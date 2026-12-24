from __future__ import annotations

import argparse
import os
import threading
import time
from datetime import datetime
from pathlib import Path

from core.config import PipelineConfig
from core.dataset import atomic_write_text
from core.events import emit_stdout, make_event
from core.pipeline import PipelineRunner, load_run_state


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="YOLO2MaixCAM2 后台流水线工作进程")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--retry", action="store_true")
    args = parser.parse_args(argv)

    run_dir = Path(args.run_dir).resolve()
    config = PipelineConfig.load(run_dir / "config.json")
    prior = load_run_state(run_dir) if (run_dir / "run_state.json").is_file() else {}
    work_dir = Path(prior.get("work_dir") or run_dir.parent.parent).resolve()
    logs_dir = run_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    log_path = logs_dir / "pipeline.log"
    if args.retry and log_path.exists():
        archive = logs_dir / f"pipeline_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
        os.replace(log_path, archive)

    log_lock = threading.Lock()
    with log_lock:
        with open(log_path, "a", encoding="utf-8", newline="\n") as f:
            f.write(f"\n===== worker start {datetime.now().isoformat(timespec='seconds')} retry={args.retry} =====\n")

    def emit(ev: dict) -> None:
        emit_stdout(ev)
        if ev.get("type") == "log":
            line = f"{ev.get('time', '')} [{ev.get('source', 'system')}] {ev.get('message', '')}\n"
            with log_lock:
                with open(log_path, "a", encoding="utf-8", newline="\n") as f:
                    f.write(line)

    cancel_event = threading.Event()
    cancel_file = run_dir / "CANCEL_REQUESTED"
    runner = PipelineRunner(
        config=config,
        work_dir=work_dir,
        run_dir=run_dir,
        emit=emit,
        cancel_event=cancel_event,
    )

    stop_watch = threading.Event()

    def watch_cancel() -> None:
        while not stop_watch.is_set():
            if cancel_file.exists():
                emit(make_event("log", "system", "检测到取消请求文件，正在停止当前容器并清理..."))
                runner.request_cancel()
                return
            time.sleep(0.3)

    atomic_write_text(run_dir / "RUNNING.lock", str(os.getpid()))
    watcher = threading.Thread(target=watch_cancel, name="cancel-watcher", daemon=True)
    watcher.start()
    try:
        code = runner.run(retry=args.retry)
        return code
    except KeyboardInterrupt:
        runner.request_cancel()
        return 130
    finally:
        stop_watch.set()
        (run_dir / "RUNNING.lock").unlink(missing_ok=True)


if __name__ == "__main__":
    raise SystemExit(main())
