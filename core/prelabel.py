from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from core.config import safe_name
from core.dataset import atomic_write_text
from core.events import EVENT_PREFIX, EventCallback, emit_stdout, make_event


def posix_join(*parts: str) -> str:
    import posixpath
    segments = [str(p).replace("\\", "/") for p in parts if str(p) != ""]
    out = segments[0]
    for seg in segments[1:]:
        out = posixpath.join(out, seg.lstrip("/"))
    return out


class PrelabelCancelled(RuntimeError):
    pass


def run_local_prelabel(job: dict[str, Any], emit: EventCallback, cancel_check) -> dict[str, Any]:
    from ultralytics import YOLO

    pool_root = Path(job["pool_root"])
    pool_state = json.loads((pool_root / "pool_state.json").read_text(encoding="utf-8"))
    pool_classes = [str(x) for x in pool_state["classes"]]
    lower_map = {name.strip().lower(): idx for idx, name in enumerate(pool_classes)}
    manual_map = {str(k).strip().lower(): int(v) for k, v in job.get("manual_mapping", {}).items()}

    model_path = str(job["model_path"])
    device = str(job.get("device", "cpu"))
    model = YOLO(model_path)
    raw_names = model.names
    model_names = {int(k): str(v) for k, v in (raw_names.items() if isinstance(raw_names, dict) else enumerate(raw_names))}

    mapping: dict[int, int] = {}
    unmatched: list[str] = []
    for model_id, name in model_names.items():
        key = name.strip().lower()
        if key in manual_map:
            pid = manual_map[key]
            if 0 <= pid < len(pool_classes):
                mapping[model_id] = pid
        elif key in lower_map:
            mapping[model_id] = lower_map[key]
        else:
            unmatched.append(name)

    emit(make_event("log", "prelabel", f"模型类别 {len(model_names)} 个，映射到标注池 {len(mapping)} 类；未匹配类别将忽略 {len(unmatched)} 个"))
    targets = job.get("targets", [])
    conf = float(job.get("conf", 0.35))
    imgsz = int(job.get("imgsz", 640))
    batch_size = max(1, int(job.get("batch_size", 4 if device == "cpu" else 16)))
    suggestion_dir = pool_root / "ai_suggestions"
    suggestion_dir.mkdir(parents=True, exist_ok=True)
    done = 0
    total_candidates = 0

    for start in range(0, len(targets), batch_size):
        if cancel_check():
            raise PrelabelCancelled("预标注已取消（已生成的建议文件保留供查看）")
        batch = targets[start:start + batch_size]
        paths = [str(t["image_path"]) for t in batch]
        results = model.predict(source=paths, conf=conf, imgsz=imgsz, device=device, verbose=False)
        for item, result in zip(batch, results):
            if cancel_check():
                raise PrelabelCancelled("预标注已取消")
            candidates = []
            boxes = result.boxes
            if boxes is not None and len(boxes) > 0:
                xywhn = boxes.xywhn.cpu().numpy().tolist()
                clss = boxes.cls.cpu().numpy().tolist()
                confs = boxes.conf.cpu().numpy().tolist()
                for xy, cls_id, cval in zip(xywhn, clss, confs):
                    pid = mapping.get(int(cls_id))
                    if pid is None:
                        continue
                    cx, cy, w, h = [float(x) for x in xy]
                    if w <= 0 or h <= 0:
                        continue
                    candidates.append({"cls": pid, "cx": cx, "cy": cy, "w": w, "h": h, "conf": round(float(cval), 4)})
            sp = suggestion_dir / (Path(item["filename"]).stem + ".json")
            atomic_write_text(sp, json.dumps(candidates, ensure_ascii=False, indent=2))
            done += 1
            total_candidates += len(candidates)
            emit(make_event("prelabel_progress", "prelabel", f"[{done}/{len(targets)}] {item['filename']}: {len(candidates)} 个候选框", done=done, total=len(targets), candidates=len(candidates)))

    summary = {"done": done, "total": len(targets), "candidates": total_candidates, "unmatched_model_classes": unmatched[:30]}
    emit(make_event("prelabel_done", "prelabel", f"预标注完成：处理 {done} 张，生成 {total_candidates} 个待确认候选框", **summary))
    return summary


def _posix_path_in_container(host_path: Path, mounts: list[tuple[Path, str]]) -> str:
    resolved = host_path.resolve()
    norm_res = os.path.normcase(str(resolved))
    ordered = sorted(mounts, key=lambda m: len(str(m[0])), reverse=True)
    for root, container_root in ordered:
        try:
            rel = resolved.relative_to(root.resolve())
        except ValueError:
            continue
        return posix_join(container_root, rel.as_posix()) if str(rel) != "." else posix_join(container_root, "")
    raise ValueError(f"路径未被容器挂载覆盖: {resolved}（已挂载 {mounts}）")


def run_docker_gpu_prelabel(job: dict[str, Any], emit: EventCallback, cancel_check) -> dict[str, Any]:
    import docker
    from docker.types import DeviceRequest
    from docker import errors

    client = docker.from_env()
    image = job["train_image"]
    try:
        client.images.get(image)
    except errors.ImageNotFound as exc:
        raise RuntimeError(f"缺少训练镜像 {image}，请先在环境与镜像页拉取") from exc

    work_dir = Path(job["work_dir"]).resolve()
    pool_root = Path(job["pool_root"]).resolve()
    model_path = Path(job["model_path"]).resolve()
    job_id = datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + __import__("uuid").uuid4().hex[:6]
    job_host_dir = work_dir / "runs" / "prelabel_jobs" / job_id
    job_host_dir.mkdir(parents=True, exist_ok=True)
    code_root = Path(__file__).resolve().parent.parent

    mounts: list[tuple[Path, str]] = [(work_dir, "/workspace")]
    extra_volumes: dict[str, dict[str, str]] = {}

    def ensure_mount(host_path: Path, preferred: str, mode: str = "rw") -> None:
        nonlocal extra_volumes
        for root, _ in mounts:
            try:
                host_path.resolve().relative_to(root)
                return
            except ValueError:
                continue
        target_root = preferred
        mounts.append((host_path.resolve(), target_root))
        extra_volumes[str(host_path.resolve())] = {"bind": target_root, "mode": mode}

    ensure_mount(pool_root, "/prelabel_pool", "rw")
    ensure_mount(model_path.parent, "/prelabel_model", "ro")
    ensure_mount(code_root, "/opt/y2m_app", "ro")

    volumes = {str(root): {"bind": croot, "mode": "rw"} for root, croot in mounts if croot == "/workspace"}
    volumes.update(extra_volumes)
    for root, croot in mounts:
        volumes[str(root)] = {"bind": croot, "mode": "ro" if croot in {"/prelabel_model", "/opt/y2m_app"} else "rw"}

    c_pool = _posix_path_in_container(pool_root, mounts)
    c_model = _posix_path_in_container(model_path, mounts)
    c_targets = []
    for t in job.get("targets", []):
        p = Path(t["image_path"]).resolve()
        c_targets.append({"filename": t["filename"], "image_path": _posix_path_in_container(p, mounts)})

    inner_job = dict(job)
    inner_job.update({"pool_root": c_pool, "model_path": c_model, "targets": c_targets, "device": "0"})
    job_json_host = job_host_dir / "job.json"
    job_json_host.write_text(json.dumps(inner_job, ensure_ascii=False, indent=2), encoding="utf-8")
    c_job_json = _posix_path_in_container(job_json_host, mounts)
    container_name = f"y2m_prelabel_{safe_name(job_id)}"

    emit(make_event("log", "prelabel", f"启动 GPU 预标注容器 {container_name}（镜像 {image}）"))
    container = client.containers.run(
        image,
        command=["python", "-m", "core.prelabel", "--job", c_job_json, "--device", "0"],
        name=container_name,
        detach=True,
        auto_remove=False,
        volumes=volumes,
        environment={"PYTHONPATH": _posix_path_in_container(code_root, mounts), "PYTHONUNBUFFERED": "1"},
        device_requests=[DeviceRequest(count=-1, capabilities=[["gpu"]])],
        labels={"yolo2maix.managed": "1", "yolo2maix.job": job_id},
    )
    cancelled = False
    try:
        stream = container.logs(stream=True, follow=True)
        for chunk in stream:
            text = chunk.decode("utf-8", errors="replace")
            for line in text.splitlines():
                if line.startswith(EVENT_PREFIX):
                    try:
                        emit(json.loads(line[len(EVENT_PREFIX):]))
                        continue
                    except Exception:
                        pass
                if line.strip():
                    emit(make_event("log", "prelabel", line))
            if cancel_check():
                cancelled = True
                emit(make_event("log", "prelabel", "收到取消请求，正在停止 GPU 预标注容器..."))
                container.stop(timeout=5)
                raise PrelabelCancelled("预标注已取消")
        result = container.wait()
        code = result.get("StatusCode", 0) if isinstance(result, dict) else int(result)
        if cancelled or cancel_check():
            raise PrelabelCancelled("预标注已取消")
        if code != 0:
            raise RuntimeError(f"Docker 预标注容器退出码 {code}，请查看上方容器日志")
        summary_file = job_host_dir / "container_summary.json"
        return {"exit_code": code, "summary_file": str(summary_file)}
    finally:
        try:
            container.remove(force=True)
            emit(make_event("log", "prelabel", f"已清理预标注容器 {container_name}"))
        except Exception:
            pass


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--job", required=True)
    parser.add_argument("--device", default=None)
    args = parser.parse_args(argv)
    job_path = Path(args.job).resolve()
    job = json.loads(job_path.read_text(encoding="utf-8"))
    cancel_file = Path(job["cancel_file"]) if job.get("cancel_file") else job_path.parent / "CANCEL_REQUESTED"
    if args.device is not None:
        job["device"] = args.device

    def cancel_check() -> bool:
        return cancel_file.exists()

    def emit(ev: dict[str, Any]) -> None:
        emit_stdout(ev)
        summary_file = job_path.parent / "container_summary.json"
        if ev.get("type") == "prelabel_done":
            try:
                summary_file.write_text(json.dumps(ev, ensure_ascii=False, indent=2), encoding="utf-8")
            except Exception:
                pass

    try:
        if job.get("backend") == "docker_gpu" and args.device is None:
            run_docker_gpu_prelabel(job, emit, cancel_check)
            summary = {"ok": True}
        else:
            summary = run_local_prelabel(job, emit, cancel_check)
        emit(make_event("job_finished", "prelabel", "预标注任务结束", ok=True, summary=summary))
        return 0
    except PrelabelCancelled as exc:
        emit(make_event("job_finished", "prelabel", str(exc), ok=False, cancelled=True))
        return 130
    except Exception as exc:
        import traceback
        emit(make_event("log", "prelabel", traceback.format_exc()))
        emit(make_event("job_finished", "prelabel", f"预标注失败: {exc}", ok=False, error=str(exc)))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
