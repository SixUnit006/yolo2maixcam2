from __future__ import annotations

import csv
import hashlib
import json
import os
import posixpath
import random
import shlex
import stat
import re
import shutil
import subprocess
import tarfile
import threading
import time
import traceback
import uuid
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import onnx
import yaml

from core.config import IMAGE_EXTENSIONS, OUTPUT_PRESETS, STAGE_LABELS, STAGES, PipelineConfig, safe_name
from core.dataset import (
    remove_tree_windows,
    atomic_write_text,
    find_split_images,
    load_data_yaml,
    normalize_class_names,
    validate_class_names,
)
from core.env_check import is_docker_running, start_docker_desktop
from core.events import EventCallback, make_event
from core.onnx_tools import extract_model_checked, validate_for_extract


class PipelineCancelled(RuntimeError):
    pass


def posix_join(*parts: str) -> str:
    segments = [str(p).replace("\\", "/") for p in parts if str(p) != ""]
    if not segments:
        return ""
    result = segments[0]
    for seg in segments[1:]:
        result = posixpath.join(result, seg.lstrip("/"))
    return result


def atomic_copy_file(src: str | Path, dst: str | Path) -> None:
    """复制文件到同目录临时文件再原子替换，兼容只读属性目录/已有文件。"""
    src_p = Path(src)
    dst_p = Path(dst)
    dst_p.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst_p.with_name(dst_p.name + f".copying.{os.getpid()}.{uuid.uuid4().hex[:5]}")
    try:
        shutil.copy2(src_p, tmp)
        try:
            os.chmod(tmp, stat.S_IRWXU | stat.S_IRWXG | stat.S_IRWXO)
        except OSError:
            pass
        os.replace(tmp, dst_p)
    finally:
        if tmp.exists():
            remove_tree_file(tmp)


def remove_tree_file(path: Path) -> None:
    try:
        os.chmod(path, stat.S_IRWXU | stat.S_IRWXG | stat.S_IRWXO)
    except OSError:
        pass
    try:
        path.unlink()
    except OSError:
        pass


def create_run_directory(work_dir: str | Path, config: PipelineConfig) -> Path:
    base = Path(work_dir).resolve()
    runs_root = base / "runs"
    runs_root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    short = uuid.uuid4().hex[:4]
    run_dir = runs_root / f"{stamp}_{config.model_out_subdir}_{short}"
    (run_dir / "logs").mkdir(parents=True, exist_ok=False)
    config.save(run_dir / "config.json")
    state = {
        "run_id": run_dir.name,
        "run_dir": str(run_dir),
        "work_dir": str(base),
        "status": "queued",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "started_at": None,
        "finished_at": None,
        "duration_seconds": None,
        "completed_stages": [],
        "current_stage": None,
        "failed_stage": None,
        "error": None,
        "metrics": {},
        "artifacts": {},
        "config": config.to_dict(),
    }
    atomic_write_text(run_dir / "run_state.json", json.dumps(state, ensure_ascii=False, indent=2))
    return run_dir


def write_run_state(run_dir: Path, state: dict[str, Any]) -> None:
    atomic_write_text(Path(run_dir) / "run_state.json", json.dumps(state, ensure_ascii=False, indent=2))


def load_run_state(run_dir: str | Path) -> dict[str, Any]:
    return json.loads((Path(run_dir) / "run_state.json").read_text(encoding="utf-8"))


def read_training_metrics(train_dir: str | Path) -> dict[str, Any]:
    base = Path(train_dir)
    csv_path = base / "exp" / "results.csv"
    if not csv_path.is_file():
        csv_path = base / "results.csv"
    if not csv_path.is_file():
        return {}
    try:
        with open(csv_path, newline="", encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        if not rows:
            return {}
        last = rows[-1]
        result: dict[str, Any] = {"epoch": int(float(last.get("epoch", len(rows))))}
        for key in (
            "metrics/precision(B)", "metrics/recall(B)", "metrics/mAP50(B)", "metrics/mAP50-95(B)",
            "train/box_loss", "train/cls_loss", "train/dfl_loss", "val/box_loss", "time",
        ):
            if key in last and last[key] not in (None, ""):
                result[key] = float(last[key])
        result["rows_count"] = len(rows)
        return result
    except Exception:
        return {}


def build_pulsar_config(
    npu_mode: str,
    input_tensor: str,
    calib_tar_container: str,
    calib_count: int,
    output_nodes: list[list[Any]],
    cosine: float = 0.9,
) -> dict[str, Any]:
    return {
        "model_type": "ONNX",
        "npu_mode": npu_mode,
        "quant": {
            "input_configs": [{
                "tensor_name": input_tensor,
                "calibration_dataset": calib_tar_container,
                "calibration_size": int(calib_count),
                "calibration_mean": [0, 0, 0],
                "calibration_std": [255, 255, 255],
            }],
            "calibration_method": "MinMax",
            "precision_analysis": True,
        },
        "input_processors": [{
            "tensor_name": input_tensor,
            "tensor_format": "RGB",
            "tensor_layout": "NCHW",
            "src_format": "RGB",
            "src_dtype": "U8",
            "src_layout": "NHWC",
            "csc_mode": "NoCSC",
        }],
        "output_processors": [{"tensor_name": n, "dst_perm": list(p)} for n, p in output_nodes],
        "compiler": {
            "check": 3,
            "check_mode": "CheckOutput",
            "check_cosine_simularity": float(cosine),
        },
    }


class PipelineRunner:
    def __init__(
        self,
        config: PipelineConfig,
        work_dir: str | Path,
        run_dir: str | Path,
        emit: EventCallback | None = None,
        cancel_event: threading.Event | None = None,
        docker_client: Any = None,
        skip_docker_ensure: bool = False,
    ) -> None:
        self.config = config
        self.work_dir = Path(work_dir).resolve()
        self.run_dir = Path(run_dir).resolve()
        self.run_dir.mkdir(parents=True, exist_ok=True)
        (self.run_dir / "logs").mkdir(exist_ok=True)
        self.external_emit = emit or (lambda _e: None)
        self.cancel_event = cancel_event or threading.Event()
        self.internal_abort = threading.Event()
        self.skip_docker_ensure = skip_docker_ensure
        self.client = docker_client
        self.active_lock = threading.RLock()
        self.active_containers: dict[str, Any] = {}
        self.log_lock = threading.Lock()
        self.start_time = time.time()
        self.state: dict[str, Any] = self._initial_state()
        run_token = re.sub(r"[^a-zA-Z0-9]", "", self.run_dir.name)[-20:] or uuid.uuid4().hex[:10]
        self.name_prefix = f"y2m_{run_token}"
        self.mounts: list[tuple[Path, str]] = [(self.work_dir, "/workspace")]

    def _initial_state(self) -> dict[str, Any]:
        p = self.run_dir / "run_state.json"
        if p.is_file():
            try:
                return json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                pass
        return {
            "run_id": self.run_dir.name,
            "run_dir": str(self.run_dir),
            "work_dir": str(self.work_dir),
            "status": "queued",
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "completed_stages": [],
            "artifacts": {},
            "metrics": {},
            "config": self.config.to_dict(),
        }

    def _save_state(self) -> None:
        self.state["config"] = self.config.to_dict()
        self.state["duration_seconds"] = round(time.time() - self.start_time, 2) if self.state.get("started_at") else self.state.get("duration_seconds")
        write_run_state(self.run_dir, self.state)

    def emit_event(self, ev: dict[str, Any]) -> None:
        self.external_emit(ev)

    def log(self, message: str, source: str = "system") -> None:
        for part in str(message).replace("\r", "\n").split("\n"):
            if part.strip():
                self.emit_event(make_event("log", source, part.rstrip()))

    def request_cancel(self) -> None:
        self.cancel_event.set()
        self._stop_active_containers()

    def _is_cancelled(self) -> bool:
        return self.cancel_event.is_set() or self.internal_abort.is_set()

    def _check_cancel(self) -> None:
        if self.cancel_event.is_set():
            raise PipelineCancelled("用户取消了任务")
        if self.internal_abort.is_set():
            raise RuntimeError("并行任务中另一分支失败，已中止本分支")

    def _container_name(self, role: str) -> str:
        return safe_name(f"{self.name_prefix}_{role}", "y2m_container").replace("_", "_")

    def _register_mount(self, host_path: Path, preferred: str, mode: str = "rw") -> None:
        hp = host_path.resolve()
        for root, _ in self.mounts:
            try:
                hp.relative_to(root)
                return
            except ValueError:
                continue
        self.mounts.append((hp, preferred))
        for existing in self.mounts[:-1]:
            try:
                hp.relative_to(existing[0])
                return
            except ValueError:
                continue
        _ = mode

    def _volume_dict(self) -> dict[str, dict[str, str]]:
        volumes: dict[str, dict[str, str]] = {}
        for root, croot in self.mounts:
            mode = "rw"
            if croot.startswith("/external_models"):
                mode = "ro"
            volumes[str(root)] = {"bind": croot, "mode": mode}
        return volumes

    def to_container(self, host_path: str | Path) -> str:
        hp = Path(host_path).resolve()
        ordered = sorted(self.mounts, key=lambda m: len(str(m[0])), reverse=True)
        for root, croot in ordered:
            try:
                rel = hp.relative_to(root)
            except ValueError:
                continue
            return posix_join(croot, rel.as_posix()) if str(rel) != "." else croot
        raise ValueError(f"宿主机路径不在容器挂载范围内: {hp}")

    def _setup_mounts(self) -> None:
        ds_dir = self.config.resolve_dataset_dir(self.work_dir)
        if ds_dir.is_dir():
            self._register_mount(ds_dir, "/external_dataset", "rw")
        model_path = self.config.resolve_model_path(self.work_dir)
        if model_path.exists():
            self._register_mount(model_path.parent, "/external_models", "ro")

    def _start_container(self, role: str, image: str, gpu: bool = False, privileged: bool = False, shm_size: str | None = None, use_default_entrypoint: bool = False) -> Any:
        from docker.types import DeviceRequest
        from docker import errors

        name = self._container_name(role)
        try:
            old = self.client.containers.get(name)
            old.stop(timeout=3)
            old.remove(force=True)
        except errors.NotFound:
            pass
        except Exception:
            try:
                old.remove(force=True)
            except Exception:
                pass

        kwargs: dict[str, Any] = {
            "name": name,
            "detach": True,
            "auto_remove": False,
            "volumes": self._volume_dict(),
            "labels": {"yolo2maix.managed": "1", "yolo2maix.run": self.run_dir.name},
            "stdin_open": True,
            "privileged": privileged,
        }
        if use_default_entrypoint:
            # pulsar2 镜像 Entrypoint=["/bin/bash"]：不传 command，用 tty 保持默认 bash 常驻
            kwargs["tty"] = True
        else:
            kwargs["command"] = ["tail", "-f", "/dev/null"]
            kwargs["tty"] = False
        if shm_size:
            kwargs["shm_size"] = shm_size
        if gpu:
            kwargs["device_requests"] = [DeviceRequest(count=-1, capabilities=[["gpu"]])]
            kwargs["environment"] = ["NVIDIA_VISIBLE_DEVICES=all"]
        elif role == "train" and str(self.config.device).lower() == "cpu":
            kwargs["environment"] = ["NVIDIA_VISIBLE_DEVICES="]

        container = self.client.containers.run(image, **kwargs)
        actual_name = getattr(container, "name", name)
        with self.active_lock:
            self.active_containers[actual_name] = container
        self.log(f"容器已启动: {actual_name} ({image})", "system")
        self._wait_container_running(actual_name)
        return container

    def _wait_container_running(self, name: str, timeout_s: float = 12.0) -> Any:
        from docker import errors
        deadline = time.monotonic() + timeout_s
        last_status = "unknown"
        while time.monotonic() < deadline:
            try:
                c = self.client.containers.get(name)
                c.reload()
                last_status = c.status
                if last_status == "running":
                    with self.active_lock:
                        self.active_containers[name] = c
                    return c
                if last_status in ("exited", "dead", "removing"):
                    logs = c.logs(tail=60).decode("utf-8", errors="replace")
                    raise RuntimeError(f"容器启动后立即退出（status={last_status}）：{name}\n容器日志：\n{logs[-1500:]}")
            except errors.NotFound as exc:
                raise RuntimeError(f"容器 {name} 启动后消失: {exc}") from exc
            time.sleep(0.25)
        raise RuntimeError(f"容器 {name} 在 {timeout_s} 秒内未进入 running 状态（当前 {last_status}）")

    def _remove_container(self, name: str) -> None:
        from docker import errors
        with self.active_lock:
            obj = self.active_containers.pop(name, None)
        try:
            if obj is not None:
                try:
                    obj.stop(timeout=5)
                except Exception:
                    pass
                obj.remove(force=True)
            else:
                c = self.client.containers.get(name)
                c.stop(timeout=5)
                c.remove(force=True)
        except errors.NotFound:
            pass
        except Exception as exc:
            self.log(f"清理容器 {name} 时提示: {exc}", "system")

    def _stop_active_containers(self) -> None:
        with self.active_lock:
            items = list(self.active_containers.items())
        for name, obj in items:
            try:
                obj.stop(timeout=3)
            except Exception:
                pass

    def _cleanup_containers(self) -> None:
        with self.active_lock:
            names = list(self.active_containers.keys())
        for name in names:
            self._remove_container(name)

    def _exec_in_container(self, container_name: str, cmd: list[str], source: str, workdir: str | None = None) -> None:
        self._check_cancel()
        try:
            exec_create = self.client.api.exec_create(container_name, cmd, workdir=workdir or "/workspace")
        except Exception as exc:
            log_tail = ""
            try:
                c = self.client.containers.get(container_name)
                c.reload()
                raw_logs = c.logs(tail=40)
                log_tail = raw_logs.decode("utf-8", errors="replace") if isinstance(raw_logs, bytes) else str(raw_logs)
            except Exception:
                pass
            raise RuntimeError(f"容器 {container_name} 无法执行命令（可能未保持运行）：{exc}\n容器近期日志：\n{log_tail[-1200:]}") from exc
        exec_id = exec_create["Id"]
        stream = self.client.api.exec_start(exec_id, stream=True, demux=False)
        buffer = ""
        tail: deque[str] = deque(maxlen=12)
        last_metrics = time.monotonic()

        def handle_text(text: str) -> None:
            nonlocal buffer
            buffer += text.replace("\r", "\n")
            while "\n" in buffer:
                line, buffer = buffer.split("\n", 1)
                line = line.rstrip()
                if line.strip():
                    tail.append(line)
                    self.log(line, source)

        for chunk in stream:
            if self._is_cancelled():
                raise PipelineCancelled("用户取消了任务")
            if isinstance(chunk, bytes):
                handle_text(chunk.decode("utf-8", errors="replace"))
            else:
                handle_text(str(chunk))
            if source == "train" and time.monotonic() - last_metrics >= 4.0:
                last_metrics = time.monotonic()
                self._emit_train_progress()

        if buffer.strip():
            tail.append(buffer.strip())
            self.log(buffer.strip(), source)

        if self.cancel_event.is_set():
            raise PipelineCancelled("用户取消了任务")
        if self.internal_abort.is_set():
            raise RuntimeError("并行编译的另一分支失败，本分支已中止")

        info = self.client.api.exec_inspect(exec_id)
        code = info.get("ExitCode", 0)
        if code != 0:
            detail = "\n".join(tail)
            raise RuntimeError(f"容器内命令退出码 {code}（{source}）。末尾日志：\n{detail}")

    def _emit_train_progress(self) -> None:
        metrics = read_training_metrics(self.run_dir / "train")
        if metrics:
            self.state["metrics"] = metrics
            self.emit_event(make_event("progress", "train", f"训练进度 epoch {metrics.get('epoch', '?')}/{self.config.epochs}", stage="train", metrics=metrics))

    def _mode_stages(self) -> list[str]:
        mapping = {
            "full": ["train", "export", "extract", "quant"],
            "from_pt": ["export", "extract", "quant"],
            "from_onnx": ["extract", "quant"],
            "from_extracted_onnx": ["quant"],
        }
        return mapping[self.config.run_mode]

    def _stages_to_run(self, retry: bool) -> list[str]:
        ordered_all = list(STAGES)
        mode_stages = self._mode_stages()
        if not retry:
            return mode_stages
        completed = set(self.state.get("completed_stages", []))
        pending = [s for s in ordered_all if s in mode_stages and s not in completed]
        invalidation_order = ["train", "export", "extract", "quant"]
        check_paths = {
            "train": self.run_dir / "train" / "exp" / "weights" / "best.pt",
            "export": self.run_dir / "onnx" / "best.onnx",
            "extract": self.run_dir / "onnx" / "best_extracted.onnx",
            "quant": self._expected_release_dir() / f"{self.config.model_out_subdir}.mud",
        }
        first_missing = None
        for s in invalidation_order:
            if s not in mode_stages:
                continue
            if s in completed and not check_paths[s].exists():
                first_missing = invalidation_order.index(s)
                break
        if first_missing is not None:
            missing_stages = invalidation_order[first_missing:]
            pending = [s for s in ordered_all if s in mode_stages and (s in missing_stages or s in pending)]
        return [s for s in ordered_all if s in pending]

    def _ensure_mode_input_artifacts(self, retry: bool) -> None:
        input_dir = self.run_dir / "input"
        input_dir.mkdir(exist_ok=True)
        mode = self.config.run_mode
        source = self.config.resolve_artifact_path(self.work_dir) if self.config.source_artifact else None

        def link_or_copy(src: Path, dst: Path) -> None:
            dst.parent.mkdir(parents=True, exist_ok=True)
            if src.resolve() == dst.resolve():
                return
            if retry and dst.exists():
                return
            dst.unlink(missing_ok=True)
            try:
                os.link(src, dst)
            except OSError:
                shutil.copy2(src, dst)

        if mode == "from_pt" and source:
            link_or_copy(source, input_dir / "source.pt")
        elif mode == "from_onnx" and source:
            link_or_copy(source, self.run_dir / "onnx" / "best.onnx")
        elif mode == "from_extracted_onnx" and source:
            link_or_copy(source, self.run_dir / "onnx" / "best_extracted.onnx")

    def _prepare_dataset_runtime(self) -> tuple[Path, list[str], Path]:
        from core.dataset import resolve_split_dir

        ds_dir, yaml_path, data = load_data_yaml(self.config.resolve_dataset_dir(self.work_dir))
        names = normalize_class_names(data)
        validate_class_names(names)
        declared_nc = data.get("nc")
        if declared_nc is not None and int(declared_nc) != len(names):
            self.log(f"警告：data.yaml 中 nc={declared_nc} 与 names 数量 {len(names)} 不一致，本次按 names 数量 {len(names)} 写入 MUD。", "dataset")

        runtime_data = dict(data)
        runtime_data["path"] = self.to_container(ds_dir)
        runtime_data["names"] = names
        runtime_data["nc"] = len(names)

        for split in ("train", "val", "test"):
            val = data.get(split)
            if val is None:
                continue
            vals = val if isinstance(val, list) else [val]
            new_vals = []
            for v in vals:
                p = Path(str(v))
                if p.is_absolute() and p.exists():
                    self._register_mount(p, f"/external_split_{split}_{len(self.mounts)}", "rw")
                    new_vals.append(self.to_container(p))
                else:
                    new_vals.append(str(v).replace("\\", "/"))
            runtime_data[split] = new_vals if isinstance(val, list) else new_vals[0]

        runtime_yaml = self.run_dir / "data.runtime.yaml"
        atomic_write_text(runtime_yaml, yaml.safe_dump(runtime_data, allow_unicode=True, sort_keys=False, default_flow_style=False))
        self.log(f"已生成运行专用 data.runtime.yaml（原 data.yaml 未被修改）: {runtime_yaml}", "dataset")
        _ = resolve_split_dir
        return runtime_yaml, names, ds_dir

    def _ensure_docker_and_images(self, stages: list[str]) -> None:
        self._setup_mounts()
        if not is_docker_running():
            if self.skip_docker_ensure:
                raise RuntimeError("Docker daemon 未运行")
            self.log("Docker 未运行，正在尝试启动 Docker Desktop...", "system")
            if not start_docker_desktop(lambda m: self.log(m, "system")):
                raise RuntimeError("Docker Desktop 未能自动启动，请手动启动后重试")

        if self.client is None:
            import docker
            self.client = docker.from_env()
        try:
            self.client.ping()
        except Exception as exc:
            raise RuntimeError(f"无法连接 Docker daemon: {exc}") from exc

        from docker import errors
        missing = []
        for image in self.config.required_images(stages):
            try:
                self.client.images.get(image)
                self.log(f"镜像检查通过: {image}", "system")
            except errors.ImageNotFound:
                missing.append(image)
        if missing:
            raise RuntimeError("缺少所需 Docker 镜像：\n- " + "\n- ".join(missing) + "\n请到「环境与镜像」页拉取、构建或导入后重试。")

    def run(self, retry: bool = False) -> int:
        current_stage: str | None = None
        try:
            self.state.update({
                "status": "running",
                "started_at": datetime.now().isoformat(timespec="seconds"),
                "finished_at": None,
                "error": None,
                "failed_stage": None,
                "work_dir": str(self.work_dir),
            })
            (self.run_dir / "CANCEL_REQUESTED").unlink(missing_ok=True)
            self._save_state()

            stages = self._stages_to_run(retry)
            if not stages:
                self.log("所有目标步骤均已完成，无需重复执行。", "system")
            self._prepare_dataset_runtime()
            if not self.config.allow_mismatched_preset:
                current_key = f"{self.config.model_family}:{self.config.task_type}"
                other_matches = [k for k, v in OUTPUT_PRESETS.items() if v == self.config.output_nodes and k != current_key]
                if other_matches:
                    raise ValueError(
                        f"OUTPUT_NODES 完整匹配了预设 {other_matches}，与当前模型系列/任务 ({current_key}) 不一致。"
                        "为避免白跑训练，已在启动前阻止。请同步修改 OUTPUT_NODES；若为确认过的自定义结构，可在 main.py 设置 ALLOW_MISMATCHED_PRESET = True。"
                    )
            errors = self.config.validation_errors(self.work_dir, stages)
            if errors:
                raise ValueError("运行前参数校验未通过：\n- " + "\n- ".join(errors))
            self._ensure_docker_and_images(stages)
            self._ensure_mode_input_artifacts(retry)

            stage_methods = {
                "train": self._stage_train,
                "export": self._stage_export,
                "extract": self._stage_extract,
                "quant": self._stage_quant,
            }
            total = len(stages)
            for idx, stage in enumerate(stages, start=1):
                self._check_cancel()
                current_stage = stage
                self.state.update({"status": "running", "current_stage": stage, "failed_stage": None})
                self._save_state()
                self.emit_event(make_event("stage_started", "system", STAGE_LABELS[stage], stage=stage, index=idx, total=total, label=STAGE_LABELS[stage]))
                self.log(f"========== 开始阶段 {idx}/{total}：{STAGE_LABELS[stage]} ==========", "system")
                stage_methods[stage]()
                completed = self.state.setdefault("completed_stages", [])
                if stage not in completed:
                    completed.append(stage)
                    completed.sort(key=lambda s: STAGES.index(s))
                self.state["current_stage"] = None
                self.state["metrics"] = read_training_metrics(self.run_dir / "train") or self.state.get("metrics", {})
                self._save_state()
                self.emit_event(make_event("stage_done", "system", STAGE_LABELS[stage], stage=stage, label=STAGE_LABELS[stage]))

            self.state["status"] = "completed"
            self.state["finished_at"] = datetime.now().isoformat(timespec="seconds")
            self.state["duration_seconds"] = round(time.time() - self.start_time, 2)
            self._save_state()
            release_dir = str(self._expected_release_dir())
            self.emit_event(make_event("pipeline_finished", "system", "全流程执行完成", ok=True, cancelled=False, run_dir=str(self.run_dir), release_dir=release_dir, artifacts=self.state.get("artifacts", {})))
            return 0

        except PipelineCancelled as exc:
            self.state.update({"status": "cancelled", "finished_at": datetime.now().isoformat(timespec="seconds"), "error": str(exc)})
            if current_stage:
                self.state["failed_stage"] = current_stage
            self.state["current_stage"] = None
            self._save_state()
            self._cleanup_containers()
            self.emit_event(make_event("pipeline_finished", "system", f"任务已取消：{exc}", ok=False, cancelled=True, run_dir=str(self.run_dir), failed_stage=self.state.get("failed_stage")))
            return 130
        except Exception as exc:
            self.state.update({"status": "failed", "finished_at": datetime.now().isoformat(timespec="seconds"), "error": str(exc), "failed_stage": current_stage})
            self.state["current_stage"] = None
            self._save_state()
            self.log(traceback.format_exc(), "system")
            self._cleanup_containers()
            self.emit_event(make_event("pipeline_finished", "system", f"执行失败: {exc}", ok=False, cancelled=False, error=str(exc), run_dir=str(self.run_dir), failed_stage=current_stage))
            return 1
        finally:
            self._cleanup_containers()
            (self.run_dir / "RUNNING.lock").unlink(missing_ok=True)

    def _stage_train(self) -> None:
        container = self._start_container("train", self.config.train_image, gpu=str(self.config.device).lower() != "cpu", shm_size=self.config.shm_size)
        cname = container.name
        try:
            model_path = self.config.resolve_model_path(self.work_dir)
            if model_path.is_file():
                self.log(f"使用本地预训练权重: {model_path}", "train")
            else:
                if not self.model_name_is_downloadable():
                    raise FileNotFoundError(f"本地权重不存在: {model_path}（自定义路径不存在，无法按官方名称下载）")
                target_host = (self.work_dir / self.config.pretrained_dir / Path(self.config.model_name).name).resolve()
                target_host.parent.mkdir(parents=True, exist_ok=True)
                self.log(f"本地未找到 {model_path}，在训练容器内下载并缓存到 {target_host}", "train")
                code = (
                    "import sys, pathlib, shutil; from ultralytics import YOLO; "
                    "m = YOLO(sys.argv[1]); src = pathlib.Path(m.ckpt_path or sys.argv[1]); dst = pathlib.Path(sys.argv[2]); "
                    "dst.parent.mkdir(parents=True, exist_ok=True); "
                    "shutil.copy2(src, dst) if src.resolve() != dst.resolve() else None; print('cached:', dst)"
                )
                self._exec_in_container(cname, ["python", "-c", code, self.config.model_name, self.to_container(target_host)], "train")
                model_path = target_host
                if not model_path.is_file():
                    raise FileNotFoundError(f"权重下载后未找到缓存文件: {model_path}")

            runtime_yaml, _, _ = self._prepare_dataset_runtime()
            h, w = self.config.image_hw()
            train_out = self.run_dir / "train"
            train_out.mkdir(parents=True, exist_ok=True)
            cmd = [
                "yolo", "train",
                f"data={self.to_container(runtime_yaml)}",
                f"model={self.to_container(model_path)}",
                f"epochs={self.config.epochs}",
                f"imgsz={h},{w}",
                f"batch={self.config.batch}",
                f"device={self.config.device}",
                f"degrees={self.config.degrees}",
                f"project={self.to_container(train_out)}",
                "name=exp",
                "exist_ok=True",
            ]
            self._exec_in_container(cname, cmd, "train")
            best_pt = train_out / "exp" / "weights" / "best.pt"
            if not best_pt.is_file():
                raise FileNotFoundError(f"训练结束但未找到 best.pt: {best_pt}")
            metrics = read_training_metrics(train_out)
            self.state["metrics"] = metrics
            self.state["artifacts"]["best_pt"] = str(best_pt)
            self._emit_train_progress()
        finally:
            self._remove_container(cname)

    @staticmethod
    def model_name_is_downloadable_from(name: str) -> bool:
        base = Path(name).name
        return bool(re.fullmatch(r"(?i)yolo(v?\d+)?[a-z0-9.-]*\.pt", base)) or ("/" not in name and "\\" not in name and base.endswith(".pt"))

    def model_name_is_downloadable(self) -> bool:
        return self.model_name_is_downloadable_from(self.config.model_name)

    def _resolve_best_pt_for_export(self) -> Path:
        if self.config.run_mode == "from_pt":
            p = self.run_dir / "input" / "source.pt"
        else:
            p = self.run_dir / "train" / "exp" / "weights" / "best.pt"
        if not p.is_file():
            raise FileNotFoundError(f"导出所需 best.pt 不存在: {p}")
        return p

    def _stage_export(self) -> None:
        env = self.config.onnx_env_map[self.config.model_family]
        onnx_image = env["image"]
        opset = int(env.get("opset", 17))
        best_pt = self._resolve_best_pt_for_export()
        h, w = self.config.image_hw()
        self.log(f"使用 ONNX 导出镜像 {onnx_image}（opset={opset}，输入 {h}×{w}）", "onnx")
        container = self._start_container("export", onnx_image, gpu=False)
        cname = container.name
        try:
            code = (
                "import sys; from ultralytics import YOLO; "
                "m = YOLO(sys.argv[1]); "
                "m.export(format='onnx', imgsz=[int(sys.argv[2]), int(sys.argv[3])], dynamic=False, simplify=True, opset=int(sys.argv[4]))"
            )
            self._exec_in_container(
                cname,
                ["python", "-c", code, self.to_container(best_pt), str(h), str(w), str(opset)],
                "onnx",
            )
            produced = best_pt.parent / "best.onnx"
            if not produced.is_file():
                raise FileNotFoundError(f"导出容器结束但未生成 ONNX: {produced}")
            target = self.run_dir / "onnx" / "best.onnx"
            target.parent.mkdir(parents=True, exist_ok=True)
            if produced.resolve() != target.resolve():
                shutil.copy2(produced, target)
            self.state["artifacts"]["best_onnx"] = str(target)
            self.log(f"ONNX 已保存到本次运行目录: {target}", "onnx")
        finally:
            self._remove_container(cname)

    def _stage_extract(self) -> None:
        src = self.run_dir / "onnx" / "best.onnx"
        if not src.is_file():
            raise FileNotFoundError(f"裁剪所需 ONNX 不存在: {src}")
        dst = self.run_dir / "onnx" / "best_extracted.onnx"
        self.log(f"预检并裁剪 ONNX 子图：input={self.config.input_nodes}，输出 {len(self.config.output_nodes)} 个", "onnx")
        check = extract_model_checked(src, dst, self.config.input_nodes, self.config.output_nodes)
        for out in check["outputs"]:
            self.log(f"  输出 {out['name']} shape={out['shape_text']} dst_perm={out['perm']}", "onnx")
        self.state["artifacts"]["best_extracted_onnx"] = str(dst)
        self.log(f"子图裁剪与校验通过: {dst}", "onnx")

    def _prepare_calibration(self, input_tensor: str) -> tuple[Path, int]:
        cal_dir = self.run_dir / "calib"
        cal_dir.mkdir(parents=True, exist_ok=True)
        tar_path = cal_dir / "calib.tar"
        tmp_tar = cal_dir / "calib.building.tar"
        tmp_tar.unlink(missing_ok=True)
        manifest: dict[str, str] = {}

        if self.config.auto_calib:
            images = find_split_images(self.config.resolve_dataset_dir(self.work_dir), "train")
            if not images:
                raise FileNotFoundError("训练集 images/train 中没有可用于自动校准的图片")
            count = min(self.config.calib_count, len(images))
            if self.config.calib_count > len(images):
                self.log(f"CALIB_COUNT={self.config.calib_count} 超过训练集图片数 {len(images)}，本次使用全部 {len(images)} 张（不修改原 calib/ 目录）。", "dataset")
            rng = random.Random(self.config.calib_seed)
            selected = rng.sample(images, count) if count < len(images) else list(images)
            with tarfile.open(tmp_tar, "w") as tar:
                for idx, img in enumerate(sorted(selected, key=lambda p: str(p)), start=1):
                    arc = f"{idx:04d}_{img.name}"
                    tar.add(str(img), arcname=arc)
                    manifest[arc] = str(img)
        else:
            source = self.config.resolve_calib_dir(self.work_dir)
            if source.is_file() and source.suffix.lower() == ".tar":
                shutil.copy2(source, tmp_tar)
            elif source.is_dir():
                files = [p for p in sorted(source.iterdir()) if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS]
                if not files:
                    raise FileNotFoundError(f"手动校准目录中没有图片: {source}")
                with tarfile.open(tmp_tar, "w") as tar:
                    for idx, img in enumerate(files, start=1):
                        arc = f"{idx:04d}_{img.name}"
                        tar.add(str(img), arcname=arc)
                        manifest[arc] = str(img)
            else:
                raise FileNotFoundError(f"手动校准路径不存在: {source}")

        with tarfile.open(tmp_tar, "r") as tar:
            count = sum(1 for m in tar.getmembers() if m.isfile() and Path(m.name).suffix.lower() in IMAGE_EXTENSIONS)
        if count <= 0:
            tmp_tar.unlink(missing_ok=True)
            raise ValueError("校准包中没有有效图片")
        os.replace(tmp_tar, tar_path)
        atomic_write_text(cal_dir / "calib_manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2))
        self.log(f"校准包就绪: {tar_path}（{count} 张图片）", "dataset")
        _ = input_tensor
        return tar_path, count

    def _expected_release_dir(self) -> Path:
        return self.run_dir / "release"

    def _stage_quant(self) -> None:
        extracted = self.run_dir / "onnx" / "best_extracted.onnx"
        if not extracted.is_file():
            raise FileNotFoundError(f"量化所需裁剪后 ONNX 不存在: {extracted}")
        model = onnx.load(str(extracted))
        graph_inputs = [i.name for i in model.graph.input]
        input_tensor = self.config.input_nodes[0]
        if input_tensor not in graph_inputs:
            raise ValueError(f"裁剪后模型输入为 {graph_inputs}，与量化输入节点 {input_tensor} 不一致")
        for name, _ in self.config.output_nodes:
            graph_tensor_names = {o for node in model.graph.node for o in node.output} | {o.name for o in model.graph.output}
            if name not in graph_tensor_names:
                raise ValueError(f"裁剪后模型中找不到 Pulsar2 输出节点 {name}")

        cal_tar, cal_count = self._prepare_calibration(input_tensor)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        pulsar_dir = self.run_dir / f"quant_work_{stamp}_{uuid.uuid4().hex[:5]}"
        pulsar_dir.mkdir(parents=True, exist_ok=False)
        npu_tem = pulsar_dir / "npu_tem"
        vnpu_tem = pulsar_dir / "vnpu_tem"
        self.log(f"本次量化使用全新工作目录（不删除、不覆盖旧 Pulsar 目录）: {pulsar_dir}", "system")
        self.state.setdefault("artifacts", {})["quant_work_dir"] = str(pulsar_dir)
        self._save_state()

        cfg_npu = build_pulsar_config("NPU2", input_tensor, self.to_container(cal_tar), cal_count, self.config.output_nodes, self.config.cosine_similarity)
        cfg_vnpu = build_pulsar_config("NPU1", input_tensor, self.to_container(cal_tar), cal_count, self.config.output_nodes, self.config.cosine_similarity)
        cfg_npu_path = pulsar_dir / "config_npu.json"
        cfg_vnpu_path = pulsar_dir / "config_vnpu.json"
        atomic_write_text(cfg_npu_path, json.dumps(cfg_npu, ensure_ascii=False, indent=2))
        atomic_write_text(cfg_vnpu_path, json.dumps(cfg_vnpu, ensure_ascii=False, indent=2))

        c_npu = self._start_container("pulsar_npu", self.config.pulsar_image, privileged=True, use_default_entrypoint=True)
        try:
            c_vnpu = self._start_container("pulsar_vnpu", self.config.pulsar_image, privileged=True, use_default_entrypoint=True)
        except Exception:
            self._remove_container(c_npu.name)
            raise

        names = {c_npu.name, c_vnpu.name}

        def compile_one(cname: str, out_dir: Path, cfg_path: Path, label: str, source: str) -> Path:
            cmd = [
                "pulsar2", "build", "--target_hardware", "AX620E",
                "--input", self.to_container(extracted),
                "--output_dir", self.to_container(out_dir),
                "--config", self.to_container(cfg_path),
            ]
            self._exec_in_container(cname, ["bash", "-c", shlex.join(cmd)], source, workdir="/data")
            compiled = out_dir / "compiled.axmodel"
            if not compiled.is_file():
                raise FileNotFoundError(f"{label} 编译完成但未找到 {compiled}")
            self.log(f"{label} 编译成功: {compiled}", source)
            return compiled

        executor = ThreadPoolExecutor(max_workers=2)
        try:
            futures = [
                executor.submit(compile_one, c_npu.name, npu_tem, cfg_npu_path, "NPU2", "npu"),
                executor.submit(compile_one, c_vnpu.name, vnpu_tem, cfg_vnpu_path, "VNPU1", "vnpu"),
            ]
            paths = []
            try:
                paths = [f.result() for f in futures]
            except Exception:
                self.internal_abort.set()
                self._stop_active_containers()
                raise
            npu_compiled, vnpu_compiled = paths
        finally:
            executor.shutdown(wait=True)
            for name in list(names):
                self._remove_container(name)

        _, class_names, _ = self._prepare_dataset_runtime()
        release = self._expected_release_dir()
        release.mkdir(parents=True, exist_ok=True)
        stem = self.config.model_out_subdir
        npu_name = f"{stem}_npu.axmodel"
        vnpu_name = f"{stem}_vnpu.axmodel"
        mud_name = f"{stem}.mud"
        atomic_copy_file(npu_compiled, release / npu_name)
        atomic_copy_file(vnpu_compiled, release / vnpu_name)

        mud_content = f"""[basic]
type = axmodel
model_npu = {npu_name}
model_vnpu = {vnpu_name}

[extra]
model_type = {self.config.model_family}
type = {self.config.task_type}
input_type = rgb
labels = {",".join(class_names)}

input_cache = true
output_cache = true
input_cache_flush = true
output_cache_inval = true

mean = 0,0,0
scale = 0.00392156862745098,0.00392156862745098,0.00392156862745098
"""
        atomic_write_text(release / mud_name, mud_content)

        files_info = {}
        for fn in (npu_name, vnpu_name, mud_name):
            fp = release / fn
            files_info[fn] = {"size": fp.stat().st_size, "sha256": hashlib.sha256(fp.read_bytes()).hexdigest()}
        manifest = {
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "run_dir": str(self.run_dir),
            "model_type": self.config.model_family,
            "task_type": self.config.task_type,
            "input_shape": list(self.config.image_hw()),
            "labels": class_names,
            "files": files_info,
            "config": self.config.to_dict(),
        }
        atomic_write_text(release / "manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2))

        compat_dir = self.work_dir / "maix_model" / stem
        compat_dir.mkdir(parents=True, exist_ok=True)
        for fn in (npu_name, vnpu_name, mud_name):
            atomic_copy_file(release / fn, compat_dir / fn)

        self.state["artifacts"].update({
            "release_dir": str(release),
            "npu_axmodel": str(release / npu_name),
            "vnpu_axmodel": str(release / vnpu_name),
            "mud": str(release / mud_name),
            "compat_dir": str(compat_dir),
        })
        self.log(f"MUD 与双模型已生成到: {release}", "system")
        self.log(f"同步交付副本到: {compat_dir}", "system")
