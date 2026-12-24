from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable


def run_capture(cmd: list[str], timeout: int = 15, cwd: str | Path | None = None) -> tuple[int, str]:
    try:
        p = subprocess.run(
            cmd, cwd=str(cwd) if cwd else None, capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=timeout, check=False,
            env={**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONDONTWRITEBYTECODE": "1"},
        )
        return p.returncode, ((p.stdout or "") + (p.stderr or "")).strip()
    except FileNotFoundError:
        return 127, f"找不到命令: {cmd[0]}"
    except subprocess.TimeoutExpired:
        return 124, f"命令超时（>{timeout}s）: {' '.join(cmd[:4])}"
    except Exception as exc:
        return 1, str(exc)


def inspect_python_env(python_exe: str | None = None) -> dict[str, Any]:
    exe = python_exe or sys.executable
    code = r'''
import json, os, sys, importlib.util, importlib.metadata as m
pairs = [("onnx","onnx"),("docker","docker"),("PyYAML","yaml"),("PySide6","PySide6"),("torch","torch"),("ultralytics","ultralytics"),("onnxruntime","onnxruntime"),("Pillow","PIL")]
packages = {}
for dist, mod in pairs:
    found = importlib.util.find_spec(mod) is not None
    ver = None
    if found:
        try: ver = m.version(dist)
        except Exception: ver = "installed"
    packages[dist] = ver
cuda = False
torch_ver = packages.get("torch")
if torch_ver:
    try:
        import torch
        cuda = bool(torch.cuda.is_available())
    except Exception:
        pass
providers = []
if packages.get("onnxruntime"):
    try:
        import onnxruntime as ort
        providers = list(ort.get_available_providers())
    except Exception:
        pass
print("__ENV_JSON__" + json.dumps({
    "python": sys.version.split()[0], "executable": sys.executable,
    "conda_prefix": os.environ.get("CONDA_PREFIX", ""), "conda_env": os.environ.get("CONDA_DEFAULT_ENV", ""),
    "packages": packages, "torch_cuda": cuda, "ort_providers": providers,
}, ensure_ascii=False))
'''
    rc, out = run_capture([exe, "-c", code], timeout=45, cwd=tempfile_dir())
    for line in out.splitlines():
        if line.startswith("__ENV_JSON__"):
            try:
                data = json.loads(line[len("__ENV_JSON__"):])
                data["ok"] = rc == 0
                return data
            except Exception as exc:
                return {"ok": False, "error": str(exc), "raw": out}
    return {"ok": False, "error": out or f"检测失败 rc={rc}", "executable": exe}


def tempfile_dir() -> str:
    import tempfile
    return tempfile.gettempdir()


def get_sdk_docker_client(timeout: float = 5.0):
    import docker
    return docker.from_env(timeout=timeout)


def is_docker_running() -> bool:
    try:
        client = get_sdk_docker_client(timeout=4.0)
        ok = bool(client.ping())
        try:
            client.close()
        except Exception:
            pass
        if ok:
            return True
    except Exception:
        pass
    rc, _ = run_capture(["docker", "info", "--format", "{{.ServerVersion}}"], timeout=6)
    return rc == 0


def check_environment(work_dir: str | Path, config: Any, include_python_subprocess: bool = True, include_container_gpu: bool = False) -> dict[str, Any]:
    work_dir = Path(work_dir).resolve()
    disk = shutil.disk_usage(work_dir)
    docker_cli = shutil.which("docker")
    docker_running = is_docker_running()
    images: dict[str, bool] = {}
    names = []
    for img in [config.train_image, config.pulsar_image] + [v["image"] for v in config.onnx_env_map.values()]:
        if img not in names:
            names.append(img)
    sdk_client = None
    if docker_running:
        try:
            sdk_client = get_sdk_docker_client(timeout=5.0)
        except Exception:
            sdk_client = None
    for name in names:
        found = False
        if docker_running and sdk_client is not None:
            try:
                sdk_client.images.get(name)
                found = True
            except Exception:
                found = False
        if not found and docker_running:
            rc, _ = run_capture(["docker", "image", "inspect", name, "--format", "{{.Id}}"], timeout=8)
            found = rc == 0
        images[name] = found if docker_running else False
    if sdk_client is not None:
        try:
            sdk_client.close()
        except Exception:
            pass

    gpu_host = False
    gpu_text = ""
    if shutil.which("nvidia-smi"):
        rc, out = run_capture(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"], timeout=8)
        gpu_host = rc == 0
        gpu_text = out.splitlines()[0].strip() if gpu_host and out else out[:160]

    container_gpu = None
    if include_container_gpu and docker_running and images.get(config.train_image):
        rc, out = run_capture(
            ["docker", "run", "--rm", "--pull=never", "--gpus", "all", "--entrypoint", "nvidia-smi", config.train_image],
            timeout=60, cwd=work_dir,
        )
        container_gpu = {"ok": rc == 0, "detail": out[:800]}

    py_info = inspect_python_env(sys.executable) if include_python_subprocess else None
    import time as _time
    return {
        "checked_at": _time.time(),
        "work_dir": str(work_dir),
        "disk_free_gb": round(disk.free / (1024 ** 3), 2),
        "docker_cli": docker_cli,
        "docker_running": docker_running,
        "images": images,
        "gpu_host": gpu_host,
        "gpu_text": gpu_text,
        "container_gpu": container_gpu,
        "python": py_info,
    }


def start_docker_desktop(log_cb: Callable[[str], None] | None = None, max_wait_seconds: int = 90) -> bool:
    log = log_cb or (lambda _msg: None)
    if is_docker_running():
        log("Docker 已在运行。")
        return True

    launched = False
    candidates: list[Path] = []
    for env_key in ("ProgramW6432", "ProgramFiles", "LOCALAPPDATA"):
        base = os.environ.get(env_key, "")
        if base:
            candidates.append(Path(base) / "Docker" / "Docker Desktop.exe")
    for path in candidates:
        if path.is_file():
            log(f"启动 Docker Desktop: {path}")
            subprocess.Popen([str(path)], creationflags=getattr(subprocess, "DETACHED_PROCESS", 0))
            launched = True
            break

    if not launched:
        appdata = os.environ.get("APPDATA", "")
        lnk_root = Path(appdata) / "Microsoft" / "Windows" / "Start Menu" / "Programs" if appdata else None
        if lnk_root and lnk_root.is_dir():
            lnk = next(lnk_root.rglob("Docker Desktop.lnk"), None)
            if lnk:
                log(f"通过快捷方式启动: {lnk}")
                os.startfile(str(lnk))  # type: ignore[attr-defined]
                launched = True

    if not launched:
        log("未在常见路径找到 Docker Desktop，请手动从开始菜单启动。")
        return False

    deadline = time.time() + max_wait_seconds
    while time.time() < deadline:
        time.sleep(3)
        if is_docker_running():
            log("Docker Desktop 启动完成。")
            return True
        log("等待 Docker daemon 就绪...")
    return False
