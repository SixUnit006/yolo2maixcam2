"""
一键训练 + 导出 ONNX + 裁剪 + Pulsar2 NPU/VNPU 量化 + MUD（命令行入口）。

命令行仍读取下方配置区常量，实际执行由 core.pipeline.PipelineRunner 完成：
- 每次运行使用 runs/<时间戳>/ 独立目录，不修改原 data.yaml、不清空 calib/；
- 完成后同时把交付文件复制到 maix_model/<前缀>_<模型名>/；
- 开始训练前会预检 OUTPUT_NODES 是否误用了其他系列的内置预设。

图形界面请运行：
    conda activate yolo_env
    python gui.py
"""
from __future__ import annotations

import ctypes
import sys
import time
import winsound
from pathlib import Path

from core.config import PipelineConfig, config_from_legacy_main
from core.env_check import is_docker_running, start_docker_desktop
from core.pipeline import PipelineRunner, create_run_directory, posix_join

# 支持的图片扩展名白名单
IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif'}

# ========================  配 置 区  ==========================

# 数据集在 WORK_DIR 下的子目录名（也可填绝对路径，包含 data.yaml、images、labels）
DATASET_DIR = r"drone_dataset"

# 模型输出文件名前缀
MODEL_PREFIX = "drone"

# 自动校准设置
AUTO_CALIB = True           # True: 自动从训练集抽取图片作为校准集; False: 手动使用 CALIB_DIR 目录中的图片
CALIB_COUNT = 128            # 自动抽取的校准图片数量（超出训练集总数时使用全部并提示）
CALIB_SEED = 42

# 训练参数（以下保留当前本地调试值；切换模型时记得同步 OUTPUT_NODES）
MODEL_NAME = "yolov8n.pt"       # 预训练权重（先查找本地 PRETRAINED_DIR，找不到则尝试联网下载）
EPOCHS = 10
IMG_SIZE = "640,640"            # 高度,宽度 (注意：YOLO 先高后宽)
BATCH = 16
DEVICE = 0                      # GPU 编号，如无 GPU 改为 "cpu"
DEGREES = 0                     # 旋转增强角度：0=不旋转，45=±45°，180=任意角度旋转

# OUTPUT_NODES 默认是 yolo26 detector 的节点。当前 MODEL_NAME 若改为 yolov8n.pt，
# 开跑前预检会提示二者不匹配并阻止空跑训练；确认自定义结构后才把下面开关改为 True。
ALLOW_MISMATCHED_PRESET = False
INPUT_NODES = ["images"]
OUTPUT_NODES = [
    ["/model.23/one2one_cv2.0/one2one_cv2.0.2/Conv_output_0", [0, 2, 3, 1]],
    ["/model.23/one2one_cv2.1/one2one_cv2.1.2/Conv_output_0", [0, 2, 3, 1]],
    ["/model.23/one2one_cv2.2/one2one_cv2.2.2/Conv_output_0", [0, 2, 3, 1]],
    ["/model.23/one2one_cv3.0/one2one_cv3.0.2/Conv_output_0", [0, 2, 3, 1]],
    ["/model.23/one2one_cv3.1/one2one_cv3.1.2/Conv_output_0", [0, 2, 3, 1]],
    ["/model.23/one2one_cv3.2/one2one_cv3.2.2/Conv_output_0", [0, 2, 3, 1]]
]

# Docker 镜像
TRAIN_IMAGE = "ultralytics/ultralytics:latest"
PULSAR_IMAGE = "pulsar2:7.0"

# 各模型版本对应的 ONNX 导出环境
ONNX_ENV_MAP = {
    "yolov8": {"image": "maixcam-yolov8-pt2onnx:latest", "opset": 17},
    "yolo11": {"image": "maixcam-yolov8-pt2onnx:latest", "opset": 17},
    "yolo26": {"image": "maixcam-yolo26-pt2onnx:latest", "opset": 17},
}

# ========================  目录配置区  ====================
WORK_DIR = r"."
CALIB_DIR = "calib"
PRETRAINED_DIR = "models"
TRAIN_OUT_DIR = "train_results"    # 兼容保留的配置名；新流水线训练结果写入 runs/<本次>/train/exp
ONNX_DIR = "onnx"                  # 兼容保留的配置名；新流水线 ONNX 写入 runs/<本次>/onnx
PULSAR_OUT_DIR = "maix_model"      # 最终交付副本目录（与原版一致）
# =================================================================


def check_docker_running() -> bool:
    return is_docker_running()


def ensure_docker_running() -> bool:
    return start_docker_desktop()


def run_pipeline(config: PipelineConfig | None = None, work_dir: str | Path | None = None) -> int:
    cfg = config or config_from_legacy_main(sys.modules[__name__])
    base = Path(work_dir or WORK_DIR).resolve()
    run_dir = create_run_directory(base, cfg)

    def emit(ev: dict) -> None:
        t = ev.get("type")
        if t == "log":
            print(f"[{ev.get('source', 'system')}] {ev.get('message', '')}", flush=True)
        elif t == "stage_started":
            print("\n" + "=" * 64)
            print(f"阶段 {ev.get('index')}/{ev.get('total')}  {ev.get('label')}")
            print("=" * 64, flush=True)
        elif t == "progress" and ev.get("metrics"):
            m = ev["metrics"]
            print(f"  epoch {m.get('epoch')}/{cfg.epochs}  mAP50={m.get('metrics/mAP50(B)', 0):.4f}  mAP50-95={m.get('metrics/mAP50-95(B)', 0):.4f}", flush=True)
        elif t == "pipeline_finished":
            print("\n" + "=" * 64)
            print(ev.get("message", ""))
            if ev.get("release_dir"):
                print("运行交付目录:", ev["release_dir"])
            print("运行目录:", run_dir)
            print("=" * 64, flush=True)

    runner = PipelineRunner(cfg, base, run_dir, emit=emit)
    return runner.run(retry=False)


def format_elapsed(seconds: float) -> str:
    if seconds < 300:
        return f"{seconds:.2f} 秒"
    if seconds < 10800:
        return f"{int(seconds // 60)} 分 {seconds % 60:.2f} 秒"
    return f"{int(seconds // 3600)} 小时 {int((seconds % 3600) // 60)} 分 {seconds % 60:.2f} 秒"


def notify_popup(title: str, message: str, is_success: bool = True) -> None:
    try:
        flags = 0x00040000 | 0x00010000 | (0x00000040 if is_success else 0x00000010)
        winsound.MessageBeep() if is_success else winsound.MessageBeep(winsound.MB_ICONERROR)
        ctypes.windll.user32.MessageBoxW(None, message, title, flags)
    except Exception:
        pass


if __name__ == "__main__":
    start_time = time.time()
    exit_code = 1
    try:
        exit_code = run_pipeline()
    except Exception as exc:
        print(f"启动失败: {exc}", file=sys.stderr)
        exit_code = 1
    elapsed = format_elapsed(time.time() - start_time)
    print(f"总耗时: {elapsed}")
    if exit_code == 0:
        notify_popup("训练与转换完成", f"MaixCAM2 模型已生成。\n总耗时：{elapsed}\n输出目录见控制台最后打印路径。", True)
    else:
        notify_popup("训练或转换未完成", f"退出码：{exit_code}\n总耗时：{elapsed}\n请查看终端完整日志。", False)
    raise SystemExit(exit_code)
