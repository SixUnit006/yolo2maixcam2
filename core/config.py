from __future__ import annotations

import json
import os
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".webp"}
RUN_MODES = {"full", "from_pt", "from_onnx", "from_extracted_onnx"}
STAGES = ("train", "export", "extract", "quant")
STAGE_LABELS = {
    "train": "训练 YOLO 模型",
    "export": "导出 ONNX",
    "extract": "裁剪 ONNX 子图",
    "quant": "Pulsar2 量化与 MUD",
}

DEFAULT_ONNX_ENV_MAP = {
    "yolov8": {"image": "maixcam-yolov8-pt2onnx:latest", "opset": 17},
    "yolo11": {"image": "maixcam-yolov8-pt2onnx:latest", "opset": 17},
    "yolo26": {"image": "maixcam-yolo26-pt2onnx:latest", "opset": 17},
}

OUTPUT_PRESETS: dict[str, list[list[Any]]] = {
    "yolo26:detector": [
        ["/model.23/one2one_cv2.0/one2one_cv2.0.2/Conv_output_0", [0, 2, 3, 1]],
        ["/model.23/one2one_cv2.1/one2one_cv2.1.2/Conv_output_0", [0, 2, 3, 1]],
        ["/model.23/one2one_cv2.2/one2one_cv2.2.2/Conv_output_0", [0, 2, 3, 1]],
        ["/model.23/one2one_cv3.0/one2one_cv3.0.2/Conv_output_0", [0, 2, 3, 1]],
        ["/model.23/one2one_cv3.1/one2one_cv3.1.2/Conv_output_0", [0, 2, 3, 1]],
        ["/model.23/one2one_cv3.2/one2one_cv3.2.2/Conv_output_0", [0, 2, 3, 1]],
    ],
    "yolo11:detector": [
        ["/model.23/Concat_output_0", [0, 2, 3, 1]],
        ["/model.23/Concat_1_output_0", [0, 2, 3, 1]],
        ["/model.23/Concat_2_output_0", [0, 2, 3, 1]],
    ],
    "yolo11:seg": [
        ["/model.23/Concat_1_output_0", [0, 2, 3, 1]],
        ["/model.23/Concat_2_output_0", [0, 2, 3, 1]],
        ["/model.23/Concat_3_output_0", [0, 2, 3, 1]],
        ["/model.23/Concat_output_0", [0, 2, 1]],
        ["output1", [0, 1, 2, 3]],
    ],
}


def preset_for(family: str, task_type: str) -> list[list[list[Any]]] | list[list[Any]]:
    nodes = OUTPUT_PRESETS.get(f"{family}:{task_type}", [])
    return [[name, list(perm)] for name, perm in nodes]


def default_dst_perm(rank: int, name: str = "") -> list[int]:
    if rank == 4:
        return [0, 2, 3, 1] if name != "output1" else [0, 1, 2, 3]
    if rank == 3:
        return [0, 2, 1]
    return list(range(max(rank, 1)))


def safe_name(value: str, fallback: str = "model") -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value).strip()).strip("._")
    return cleaned or fallback


@dataclass
class PipelineConfig:
    dataset_dir: str = "drone_dataset"
    model_prefix: str = "drone"
    model_name: str = "yolo26n.pt"
    model_tag: str = ""
    model_family: str = "yolo26"
    task_type: str = "detector"
    epochs: int = 100
    img_size: str = "640,640"
    batch: int = 16
    device: str | int = 0
    degrees: float = 180
    auto_calib: bool = True
    calib_count: int = 128
    calib_dir: str = "calib"
    calib_seed: int = 42
    input_nodes: list[str] = field(default_factory=lambda: ["images"])
    output_nodes: list[list[Any]] = field(default_factory=lambda: preset_for("yolo26", "detector"))
    cosine_similarity: float = 0.9
    train_image: str = "ultralytics/ultralytics:latest"
    pulsar_image: str = "pulsar2:7.0"
    pretrained_dir: str = "models"
    onnx_env_map: dict[str, dict[str, Any]] = field(default_factory=lambda: json.loads(json.dumps(DEFAULT_ONNX_ENV_MAP)))
    run_mode: str = "full"
    source_artifact: str = ""
    shm_size: str = "8G"
    allow_mismatched_preset: bool = False

    def __post_init__(self) -> None:
        self.device = str(self.device).strip()
        self.output_nodes = [[str(n), [int(x) for x in p]] for n, p in self.output_nodes]
        self.input_nodes = [str(x).strip() for x in self.input_nodes if str(x).strip()]

    @property
    def model_stem(self) -> str:
        raw = self.model_tag.strip() or Path(self.model_name).stem
        return safe_name(raw, "model")

    @property
    def model_out_subdir(self) -> str:
        return f"{safe_name(self.model_prefix, 'model')}_{self.model_stem}"

    def resolve_base_dir(self, work_dir: str | Path = ".") -> Path:
        return Path(work_dir).expanduser().resolve()

    def resolve_dataset_dir(self, work_dir: str | Path = ".") -> Path:
        p = Path(self.dataset_dir).expanduser()
        base = self.resolve_base_dir(work_dir)
        return (p if p.is_absolute() else base / p).resolve()

    def resolve_calib_dir(self, work_dir: str | Path = ".") -> Path:
        p = Path(self.calib_dir).expanduser()
        base = self.resolve_base_dir(work_dir)
        return (p if p.is_absolute() else base / p).resolve()

    def resolve_model_path(self, work_dir: str | Path = ".") -> Path:
        base = self.resolve_base_dir(work_dir)
        raw = Path(self.model_name).expanduser()
        if raw.is_absolute():
            return raw.resolve()
        direct = (base / raw).resolve()
        if direct.exists() or str(raw).startswith("models" + os.sep) or "/" in self.model_name.replace("\\", "/"):
            return direct
        return (base / self.pretrained_dir / raw).resolve()

    def resolve_artifact_path(self, work_dir: str | Path = ".") -> Path:
        base = self.resolve_base_dir(work_dir)
        p = Path(self.source_artifact).expanduser()
        return (p if p.is_absolute() else base / p).resolve()

    def image_hw(self) -> tuple[int, int]:
        parts = [x.strip() for x in str(self.img_size).split(",") if x.strip()]
        if len(parts) == 1:
            h = w = int(parts[0])
        elif len(parts) == 2:
            h, w = int(parts[0]), int(parts[1])
        else:
            raise ValueError("IMG_SIZE 格式应为 '高,宽'（例如 480,640）或单个整数")
        if h <= 0 or w <= 0:
            raise ValueError("输入尺寸必须为正整数")
        return h, w

    def set_image_hw(self, height: int, width: int) -> None:
        self.img_size = f"{int(height)},{int(width)}"

    def apply_preset(self) -> bool:
        nodes = preset_for(self.model_family, self.task_type)
        if nodes:
            self.output_nodes = nodes
        if self.input_nodes == []:
            self.input_nodes = ["images"]
        return bool(nodes)

    def infer_family_from_model(self) -> str | None:
        match = re.match(r"(?i)(yolov?\d+)", Path(self.model_name).stem)
        if match:
            return match.group(1).lower()
        return None

    def infer_task_from_model(self) -> str | None:
        match = re.search(r"-(seg|pose|obb)$", Path(self.model_name).stem, re.IGNORECASE)
        return match.group(1).lower() if match else None

    def required_images(self, stages: list[str] | None = None) -> list[str]:
        stages = stages or list(STAGES)
        images: list[str] = []
        if "train" in stages and self.train_image not in images:
            images.append(self.train_image)
        if "export" in stages:
            env = self.onnx_env_map.get(self.model_family)
            if env and env["image"] not in images:
                images.append(env["image"])
        if "quant" in stages and self.pulsar_image not in images:
            images.append(self.pulsar_image)
        return images

    def validation_errors(self, work_dir: str | Path = ".", stages: list[str] | None = None) -> list[str]:
        stages = stages or list(STAGES)
        errors: list[str] = []
        try:
            self.image_hw()
        except Exception as exc:
            errors.append(str(exc))
        if self.model_family not in self.onnx_env_map:
            errors.append(f"模型系列 {self.model_family} 不在 ONNX 导出环境中配置")
        if self.task_type not in {"detector", "seg", "pose", "obb"}:
            errors.append(f"不支持的任务类型: {self.task_type}")
        if self.epochs < 1 or self.batch < 1:
            errors.append("EPOCHS 与 BATCH 必须大于 0")
        if not (0 <= float(self.degrees) <= 180):
            errors.append("DEGREES 应在 0~180 之间")
        if not self.model_prefix.strip() or re.search(r"[\\/]", self.model_prefix):
            errors.append("模型前缀不能为空且不能包含路径分隔符")
        if self.calib_count < 1:
            errors.append("CALIB_COUNT 必须大于 0")
        if not (0 < float(self.cosine_similarity) <= 1):
            errors.append("余弦相似度阈值应在 (0, 1] 之间")
        if self.run_mode not in RUN_MODES:
            errors.append(f"未知运行模式: {self.run_mode}")

        ds_dir = self.resolve_dataset_dir(work_dir)
        yaml_path = ds_dir / "data.yaml"
        if not yaml_path.is_file():
            errors.append(f"数据集 data.yaml 不存在: {yaml_path}")
        if self.auto_calib and "quant" in stages:
            from core.dataset import find_split_images
            imgs = find_split_images(ds_dir, "train")
            if not imgs:
                errors.append(f"自动校准找不到训练集图片（检查 data.yaml 的 train 路径）: {ds_dir}")
        elif "quant" in stages:
            cal = self.resolve_calib_dir(work_dir)
            valid_cal = cal.is_file() and cal.suffix.lower() == ".tar"
            if cal.is_dir():
                valid_cal = any(p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS for p in cal.iterdir())
            if not valid_cal:
                errors.append(f"手动校准目录不存在或没有图片: {cal}")

        if "train" in stages:
            if not self.resolve_model_path(work_dir) and not self.model_name.strip():
                errors.append("预训练权重路径为空")
        if self.run_mode != "full" and ("export" in stages or "extract" in stages or "quant" in stages):
            artifact = self.resolve_artifact_path(work_dir)
            if not self.source_artifact.strip() or not artifact.is_file():
                errors.append(f"所选运行模式需要的源文件不存在: {artifact}")

        if "extract" in stages or "quant" in stages:
            if not self.input_nodes:
                errors.append("ONNX 输入节点不能为空")
            if not self.output_nodes:
                errors.append("至少启用一个 ONNX 输出节点")
            seen = set()
            for idx, item in enumerate(self.output_nodes):
                if len(item) != 2:
                    errors.append(f"输出节点第 {idx + 1} 行格式错误")
                    continue
                name, perm = item
                if not str(name).strip():
                    errors.append(f"第 {idx + 1} 个输出节点名称为空")
                if not perm or sorted(perm) != list(range(len(perm))):
                    errors.append(f"输出节点 {name or idx + 1} 的 dst_perm={perm} 不是合法排列（例如 [0,2,3,1]）")
                if name in seen:
                    errors.append(f"输出节点重复: {name}")
                seen.add(name)
        return errors

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PipelineConfig":
        known = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in data.items() if k in known}
        return cls(**filtered)

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(p.suffix + ".tmp")
        tmp.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, p)

    @classmethod
    def load(cls, path: str | Path) -> "PipelineConfig":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def config_from_legacy_main(module: Any) -> PipelineConfig:
    model_name = str(getattr(module, "MODEL_NAME", "yolo26n.pt"))
    stem = Path(model_name).stem
    match = re.match(r"(?i)(yolov?\d+)", stem)
    family = match.group(1).lower() if match else str(getattr(module, "MODEL_BASENAME", "yolo26")).lower()
    task_match = re.search(r"-(seg|pose|obb)(?:\.pt)?$", model_name, re.IGNORECASE)
    task = task_match.group(1).lower() if task_match else "detector"
    return PipelineConfig(
        dataset_dir=str(getattr(module, "DATASET_DIR", "drone_dataset")),
        model_prefix=str(getattr(module, "MODEL_PREFIX", "drone")),
        model_name=model_name,
        model_family=family,
        task_type=task,
        epochs=int(getattr(module, "EPOCHS", 100)),
        img_size=str(getattr(module, "IMG_SIZE", "640,640")),
        batch=int(getattr(module, "BATCH", 16)),
        device=getattr(module, "DEVICE", 0),
        degrees=float(getattr(module, "DEGREES", 180)),
        auto_calib=bool(getattr(module, "AUTO_CALIB", True)),
        calib_count=int(getattr(module, "CALIB_COUNT", 128)),
        calib_seed=int(getattr(module, "CALIB_SEED", 42)),
        calib_dir=str(getattr(module, "CALIB_DIR", "calib")),
        input_nodes=list(getattr(module, "INPUT_NODES", ["images"])),
        output_nodes=[[n, list(p)] for n, p in getattr(module, "OUTPUT_NODES", preset_for("yolo26", "detector"))],
        train_image=str(getattr(module, "TRAIN_IMAGE", "ultralytics/ultralytics:latest")),
        pulsar_image=str(getattr(module, "PULSAR_IMAGE", "pulsar2:7.0")),
        pretrained_dir=str(getattr(module, "PRETRAINED_DIR", "models")),
        onnx_env_map=json.loads(json.dumps(getattr(module, "ONNX_ENV_MAP", DEFAULT_ONNX_ENV_MAP))),
        allow_mismatched_preset=bool(getattr(module, "ALLOW_MISMATCHED_PRESET", False)),
    )
