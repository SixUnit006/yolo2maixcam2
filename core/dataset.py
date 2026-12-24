from __future__ import annotations

import os
import shutil
import stat
import time
import uuid
from pathlib import Path
from typing import Any

import yaml

from core.config import IMAGE_EXTENSIONS


def remove_tree_windows(path: str | Path, strict: bool = False, retries: int = 4) -> bool:
    """清理带 Windows 只读属性或短暂同步锁的目录（仅用于工具自己创建的临时目录）。"""
    target = Path(path)
    if not target.exists():
        return True

    def _onerror(func, p, _exc_info):
        try:
            os.chmod(p, stat.S_IRWXU | stat.S_IRWXG | stat.S_IRWXO)
        except OSError:
            pass
        func(p)

    for attempt in range(max(1, retries)):
        try:
            for root, dirs, files in os.walk(target):
                for name in dirs + files:
                    fp = Path(root) / name
                    try:
                        os.chmod(fp, stat.S_IRWXU | stat.S_IRWXG | stat.S_IRWXO)
                    except OSError:
                        pass
            try:
                os.chmod(target, stat.S_IRWXU | stat.S_IRWXG | stat.S_IRWXO)
            except OSError:
                pass
            shutil.rmtree(target, onerror=_onerror)
            return True
        except PermissionError:
            time.sleep(0.35 * (attempt + 1))
        except OSError:
            if strict:
                raise
            time.sleep(0.2)
    if strict:
        raise PermissionError(f"无法删除目录（存在权限或占用锁）: {target}")
    return False


def atomic_write_text(path: str | Path, text: str, encoding: str = "utf-8") -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + f".tmp.{os.getpid()}.{uuid.uuid4().hex[:6]}")
    with open(tmp, "w", encoding=encoding, newline="\n") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, p)


def write_yaml_with_backup(path: str | Path, data: dict[str, Any]) -> None:
    p = Path(path)
    if p.exists():
        shutil.copy2(p, p.with_name(p.name + ".bak"))
    text = yaml.safe_dump(data, allow_unicode=True, sort_keys=False, default_flow_style=False)
    atomic_write_text(p, text)


def load_data_yaml(dataset_dir_or_yaml: str | Path) -> tuple[Path, Path, dict[str, Any]]:
    p = Path(dataset_dir_or_yaml).expanduser().resolve()
    yaml_path = p if p.is_file() else p / "data.yaml"
    ds_dir = yaml_path.parent
    if not yaml_path.is_file():
        raise FileNotFoundError(f"找不到数据集配置: {yaml_path}")
    data = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise ValueError(f"data.yaml 顶层必须是字典: {yaml_path}")
    return ds_dir, yaml_path, data


def normalize_class_names(data: dict[str, Any]) -> list[str]:
    names = data.get("names", [])
    if isinstance(names, dict):
        def sort_key(k: Any) -> tuple[int, str]:
            try:
                return (0, f"{int(k):012d}")
            except Exception:
                return (1, str(k))
        names = [names[k] for k in sorted(names.keys(), key=sort_key)]
    elif not isinstance(names, list):
        names = [str(names)]
    return [str(x).strip() for x in names]


def validate_class_names(names: list[str]) -> None:
    if not names:
        raise ValueError("类别列表不能为空")
    cleaned = [str(x).strip() for x in names]
    if any(not x or "," in x or "，" in x or "\n" in x for x in cleaned):
        raise ValueError("类别名不能为空，也不能包含中英文逗号（.mud labels 以逗号分隔）")
    lowered = [x.lower() for x in cleaned]
    if len(set(lowered)) != len(lowered):
        raise ValueError("类别名不能重复（忽略大小写）")


def natural_key(p: Path) -> tuple:
    parts = []
    for part in p.stem.replace("\\", "/").split("/"):
        parts.append((0, int(part)) if part.isdigit() else (1, part.lower()))
    return tuple(parts)


def label_dir_for_image_dir(image_dir: Path) -> Path:
    parts = list(image_dir.parts)
    lowered = [x.lower() for x in parts]
    if "images" in lowered:
        idx = len(lowered) - 1 - lowered[::-1].index("images")
        parts[idx] = "labels"
        return Path(*parts)
    return image_dir.parent / "labels" / image_dir.name


def resolve_split_dir(ds_dir: Path, data: dict[str, Any], split: str) -> list[Path]:
    raw = data.get(split)
    if raw is None:
        return []
    values = raw if isinstance(raw, list) else [raw]
    result: list[Path] = []
    root_field = data.get("path")
    base_from_path = None
    if root_field:
        candidate = Path(str(root_field))
        if candidate.is_dir():
            base_from_path = candidate.resolve()
        elif not candidate.is_absolute() and (ds_dir / candidate).is_dir():
            base_from_path = (ds_dir / candidate).resolve()
    base = base_from_path or ds_dir
    for item in values:
        s = str(item)
        p = Path(s)
        candidates = []
        if p.is_absolute():
            candidates.append(p)
        candidates.extend([base / p, ds_dir / p])
        chosen = next((c.resolve() for c in candidates if c.exists()), (ds_dir / p).resolve())
        result.append(chosen)
    return result


def find_split_images(dataset_dir: str | Path, split: str = "train") -> list[Path]:
    ds_dir, _, data = load_data_yaml(dataset_dir)
    images: list[Path] = []
    for d in resolve_split_dir(ds_dir, data, split):
        if d.is_dir():
            images.extend(p for p in sorted(d.rglob("*"), key=natural_key) if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
    return images


def _expected_line_ok(n_fields: int, task_type: str) -> bool:
    if task_type == "detector":
        return n_fields == 5
    if task_type == "obb":
        return n_fields == 9
    if task_type == "seg":
        return n_fields >= 7 and (n_fields - 1) % 2 == 0
    if task_type == "pose":
        return n_fields >= 8 and (n_fields - 5) % 3 == 0
    return n_fields == 5


def parse_label_shapes(label_path: Path, max_shapes: int = 200) -> dict[str, Any]:
    result = {"boxes": [], "shapes": [], "cls_ids": set(), "lines": 0, "bad_lines": 0, "raw_lines": [], "exists": label_path.is_file()}
    if not label_path.is_file():
        return result
    text = label_path.read_text(encoding="utf-8-sig", errors="replace")
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        result["lines"] += 1
        if len(result["raw_lines"]) < 500:
            result["raw_lines"].append(line)
        parts = line.split()
        try:
            cls = int(parts[0])
            vals = [float(x) for x in parts[1:]]
        except Exception:
            result["bad_lines"] += 1
            continue
        result["cls_ids"].add(cls)
        if len(result["shapes"]) >= max_shapes:
            continue
        if len(vals) >= 4:
            cx, cy, w, h = vals[:4]
            rect = (cx - w / 2, cy - h / 2, w, h)
            result["boxes"].append({"cls": cls, "box": rect, "vals": vals})
            if len(parts) == 5 and len(vals) == 4:
                result["shapes"].append({"kind": "rect", "cls": cls, "box": rect})
            elif len(vals) % 2 == 0 and len(vals) >= 6 and len(parts) != 5:
                pts = [(vals[i], vals[i + 1]) for i in range(0, len(vals) - 1, 2)]
                if len(pts) >= 3 and all(abs(x) <= 1.5 and abs(y) <= 1.5 for x, y in pts[:2]):
                    result["shapes"].append({"kind": "poly", "cls": cls, "points": pts})
                else:
                    result["shapes"].append({"kind": "rect", "cls": cls, "box": rect})
            else:
                result["shapes"].append({"kind": "rect", "cls": cls, "box": rect})
        else:
            result["bad_lines"] += 1
    return result


def scan_dataset(dataset_dir: str | Path, task_type: str = "detector", preview_limit: int = 120) -> dict[str, Any]:
    ds_dir, yaml_path, data = load_data_yaml(dataset_dir)
    names = normalize_class_names(data)
    nc = int(data.get("nc", len(names))) if str(data.get("nc", len(names))).lstrip("-").isdigit() else len(names)
    splits: dict[str, Any] = {}
    all_samples: list[dict[str, Any]] = []
    issues = {
        "missing_label": 0,
        "empty_label": 0,
        "bad_line": 0,
        "class_out_of_range": 0,
        "coord_out_of_range": 0,
        "unexpected_fields": 0,
        "orphan_label": 0,
    }
    class_counts = [0 for _ in range(max(len(names), nc, 1))]
    bad_examples: list[str] = []

    for split in ("train", "val", "test"):
        split_dirs = resolve_split_dir(ds_dir, data, split)
        image_paths: list[Path] = []
        for d in split_dirs:
            if d.is_dir():
                image_paths.extend(p for p in sorted(d.rglob("*"), key=natural_key) if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
        label_paths_seen = set()
        boxes_total = 0
        for img in image_paths:
            label_candidates = [label_dir_for_image_dir(img.parent) / (img.stem + ".txt")]
            flat_rel = None
            for d in split_dirs:
                if img.is_relative_to(d):
                    flat_rel = label_dir_for_image_dir(d) / img.relative_to(d).with_suffix(".txt")
                    break
            if flat_rel is not None:
                label_candidates.insert(0, flat_rel)
            label_candidates.append(img.with_suffix(".txt"))
            lp = next((c for c in label_candidates if c.is_file()), label_candidates[0])
            label_paths_seen.add(lp.resolve())
            info = parse_label_shapes(lp)
            if not info["exists"]:
                issues["missing_label"] += 1
            elif info["lines"] == 0:
                issues["empty_label"] += 1
            issues["bad_line"] += info["bad_lines"]
            for line in info["raw_lines"]:
                parts = line.split()
                if not _expected_line_ok(len(parts), task_type):
                    issues["unexpected_fields"] += 1
            for item in info["boxes"]:
                cls = item["cls"]
                vals = item["vals"]
                boxes_total += 1
                if 0 <= cls < len(class_counts):
                    class_counts[cls] += 1
                else:
                    issues["class_out_of_range"] += 1
            for line in info["raw_lines"]:
                parts = line.split()
                if len(parts) < 5:
                    continue
                try:
                    vals = [float(v) for v in parts[1:]]
                except Exception:
                    continue
                if len(parts) == 5:
                    cx, cy, w, h = vals[:4]
                    if w <= 0 or h <= 0 or min(cx - w / 2, cy - h / 2) < -0.001 or max(cx + w / 2, cy + h / 2) > 1.001:
                        issues["coord_out_of_range"] += 1
                elif task_type in {"seg", "obb"} and len(vals) % 2 == 0:
                    if any(v < -0.001 or v > 1.001 for v in vals):
                        issues["coord_out_of_range"] += 1
                elif task_type == "pose" and len(vals) >= 7:
                    cx, cy, w, h = vals[:4]
                    if w <= 0 or h <= 0 or any(v < -0.001 or v > 1.001 for v in vals[4::3][:0]):
                        issues["coord_out_of_range"] += 1
                    kpts = vals[4:]
                    for j in range(0, len(kpts) - 2, 3):
                        if not (0 <= kpts[j] <= 1 and 0 <= kpts[j + 1] <= 1):
                            issues["coord_out_of_range"] += 1
            if len(all_samples) < preview_limit:
                all_samples.append({"image": str(img), "label": str(lp), "split": split, **info})

        orphan = 0
        for d in split_dirs:
            ld = label_dir_for_image_dir(d)
            if ld.is_dir():
                for lp in ld.rglob("*.txt"):
                    if lp.resolve() not in label_paths_seen:
                        orphan += 1
        issues["orphan_label"] += orphan
        splits[split] = {"images": len(image_paths), "labels": sum(1 for p in label_paths_seen if p.is_file()), "boxes": boxes_total}

    return {
        "dataset_dir": str(ds_dir),
        "yaml_path": str(yaml_path),
        "names": names,
        "nc": nc,
        "nc_match": nc == len(names),
        "splits": splits,
        "issues": issues,
        "class_counts": class_counts[:len(names)],
        "samples": all_samples,
        "data": data,
    }


def update_data_yaml_classes(dataset_dir: str | Path, names: list[str]) -> Path:
    validate_class_names(names)
    _, yaml_path, data = load_data_yaml(dataset_dir)
    data["names"] = [str(x).strip() for x in names]
    data["nc"] = len(data["names"])
    write_yaml_with_backup(yaml_path, data)
    return yaml_path
