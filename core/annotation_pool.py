from __future__ import annotations

import json
import math
import os
import re
import shutil
import threading
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from PIL import Image, ImageOps

from core.config import IMAGE_EXTENSIONS, safe_name
from core.dataset import atomic_write_text, validate_class_names


class AnnotationPool:
    """基于目录的标注池：images 存原图硬链接/副本，labels 存 YOLO txt，AI 建议独立存放。"""

    def __init__(self, root: str | Path, default_classes: list[str] | None = None) -> None:
        self.root = Path(root).expanduser().resolve()
        self.images_dir = self.root / "images"
        self.labels_dir = self.root / "labels"
        self.ai_dir = self.root / "ai_suggestions"
        self.backup_dir = self.root / "backups"
        self.state_path = self.root / "pool_state.json"
        self.lock = threading.RLock()
        for d in (self.root, self.images_dir, self.labels_dir, self.ai_dir):
            d.mkdir(parents=True, exist_ok=True)
        self.state = self._load_or_init_state(default_classes)
        self.rescan()

    def _default_state(self, classes: list[str]) -> dict[str, Any]:
        names = classes or ["object"]
        validate_class_names(names)
        return {"version": 1, "classes": list(names), "items": {}, "created_at": datetime.now().isoformat(timespec="seconds")}

    def _load_or_init_state(self, default_classes: list[str] | None) -> dict[str, Any]:
        if self.state_path.is_file():
            data = json.loads(self.state_path.read_text(encoding="utf-8"))
            data.setdefault("version", 1)
            data.setdefault("classes", default_classes or ["object"])
            data.setdefault("items", {})
            validate_class_names(data["classes"])
            self._write_classes_txt(data["classes"])
            return data
        state = self._default_state(default_classes or ["object"])
        self._save_state(state)
        self._write_classes_txt(state["classes"])
        return state

    def _save_state(self, state: dict[str, Any] | None = None) -> None:
        state = state or self.state
        atomic_write_text(self.state_path, json.dumps(state, ensure_ascii=False, indent=2))

    def _write_classes_txt(self, classes: list[str]) -> None:
        atomic_write_text(self.root / "classes.txt", "\n".join(classes) + "\n")

    @property
    def classes(self) -> list[str]:
        return list(self.state["classes"])

    def label_path(self, filename: str) -> Path:
        return self.labels_dir / (Path(filename).stem + ".txt")

    def suggestion_path(self, filename: str) -> Path:
        return self.ai_dir / (Path(filename).stem + ".json")

    def image_path(self, filename: str) -> Path:
        return self.images_dir / filename

    def rescan(self) -> None:
        with self.lock:
            items = self.state["items"]
            seen = set()
            for p in sorted(self.images_dir.iterdir()):
                if not p.is_file() or p.suffix.lower() not in IMAGE_EXTENSIONS:
                    continue
                seen.add(p.name)
                if p.name not in items:
                    items[p.name] = {
                        "source_path": str(p),
                        "group": "外部放入",
                        "status": self._status_from_label(self.label_path(p.name)),
                        "updated_at": datetime.now().isoformat(timespec="seconds"),
                    }
            for name in list(items.keys()):
                if name not in seen:
                    del items[name]
            self._save_state()

    def _status_from_label(self, lp: Path) -> str:
        if not lp.is_file():
            return "unlabeled"
        return "negative" if not lp.read_text(encoding="utf-8-sig", errors="replace").strip() else "annotated"

    def get_meta(self, filename: str) -> dict[str, Any]:
        with self.lock:
            return dict(self.state["items"].get(filename, {}))

    def read_labels(self, filename: str) -> dict[str, Any]:
        lp = self.label_path(filename)
        raw_lines: list[str] = []
        boxes: list[dict[str, float | int]] = []
        parse_errors = 0
        if lp.is_file():
            for raw in lp.read_text(encoding="utf-8-sig", errors="replace").splitlines():
                line = raw.strip()
                if not line:
                    continue
                raw_lines.append(line)
                parts = line.split()
                if len(parts) != 5:
                    parse_errors += 1
                    continue
                try:
                    cls = int(parts[0])
                    cx, cy, w, h = [float(x) for x in parts[1:]]
                    if not all(math.isfinite(v) for v in (cx, cy, w, h)):
                        raise ValueError
                    boxes.append({"cls": cls, "cx": cx, "cy": cy, "w": w, "h": h})
                except Exception:
                    parse_errors += 1
        editable = parse_errors == 0 and len(boxes) == len(raw_lines)
        fmt = "complex" if not editable else ("empty" if not raw_lines else "detect")
        meta = self.get_meta(filename)
        if meta.get("status") == "negative" or (lp.is_file() and not raw_lines and editable):
            status = "negative"
        elif raw_lines:
            status = "annotated"
        else:
            status = "unlabeled"
        return {
            "exists": lp.is_file(),
            "raw_lines": raw_lines,
            "boxes": boxes,
            "format": fmt,
            "editable": editable,
            "status": status,
            "parse_errors": parse_errors,
        }

    def list_items(self) -> list[dict[str, Any]]:
        with self.lock:
            result = []
            for name, meta in self.state["items"].items():
                p = self.images_dir / name
                if not p.is_file():
                    continue
                labels = self.read_labels(name)
                suggestions = self.get_suggestions(name)
                status = labels["status"]
                if suggestions and status != "negative":
                    status = "ai_pending"
                elif suggestions and status == "negative":
                    status = "ai_pending"
                size = None
                result.append({
                    "filename": name,
                    "display_name": re.sub(r"^[0-9a-f]{10}_", "", name),
                    "image_path": str(p),
                    "label_path": str(self.label_path(name)),
                    "group": meta.get("group", ""),
                    "source_path": meta.get("source_path", str(p)),
                    "status": status,
                    "base_status": labels["status"],
                    "box_count": len(labels["boxes"]) if labels["editable"] else len(labels["raw_lines"]),
                    "suggestion_count": len(suggestions),
                    "editable": labels["editable"],
                    "format": labels["format"],
                    "size": size,
                })
            def sort_key(it: dict[str, Any]) -> tuple:
                stem = Path(it["filename"]).stem
                tail = stem.split("_")[-1]
                return (0, int(tail)) if tail.isdigit() else (1, it["filename"].lower())
            result.sort(key=sort_key)
            return result

    def _validate_boxes(self, boxes: list[dict[str, Any]]) -> list[str]:
        lines = []
        n_classes = len(self.state["classes"])
        for idx, b in enumerate(boxes):
            cls = int(b["cls"])
            if not (0 <= cls < n_classes):
                raise ValueError(f"第 {idx + 1} 个框的类别 ID {cls} 超出范围 (0~{n_classes - 1})")
            cx, cy, w, h = (float(b[k]) for k in ("cx", "cy", "w", "h"))
            if not all(math.isfinite(v) for v in (cx, cy, w, h)):
                raise ValueError(f"第 {idx + 1} 个框包含非数值坐标")
            w = min(max(w, 0.0005), 1.0)
            h = min(max(h, 0.0005), 1.0)
            cx = min(max(cx, w / 2), 1.0 - w / 2)
            cy = min(max(cy, h / 2), 1.0 - h / 2)
            lines.append(f"{cls} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
        return lines

    def save_boxes(self, filename: str, boxes: list[dict[str, Any]], negative: bool = False) -> None:
        with self.lock:
            existing = self.read_labels(filename)
            if not existing["editable"] and existing["raw_lines"]:
                raise ValueError("该图片包含非检测框格式的外部标签（分割/姿态等），已锁定保护；请用外部工具编辑。")
            lines = self._validate_boxes(boxes)
            lp = self.label_path(filename)
            if negative:
                atomic_write_text(lp, "")
                status = "negative"
            elif lines:
                atomic_write_text(lp, "\n".join(lines) + "\n")
                status = "annotated"
            else:
                lp.unlink(missing_ok=True)
                status = "unlabeled"
            meta = self.state["items"].setdefault(filename, {"source_path": str(self.image_path(filename)), "group": "手动"})
            meta["status"] = status
            meta["updated_at"] = datetime.now().isoformat(timespec="seconds")
            self._save_state()

    def get_suggestions(self, filename: str) -> list[dict[str, Any]]:
        sp = self.suggestion_path(filename)
        if not sp.is_file():
            return []
        try:
            data = json.loads(sp.read_text(encoding="utf-8"))
            return [dict(x) for x in data if isinstance(x, dict) and "cls" in x] if isinstance(data, list) else []
        except Exception:
            return []

    def set_suggestions(self, filename: str, suggestions: list[dict[str, Any]]) -> None:
        with self.lock:
            sp = self.suggestion_path(filename)
            if not suggestions:
                sp.unlink(missing_ok=True)
            else:
                atomic_write_text(sp, json.dumps(suggestions, ensure_ascii=False, indent=2))

    @staticmethod
    def _iou(b1: dict[str, Any], b2: dict[str, Any]) -> float:
        ax1, ay1 = b1["cx"] - b1["w"] / 2, b1["cy"] - b1["h"] / 2
        ax2, ay2 = ax1 + b1["w"], ay1 + b1["h"]
        bx1, by1 = b2["cx"] - b2["w"] / 2, b2["cy"] - b2["h"] / 2
        bx2, by2 = bx1 + b2["w"], by1 + b2["h"]
        iw = max(0.0, min(ax2, bx2) - max(ax1, bx1))
        ih = max(0.0, min(ay2, by2) - max(ay1, by1))
        inter = iw * ih
        union = b1["w"] * b1["h"] + b2["w"] * b2["h"] - inter
        return inter / union if union > 0 else 0.0

    def accept_suggestions(self, filename: str, indices: list[int] | None = None) -> int:
        with self.lock:
            labels = self.read_labels(filename)
            if not labels["editable"]:
                raise ValueError("该图片为非检测框外部标签，不能直接合并检测框建议。")
            suggestions = self.get_suggestions(filename)
            chosen_idx = list(range(len(suggestions))) if indices is None else [i for i in indices if 0 <= i < len(suggestions)]
            chosen_set = set(chosen_idx)
            boxes = list(labels["boxes"])
            added = 0
            for i in chosen_idx:
                cand = suggestions[i]
                cand_box = {"cls": int(cand["cls"]), "cx": float(cand["cx"]), "cy": float(cand["cy"]), "w": float(cand["w"]), "h": float(cand["h"])}
                duplicate = any(b["cls"] == cand_box["cls"] and self._iou(b, cand_box) >= 0.85 for b in boxes)
                if not duplicate:
                    boxes.append(cand_box)
                    added += 1
            remaining = [s for i, s in enumerate(suggestions) if i not in chosen_set]
            self.save_boxes(filename, boxes, negative=False)
            self.set_suggestions(filename, remaining)
            return added

    def clear_suggestions(self, filename: str | None = None, indices: list[int] | None = None) -> int:
        with self.lock:
            if filename is not None:
                suggestions = self.get_suggestions(filename)
                if indices is None:
                    count = len(suggestions)
                    self.set_suggestions(filename, [])
                    return count
                remove_set = set(indices)
                kept = [s for i, s in enumerate(suggestions) if i not in remove_set]
                removed = len(suggestions) - len(kept)
                self.set_suggestions(filename, kept)
                return removed
            total = 0
            for item in self.list_items():
                total += self.clear_suggestions(item["filename"], None)
            return total

    def _backup_labels(self, tag: str) -> Path:
        dst = self.backup_dir / f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{tag}" / "labels"
        dst.mkdir(parents=True, exist_ok=True)
        for lp in self.labels_dir.glob("*.txt"):
            shutil.copy2(lp, dst / lp.name)
        return dst

    def add_class(self, name: str) -> int:
        with self.lock:
            clean = name.strip()
            validate_class_names(self.state["classes"] + [clean])
            self.state["classes"].append(clean)
            self._save_state()
            self._write_classes_txt(self.state["classes"])
            return len(self.state["classes"]) - 1

    def rename_class(self, cls_id: int, new_name: str) -> None:
        with self.lock:
            if not (0 <= cls_id < len(self.state["classes"])):
                raise IndexError("类别 ID 超出范围")
            names = self.classes
            names[cls_id] = new_name.strip()
            validate_class_names(names)
            self.state["classes"] = names
            self._save_state()
            self._write_classes_txt(names)

    def merge_class(self, src_id: int, dst_id: int) -> int:
        with self.lock:
            classes = self.classes
            if src_id == dst_id or not (0 <= src_id < len(classes) and 0 <= dst_id < len(classes)):
                raise ValueError("合并类别参数无效")
            self._backup_labels("before_merge")
            surviving = [n for i, n in enumerate(classes) if i != src_id]
            target_name = classes[dst_id]
            new_dst = surviving.index(target_name)
            changed_files = 0
            for lp in self.labels_dir.glob("*.txt"):
                out_lines = []
                changed = False
                for line in lp.read_text(encoding="utf-8-sig").splitlines():
                    if not line.strip():
                        continue
                    parts = line.strip().split()
                    old_cls = int(parts[0])
                    mapped = new_dst if old_cls == src_id else surviving.index(classes[old_cls]) if 0 <= old_cls < len(classes) else old_cls
                    parts[0] = str(mapped)
                    changed = changed or mapped != old_cls
                    out_lines.append(" ".join(parts))
                if changed:
                    atomic_write_text(lp, "\n".join(out_lines) + ("\n" if out_lines else ""))
                    changed_files += 1
            self.state["classes"] = surviving
            for name, meta in self.state["items"].items():
                meta["status"] = self._status_from_label(self.label_path(name))
            self._save_state()
            self._write_classes_txt(surviving)
            return changed_files

    def get_label_lines_for_export(self, filename: str, include_ai: bool = False) -> list[str]:
        labels = self.read_labels(filename)
        lines = list(labels["raw_lines"])
        if include_ai and labels["editable"]:
            for s in self.get_suggestions(filename):
                lines.append(f"{int(s['cls'])} {float(s['cx']):.6f} {float(s['cy']):.6f} {float(s['w']):.6f} {float(s['h']):.6f}")
        return lines

    def import_images(
        self,
        source_dir: str | Path,
        progress_cb: Callable[[int, int, str], None] | None = None,
        cancel_check: Callable[[], bool] | None = None,
    ) -> dict[str, Any]:
        src_root = Path(source_dir).expanduser().resolve()
        if not src_root.is_dir():
            raise FileNotFoundError(f"导入目录不存在: {src_root}")
        if src_root == self.images_dir:
            raise ValueError("不能把标注池自身的 images 目录重复导入")

        all_files: list[Path] = []
        for p in src_root.rglob("*"):
            if not p.is_file() or p.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            if self.root == p or self.root in p.parents:
                continue
            rel_parts = [x.lower() for x in p.relative_to(src_root).parts]
            if "labels" in rel_parts[:-1] or "backups" in rel_parts[:-1]:
                continue
            all_files.append(p)
        all_files.sort()
        summary = {"total": len(all_files), "imported": 0, "existing": 0, "labels_copied": 0, "complex_labels": 0, "cancelled": False}
        changed = False

        for idx, src in enumerate(all_files, start=1):
            if cancel_check and cancel_check():
                summary["cancelled"] = True
                break
            rel_src = src.relative_to(src_root)
            digest = __import__("hashlib").sha1(str(src).encode("utf-8")).hexdigest()[:10]
            target_name = f"{digest}_{safe_name(src.stem, 'img')}{src.suffix.lower()}"
            target_img = self.images_dir / target_name
            label_target = self.label_path(target_name)
            is_existing = target_name in self.state["items"] and target_img.exists()

            src_label = self._find_source_label(src)
            try:
                with Image.open(src) as im:
                    orientation = im.getexif().get(274, 1)
                    fixed = ImageOps.exif_transpose(im)
                    width, height = fixed.size
                    if not target_img.exists():
                        if orientation not in (None, 1):
                            tmp_img = target_img.with_name(target_img.name + ".tmpimg")
                            save_format = "JPEG" if target_img.suffix.lower() in {".jpg", ".jpeg"} else (im.format or "PNG")
                            if save_format.upper() == "JPEG":
                                fixed.convert("RGB").save(tmp_img, format="JPEG", quality=95)
                            else:
                                fixed.save(tmp_img, format=save_format)
                            os.replace(tmp_img, target_img)
                        else:
                            try:
                                os.link(src, target_img)
                            except OSError:
                                shutil.copy2(src, target_img)
            except Exception as exc:
                raise RuntimeError(f"读取图片失败 {src}: {exc}") from exc

            group = str(rel_src.parent).replace("\\", "/") if str(rel_src.parent) != "." else "根目录"
            if is_existing:
                summary["existing"] += 1
                self.state["items"][target_name].update({"width": width, "height": height})
            else:
                status = "unlabeled"
                if src_label and src_label.is_file():
                    text = src_label.read_text(encoding="utf-8-sig", errors="replace")
                    atomic_write_text(label_target, text)
                    summary["labels_copied"] += 1
                    nonblank = [ln for ln in text.splitlines() if ln.strip()]
                    if not nonblank:
                        status = "negative"
                    else:
                        status = "annotated"
                        if any(len(ln.split()) != 5 for ln in nonblank):
                            summary["complex_labels"] += 1
                self.state["items"][target_name] = {
                    "source_path": str(src),
                    "group": group,
                    "status": status,
                    "width": width,
                    "height": height,
                    "updated_at": datetime.now().isoformat(timespec="seconds"),
                }
                summary["imported"] += 1
                changed = True

            if progress_cb and (idx == len(all_files) or idx % 5 == 0 or summary["imported"] < 20):
                progress_cb(idx, len(all_files), rel_src.name)
            if idx % 25 == 0:
                self._save_state()

        if changed or summary["imported"]:
            self._save_state()
        return summary

    @staticmethod
    def _find_source_label(src: Path) -> Path | None:
        parts = list(src.parts)
        lowered = [x.lower() for x in parts]
        for i in range(len(lowered) - 2, -1, -1):
            if lowered[i] == "images":
                candidate = Path(*parts[:i]) / "labels" / Path(*parts[i + 1:]).with_suffix(".txt")
                if candidate.is_file():
                    return candidate
                break
        sibling = src.with_suffix(".txt")
        return sibling if sibling.is_file() else None
