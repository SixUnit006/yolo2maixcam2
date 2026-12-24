from __future__ import annotations

import json
import os
import random
import re
import shutil
import uuid
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

from core.annotation_pool import AnnotationPool
from core.dataset import atomic_write_text, remove_tree_windows, validate_class_names


def calc_split_counts(n: int, ratios: tuple[float, float, float]) -> tuple[int, int, int]:
    weights = [max(0.0, float(x)) for x in ratios]
    total_w = sum(weights)
    if n <= 0 or total_w <= 0:
        return (0, 0, 0)
    raw = [n * w / total_w for w in weights]
    base = [int(x) for x in raw]
    rem = n - sum(base)
    order = sorted(range(3), key=lambda i: raw[i] - base[i], reverse=True)
    for i in range(rem):
        base[order[i % 3]] += 1
    return tuple(base)  # type: ignore[return-value]


def allocate_items(items: list[dict[str, Any]], ratios: tuple[float, float, float], seed: int, stratify: bool, group_split: bool) -> dict[str, list[dict[str, Any]]]:
    rnd = random.Random(seed)
    nt, nv, ns = calc_split_counts(len(items), ratios)
    if group_split:
        grouped: dict[str, list[dict[str, Any]]] = {}
        for it in items:
            grouped.setdefault(it.get("group") or "default", []).append(it)
        groups = list(grouped.values())
        rnd.shuffle(groups)
        groups.sort(key=len, reverse=True)
        buckets: list[list[dict[str, Any]]] = [[], [], []]
        targets = [nt, nv, ns]
        for group in groups:
            scores = []
            for idx in range(3):
                cur = len(buckets[idx])
                target = max(targets[idx], 1)
                overflow = max(0, cur + len(group) - targets[idx])
                scores.append((target - cur) - overflow * 2 - cur * 0.2)
            best = max(range(3), key=lambda i: (scores[i], rnd.random()))
            buckets[best].extend(group)
        return {"train": buckets[0], "val": buckets[1], "test": buckets[2]}

    if stratify:
        by_cls: dict[Any, list[dict[str, Any]]] = {}
        for it in items:
            by_cls.setdefault(it.get("main_cls", -1), []).append(it)
        ordered: list[dict[str, Any]] = []
        lists = [rnd.sample(bucket, len(bucket)) for _, bucket in sorted(by_cls.items(), key=lambda kv: str(kv[0]))]
        remaining = sum(len(x) for x in lists)
        turn = 0
        while remaining > 0:
            idx = turn % len(lists)
            if lists[idx]:
                ordered.append(lists[idx].pop())
                remaining -= 1
            turn += 1
    else:
        ordered = rnd.sample(items, len(items))
    return {"train": ordered[:nt], "val": ordered[nt:nt + nv], "test": ordered[nt + nv:]}


def _line_matches_task(line: str, task_type: str) -> bool:
    parts = line.split()
    n = len(parts)
    if task_type == "detector":
        return n == 5
    if task_type == "obb":
        return n == 9
    if task_type == "seg":
        return n >= 7 and (n - 1) % 2 == 0
    if task_type == "pose":
        return n >= 8 and (n - 5) % 3 == 0
    return n == 5


def collect_export_candidates(pool: AnnotationPool, include_negative: bool, include_ai: bool, task_type: str = "detector") -> tuple[list[dict[str, Any]], dict[str, int]]:
    from collections import Counter as _Counter
    counts: dict[str, int] = {"annotated": 0, "negative": 0, "unlabeled": 0, "ai": 0, "excluded_task_format": 0}
    candidates: list[dict[str, Any]] = []
    for item in pool.list_items():
        fn = item["filename"]
        labels = pool.read_labels(fn)
        base_status = labels["status"]
        has_ai = bool(pool.get_suggestions(fn))
        if base_status in counts:
            counts[base_status] += 1
        if has_ai:
            counts["ai"] += 1
        include = base_status == "annotated" or (base_status == "negative" and include_negative)
        if include_ai and has_ai and labels["editable"]:
            include = True
        if not include:
            continue
        lines = pool.get_label_lines_for_export(fn, include_ai=include_ai)
        if any(not _line_matches_task(ln, task_type) for ln in lines):
            counts["excluded_task_format"] += 1
            continue
        cls_freq = _Counter(int(ln.split()[0]) for ln in lines if ln.split() and ln.split()[0].lstrip("-").isdigit())
        main_cls = cls_freq.most_common(1)[0][0] if cls_freq else -1
        candidates.append({"filename": fn, "lines": lines, "group": item.get("group") or "default", "main_cls": main_cls, "status": base_status, "image_path": item["image_path"]})
    return candidates, counts


def preview_dataset_build(pool: AnnotationPool, ratios: tuple[float, float, float], seed: int, stratify: bool, include_negative: bool, group_split: bool, include_ai: bool, task_type: str = "detector") -> dict[str, Any]:
    candidates, counts = collect_export_candidates(pool, include_negative, include_ai, task_type)
    sm = allocate_items(candidates, ratios, seed, stratify, group_split)
    return {
        "counts": {k: len(v) for k, v in sm.items()},
        "total": len(candidates),
        "candidate_counts": counts,
        "val_zero": len(candidates) > 0 and len(sm["val"]) == 0,
    }


def build_dataset_snapshot(
    pool: AnnotationPool,
    name: str,
    datasets_root: str | Path,
    ratios: tuple[float, float, float] = (70, 20, 10),
    seed: int = 42,
    stratify: bool = True,
    include_negative: bool = True,
    group_split: bool = False,
    include_ai: bool = False,
    task_type: str = "detector",
) -> dict[str, Any]:
    if not re.fullmatch(r"[A-Za-z0-9_-]+", name.strip()):
        raise ValueError("数据集名称只能包含字母、数字、下划线和中划线")
    validate_class_names(pool.classes)
    ratios = tuple(max(0.0, float(x)) for x in ratios)  # type: ignore[assignment]
    if sum(ratios) <= 0:
        raise ValueError("train/val/test 比例之和必须大于 0")

    candidates, counts = collect_export_candidates(pool, include_negative, include_ai, task_type)
    if not candidates:
        raise ValueError("没有可导出的图片：请先标注、复核采纳 AI 建议，或勾选包含负样本")

    datasets_root = Path(datasets_root).expanduser().resolve()
    datasets_root.mkdir(parents=True, exist_ok=True)
    base_name = name.strip()
    final_dir = datasets_root / base_name
    suffix = 1
    while final_dir.exists():
        suffix += 1
        final_dir = datasets_root / f"{base_name}_{suffix:03d}"

    split_map = allocate_items(candidates, ratios, seed, stratify, group_split)
    nc = len(split_map["val"])
    warnings: list[str] = []
    if nc == 0:
        raise ValueError(f"当前划分使 val=0 张（总数 {len(candidates)}），训练将缺少验证集；请调整 train/val/test 比例。")
    if split_map["test"].__len__() == 0 and ratios[2] > 0:
        warnings.append("test 分配到 0 张；不影响 yolo train 的训练与验证，需要独立测试集时请调大 test 比例。")
    if counts.get("excluded_task_format", 0):
        warnings.append(f"{counts['excluded_task_format']} 张图片的标签字段格式与当前任务 ({task_type}) 不符，已自动排除出本次快照（标注池原标签未改动）。")

    staging = datasets_root / f".staging_{base_name}_{uuid.uuid4().hex[:8]}"
    staging.mkdir(parents=True)
    try:
        for split_name in ("train", "val", "test"):
            (staging / "images" / split_name).mkdir(parents=True, exist_ok=True)
            (staging / "labels" / split_name).mkdir(parents=True, exist_ok=True)

        manifest_items = []
        for split_name, entries in split_map.items():
            for entry in entries:
                fn = entry["filename"]
                dst_img = staging / "images" / split_name / fn
                try:
                    os.link(entry["image_path"], dst_img)
                except OSError:
                    shutil.copy2(entry["image_path"], dst_img)
                dst_lbl = staging / "labels" / split_name / (Path(fn).stem + ".txt")
                content = ("\n".join(entry["lines"]) + "\n") if entry["lines"] else ""
                atomic_write_text(dst_lbl, content)
                manifest_items.append({"image": f"images/{split_name}/{fn}", "label": f"labels/{split_name}/{Path(fn).stem}.txt", "split": split_name, "source_status": entry["status"]})

        data: dict[str, Any] = {
            "path": final_dir.as_posix(),
            "train": "images/train",
            "val": "images/val",
            "test": "images/test",
            "nc": len(pool.classes),
            "names": pool.classes,
        }
        atomic_write_text(staging / "data.yaml", yaml.safe_dump(data, allow_unicode=True, sort_keys=False))
        atomic_write_text(staging / "classes.txt", "\n".join(pool.classes) + "\n")
        manifest = {
            "name": final_dir.name,
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "pool_root": str(pool.root),
            "ratios": list(ratios),
            "seed": seed,
            "stratify": stratify,
            "group_split": group_split,
            "include_negative": include_negative,
            "include_ai": include_ai,
            "counts": {k: len(v) for k, v in split_map.items()},
            "items": manifest_items,
        }
        atomic_write_text(staging / "dataset_manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2))
        os.replace(staging, final_dir)
    except Exception:
        remove_tree_windows(staging, strict=False)
        raise

    return {
        "dataset_dir": str(final_dir),
        "data_yaml": str(final_dir / "data.yaml"),
        "counts": {k: len(v) for k, v in split_map.items()},
        "total": len(candidates),
        "classes": pool.classes,
        "warnings": warnings,
        "candidate_counts": dict(counts),
    }
