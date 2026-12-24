from __future__ import annotations

import json
import zipfile
from datetime import datetime
from pathlib import Path

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtGui import QColor, QFont, QIcon, QPixmap
from PySide6.QtWidgets import (
    QHeaderView, QSizePolicy,
    QComboBox, QFileDialog, QHBoxLayout, QLabel, QListWidget, QListWidgetItem, QMessageBox,
    QPlainTextEdit, QPushButton, QTabWidget, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)

from core.pipeline import load_run_state, read_training_metrics
from gui.pages_common import page_header
from gui.widgets import Badge, Card, ScaledImageLabel, open_in_explorer

STATUS_LABEL = {
    "queued": ("排队中", "neutral"),
    "running": ("运行中", "info"),
    "completed": ("已完成", "success"),
    "failed": ("失败", "danger"),
    "cancelled": ("已取消", "warning"),
    "interrupted": ("中断", "warning"),
}


def _dot_icon(color: str) -> QIcon:
    pix = QPixmap(12, 12)
    pix.fill(Qt.transparent)
    from PySide6.QtGui import QPainter
    p = QPainter(pix)
    p.setBrush(QColor(color))
    p.setPen(Qt.NoPen)
    p.drawEllipse(1, 1, 10, 10)
    p.end()
    return QIcon(pix)


class ResultsPage(QWidget):
    loadRunRequested = Signal(str)
    retryRunRequested = Signal(str)
    continueFromPtRequested = Signal(str)

    def __init__(self, work_dir: str | Path, parent=None) -> None:
        super().__init__(parent)
        self.work_dir = Path(work_dir).resolve()
        self.records: list[dict] = []
        self.current_record: dict | None = None
        self.active_run_dir: str = ""
        self._loading_list = False
        self._build_ui()

    def _build_ui(self) -> None:
        lay = QVBoxLayout(self)
        lay.setContentsMargins(18, 14, 18, 16)
        lay.setSpacing(10)
        header, hrow = page_header("结果与历史", "读取 runs/*/run_state.json 追踪每次运行的参数、指标与交付文件；保留你原有的 train_results 作为只读历史入口")
        refresh_btn = QPushButton("刷新历史")
        refresh_btn.clicked.connect(lambda: self.refresh_runs())
        hrow.addWidget(refresh_btn)
        lay.addWidget(header)

        body = QHBoxLayout()
        left_card = Card("运行历史")
        self.run_list = QListWidget()
        self.run_list.setIconSize(QSize(12, 12))
        self.run_list.setMinimumWidth(0)
        self.run_list.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.run_list.currentItemChanged.connect(self._on_item_changed)
        left_card.body.addWidget(self.run_list, 1)
        left_card.setMinimumWidth(245)
        left_card.setMaximumWidth(330)
        body.addWidget(left_card)

        right = Card()
        right.setMinimumWidth(0)
        top = QHBoxLayout()
        title_box = QVBoxLayout()
        self.detail_title = QLabel("未选择任务")
        self.detail_title.setStyleSheet("font-size:12pt;font-weight:700;")
        self.detail_sub = QLabel("")
        self.detail_sub.setObjectName("SubTitle")
        self.detail_sub.setWordWrap(True)
        self.detail_title.setMinimumWidth(0)
        self.detail_title.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)
        self.detail_sub.setMinimumWidth(0)
        self.detail_sub.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Preferred)
        title_box.addWidget(self.detail_title)
        title_box.addWidget(self.detail_sub)
        top.addLayout(title_box, 1)
        self.badge = Badge("无状态", "neutral")
        top.addWidget(self.badge)
        right.body.addLayout(top)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(6)
        self.btn_open = QPushButton("打开运行目录")
        self.btn_open.clicked.connect(lambda: open_in_explorer(self._record_base_dir()))
        self.btn_zip = QPushButton("打包交付 zip")
        self.btn_zip.clicked.connect(self.export_zip)
        self.btn_load = QPushButton("载入到控制台")
        self.btn_load.clicked.connect(self.load_selected_to_console)
        self.btn_retry = QPushButton("从失败步骤重试")
        self.btn_retry.setProperty("kind", "soft")
        self.btn_retry.clicked.connect(lambda: self.retryRunRequested.emit(self.current_record["key"]) if self.current_record else None)
        self.btn_from_pt = QPushButton("从 best.pt 继续")
        self.btn_from_pt.clicked.connect(self.continue_from_pt)
        for b in (self.btn_open, self.btn_zip, self.btn_load, self.btn_retry, self.btn_from_pt):
            btn_row.addWidget(b)
        btn_row.addStretch(1)
        right.body.addLayout(btn_row)

        self.tabs = QTabWidget()
        overview = QWidget()
        ov = QVBoxLayout(overview)
        self.metric_labels_row = QHBoxLayout()
        self.metric_value_labels = []
        for name in ("Precision", "Recall", "mAP50", "mAP50-95"):
            card = QWidget()
            card.setStyleSheet("background:#f8fafc;border:1px solid #e2e8f0;border-radius:8px;padding:8px;")
            cl = QVBoxLayout(card)
            l = QLabel(name)
            l.setObjectName("SubTitle")
            v = QLabel("-")
            v.setStyleSheet("font-size:16pt;font-weight:700;")
            cl.addWidget(l)
            cl.addWidget(v)
            self.metric_labels_row.addWidget(card)
            self.metric_value_labels.append(v)
        ov.addLayout(self.metric_labels_row)
        ov_grid = QHBoxLayout()
        art_box = QWidget()
        av = QVBoxLayout(art_box)
        av.setContentsMargins(0, 0, 0, 0)
        av.addWidget(QLabel("交付模型文件"))
        self.artifact_table = QTableWidget(0, 3)
        self.artifact_table.setHorizontalHeaderLabels(["文件", "大小", "状态"])
        self.artifact_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.artifact_table.setMinimumWidth(0)
        self.artifact_table.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.artifact_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self.artifact_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeToContents)
        self.artifact_table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeToContents)
        av.addWidget(self.artifact_table, 1)
        av.addWidget(QLabel(".mud 内容："))
        self.mud_text = QPlainTextEdit()
        self.mud_text.setReadOnly(True)
        self.mud_text.setFont(QFont("Consolas", 9))
        self.mud_text.setMaximumHeight(175)
        self.mud_text.setMinimumWidth(0)
        self.mud_text.setLineWrapMode(QPlainTextEdit.WidgetWidth)
        av.addWidget(self.mud_text)
        ov_grid.addWidget(art_box, 3)
        self.overview_img = ScaledImageLabel("验证集预测预览")
        self.overview_img.setMinimumHeight(260)
        self.overview_img.setMinimumWidth(80)
        ov_grid.addWidget(self.overview_img, 2)
        ov.addLayout(ov_grid, 1)
        self.tabs.addTab(overview, "交付概览")

        curves = QWidget()
        cv = QVBoxLayout(curves)
        self.curves_img = ScaledImageLabel("results.png")
        self.curves_img.setMinimumHeight(520)
        cv.addWidget(self.curves_img, 1)
        self.tabs.addTab(curves, "训练曲线")

        valw = QWidget()
        vv = QVBoxLayout(valw)
        vbar = QHBoxLayout()
        vbar.addWidget(QLabel("选择训练/验证图片："))
        self.image_file_combo = QComboBox()
        self.image_file_combo.setMinimumWidth(0)
        self.image_file_combo.currentIndexChanged.connect(self._change_validation_image)
        vbar.addWidget(self.image_file_combo, 1)
        vv.addLayout(vbar)
        self.val_img = ScaledImageLabel("选择上方图片查看")
        self.val_img.setMinimumHeight(480)
        vv.addWidget(self.val_img, 1)
        self._val_images: dict[str, str] = {}
        self.tabs.addTab(valw, "验证效果与图表")

        prec = QWidget()
        pv = QVBoxLayout(prec)
        self.prec_summary = QLabel("余弦相似度摘要")
        self.prec_summary.setObjectName("SubTitle")
        pv.addWidget(self.prec_summary)
        self.prec_tabs = QTabWidget()
        self.prec_texts = []
        for label in ("NPU (npu_tem)", "VNPU (vnpu_tem)"):
            t = QPlainTextEdit()
            t.setReadOnly(True)
            t.setMinimumWidth(0)
            t.setFont(QFont("Consolas", 8))
            self.prec_tabs.addTab(t, label)
            self.prec_texts.append(t)
        pv.addWidget(self.prec_tabs, 1)
        self.tabs.addTab(prec, "Pulsar2 精度分析")

        right.body.addWidget(self.tabs, 1)
        body.addWidget(right, 1)
        lay.addLayout(body, 1)

    def refresh_runs(self, prefer_key: str = "") -> None:
        records = []
        runs_root = self.work_dir / "runs"
        if runs_root.is_dir():
            for rd in runs_root.iterdir():
                if rd.is_dir() and (rd / "run_state.json").is_file():
                    try:
                        st = load_run_state(rd)
                        st["key"] = str(rd)
                        st["legacy"] = False
                        st["run_dir"] = str(rd)
                        records.append(st)
                    except Exception:
                        continue
        records.sort(key=lambda x: x.get("created_at") or "", reverse=True)

        legacy_exp = self.work_dir / "train_results" / "exp"
        if (legacy_exp / "weights" / "best.pt").is_file() or (legacy_exp / "results.csv").is_file():
            records.append({
                "key": "__legacy_train_results__", "legacy": True, "run_dir": str(legacy_exp),
                "status": "completed", "created_at": "项目原有结果", "completed_stages": [],
                "metrics": read_training_metrics(self.work_dir / "train_results"),
                "config": {}, "artifacts": {}, "error": None,
            })

        self.records = records
        self._loading_list = True
        self.run_list.blockSignals(True)
        self.run_list.clear()
        choose_row = 0
        for idx, rec in enumerate(records):
            st_key = self._effective_status(rec)
            label, kind = STATUS_LABEL.get(st_key, (st_key, "neutral"))
            cfg = rec.get("config", {})
            name = f"{cfg.get('model_prefix', 'drone')}_{cfg.get('model_family', 'legacy')}"
            sub = f"{rec.get('created_at', '')} · {rec.get('duration_seconds') or '-'}s"
            item = QListWidgetItem(f"[{label}] {rec.get('run_id', rec['key'])}\n{name} · {sub}")
            color_map = {"success": "#22c55e", "info": "#3b82f6", "danger": "#ef4444", "warning": "#f59e0b", "neutral": "#94a3b8"}
            item.setIcon(_dot_icon(color_map[kind]))
            item.setData(Qt.UserRole, rec["key"])
            item.setToolTip(f"{rec.get('run_id', rec['key'])}\n{name}\n{rec.get('created_at', '')}")
            self.run_list.addItem(item)
            if prefer_key and rec["key"] == prefer_key:
                choose_row = idx
            elif not prefer_key and self.current_record and rec["key"] == self.current_record["key"]:
                choose_row = idx
        self.run_list.setCurrentRow(choose_row if records else -1)
        self.run_list.blockSignals(False)
        self._loading_list = False
        if records:
            self._show_record(records[choose_row])
        else:
            self.current_record = None

    def _effective_status(self, rec: dict) -> str:
        st = rec.get("status", "unknown")
        if st == "running" and rec.get("key") != self.active_run_dir:
            rd = Path(rec["run_dir"])
            if not (rd / "RUNNING.lock").exists():
                return "interrupted"
        return st

    def _on_item_changed(self, current, _prev) -> None:
        if self._loading_list or current is None:
            return
        key = current.data(Qt.UserRole)
        rec = next((r for r in self.records if r["key"] == key), None)
        if rec:
            self._show_record(rec)

    def _record_paths(self, rec: dict) -> tuple[Path, Path, Path, Path]:
        rd = Path(rec["run_dir"])
        if rec.get("legacy"):
            train_dir = self.work_dir / "train_results" / "exp"
            onnx_dir = self.work_dir / "onnx"
            release = self._find_legacy_release()
        else:
            train_dir = rd / "train" / "exp"
            onnx_dir = rd / "onnx"
            rel_str = rec.get("artifacts", {}).get("release_dir")
            release = Path(rel_str) if rel_str else rd / "release"
        compat = Path(rec.get("artifacts", {}).get("compat_dir", "")) if rec.get("artifacts", {}).get("compat_dir") else self._find_legacy_release()
        return train_dir, onnx_dir, release, compat

    def _find_legacy_release(self) -> Path:
        mm = self.work_dir / "maix_model"
        candidates = sorted([p for p in mm.glob("*") if p.is_dir() and any(p.glob("*.mud"))], key=lambda p: p.stat().st_mtime, reverse=True) if mm.is_dir() else []
        return candidates[0] if candidates else mm

    def _record_base_dir(self) -> Path:
        if not self.current_record:
            return self.work_dir
        if self.current_record.get("legacy"):
            return Path(self.current_record["run_dir"]).parent
        return Path(self.current_record["run_dir"])

    def _show_record(self, rec: dict) -> None:
        self.current_record = rec
        st_key = self._effective_status(rec)
        label, kind = STATUS_LABEL.get(st_key, (st_key, "neutral"))
        self.badge.set_status(label, kind)
        title = rec.get("run_id", rec["key"])
        self.detail_title.setText(title)
        cfg = rec.get("config", {})
        sub = f"状态文件：{rec.get('run_dir', '')} · 已完成阶段：{', '.join(rec.get('completed_stages', [])) or '-'}"
        if rec.get("error"):
            sub += f"\n错误：{rec['error']}"
        self.detail_sub.setText(sub)
        self.detail_title.setToolTip(title)
        self.detail_sub.setToolTip(sub)

        metrics = read_training_metrics(self._record_paths(rec)[0]) or rec.get("metrics", {})
        keys = ["metrics/precision(B)", "metrics/recall(B)", "metrics/mAP50(B)", "metrics/mAP50-95(B)"]
        for label_widget, k in zip(self.metric_value_labels, keys):
            v = metrics.get(k)
            label_widget.setText(f"{float(v):.4f}" if v is not None else "-")

        _train_dir, _onnx_dir, release, compat = self._record_paths(rec)
        candidates = []
        for directory in (release, compat):
            if directory and directory.is_dir():
                for pat in ("*.axmodel", "*.mud"):
                    for p in sorted(directory.glob(pat)):
                        if p not in candidates:
                            candidates.append(p)
        self.artifact_table.setRowCount(0)
        for p in candidates[:12]:
            r = self.artifact_table.rowCount()
            self.artifact_table.insertRow(r)
            size_mb = p.stat().st_size / (1024 * 1024)
            self.artifact_table.setItem(r, 0, QTableWidgetItem(p.name))
            self.artifact_table.setItem(r, 1, QTableWidgetItem(f"{size_mb:.2f} MB"))
            st_item = QTableWidgetItem("已生成" if release in p.parents or p.parent == release else "交付副本")
            st_item.setForeground(QColor("#16a34a"))
            self.artifact_table.setItem(r, 2, st_item)
        if not candidates:
            r = self.artifact_table.rowCount()
            self.artifact_table.insertRow(r)
            self.artifact_table.setItem(r, 0, QTableWidgetItem("尚未生成交付模型"))
            self.artifact_table.setItem(r, 1, QTableWidgetItem("-"))
            self.artifact_table.setItem(r, 2, QTableWidgetItem("未完成"))
        mfiles = [p for p in candidates if p.suffix.lower() == ".mud"]
        self.mud_text.setPlainText(mfiles[0].read_text(encoding="utf-8", errors="replace") if mfiles else "（尚未生成 .mud）")

        train_dir = self._record_paths(rec)[0]
        self.curves_img.set_image(train_dir / "results.png" if (train_dir / "results.png").is_file() else None)
        self.overview_img.set_image(train_dir / "val_batch0_pred.jpg" if (train_dir / "val_batch0_pred.jpg").is_file() else None)

        self._val_images = {}
        self.image_file_combo.blockSignals(True)
        self.image_file_combo.clear()
        imgs = sorted(list(train_dir.glob("*.png")) + list(train_dir.glob("*.jpg"))) if train_dir.is_dir() else []
        for p in imgs:
            self.image_file_combo.addItem(p.name, str(p))
            self._val_images[p.name] = str(p)
        self.image_file_combo.blockSignals(False)
        if imgs:
            self.image_file_combo.setCurrentIndex(0)
            self.val_img.set_image(str(imgs[0]))
        else:
            self.val_img.set_image(None)

        self._load_precision_files(rec, train_dir)

        can_retry = (not rec.get("legacy")) and st_key in ("failed", "cancelled", "interrupted")
        self.btn_retry.setEnabled(can_retry)
        self.btn_zip.setEnabled(bool(candidates))
        self.btn_from_pt.setEnabled((train_dir / "weights" / "best.pt").is_file() or (train_dir.parent / "best.pt").is_file())

    def _change_validation_image(self, index: int) -> None:
        p = self.image_file_combo.itemData(index)
        self.val_img.set_image(p if p else None)

    def _load_precision_files(self, rec: dict, train_dir: Path) -> None:
        rd = Path(rec["run_dir"])
        roots: list[Path] = []
        qw = rec.get("artifacts", {}).get("quant_work_dir")
        if qw:
            roots.append(Path(qw))
        if rec.get("legacy"):
            roots.append(self.work_dir / "maix_model")
        else:
            if rd.is_dir():
                roots.extend(sorted(rd.glob("quant_work_*"), key=lambda p: p.stat().st_mtime, reverse=True))
            roots.append(rd / "pulsar")

        all_cos = []
        for txt, sub in zip(self.prec_texts, ("npu_tem", "vnpu_tem")):
            chosen = next((r / sub / "quant" / "debug" / "precision_analysis_table.txt" for r in roots if (r / sub / "quant" / "debug" / "precision_analysis_table.txt").is_file()), None)
            if chosen is not None:
                text = chosen.read_text(encoding="utf-8", errors="replace")
                txt.setPlainText(text)
                for line in text.splitlines():
                    if "│" in line:
                        cells = [c.strip() for c in line.split("│")]
                        if len(cells) >= 9:
                            try:
                                val = float(cells[7])
                                if 0 <= val <= 1.0001:
                                    all_cos.append(val)
                            except Exception:
                                pass
            else:
                searched = "\n".join(str(r) for r in roots[:4])
                txt.setPlainText(f"未找到精度分析表（{sub}）。已查找：\n{searched}")
        if all_cos:
            self.prec_summary.setText(f"共解析 {len(all_cos)} 层余弦相似度：最小 {min(all_cos):.5f} · 平均 {sum(all_cos)/len(all_cos):.5f}（仅统计表格 Cosin 列）")
        else:
            self.prec_summary.setText("未解析到余弦相似度列（可能尚未完成量化或文件格式不同），可直接查看下方原始表格。")

    def export_zip(self) -> None:
        if not self.current_record:
            return
        _t, _o, release, compat = self._record_paths(self.current_record)
        directory = release if release.is_dir() and any(release.glob("*.mud")) else compat
        files = sorted(list(directory.glob("*.axmodel")) + list(directory.glob("*.mud"))) if directory.is_dir() else []
        if not files:
            QMessageBox.warning(self, "没有交付文件", "该任务尚未生成可打包的 .axmodel / .mud 文件。")
            return
        default_name = directory / f"{directory.name}_maixcam2.zip"
        path, _ = QFileDialog.getSaveFileName(self, "保存交付压缩包", str(default_name), "ZIP 压缩包 (*.zip)")
        if not path:
            return
        with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as zf:
            for p in files:
                zf.write(p, arcname=p.name)
        QMessageBox.information(self, "打包完成", f"已打包 {len(files)} 个交付文件：\n{path}\n\n将 zip 解压后的整个目录放到 MaixCAM2 即可使用。")

    def load_selected_to_console(self) -> None:
        if self.current_record and not self.current_record.get("legacy"):
            self.loadRunRequested.emit(self.current_record["key"])

    def continue_from_pt(self) -> None:
        if not self.current_record:
            return
        train_dir = self._record_paths(self.current_record)[0]
        best_pt = train_dir / "weights" / "best.pt"
        if best_pt.is_file():
            self.continueFromPtRequested.emit(str(best_pt))
