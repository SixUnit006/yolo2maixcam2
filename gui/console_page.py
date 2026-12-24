from __future__ import annotations

import csv
import re
from pathlib import Path

from PySide6.QtCharts import QChart, QChartView, QLineSeries, QValueAxis
from PySide6.QtCore import QMargins, Qt
from PySide6.QtGui import QBrush, QColor, QPainter
from PySide6.QtWidgets import (
    QSizePolicy,
    QApplication,
    QComboBox, QGridLayout, QHBoxLayout, QLabel, QProgressBar, QVBoxLayout, QWidget,
)

from core.config import PipelineConfig, STAGE_LABELS
from core.pipeline import read_training_metrics
from gui.pages_common import page_header
from gui.widgets import Badge, Card, ElideLabel, LogPanel, StageCard, open_in_explorer


class CompileBox(Card):
    def __init__(self, title: str, subtitle: str, accent: str = "#2563eb", parent=None) -> None:
        super().__init__(title, subtitle)
        self.accent = accent
        self.badge = Badge("待开始", "neutral")
        self.body.addWidget(self.badge, alignment=Qt.AlignLeft)
        self.meta = ElideLabel("-", Qt.ElideMiddle)
        self.meta.setObjectName("SubTitle")
        self.body.addWidget(self.meta)
        self.bar = QProgressBar()
        self.bar.setRange(0, 100)
        self.bar.setValue(0)
        self.bar.setTextVisible(False)
        self.bar.setStyleSheet(f"QProgressBar {{ background-color:#e2e8f0; border-radius:4px; }} QProgressBar::chunk {{ background-color:{accent}; border-radius:4px; }}")
        self.bar.setMaximumHeight(7)
        self.body.addWidget(self.bar)
        self.phase = QLabel("等待前序阶段")
        self.phase.setWordWrap(True)
        self.phase.setStyleSheet(f"color:{accent};font-weight:600;")
        self.body.addWidget(self.phase)
        self.last_log = ElideLabel("", Qt.ElideRight)
        self.last_log.setObjectName("SubTitle")
        self.last_log.setMaximumHeight(48)
        self.body.addWidget(self.last_log)

    def set_status(self, state: str, phase: str) -> None:
        mapping = {
            "pending": ("待开始", "neutral", 0, False),
            "active": ("进行中", "info" if self.accent == "#2563eb" else "purple", 0, True),
            "done": ("已完成", "success", 100, False),
            "error": ("失败", "danger", 0, False),
        }
        text, kind, value, indeterminate = mapping.get(state, mapping["pending"])
        self.badge.set_status(text, kind)
        if indeterminate:
            self.bar.setRange(0, 0)
        else:
            self.bar.setRange(0, 100)
            self.bar.setValue(value)
        self.phase.setText(phase)


class ConsolePage(QWidget):
    def __init__(self, work_dir: str | Path, parent=None) -> None:
        super().__init__(parent)
        self.work_dir = Path(work_dir).resolve()
        self.current_run_dir: Path | None = None
        self.run_config: PipelineConfig | None = None
        self.chart_mode = "map"
        self._stage_started_at: dict[str, float] = {}
        self._build_ui()

    def _build_ui(self) -> None:
        import time
        self._time = time
        lay = QVBoxLayout(self)
        lay.setContentsMargins(18, 14, 18, 16)
        lay.setSpacing(10)
        header, hrow = page_header("流水线控制台", "训练 → ONNX 导出 → 子图裁剪 → NPU/VNPU 并行量化与 MUD；所有产物保存在 runs/ 独立目录")
        self.run_mode_combo = QComboBox()
        self.run_mode_combo.addItem("全流程：训练 → MaixCAM2", "full")
        self.run_mode_combo.addItem("从 best.pt 导出并量化", "from_pt")
        self.run_mode_combo.addItem("从原始 ONNX 裁剪并量化", "from_onnx")
        self.run_mode_combo.addItem("从已裁剪 ONNX 直接量化", "from_extracted_onnx")
        open_run_btn = __import__("PySide6.QtWidgets", fromlist=["QPushButton"]).QPushButton("打开运行目录")
        open_run_btn.clicked.connect(lambda: open_in_explorer(self.current_run_dir or self.work_dir))
        hrow.addWidget(self.run_mode_combo)
        hrow.addWidget(open_run_btn)
        lay.addWidget(header)

        self.run_info_label = ElideLabel("当前未选择运行目录", Qt.ElideMiddle)
        self.run_info_label.setObjectName("SubTitle")
        lay.addWidget(self.run_info_label)

        self.error_banner = QLabel()
        self.error_banner.setWordWrap(True)
        self.error_banner.setVisible(False)
        self.error_banner.setStyleSheet("background:#fef2f2;color:#b91c1c;border:1px solid #fecaca;border-radius:7px;padding:8px 10px;")
        lay.addWidget(self.error_banner)

        stages_row = QHBoxLayout()
        self.stage_cards = {
            "train": StageCard(1, "训练 YOLO 模型"),
            "export": StageCard(2, "导出 ONNX"),
            "extract": StageCard(3, "裁剪 ONNX 子图"),
            "quant": StageCard(4, "Pulsar2 量化与 MUD"),
        }
        for s in ("train", "export", "extract", "quant"):
            stages_row.addWidget(self.stage_cards[s], 1)
        lay.addLayout(stages_row)

        mid = QHBoxLayout()
        metric_card = Card("训练指标", "实时读取当前运行 train/exp/results.csv")
        self.metric_combo = QComboBox()
        self.metric_combo.setMinimumWidth(90)
        self.metric_combo.addItem("mAP 曲线", "map")
        self.metric_combo.addItem("Box Loss 曲线", "loss")
        self.metric_combo.currentIndexChanged.connect(self._set_chart_mode)
        mh = QHBoxLayout()
        self.mp_label = self._metric_chip(mh, "Precision", "-")
        self.mr_label = self._metric_chip(mh, "Recall", "-")
        self.m50_label = self._metric_chip(mh, "mAP50", "-")
        self.m5095_label = self._metric_chip(mh, "mAP50-95", "-")
        metric_card.body.addLayout(mh)
        top_right = QHBoxLayout()
        top_right.addWidget(self.metric_combo)
        top_right.addStretch(1)
        metric_card.body.insertLayout(0, top_right)
        self.chart = QChart()
        self.chart.setAnimationOptions(QChart.NoAnimation)
        self.chart.legend().setAlignment(Qt.AlignTop)
        self.chart.setBackgroundBrush(QBrush(QColor("#ffffff")))
        self.chart.setBackgroundVisible(True)
        self.chart.setPlotAreaBackgroundBrush(QBrush(QColor("#ffffff")))
        self.chart.setPlotAreaBackgroundVisible(True)
        self.chart.setPalette(QApplication.palette())
        self.chart.legend().setLabelColor(QColor("#334155"))
        self.chart.setMargins(QMargins(16, 6, 16, 6))
        self.chart_view = QChartView(self.chart)
        self.chart_view.setRenderHint(QPainter.Antialiasing, True)
        self.chart_view.setMinimumHeight(190)
        self.chart_view.setMinimumWidth(0)
        self.chart_view.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Expanding)
        metric_card.body.addWidget(self.chart_view, 1)
        mid.addWidget(metric_card, 3)

        par_card = Card("并行量化编译", "AX620E · Pulsar2 · 独立双容器")
        grid = QHBoxLayout()
        self.npu_box = CompileBox("NPU2 编译", "NPU2 · 高算力模式", "#2563eb")
        self.vnpu_box = CompileBox("VNPU1 编译", "VNPU1 · 向量加速模式", "#7c3aed")
        grid.addWidget(self.npu_box)
        grid.addWidget(self.vnpu_box)
        par_card.body.addLayout(grid)
        mid.addWidget(par_card, 2)
        lay.addLayout(mid, 1)

        self.log_panel = LogPanel("实时运行日志")
        lay.addWidget(self.log_panel, 1)

    def _set_chart_mode(self, _idx: int) -> None:
        self.chart_mode = self.metric_combo.currentData() or "map"
        self._render_chart()

    def _metric_chip(self, layout: QHBoxLayout, name: str, val: str) -> QLabel:
        box = QVBoxLayout()
        l = QLabel(name)
        l.setObjectName("SubTitle")
        v = QLabel(val)
        v.setStyleSheet("font-size:14pt;font-weight:700;color:#0f172a;")
        holder = QWidget()
        holder.setStyleSheet("background:#f8fafc;border:1px solid #eef2f7;border-radius:7px;")
        hl = QVBoxLayout(holder)
        hl.setContentsMargins(8, 5, 8, 5)
        hl.addWidget(l)
        hl.addWidget(v)
        layout.addWidget(holder)
        box = None
        return v

    def reset_for_run(self, run_dir: Path, config: PipelineConfig | None) -> None:
        self.current_run_dir = Path(run_dir)
        self.run_config = config
        self._stage_started_at.clear()
        self.run_info_label.setText(f"当前运行：{self.current_run_dir}")
        self.error_banner.setVisible(False)
        for k, card in self.stage_cards.items():
            card.set_state("idle", "待运行", "等待执行", file_text="未生成")
        self.npu_box.set_status("pending", "等待前序阶段")
        self.vnpu_box.set_status("pending", "等待前序阶段")
        self.npu_box.meta.setText("NPU2 · 独立临时容器（pulsar2:7.0）")
        self.vnpu_box.meta.setText("VNPU1 · 独立临时容器（pulsar2:7.0）")
        self.log_panel.clear_view()
        self._csv_cache = []
        self._render_chart()

    def handle_event(self, ev: dict) -> None:
        t = ev.get("type")
        msg = ev.get("message", "")
        source = ev.get("source", "system")
        if t in ("log", "progress"):
            self.log_panel.append_log(source, msg, ev.get("time"))
        if t == "log" and source == "system" and "容器已启动" in msg:
            m = re.search(r"容器已启动:\s*(\S+)\s*\(([^)]+)\)", msg)
            if m:
                cname, image_name = m.group(1), m.group(2)
                if "pulsar_npu" in cname:
                    self.npu_box.meta.setText(f"{cname} · {image_name}")
                elif "pulsar_vnpu" in cname:
                    self.vnpu_box.meta.setText(f"{cname} · {image_name}")
        if source in ("npu", "vnpu") and t == "log":
            box = self.npu_box if source == "npu" else self.vnpu_box
            clean_msg = __import__("gui.widgets", fromlist=["ANSI_RE"]).ANSI_RE.sub("", msg)
            box.last_log.setText(clean_msg[:160])
            low = clean_msg.lower()
            if "generate gt" in low:
                box.phase.setText("生成参考输出 (GT)...")
            elif "simulate npu" in low or "simulat" in low:
                box.phase.setText("NPU 仿真与参考对比...")
            elif "assemble model" in low:
                box.phase.setText("组装模型子图...")
            elif "link_with_dispatcher" in low or "build jobs" in low or "assign eu" in low:
                box.phase.setText("指令调度与链接优化...")
            elif "calibrat" in low:
                box.phase.setText("量化校准中...")
            elif "precision" in low or "cosine" in low or "checkoutput" in low or "check_data" in low:
                box.phase.setText("精度分析与相似度校验...")
            elif "compiler" in low or "compile" in low:
                box.phase.setText("子图编译中...")

        if t == "stage_started":
            stage = ev.get("stage")
            self._stage_started_at[stage] = self._time.monotonic()
            card = self.stage_cards.get(stage)
            if card:
                card.set_state("active", "进行中", msg, file_text="正在执行...")
            if stage == "quant":
                self.npu_box.set_status("active", "校准集准备与容器启动...")
                self.vnpu_box.set_status("active", "校准集准备与容器启动...")
        elif t == "stage_done":
            stage = ev.get("stage")
            card = self.stage_cards.get(stage)
            if card:
                elapsed = self._time.monotonic() - self._stage_started_at.get(stage, self._time.monotonic())
                file_text = {
                    "train": str(self.current_run_dir / "train" / "exp" / "weights" / "best.pt") if self.current_run_dir else "best.pt",
                    "export": str(self.current_run_dir / "onnx" / "best.onnx") if self.current_run_dir else "best.onnx",
                    "extract": str(self.current_run_dir / "onnx" / "best_extracted.onnx") if self.current_run_dir else "best_extracted.onnx",
                    "quant": "release/*.axmodel + .mud",
                }[stage]
                card.set_state("done", "已完成", msg, f"{elapsed:.1f}s", file_text)
            if stage == "quant":
                self.npu_box.set_status("done", "NPU2 .axmodel 已输出")
                self.vnpu_box.set_status("done", "VNPU1 .axmodel 已输出")
            self.refresh_metrics_from_run()
        elif t == "pipeline_finished":
            ok = bool(ev.get("ok"))
            cancelled = bool(ev.get("cancelled"))
            failed_stage = ev.get("failed_stage")
            self.refresh_metrics_from_run()
            if ok:
                self.log_panel.append_log("system", f"任务完成，交付目录：{ev.get('release_dir', '')}")
            else:
                self.error_banner.setText(("任务已取消：" if cancelled else "执行失败：") + msg)
                self.error_banner.setVisible(True)
                if failed_stage in self.stage_cards:
                    card = self.stage_cards[failed_stage]
                    card.set_state("idle" if cancelled else "error", "已取消" if cancelled else "失败", "未完成；前置产物已保留")
                if failed_stage == "quant":
                    self.npu_box.set_status("error" if not cancelled else "pending", "编译未完整完成，请查看日志")
                    self.vnpu_box.set_status("error" if not cancelled else "pending", "编译未完整完成，请查看日志")

    def refresh_metrics_from_run(self) -> None:
        if self.current_run_dir:
            metrics = read_training_metrics(self.current_run_dir / "train")
            self._apply_metrics(metrics)
            self._render_chart()

    def _apply_metrics(self, m: dict) -> None:
        if not m:
            return
        self.mp_label.setText(f"{m.get('metrics/precision(B)', 0):.3f}")
        self.mr_label.setText(f"{m.get('metrics/recall(B)', 0):.3f}")
        self.m50_label.setText(f"{m.get('metrics/mAP50(B)', 0):.3f}")
        self.m5095_label.setText(f"{m.get('metrics/mAP50-95(B)', 0):.3f}")

    def _render_chart(self) -> None:
        self.chart.removeAllSeries()
        csv_path = self.current_run_dir / "train" / "exp" / "results.csv" if self.current_run_dir else None
        rows = []
        if csv_path and csv_path.is_file():
            try:
                with open(csv_path, newline="", encoding="utf-8-sig") as f:
                    rows = list(csv.DictReader(f))
            except Exception:
                rows = []
        self.chart.removeAllSeries()
        series_specs = [("metrics/mAP50(B)", "mAP50", "#2563eb"), ("metrics/mAP50-95(B)", "mAP50-95", "#0d9488")] if self.chart_mode == "map" else [("train/box_loss", "train/box_loss", "#2563eb"), ("val/box_loss", "val/box_loss", "#d97706")]
        max_x = 10.0
        max_y = 1.0 if self.chart_mode == "map" else 1.0
        for key, label, color in series_specs:
            s = QLineSeries()
            s.setName(label)
            s.setColor(QColor(color))
            for idx, r in enumerate(rows, start=1):
                try:
                    x = float(r.get("epoch", idx))
                    y = float(r.get(key, 0))
                    s.append(x, y)
                    max_x = max(max_x, x)
                    max_y = max(max_y, y)
                except Exception:
                    continue
            self.chart.addSeries(s)
        if rows and self.chart_mode != "map":
            last = rows[-1]
            self._apply_metrics({
                "metrics/precision(B)": float(last.get("metrics/precision(B)", 0) or 0),
                "metrics/recall(B)": float(last.get("metrics/recall(B)", 0) or 0),
                "metrics/mAP50(B)": float(last.get("metrics/mAP50(B)", 0) or 0),
                "metrics/mAP50-95(B)": float(last.get("metrics/mAP50-95(B)", 0) or 0),
            })
        for ax in list(self.chart.axes()):
            self.chart.removeAxis(ax)
        ax_x = QValueAxis()
        ax_x.setRange(0, max_x)
        ax_x.setLabelFormat("%d")
        ax_x.setLabelsColor(QColor("#475569"))
        ax_x.setGridLineColor(QColor("#eef2f7"))
        ax_y = QValueAxis()
        ax_y.setRange(0, 1.05 if self.chart_mode == "map" else max_y * 1.15)
        ax_y.setLabelFormat("%.1f")
        ax_y.setLabelsColor(QColor("#475569"))
        ax_y.setGridLineColor(QColor("#e2e8f0"))
        self.chart.addAxis(ax_x, Qt.AlignBottom)
        self.chart.addAxis(ax_y, Qt.AlignLeft)
        for s in self.chart.series():
            s.attachAxis(ax_x)
            s.attachAxis(ax_y)
