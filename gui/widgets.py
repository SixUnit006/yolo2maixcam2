from __future__ import annotations

import html
import re
import os
from collections import deque
from datetime import datetime
from pathlib import Path

from PySide6.QtCore import QUrl, Qt
from PySide6.QtGui import QDesktopServices, QFont, QPixmap
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QFileDialog, QFrame, QHBoxLayout, QLabel, QLineEdit,
    QMessageBox, QPushButton, QSizePolicy, QTextEdit, QVBoxLayout, QWidget,
)

ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")

class ElideLabel(QLabel):
    """长路径/容器名单行中间省略，完整文本放 Tooltip，不撑大布局最小宽度。"""
    def __init__(self, text: str = "", mode=Qt.ElideMiddle, parent=None) -> None:
        super().__init__("", parent)
        self._full_text = ""
        self._mode = mode
        self.setMinimumWidth(0)
        self.setWordWrap(False)
        self.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)
        self.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.setText(text)

    def setText(self, text: str) -> None:
        self._full_text = str(text or "")
        self.setToolTip(self._full_text)
        self._apply_elide()

    def fullText(self) -> str:
        return self._full_text

    def setElideMode(self, mode) -> None:
        self._mode = mode
        self._apply_elide()

    def sizeHint(self):
        fm = self.fontMetrics()
        w = min(1200, max(40, fm.horizontalAdvance(self._full_text) + 14))
        return __import__("PySide6.QtCore", fromlist=["QSize"]).QSize(w, fm.height() + 6)

    def minimumSizeHint(self):
        fm = self.fontMetrics()
        return __import__("PySide6.QtCore", fromlist=["QSize"]).QSize(0, fm.height() + 6)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._apply_elide()

    def _apply_elide(self) -> None:
        w = max(24, self.width() - 4)
        super().setText(self.fontMetrics().elidedText(self._full_text, self._mode, w))


BADGE_STYLES = {
    "success": ("#15803d", "#ecfdf3", "#bbf7d0"),
    "info": ("#1d4ed8", "#eff6ff", "#bfdbfe"),
    "warning": ("#b45309", "#fffbeb", "#fde68a"),
    "danger": ("#b91c1c", "#fef2f2", "#fecaca"),
    "purple": ("#6d28d9", "#f5f3ff", "#ddd6fe"),
    "neutral": ("#475569", "#f1f5f9", "#e2e8f0"),
}

SOURCE_COLORS = {
    "system": "#fbbf24",
    "train": "#60a5fa",
    "onnx": "#34d399",
    "npu": "#38bdf8",
    "vnpu": "#c084fc",
    "dataset": "#4ade80",
    "prelabel": "#c084fc",
    "env": "#93c5fd",
}


class Card(QFrame):
    def __init__(self, title: str = "", subtitle: str = "", parent=None, right_widget: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("Card")
        self.setMinimumWidth(0)
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.outer = QVBoxLayout(self)
        self.outer.setContentsMargins(0, 0, 0, 0)
        self.outer.setSpacing(0)
        if title:
            header = QWidget()
            hl = QHBoxLayout(header)
            hl.setContentsMargins(14, 11, 14, 8)
            hl.setSpacing(8)
            tl = QLabel(title)
            tl.setObjectName("CardTitle")
            tl.setMinimumWidth(0)
            tl.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)
            hl.addWidget(tl)
            if subtitle:
                st = ElideLabel(subtitle, Qt.ElideRight)
                st.setObjectName("SubTitle")
                st.setStyleSheet("color: #667085; font-size: 8.5pt;")
                hl.addWidget(st, 1)
            if right_widget is not None and not subtitle:
                hl.addStretch(1)
            if right_widget is not None:
                hl.addWidget(right_widget)
            self.outer.addWidget(header)
        self.body_widget = QWidget()
        self.body = QVBoxLayout(self.body_widget)
        self.body.setContentsMargins(14, 2 if title else 12, 14, 12)
        self.body.setSpacing(8)
        self.outer.addWidget(self.body_widget, 1)


class Badge(QLabel):
    def __init__(self, text: str = "", kind: str = "neutral", parent=None) -> None:
        super().__init__(text, parent)
        self.setAlignment(Qt.AlignCenter)
        self.set_size_policy = self.setSizePolicy(QSizePolicy.Maximum, QSizePolicy.Fixed)
        self.set_status(text, kind)

    def set_status(self, text: str, kind: str = "neutral") -> None:
        fg, bg, border = BADGE_STYLES.get(kind, BADGE_STYLES["neutral"])
        self.setText(text)
        self.setStyleSheet(f"QLabel {{ color: {fg}; background: {bg}; border: 1px solid {border}; border-radius: 9px; padding: 2px 8px; font-size: 8pt; font-weight: 600; }}")


class StatCard(QFrame):
    def __init__(self, label: str, value: str = "-", sub: str = "", parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("Card")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(14, 10, 14, 10)
        lay.setSpacing(3)
        self.label = QLabel(label)
        self.label.setObjectName("SubTitle")
        self.value = QLabel(value)
        self.value.setStyleSheet("font-size: 16pt; font-weight: 700; color: #0f172a;")
        self.sub = QLabel(sub)
        self.sub.setObjectName("SubTitle")
        self.sub.setWordWrap(True)
        self.setMinimumWidth(0)
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.label.setMinimumWidth(0)
        self.value.setMinimumWidth(0)
        self.sub.setMinimumWidth(0)
        self.value.setWordWrap(True)
        self.sub.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Preferred)
        lay.addWidget(self.label)
        lay.addWidget(self.value)
        lay.addWidget(self.sub)

    def set_values(self, value: str, sub: str | None = None) -> None:
        self.value.setText(value)
        if sub is not None:
            self.sub.setText(sub)


class StageCard(QFrame):
    def __init__(self, number: int, name: str, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("Card")
        self.setMinimumWidth(0)
        self.setMinimumHeight(118)
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(12, 10, 12, 10)
        lay.setSpacing(5)
        top = QHBoxLayout()
        num = QLabel(f"STAGE 0{number}")
        num.setObjectName("SubTitle")
        num.setStyleSheet("font-weight: 700; color: #8b95a7;")
        self.badge = Badge("待运行", "neutral")
        top.addWidget(num)
        top.addStretch(1)
        top.addWidget(self.badge)
        self.name_label = QLabel(name)
        self.name_label.setMinimumWidth(0)
        self.name_label.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)
        self.name_label.setStyleSheet("font-weight: 650; font-size: 10.5pt; color: #1e293b;")
        self.desc = QLabel("-")
        self.desc.setObjectName("SubTitle")
        self.desc.setWordWrap(True)
        self.desc.setMinimumWidth(0)
        self.desc.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Preferred)
        self.file_label = ElideLabel("", Qt.ElideMiddle)
        self.file_label.setStyleSheet("font-family: Consolas, monospace; font-size: 8pt; color: #475569; background-color: #f8fafc; padding: 4px 6px; border-radius: 4px;")
        lay.addLayout(top)
        lay.addWidget(self.name_label)
        lay.addWidget(self.desc)
        lay.addWidget(self.file_label)
        self.set_state("idle", "待运行", "等待前序步骤", file_text="未生成")

    def set_state(self, state: str, badge_text: str, desc: str, time_text: str = "", file_text: str | None = None) -> None:
        border_colors = {"idle": "#cbd5e1", "active": "#2563eb", "done": "#22c55e", "error": "#ef4444"}
        kind = {"idle": "neutral", "active": "info", "done": "success", "error": "danger"}[state]
        self.badge.set_status(badge_text, kind)
        self.setStyleSheet(f"QFrame#Card {{ border-top: 3px solid {border_colors[state]}; background-color: #ffffff; }}")
        self.desc.setText(f"{desc}" + (f"    {time_text}" if time_text else ""))
        if file_text is not None:
            self.file_label.setText(file_text)


class ScaledImageLabel(QLabel):
    def __init__(self, placeholder: str = "暂无图片", parent=None) -> None:
        super().__init__(placeholder, parent)
        self._pixmap = QPixmap()
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumSize(90, 140)
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Expanding)
        self.setStyleSheet("QLabel { background: #0f172a; color: #94a3b8; border: 1px solid #e2e8f0; border-radius: 6px; }")
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

    def set_image(self, source: str | Path | QPixmap | None) -> None:
        if source is None:
            self._pixmap = QPixmap()
        elif isinstance(source, QPixmap):
            self._pixmap = QPixmap(source)
        else:
            self._pixmap = QPixmap(str(source))
        self._rescale()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._rescale()

    def _rescale(self) -> None:
        if self._pixmap.isNull():
            self.setText("暂无图片或文件不存在")
            return
        scaled = self._pixmap.scaled(self.size() - self.contentsMargins().topLeft() - self.contentsMargins().bottomRight() if False else self.contentsRect().size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self.setText("")
        self.setPixmap(scaled)


def open_in_explorer(path: str | Path) -> None:
    p = Path(path)
    target = p if p.exists() else p.parent
    if os.name == "nt" and target.exists():
        if target.is_file():
            import subprocess
            subprocess.Popen(["explorer", "/select,", str(target)])
        else:
            os.startfile(str(target))  # type: ignore[attr-defined]
    else:
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(target)))


class LogPanel(QWidget):
    FILTERS = [
        ("全部", "all"), ("系统", "system"), ("训练", "train"), ("ONNX", "onnx"),
        ("NPU", "npu"), ("VNPU", "vnpu"), ("数据集", "dataset"), ("预标注", "prelabel"), ("环境", "env"),
    ]

    def __init__(self, title: str = "实时日志", parent=None) -> None:
        super().__init__(parent)
        self.entries = deque(maxlen=6000)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(6)

        card = Card(title)
        bar = QHBoxLayout()
        self.filter_combo = QComboBox()
        for label, key in self.FILTERS:
            self.filter_combo.addItem(label, key)
        self.filter_combo.setMinimumWidth(64)
        self.filter_combo.currentIndexChanged.connect(self.reload_view)
        self.search = QLineEdit()
        self.search.setPlaceholderText("筛选关键字...")
        self.search.setMaximumWidth(200)
        self.search.setMinimumWidth(70)
        self.search.textChanged.connect(self.reload_view)
        self.auto_scroll = QCheckBox("自动滚动")
        self.auto_scroll.setChecked(True)
        clear_btn = QPushButton("清空视图")
        clear_btn.clicked.connect(self.clear_view)
        export_btn = QPushButton("导出显示日志")
        export_btn.clicked.connect(self.export_logs)
        self.count_label = QLabel("0 条")
        self.count_label.setObjectName("SubTitle")
        self.count_label.setMinimumWidth(0)
        bar.addWidget(self.filter_combo)
        bar.addWidget(self.search)
        bar.addWidget(self.auto_scroll)
        bar.addWidget(self.count_label)
        bar.addStretch(1)
        bar.addWidget(clear_btn)
        bar.addWidget(export_btn)
        card.body.addLayout(bar)

        self.text = QTextEdit()
        self.text.setReadOnly(True)
        self.text.document().setMaximumBlockCount(4000)
        self.text.setFont(QFont("Consolas", 9))
        self.text.setStyleSheet("QTextEdit { background: #0f172a; color: #dbe5f3; border: 1px solid #1e293b; border-radius: 8px; padding: 6px; }")
        self.text.setMinimumHeight(210)
        self.text.setMinimumWidth(0)
        self.text.setLineWrapMode(QTextEdit.WidgetWidth)
        self.text.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        card.body.addWidget(self.text)
        lay.addWidget(card)

    def append_log(self, source: str, message: str, timestamp: str | None = None) -> None:
        ts = timestamp or datetime.now().strftime("%H:%M:%S")
        lines = str(message).replace("\r", "\n").split("\n")
        current_filter = self.filter_combo.currentData()
        query = self.search.text().strip().lower()
        any_added = False
        for line in lines:
            clean = ANSI_RE.sub("", line).rstrip()
            if not clean.strip():
                continue
            self.entries.append((ts, source, clean))
            if self._matches(ts, source, clean, current_filter, query):
                self.text.append(self._html_line(ts, source, clean))
                any_added = True
        self.count_label.setText(f"{len(self.entries)} 条")
        if any_added and self.auto_scroll.isChecked():
            sb = self.text.verticalScrollBar()
            sb.setValue(sb.maximum())

    def _matches(self, ts: str, source: str, line: str, current_filter: str, query: str) -> bool:
        if current_filter not in ("all", source):
            return False
        if query and query not in line.lower() and query not in source.lower():
            return False
        return True

    def _html_line(self, ts: str, source: str, line: str) -> str:
        color = SOURCE_COLORS.get(source, "#cbd5e1")
        style = ""
        low = line.lower()
        if any(k in low for k in ("error", "failed", "失败", "traceback", "错误")):
            style = "color:#f87171;"
        elif any(k in low for k in ("warn", "警告", "注意")):
            style = "color:#fbbf24;"
        return (
            f'<div style="margin:0; {style}">'
            f'<span style="color:#64748b">{html.escape(ts)}</span> '
            f'<span style="color:{color}; font-weight:bold">[{html.escape(source)}]</span> '
            f'{html.escape(line)}</div>'
        )

    def reload_view(self) -> None:
        self.text.clear()
        current_filter = self.filter_combo.currentData()
        query = self.search.text().strip().lower()
        shown = 0
        for ts, source, line in list(self.entries)[-3500:]:
            if self._matches(ts, source, line, current_filter, query):
                self.text.append(self._html_line(ts, source, line))
                shown += 1
        self.count_label.setText(f"显示 {shown} / 共 {len(self.entries)} 条")

    def clear_view(self) -> None:
        self.entries.clear()
        self.text.clear()
        self.count_label.setText("0 条")

    def export_logs(self) -> None:
        default = str(Path.cwd() / "logs_export.txt")
        path, _ = QFileDialog.getSaveFileName(self, "导出日志", default, "日志文件 (*.txt *.log);;所有文件 (*)")
        if not path:
            return
        current_filter = self.filter_combo.currentData()
        query = self.search.text().strip().lower()
        lines = [f"{ts} [{src}] {line}" for ts, src, line in self.entries if self._matches(ts, src, line, current_filter, query)]
        Path(path).write_text("\n".join(lines), encoding="utf-8")
        QMessageBox.information(self, "导出完成", f"已导出 {len(lines)} 行日志到：\n{path}")
