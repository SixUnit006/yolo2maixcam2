from __future__ import annotations

import copy
import os
import re
import shutil
import subprocess
import threading
from datetime import datetime
from pathlib import Path

from PySide6.QtCore import QEvent, QRectF, QSettings, QSize, QThread, QTimer, Qt, Signal
from PySide6.QtGui import QFont, QImageReader, QIcon, QKeySequence, QPixmap, QShortcut, QUndoCommand, QUndoStack
from PySide6.QtWidgets import (
    QAbstractItemView, QComboBox, QDialog, QFileDialog, QFormLayout, QGridLayout,
    QHBoxLayout, QHeaderView, QInputDialog, QLabel, QLineEdit, QListWidget, QListWidgetItem,
    QMessageBox, QProgressBar, QProgressDialog, QPushButton, QRadioButton, QScrollArea,
    QCheckBox, QSizePolicy, QSplitter, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)

from gui.stepper import StepDoubleSpinBox as QDoubleSpinBox, StepSpinBox as QSpinBox
from core.annotation_pool import AnnotationPool
from core.dataset import load_data_yaml, normalize_class_names
from core.dataset_builder import build_dataset_snapshot
from gui.annotation_canvas import AnnotationCanvas
from gui.dialogs import DatasetBuildDialog, PrelabelDialog
from gui.image_utils import DEFAULT_COLORS, load_oriented_pixmap, render_preview_pixmap
from gui.pages_common import page_header
from gui.widgets import Badge, Card, open_in_explorer
from gui.workers import register_thread

STATUS_TEXT = {"unlabeled": "未标注", "annotated": "已标注", "negative": "负样本", "ai_pending": "AI待确认"}


class SnapshotCommand(QUndoCommand):
    def __init__(self, page: "LabelPage", before: dict, after: dict, sel_before: int, sel_after: int, text: str = "修改标注") -> None:
        super().__init__(text)
        self.page = page
        self.before = before
        self.after = after
        self.sel_before = sel_before
        self.sel_after = sel_after

    def undo(self) -> None:
        self.page.apply_snapshot(self.before, self.sel_before, from_undo=True)

    def redo(self) -> None:
        self.page.apply_snapshot(self.after, self.sel_after, from_undo=True)


class ImportWorker(QThread):
    progress = Signal(int, int, str)
    done = Signal(object)
    failed = Signal(str)

    def __init__(self, pool: AnnotationPool, source: str, parent=None) -> None:
        super().__init__(parent)
        register_thread(self)
        self.pool = pool
        self.source = source
        self.cancel_event = threading.Event()

    def run(self) -> None:
        try:
            res = self.pool.import_images(
                self.source,
                progress_cb=lambda d, t, name: self.progress.emit(d, t, name),
                cancel_check=self.cancel_event.is_set,
            )
            self.done.emit(res)
        except Exception as exc:
            self.failed.emit(str(exc))


class LabelPage(QWidget):
    requestPrelabel = Signal(object)
    cancelPrelabelRequested = Signal()
    datasetSnapshotCreated = Signal(str)
    logMessage = Signal(str, str)

    def __init__(self, work_dir: str | Path, parent=None) -> None:
        super().__init__(parent)
        self.work_dir = Path(work_dir).resolve()
        self.pool: AnnotationPool | None = None
        self.current_filename: str | None = None
        self.current_boxes: list[dict] = []
        self._negative = False
        self._selected_uid = -1
        self._complex_mode = False
        self._uid_seq = 1
        self._next_uid = 1
        self._loading_pool = False
        self._suppress_table = False
        self._syncing_props = False
        self._drag_before_state: dict | None = None
        self._drag_sel_before = -1
        self._dirty = False
        self._item_meta_cache: dict[str, dict] = {}
        self._pix_cache: dict[str, QPixmap] = {}
        self._import_worker: ImportWorker | None = None
        self._progress_dialog: QProgressDialog | None = None

        self.undo_stack = QUndoStack(self)
        self.save_timer = QTimer(self)
        self.save_timer.setSingleShot(True)
        self.save_timer.setInterval(500)
        self.save_timer.timeout.connect(self.save_current)

        self._build_ui()
        self._setup_shortcuts()
        self.canvas.installEventFilter(self)
        self.canvas.viewport().installEventFilter(self)

    def _build_ui(self) -> None:
        lay = QVBoxLayout(self)
        lay.setContentsMargins(18, 14, 18, 16)
        lay.setSpacing(10)

        header, hrow = page_header("图片标注工作台", "原生 YOLO 检测框编辑器 · 标签直接存为 YOLO txt · AI 建议单独存放，采纳后才写入正式标签")
        self.import_btn = QPushButton("导入图片目录")
        self.import_btn.clicked.connect(self.import_images_dialog)
        self.prelabel_btn = QPushButton("AI 预标注")
        self.prelabel_btn.setProperty("kind", "soft")
        self.prelabel_btn.clicked.connect(self.open_prelabel_dialog)
        self.cancel_prelabel_btn = QPushButton("取消预标注")
        self.cancel_prelabel_btn.setProperty("kind", "danger")
        self.cancel_prelabel_btn.setVisible(False)
        self.cancel_prelabel_btn.clicked.connect(self.cancelPrelabelRequested.emit)
        build_btn = QPushButton("生成训练数据集")
        build_btn.setProperty("kind", "primary")
        build_btn.clicked.connect(self.open_build_dialog)
        for b in (self.import_btn, self.prelabel_btn, self.cancel_prelabel_btn, build_btn):
            hrow.addWidget(b)
        lay.addWidget(header)

        pool_row = QHBoxLayout()
        pool_lbl = QLabel("标注池目录")
        pool_lbl.setObjectName("SubTitle")
        self.pool_dir_edit = QLineEdit(str(self.work_dir / "annotation_pool"))
        choose_pool = QPushButton("切换/打开")
        choose_pool.clicked.connect(self.choose_pool_directory)
        open_pool_btn = QPushButton("打开池目录")
        open_pool_btn.clicked.connect(self.open_pool_dir)
        self.external_btn = QPushButton("外部工具")
        self.external_btn.clicked.connect(self.open_external_tool)
        save_btn = QPushButton("保存 (Ctrl+S)")
        save_btn.clicked.connect(lambda: self.save_current(notify=True))
        pool_row.addWidget(pool_lbl)
        pool_row.addWidget(self.pool_dir_edit, 1)
        pool_row.addWidget(choose_pool)
        pool_row.addWidget(open_pool_btn)
        pool_row.addWidget(self.external_btn)
        pool_row.addWidget(save_btn)
        lay.addLayout(pool_row)

        self.prelabel_progress = QProgressBar()
        self.prelabel_progress.setRange(0, 100)
        self.prelabel_progress.setVisible(False)
        self.prelabel_progress.setMaximumHeight(12)
        lay.addWidget(self.prelabel_progress)

        splitter = QSplitter(Qt.Horizontal)
        splitter.setChildrenCollapsible(False)

        left_card = Card("标注图片池", "按状态筛选")
        left_controls = QVBoxLayout()
        self.pool_search = QLineEdit()
        self.pool_search.setPlaceholderText("搜索文件名...")
        self.pool_search.textChanged.connect(self.apply_pool_filter_visibility)
        self.pool_filter = QComboBox()
        self.pool_filter.setMinimumWidth(0)
        self.pool_filter.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)
        for text, key in [("全部状态", "all"), ("未标注（含 AI 待确认）", "unlabeled"), ("仅已标注", "annotated"), ("仅负样本", "negative"), ("仅含 AI 建议", "ai")]:
            self.pool_filter.addItem(text, key)
        self.pool_filter.currentIndexChanged.connect(self.apply_pool_filter_visibility)
        left_controls.addWidget(self.pool_search, 1)
        left_controls.addWidget(self.pool_filter)
        left_card.body.addLayout(left_controls)
        self.pool_list = QListWidget()
        self.pool_list.setIconSize(QSize(64, 36))
        self.pool_list.setSelectionMode(QAbstractItemView.SingleSelection)
        self.pool_list.setMinimumWidth(0)
        self.pool_list.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.pool_list.currentItemChanged.connect(self._on_pool_current_changed)
        left_card.body.addWidget(self.pool_list, 1)
        self.pool_nav_label = QLabel("0 / 0")
        self.pool_nav_label.setObjectName("SubTitle")
        nav_row = QHBoxLayout()
        prev_btn = QPushButton("← 上一张")
        next_btn = QPushButton("下一张 →")
        prev_btn.clicked.connect(lambda: self.nav_step(-1))
        next_btn.clicked.connect(lambda: self.nav_step(1))
        rescan_btn = QPushButton("重新扫描")
        rescan_btn.clicked.connect(self.rescan_pool)
        nav_row.addWidget(prev_btn)
        nav_row.addWidget(self.pool_nav_label)
        nav_row.addStretch(1)
        nav_row.addWidget(next_btn)
        left_card.body.addLayout(nav_row)
        left_card.body.addWidget(rescan_btn)
        left_card.setMinimumWidth(205)
        left_card.setMaximumWidth(280)

        center_card = Card("标注画布")
        self.canvas = AnnotationCanvas()
        toolbar = QHBoxLayout()
        self.tool_select = QPushButton("选择 V")
        self.tool_draw = QPushButton("画框 B")
        self.tool_pan = QPushButton("平移 H")
        self.tool_draw.setCheckable(True)
        self.tool_select.setCheckable(True)
        self.tool_pan.setCheckable(True)
        self.tool_draw.setChecked(True)
        self.tool_select.clicked.connect(lambda: self.set_tool("select"))
        self.tool_draw.clicked.connect(lambda: self.set_tool("draw"))
        self.tool_pan.clicked.connect(lambda: self.set_tool("pan"))
        self.tool_select.setProperty("kind", "soft")
        zoom_out = QPushButton("−")
        zoom_in = QPushButton("+")
        zoom_fit = QPushButton("适应 (F)")
        zoom_out.setMaximumWidth(34)
        zoom_in.setMaximumWidth(34)
        zoom_out.clicked.connect(lambda: self.canvas.zoom_by(1 / 1.2))
        zoom_in.clicked.connect(lambda: self.canvas.zoom_by(1.2))
        zoom_fit.clicked.connect(self.canvas.fit_to_window)
        self.zoom_label = QLabel("100%")
        self.zoom_label.setMinimumWidth(44)
        self.zoom_label.setAlignment(Qt.AlignCenter)
        self.labels_cb = QCheckBox("显示标签")
        self.labels_cb.setChecked(True)
        self.labels_cb.toggled.connect(lambda v: self.canvas.set_show_labels(v))
        toolbar.addWidget(self.tool_select)
        toolbar.addWidget(self.tool_draw)
        toolbar.addWidget(self.tool_pan)
        toolbar.addSpacing(8)
        toolbar.addWidget(zoom_out)
        toolbar.addWidget(self.zoom_label)
        toolbar.addWidget(zoom_in)
        toolbar.addWidget(zoom_fit)
        toolbar.addStretch(1)
        toolbar.addWidget(self.labels_cb)
        center_card.body.addLayout(toolbar)

        toolbar2 = QHBoxLayout()
        undo_btn = QPushButton("撤销")
        redo_btn = QPushButton("重做")
        undo_btn.setEnabled(False)
        redo_btn.setEnabled(False)
        self.undo_stack.canUndoChanged.connect(undo_btn.setEnabled)
        self.undo_stack.canRedoChanged.connect(redo_btn.setEnabled)
        undo_btn.clicked.connect(self.undo_stack.undo)
        redo_btn.clicked.connect(self.undo_stack.redo)
        del_btn = QPushButton("删除选中")
        del_btn.setProperty("kind", "danger")
        del_btn.clicked.connect(self.delete_selected)
        tip_inline = QLabel("B/V 切换 · Del 删除")
        tip_inline.setObjectName("SubTitle")
        tip_inline.setToolTip("快捷键：B 画框 · V 选择 · Del 删除 · Ctrl+Z 撤销 · 1~9 换类 · ←/→ 切图")
        tip_inline.setMinimumWidth(0)
        tip_inline.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)
        toolbar2.addWidget(undo_btn)
        toolbar2.addWidget(redo_btn)
        toolbar2.addWidget(del_btn)
        toolbar2.addStretch(1)
        toolbar2.addWidget(tip_inline)
        center_card.body.addLayout(toolbar2)

        self.canvas.set_tool("draw")
        self.canvas.boxDrawn.connect(self.on_box_drawn)
        self.canvas.suggestionDoubleClicked.connect(lambda idx: self.accept_ai([int(idx)]))
        self.canvas.selectionChangedId.connect(self.on_canvas_selection)
        self.canvas.boxEditBegin.connect(self.on_box_edit_begin)
        self.canvas.boxGeomLive.connect(self.on_box_geom_live)
        self.canvas.boxEditFinished.connect(self.on_box_edit_finished)
        self.canvas.mouseNormMoved.connect(lambda x, y: self.cursor_label.setText(f"x={x:.3f}  y={y:.3f}"))
        self.canvas.viewScaleChanged.connect(lambda s: self.zoom_label.setText(f"{round(s * 100)}%"))
        center_card.body.addWidget(self.canvas, 1)

        status_row = QHBoxLayout()
        self.image_meta_label = QLabel("尚未选择图片")
        self.image_meta_label.setObjectName("SubTitle")
        self.cursor_label = QLabel("x=0.000 y=0.000")
        self.cursor_label.setObjectName("SubTitle")
        self.autosave_cb = QCheckBox("自动保存")
        self.autosave_cb.setChecked(True)
        self.save_state_label = QLabel("就绪")
        self.save_state_label.setObjectName("SubTitle")
        status_row.addWidget(self.image_meta_label)
        status_row.addStretch(1)
        status_row.addWidget(self.cursor_label)
        status_row.addWidget(self.autosave_cb)
        status_row.addWidget(self.save_state_label)
        center_card.body.addLayout(status_row)
        center_card.setMinimumWidth(360)
        center_card.setMinimumHeight(650)

        right_widget = QWidget()
        right_widget.setMinimumWidth(0)
        right_widget.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        right_lay = QVBoxLayout(right_widget)
        right_lay.setContentsMargins(0, 0, 0, 0)
        right_lay.setSpacing(10)

        self.status_banner = QLabel("请先导入图片目录")
        self.status_banner.setWordWrap(True)
        self.status_banner.setMinimumWidth(0)
        self.status_banner.setStyleSheet("background:#eff6ff;color:#1e40af;padding:8px;border-radius:7px;")
        right_lay.addWidget(self.status_banner)

        box_card = Card("当前图片正式标注")
        self.box_count_badge = Badge("0 框", "neutral")
        box_card.body.addWidget(self.box_count_badge, alignment=Qt.AlignRight)
        self.box_table = QTableWidget(0, 5)
        self.box_table.setHorizontalHeaderLabels(["类别", "cx", "cy", "w", "h"])
        self.box_table.setMinimumWidth(0)
        self.box_table.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.box_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.box_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.box_table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.box_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.box_table.setMaximumHeight(130)
        self.box_table.itemSelectionChanged.connect(self.on_box_table_select)
        box_card.body.addWidget(self.box_table)

        prop_box = QWidget()
        pl = QGridLayout(prop_box)
        pl.setContentsMargins(0, 0, 0, 0)
        pl.addWidget(QLabel("类别"), 0, 0)
        self.sel_class_combo = QComboBox()
        self.sel_class_combo.setMinimumWidth(0)
        self.sel_class_combo.currentIndexChanged.connect(self.on_selected_class_changed)
        pl.addWidget(self.sel_class_combo, 0, 1, 1, 3)
        self.prop_spins = {}
        pl.setColumnMinimumWidth(0, 26)
        pl.setColumnStretch(1, 1)
        for idx, key in enumerate(("cx", "cy", "w", "h")):
            r = 1 + idx
            pl.addWidget(QLabel(key), r, 0)
            sp = QDoubleSpinBox()
            sp.setRange(0.0, 1.0)
            sp.setDecimals(4)
            sp.setSingleStep(0.001)
            sp.setMinimumWidth(112)
            sp.editingFinished.connect(self.apply_props_from_spins)
            pl.addWidget(sp, r, 1)
            self.prop_spins[key] = sp
        box_card.body.addWidget(prop_box)

        grid = QGridLayout()
        for i, (text, fn) in enumerate([
            ("复制上一张框", self.copy_prev_boxes),
            ("标为/取消负样本", self.toggle_negative),
            ("复制选中框", self.duplicate_selected),
            ("下一张未标注", self.goto_next_unlabeled),
            ("清空为未标注", self.clear_to_unlabeled),
        ]):
            b = QPushButton(text)
            b.clicked.connect(fn)
            grid.addWidget(b, i // 2, i % 2)
        box_card.body.addLayout(grid)
        right_lay.addWidget(box_card)

        ai_card = Card("AI 候选建议（未入正式标签）", "采纳后才写入 .txt")
        self.ai_table = QTableWidget(0, 4)
        self.ai_table.setHorizontalHeaderLabels(["类别", "conf", "cx", "cy"])
        self.ai_table.setMinimumWidth(0)
        self.ai_table.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.ai_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.ai_table.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.ai_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.ai_table.setMaximumHeight(135)
        self.ai_table.itemDoubleClicked.connect(self.on_ai_double_click)
        ai_card.body.addWidget(self.ai_table)
        ai_btn_grid = QGridLayout()
        for i, (text, fn) in enumerate([
            ("采纳所选", self.accept_selected_ai),
            ("采纳本图全部", lambda: self.accept_ai(None)),
            ("忽略所选", self.ignore_selected_ai),
            ("清除全部建议", self.clear_all_ai),
        ]):
            b = QPushButton(text)
            if i == 3:
                b.setProperty("kind", "danger")
            b.clicked.connect(fn)
            ai_btn_grid.addWidget(b, i // 2, i % 2)
        ai_card.body.addLayout(ai_btn_grid)
        right_lay.addWidget(ai_card)

        cls_card = Card("类别与新建框默认类")
        self.draw_class_combo = QComboBox()
        self.draw_class_combo.setMinimumWidth(0)
        self.draw_class_combo.currentIndexChanged.connect(self.on_draw_class_changed)
        cls_card.body.addWidget(self.draw_class_combo)
        cls_btn_row = QHBoxLayout()
        for text, fn in [("新增", self.add_class), ("重命名", self.rename_class), ("合并", self.merge_class), ("打开池目录", self.open_pool_dir)]:
            b = QPushButton(text)
            b.clicked.connect(fn)
            cls_btn_row.addWidget(b)
        cls_card.body.addLayout(cls_btn_row)
        right_lay.addWidget(cls_card)
        right_lay.addStretch(1)

        right_scroll = QScrollArea()
        right_scroll.setWidgetResizable(True)
        right_scroll.setWidget(right_widget)
        right_scroll.setMinimumWidth(275)
        right_scroll.setMaximumWidth(340)
        right_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        right_scroll.setFrameShape(QScrollArea.NoFrame)

        splitter.addWidget(left_card)
        splitter.addWidget(center_card)
        splitter.addWidget(right_scroll)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setStretchFactor(2, 0)
        splitter.setSizes([250, 850, 330])
        lay.addWidget(splitter, 1)

    def _setup_shortcuts(self) -> None:
        self.canvas.setFocusPolicy(Qt.StrongFocus)
        self.canvas.viewport().setFocusPolicy(Qt.StrongFocus)
        save_sc = QShortcut(QKeySequence("Ctrl+S"), self)
        save_sc.setContext(Qt.WidgetWithChildrenShortcut)
        save_sc.activated.connect(lambda: self.save_current(notify=True))

    def eventFilter(self, watched, event) -> bool:
        if watched in (self.canvas, self.canvas.viewport()):
            et = event.type()
            if et == QEvent.KeyPress and not event.isAutoRepeat():
                k = event.key()
                if event.key() == Qt.Key_Space:
                    self.canvas.space_held = True
                    self.canvas.viewport().setCursor(Qt.OpenHandCursor)
                    return True
                if event.modifiers() & (Qt.ControlModifier | Qt.MetaModifier):
                    if k == Qt.Key_Z and event.modifiers() & Qt.ShiftModifier:
                        self.undo_stack.redo(); return True
                    if k == Qt.Key_Z:
                        self.undo_stack.undo(); return True
                    if k == Qt.Key_Y:
                        self.undo_stack.redo(); return True
                    return super().eventFilter(watched, event)
                if k == Qt.Key_B:
                    self.set_tool("draw"); return True
                if k == Qt.Key_V:
                    self.set_tool("select"); return True
                if k == Qt.Key_H:
                    self.set_tool("pan"); return True
                if k == Qt.Key_F:
                    self.canvas.fit_to_window(); return True
                if k in (Qt.Key_Delete, Qt.Key_Backspace):
                    self.delete_selected(); return True
                if k == Qt.Key_Left:
                    self.nav_step(-1); return True
                if k == Qt.Key_Right:
                    self.nav_step(1); return True
                digit_map = {getattr(Qt, f"Key_{d}"): d - 1 for d in range(1, 10)}
                if k in digit_map:
                    self.set_class_by_index(digit_map[k]); return True
            elif et == QEvent.KeyRelease and event.key() == Qt.Key_Space and not event.isAutoRepeat():
                self.canvas.space_held = False
                self.canvas.set_tool(self.canvas.mode)
                return True
        return super().eventFilter(watched, event)

    def keyPressEvent(self, event) -> None:
        super().keyPressEvent(event)

    def keyReleaseEvent(self, event) -> None:
        super().keyReleaseEvent(event)

    def default_classes(self) -> list[str]:
        try:
            cfg_page = getattr(self.window(), "config_page", None)
            if cfg_page is not None:
                ds_dir = cfg_page.dataset_edit.text().strip()
                _, _, data = load_data_yaml(ds_dir)
                names = normalize_class_names(data)
                if names:
                    return names
        except Exception:
            pass
        return ["pentagon", "red_star"]

    def ensure_pool(self) -> AnnotationPool:
        root = Path(self.pool_dir_edit.text().strip() or str(self.work_dir / "annotation_pool")).expanduser().resolve()
        if self.pool is not None and self.pool.root == root:
            return self.pool
        self.save_current()
        self.pool = AnnotationPool(root, default_classes=self.default_classes())
        self._pix_cache.clear()
        self.current_filename = None
        self.refresh_pool_list()
        return self.pool

    def on_page_entered(self) -> None:
        pool = self.ensure_pool()
        self._refresh_class_combos()
        if not self._dirty:
            self.refresh_pool_list(keep_current=True)
            _ = pool

    def set_pool_directory(self, path: str | Path, open_now: bool = True) -> None:
        self.pool_dir_edit.setText(str(Path(path)))
        if open_now:
            self.pool = None
            self.ensure_pool()

    def choose_pool_directory(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "选择标注池目录", self.pool_dir_edit.text())
        if d:
            self.set_pool_directory(d, True)

    def rescan_pool(self) -> None:
        pool = self.ensure_pool()
        self.save_current()
        pool.rescan()
        self.refresh_pool_list(keep_current=True)

    def _default_pixmap(self, filename: str, raw_lines: list[str]) -> QIcon:
        try:
            reader = QImageReader(str(self.pool.image_path(filename)))
            reader.setAutoTransform(True)
            size = reader.size()
            if size.isValid():
                ratio = size.width() / max(size.height(), 1)
                target_h = 36
                reader.setScaledSize(QSize(int(target_h * ratio), target_h))
            image = reader.read()
            if not image.isNull():
                return QIcon(QPixmap.fromImage(image))
        except Exception:
            pass
        return QIcon()

    def _compute_display_meta(self, fn: str) -> dict:
        pool = self.ensure_pool()
        labels = pool.read_labels(fn)
        suggestions = pool.get_suggestions(fn)
        status = "negative" if labels["status"] == "negative" else "annotated" if labels["raw_lines"] else "unlabeled"
        display_status = "ai_pending" if suggestions else status
        meta = {
            "filename": fn,
            "display_name": re.sub(r"^[0-9a-f]{10}_", "", fn),
            "status": display_status,
            "base_status": status,
            "box_count": len(labels["boxes"]) if labels["editable"] else len(labels["raw_lines"]),
            "suggestion_count": len(suggestions),
            "group": pool.get_meta(fn).get("group", ""),
            "editable": labels["editable"],
        }
        self._item_meta_cache[fn] = meta
        return meta

    def refresh_pool_list(self, keep_current: bool = True) -> None:
        pool = self.ensure_pool()
        prev_name = self.current_filename if keep_current else None
        items = pool.list_items()
        self._item_meta_cache = {it["filename"]: dict(it, base_status=it["base_status"], status=it["status"]) for it in items}
        self._loading_pool = True
        self.pool_list.blockSignals(True)
        self.pool_list.clear()
        for it in items:
            meta = self._item_meta_cache[it["filename"]]
            status_txt = STATUS_TEXT.get(meta["status"], meta["status"])
            count_txt = "空txt" if meta["base_status"] == "negative" and not meta["suggestion_count"] else f"{meta['box_count']}+{meta['suggestion_count']} AI" if meta["suggestion_count"] else f"{meta['box_count']}框"
            disp = it.get("display_name", it["filename"])
            grp = str(it.get("group", "")).split("/")[-1][:14]
            suffix = f" · {grp}" if grp and grp not in ("根目录", "default") else ""
            lw = QListWidgetItem(f"{disp}\n{status_txt} · {count_txt}{suffix}")
            lw.setToolTip(it["filename"])
            lw.setData(Qt.UserRole, it["filename"])
            lw.setIcon(self._default_pixmap(it["filename"], []))
            self.pool_list.addItem(lw)
        self.pool_list.blockSignals(False)
        self._loading_pool = False
        self.apply_pool_filter_visibility()

        target = prev_name if prev_name in self._item_meta_cache else (items[0]["filename"] if items else None)
        self._select_pool_row_by_name(target, load=True)

    def _select_pool_row_by_name(self, filename: str | None, load: bool) -> None:
        self.pool_list.blockSignals(True)
        chosen_row = -1
        for r in range(self.pool_list.count()):
            it = self.pool_list.item(r)
            if it.data(Qt.UserRole) == filename:
                chosen_row = r
                break
        if chosen_row < 0 and self.pool_list.count() and filename is None:
            chosen_row = 0
            target = self.pool_list.item(0).data(Qt.UserRole)
        else:
            target = filename
        self.pool_list.setCurrentRow(chosen_row)
        self.pool_list.blockSignals(False)
        if load and target:
            self.load_image_item(target)

    def _pool_item_matches(self, meta: dict) -> bool:
        f = self.pool_filter.currentData()
        if f == "unlabeled" and meta["base_status"] != "unlabeled":
            return False
        if f == "annotated" and meta["base_status"] != "annotated":
            return False
        if f == "negative" and meta["base_status"] != "negative":
            return False
        if f == "ai" and meta["suggestion_count"] == 0:
            return False
        q = self.pool_search.text().strip().lower()
        if q and q not in meta["filename"].lower():
            return False
        return True

    def apply_pool_filter_visibility(self) -> None:
        visible = 0
        for r in range(self.pool_list.count()):
            lw = self.pool_list.item(r)
            fn = lw.data(Qt.UserRole)
            meta = self._item_meta_cache.get(fn)
            ok = self._pool_item_matches(meta) if meta else True
            lw.setHidden(not ok)
            if ok:
                visible += 1
        self.pool_nav_label.setText(f"可见 {visible} 张")

    def _update_pool_row_for(self, filename: str) -> None:
        meta = self._compute_display_meta(filename)
        status_txt = STATUS_TEXT.get(meta["status"], meta["status"])
        count_txt = "空txt" if meta["base_status"] == "negative" and not meta["suggestion_count"] else f"{meta['box_count']}+{meta['suggestion_count']} AI" if meta["suggestion_count"] else f"{meta['box_count']}框"
        for r in range(self.pool_list.count()):
            lw = self.pool_list.item(r)
            if lw.data(Qt.UserRole) == filename:
                disp = re.sub(r"^[0-9a-f]{10}_", "", filename)
                grp = str(meta.get("group", "")).split("/")[-1][:14]
                suffix = f" · {grp}" if grp and grp not in ("根目录", "default") else ""
                lw.setText(f"{disp}\n{status_txt} · {count_txt}{suffix}")
                lw.setHidden(not self._pool_item_matches(meta))
                break

    def _on_pool_current_changed(self, current, previous) -> None:
        if self._loading_pool or current is None:
            return
        fn = current.data(Qt.UserRole)
        if fn != self.current_filename:
            self.load_image_item(fn)

    def flush_current(self) -> None:
        if self._dirty:
            self.save_current()

    def load_image_item(self, filename: str) -> None:
        if self.pool is None:
            return
        if self.current_filename and self.current_filename != filename:
            self.flush_current()
        if not self.pool.image_path(filename).is_file():
            return
        self.save_timer.stop()
        self.current_filename = filename
        labels = self.pool.read_labels(filename)
        self._negative = labels["status"] == "negative"
        self._complex_mode = not labels["editable"]
        self.current_boxes = []
        for b in labels["boxes"]:
            self.current_boxes.append({"uid": self._next_uid, **b})
            self._next_uid += 1
        self._selected_uid = self.current_boxes[0]["uid"] if self.current_boxes else -1
        self.undo_stack.clear()
        self._dirty = False

        if filename not in self._pix_cache:
            pix = load_oriented_pixmap(self.pool.image_path(filename))
            self._pix_cache[filename] = pix
            if len(self._pix_cache) > 12:
                self._pix_cache.pop(next(iter(self._pix_cache)))
        pix = self._pix_cache[filename]
        self.canvas.set_editable(not self._complex_mode)
        self.canvas.set_image(pix)
        self.canvas.set_tool(self.canvas.mode)
        disp_name = re.sub(r"^[0-9a-f]{10}_", "", filename)
        self.image_meta_label.setText(f"{pix.width()} × {pix.height()} 像素 · {disp_name}")
        self._render_boxes_and_panels(mark_dirty=False)
        self._update_row_text_in_place(filename)
        self.save_state_label.setText("已载入")
        self.save_state_label.setStyleSheet("color:#16a34a;")
        self._update_banner(labels)

    def _update_row_text_in_place(self, filename: str) -> None:
        self._select_pool_row_by_name(filename, load=False)

    def _update_banner(self, labels: dict | None = None) -> None:
        if self.current_filename is None:
            self.status_banner.setText("当前图片池为空：点击上方「导入图片目录」，或直接把图片放入标注池 images/ 后点重新扫描。")
            return
        if self._complex_mode:
            self.status_banner.setText("此图包含分割/姿态等非 5 列外部标签，内置画布已锁定保护原格式。请用「外部工具」编辑，或在「数据集与校准」预览/导出。")
            self.status_banner.setStyleSheet("background:#fffbeb;color:#92400e;padding:8px;border-radius:7px;")
            return
        labels = labels or self.pool.read_labels(self.current_filename)
        sug = len(self.pool.get_suggestions(self.current_filename))
        disp_current = re.sub(r"^[0-9a-f]{10}_", "", self.current_filename)
        parts = [f"文件：{disp_current}", f"正式框 {len(self.current_boxes)} 个"]
        if self._negative:
            parts.append("已确认为负样本（导出空 txt）")
        if sug:
            parts.append(f"{sug} 个 AI 候选待复核")
        self.status_banner.setText("\n".join(parts))
        self.status_banner.setStyleSheet("background:#eff6ff;color:#1e40af;padding:8px;border-radius:7px;" if not sug else "background:#f5f3ff;color:#6d28d9;padding:8px;border-radius:7px;")

    def _snapshot(self) -> dict:
        sugs = self.pool.get_suggestions(self.current_filename) if self.pool and self.current_filename else []
        return {"boxes": copy.deepcopy(self.current_boxes), "negative": self._negative, "suggestions": copy.deepcopy(sugs)}

    def apply_snapshot(self, state: dict, selected_uid: int, from_undo: bool = True) -> None:
        if self.pool is None or self.current_filename is None:
            return
        if state.get("suggestions") != self.pool.get_suggestions(self.current_filename):
            self.pool.set_suggestions(self.current_filename, state.get("suggestions", []))
        self.current_boxes = copy.deepcopy(state["boxes"])
        self._negative = bool(state.get("negative", False))
        self._selected_uid = selected_uid
        self._render_boxes_and_panels(mark_dirty=True)

    def _refresh_canvas_boxes(self) -> None:
        W, H = self.canvas.image_w, self.canvas.image_h
        items = []
        for b in self.current_boxes:
            r = QRectF((b["cx"] - b["w"] / 2) * W, (b["cy"] - b["h"] / 2) * H, b["w"] * W, b["h"] * H)
            items.append((b["uid"], int(b["cls"]), r))
        self.canvas.set_boxes(items, DEFAULT_COLORS, self.pool.classes if self.pool else [], self._selected_uid)
        sugs = self.pool.get_suggestions(self.current_filename) if self.pool and self.current_filename else []
        self.canvas.set_suggestions(sugs, self.pool.classes if self.pool else [])

    def _render_boxes_and_panels(self, mark_dirty: bool = True) -> None:
        self._refresh_canvas_boxes()
        self._refresh_box_table()
        self._refresh_ai_table()
        self._refresh_class_combos()
        self._sync_props()
        self._update_banner()
        if mark_dirty:
            self._mark_dirty()

    def _refresh_box_table(self) -> None:
        self._suppress_table = True
        self.box_table.setRowCount(0)
        names = self.pool.classes if self.pool else []
        selected_row = -1
        for i, b in enumerate(self.current_boxes):
            r = self.box_table.rowCount()
            self.box_table.insertRow(r)
            cls = int(b["cls"])
            cname = names[cls] if 0 <= cls < len(names) else str(cls)
            vals = [cname, f"{b['cx']:.4f}", f"{b['cy']:.4f}", f"{b['w']:.4f}", f"{b['h']:.4f}"]
            for c, v in enumerate(vals):
                item = QTableWidgetItem(v)
                if c == 0:
                    item.setData(Qt.UserRole, b["uid"])
                self.box_table.setItem(r, c, item)
            if b["uid"] == self._selected_uid:
                selected_row = r
        self.box_table.setCurrentCell(selected_row, 0 if selected_row >= 0 else -1)
        self._suppress_table = False
        self.box_count_badge.set_status("负样本" if self._negative else f"{len(self.current_boxes)} 框", "warning" if self._negative else "info")

    def _refresh_ai_table(self) -> None:
        sugs = self.pool.get_suggestions(self.current_filename) if self.pool and self.current_filename else []
        names = self.pool.classes if self.pool else []
        self.ai_table.setRowCount(0)
        for i, s in enumerate(sugs):
            r = self.ai_table.rowCount()
            self.ai_table.insertRow(r)
            cls = int(s["cls"])
            vals = [f"{cls}: {names[cls] if 0 <= cls < len(names) else cls}", f"{float(s.get('conf', 0)):.3f}", f"{float(s['cx']):.3f}", f"{float(s['cy']):.3f}"]
            for c, v in enumerate(vals):
                item = QTableWidgetItem(v)
                if c == 0:
                    item.setData(Qt.UserRole, i)
                self.ai_table.setItem(r, c, item)

    def _refresh_class_combos(self) -> None:
        if self.pool is None:
            return
        names = self.pool.classes
        prev_draw = self.draw_class_combo.currentData()
        self.draw_class_combo.blockSignals(True)
        self.draw_class_combo.clear()
        for i, n in enumerate(names):
            self.draw_class_combo.addItem(f"{i}: {n}", i)
        idx = self.draw_class_combo.findData(prev_draw)
        self.draw_class_combo.setCurrentIndex(idx if idx >= 0 else (0 if names else -1))
        self.draw_class_combo.blockSignals(False)

        prev_sel = self.sel_class_combo.currentData()
        self.sel_class_combo.blockSignals(True)
        self.sel_class_combo.clear()
        for i, n in enumerate(names):
            self.sel_class_combo.addItem(f"{n} (id={i})", i)
        self.sel_class_combo.blockSignals(False)
        _ = prev_sel

    def _sync_props(self) -> None:
        self._syncing_props = True
        b = self._selected_box()
        for sp in self.prop_spins.values():
            sp.setEnabled(b is not None and not self._complex_mode)
        self.sel_class_combo.setEnabled(b is not None and not self._complex_mode)
        if b:
            self.sel_class_combo.setCurrentIndex(max(0, self.sel_class_combo.findData(int(b["cls"]))))
            for k in ("cx", "cy", "w", "h"):
                self.prop_spins[k].setValue(float(b[k]))
        self._syncing_props = False

    def _selected_box(self) -> dict | None:
        return next((b for b in self.current_boxes if b["uid"] == self._selected_uid), None)

    def _mark_dirty(self) -> None:
        self._dirty = True
        self.save_state_label.setText("未保存更改...")
        self.save_state_label.setStyleSheet("color:#d97706;")
        if self.autosave_cb.isChecked():
            self.save_timer.start()

    def save_current(self, notify: bool = False) -> None:
        self.save_timer.stop()
        if self.pool is None or self.current_filename is None or self._complex_mode:
            return
        try:
            self.pool.save_boxes(self.current_filename, self.current_boxes, negative=self._negative)
            self._dirty = False
            now = datetime.now().strftime("%H:%M:%S")
            self.save_state_label.setText(f"已保存 {now}")
            self.save_state_label.setStyleSheet("color:#16a34a;")
            self._update_pool_row_for(self.current_filename)
            self._update_banner()
            if notify:
                QMessageBox.information(self, "保存完成", f"已写入 YOLO 标签文件：\n{self.pool.label_path(self.current_filename)}")
        except Exception as exc:
            self.save_state_label.setText("保存失败")
            QMessageBox.warning(self, "标签保存失败", str(exc))

    def set_tool(self, tool: str) -> None:
        self.tool_select.blockSignals(True)
        self.tool_draw.blockSignals(True)
        self.tool_pan.blockSignals(True)
        self.tool_select.setChecked(tool == "select")
        self.tool_draw.setChecked(tool == "draw")
        self.tool_pan.setChecked(tool == "pan")
        self.tool_select.blockSignals(False)
        self.tool_draw.blockSignals(False)
        self.tool_pan.blockSignals(False)
        for b in (self.tool_select, self.tool_draw, self.tool_pan):
            b.setProperty("kind", "soft" if b.isChecked() else "")
            b.style().unpolish(b)
            b.style().polish(b)
        self.canvas.set_tool(tool)

    def on_box_drawn(self, rect: QRectF) -> None:
        if self._complex_mode or self.pool is None or self.current_filename is None:
            return
        W, H = self.canvas.image_w, self.canvas.image_h
        before = self._snapshot()
        cls = self.draw_class_combo.currentData()
        if cls is None:
            cls = 0
        uid = self._next_uid
        self._next_uid += 1
        b = {"uid": uid, "cls": int(cls), "cx": (rect.left() + rect.width() / 2) / W, "cy": (rect.top() + rect.height() / 2) / H, "w": rect.width() / W, "h": rect.height() / H}
        after_boxes = copy.deepcopy(self.current_boxes) + [b]
        after = dict(before, boxes=after_boxes, negative=False)
        self.undo_stack.push(SnapshotCommand(self, before, after, self._selected_uid, uid, "绘制边界框"))

    def on_box_edit_begin(self, uid: int) -> None:
        self._drag_before_state = self._snapshot()
        self._drag_sel_before = self._selected_uid

    def on_box_geom_live(self, payload) -> None:
        uid, rect = payload
        W, H = self.canvas.image_w, self.canvas.image_h
        b = next((x for x in self.current_boxes if x["uid"] == uid), None)
        if not b:
            return
        b["cx"] = (rect.left() + rect.width() / 2) / W
        b["cy"] = (rect.top() + rect.height() / 2) / H
        b["w"] = rect.width() / W
        b["h"] = rect.height() / H
        self._negative = False
        self._sync_props()
        self._mark_dirty()

    def on_box_edit_finished(self, payload) -> None:
        uid, _before_r, _after_r = payload
        after = self._snapshot()
        before = self._drag_before_state or after
        self.undo_stack.push(SnapshotCommand(self, before, after, self._drag_sel_before, uid, "调整边界框"))
        self._drag_before_state = None

    def on_canvas_selection(self, uid: int) -> None:
        self._selected_uid = uid
        self._suppress_table = True
        for r in range(self.box_table.rowCount()):
            item = self.box_table.item(r, 0)
            if item and item.data(Qt.UserRole) == uid:
                self.box_table.setCurrentCell(r, 0)
                break
        self._suppress_table = False
        self._sync_props()

    def on_box_table_select(self) -> None:
        if self._suppress_table or not self.box_table.selectedItems():
            return
        item = self.box_table.item(self.box_table.currentRow(), 0)
        if item:
            uid = item.data(Qt.UserRole)
            self._selected_uid = uid
            self.canvas.select_box(uid)
            self._sync_props()

    def on_selected_class_changed(self, index: int) -> None:
        if self._syncing_props or self._complex_mode:
            return
        b = self._selected_box()
        cls = self.sel_class_combo.itemData(index)
        if b and cls is not None and int(b["cls"]) != int(cls):
            before = self._snapshot()
            after_boxes = copy.deepcopy(self.current_boxes)
            for x in after_boxes:
                if x["uid"] == b["uid"]:
                    x["cls"] = int(cls)
            after = dict(before, boxes=after_boxes)
            self.undo_stack.push(SnapshotCommand(self, before, after, self._selected_uid, self._selected_uid, "修改框类别"))

    def apply_props_from_spins(self) -> None:
        if self._syncing_props or self._complex_mode:
            return
        b = self._selected_box()
        if not b:
            return
        vals = {k: self.prop_spins[k].value() for k in ("cx", "cy", "w", "h")}
        vals["w"] = max(0.0005, min(1.0, vals["w"]))
        vals["h"] = max(0.0005, min(1.0, vals["h"]))
        vals["cx"] = min(max(vals["cx"], vals["w"] / 2), 1 - vals["w"] / 2)
        vals["cy"] = min(max(vals["cy"], vals["h"] / 2), 1 - vals["h"] / 2)
        if all(abs(vals[k] - float(b[k])) < 1e-7 for k in vals):
            return
        before = self._snapshot()
        after_boxes = copy.deepcopy(self.current_boxes)
        for x in after_boxes:
            if x["uid"] == b["uid"]:
                x.update(vals)
        after = dict(before, boxes=after_boxes, negative=False)
        self.undo_stack.push(SnapshotCommand(self, before, after, self._selected_uid, self._selected_uid, "数值修改坐标"))

    def set_class_by_index(self, cls_id: int) -> None:
        if self.pool is None or not (0 <= cls_id < len(self.pool.classes)):
            return
        b = self._selected_box()
        if b and not self._complex_mode:
            before = self._snapshot()
            after_boxes = copy.deepcopy(self.current_boxes)
            for x in after_boxes:
                if x["uid"] == b["uid"]:
                    x["cls"] = cls_id
            after = dict(before, boxes=after_boxes)
            self.undo_stack.push(SnapshotCommand(self, before, after, self._selected_uid, self._selected_uid, "快捷键换类别"))
        self.draw_class_combo.setCurrentIndex(self.draw_class_combo.findData(cls_id))

    def on_draw_class_changed(self, index: int) -> None:
        _ = index

    def delete_selected(self) -> None:
        b = self._selected_box()
        if b is None or self._complex_mode:
            return
        before = self._snapshot()
        after_boxes = [x for x in copy.deepcopy(self.current_boxes) if x["uid"] != b["uid"]]
        after = dict(before, boxes=after_boxes, negative=False)
        self.undo_stack.push(SnapshotCommand(self, before, after, self._selected_uid, after_boxes[0]["uid"] if after_boxes else -1, "删除边界框"))

    def duplicate_selected(self) -> None:
        b = self._selected_box()
        if b is None or self._complex_mode:
            return
        before = self._snapshot()
        nb = dict(b, uid=self._next_uid, cx=min(1 - b["w"] / 2, b["cx"] + 0.02))
        self._next_uid += 1
        after_boxes = copy.deepcopy(self.current_boxes) + [nb]
        after = dict(before, boxes=after_boxes, negative=False)
        self.undo_stack.push(SnapshotCommand(self, before, after, self._selected_uid, nb["uid"], "复制边界框"))

    def copy_prev_boxes(self) -> None:
        if self.pool is None or self.current_filename is None or self._complex_mode:
            return
        items = self.pool.list_items()
        names = [it["filename"] for it in items]
        if len(names) < 2 or self.current_filename not in names:
            return
        pos = names.index(self.current_filename)
        prev_fn = names[(pos - 1) % len(names)]
        labels = self.pool.read_labels(prev_fn)
        if not labels["boxes"] or not labels["editable"]:
            QMessageBox.information(self, "无法复制", f"上一张 {prev_fn} 没有可复制的检测框。")
            return
        before = self._snapshot()
        boxes = []
        for b in labels["boxes"]:
            boxes.append({"uid": self._next_uid, **b})
            self._next_uid += 1
        after = dict(before, boxes=boxes, negative=False)
        self.undo_stack.push(SnapshotCommand(self, before, after, self._selected_uid, boxes[0]["uid"], "复制上一张框"))

    def toggle_negative(self) -> None:
        if self._complex_mode:
            return
        before = self._snapshot()
        neg = not self._negative
        after = dict(before, boxes=[] if neg else before["boxes"], negative=neg)
        self.undo_stack.push(SnapshotCommand(self, before, after, self._selected_uid, -1 if neg else self._selected_uid, "切换负样本状态"))

    def clear_to_unlabeled(self) -> None:
        if self._complex_mode:
            return
        before = self._snapshot()
        after = dict(before, boxes=[], negative=False)
        self.undo_stack.push(SnapshotCommand(self, before, after, self._selected_uid, -1, "清空为未标注"))

    def visible_pool_filenames(self) -> list[str]:
        names = []
        for r in range(self.pool_list.count()):
            it = self.pool_list.item(r)
            if not it.isHidden():
                names.append(it.data(Qt.UserRole))
        return names

    def nav_step(self, delta: int) -> None:
        names = self.visible_pool_filenames()
        if not names:
            return
        pos = names.index(self.current_filename) if self.current_filename in names else 0
        target = names[max(0, min(len(names) - 1, pos + delta))]
        self.load_image_item(target)
        self._select_pool_row_by_name(target, load=False)

    def goto_next_unlabeled(self) -> None:
        if self.pool is None:
            return
        pool_items = self.pool.list_items()
        names = [it["filename"] for it in pool_items]
        if not names:
            return
        start = names.index(self.current_filename) if self.current_filename in names else -1
        for step in range(1, len(names) + 1):
            fn = names[(start + step) % len(names)]
            st = self.pool.read_labels(fn)["status"]
            if st == "unlabeled":
                self.load_image_item(fn)
                self._select_pool_row_by_name(fn, load=False)
                return
        QMessageBox.information(self, "标注完成", "当前标注池内没有剩余的未标注图片。")

    def _selected_ai_indices(self) -> list[int]:
        rows = sorted({i.row() for i in self.ai_table.selectedIndexes()})
        out = []
        for r in rows:
            it = self.ai_table.item(r, 0)
            if it:
                out.append(int(it.data(Qt.UserRole)))
        return out

    def accept_ai(self, indices: list[int] | None) -> None:
        if self.pool is None or self.current_filename is None:
            return
        try:
            before = self._snapshot()
            self.save_current()
            self.pool.accept_suggestions(self.current_filename, indices)
            labels = self.pool.read_labels(self.current_filename)
            after_boxes = []
            for b in labels["boxes"]:
                old_match = next((x for x in self.current_boxes if abs(x["cx"] - b["cx"]) < 1e-6 and abs(x["cy"] - b["cy"]) < 1e-6), None)
                uid = old_match["uid"] if old_match else self._next_uid
                if not old_match:
                    self._next_uid += 1
                after_boxes.append({"uid": uid, **b})
            after = {"boxes": after_boxes, "negative": False, "suggestions": self.pool.get_suggestions(self.current_filename)}
            self.undo_stack.push(SnapshotCommand(self, before, after, self._selected_uid, self._selected_uid, "采纳 AI 建议"))
            if indices is None:
                QMessageBox.information(self, "采纳完成", "已把不重复的 AI 建议合并到当前图正式标签（与已有框 IoU≥0.85 的重复项已自动跳过）。")
        except Exception as exc:
            QMessageBox.warning(self, "采纳失败", str(exc))

    def accept_selected_ai(self) -> None:
        idx = self._selected_ai_indices()
        if not idx:
            QMessageBox.information(self, "未选择", "请先在 AI 建议表中选中一行。")
            return
        self.accept_ai(idx)

    def ignore_selected_ai(self) -> None:
        idx = self._selected_ai_indices()
        if not idx or self.pool is None or self.current_filename is None:
            return
        before = self._snapshot()
        self.pool.clear_suggestions(self.current_filename, idx)
        after = self._snapshot()
        self.undo_stack.push(SnapshotCommand(self, before, after, self._selected_uid, self._selected_uid, "忽略 AI 建议"))

    def clear_all_ai(self) -> None:
        if self.pool is None:
            return
        ret = QMessageBox.question(self, "清除全部 AI 建议", "确定清除整个标注池内所有未采纳的 AI 建议吗？已写入正式 .txt 的人工标签不受影响。")
        if ret != QMessageBox.Yes:
            return
        self.save_current()
        self.pool.clear_suggestions(None)
        if self.current_filename:
            self.load_image_item(self.current_filename)
        self.refresh_pool_list(keep_current=True)

    def on_ai_double_click(self, item) -> None:
        idx = self.ai_table.item(item.row(), 0).data(Qt.UserRole)
        self.accept_ai([int(idx)])

    def add_class(self) -> None:
        if self.pool is None:
            return
        name, ok = QInputDialog.getText(self, "新增类别", "类别名称（不能包含逗号）：")
        if ok and name.strip():
            try:
                self.pool.add_class(name)
                self._refresh_class_combos()
                self._update_banner()
            except Exception as exc:
                QMessageBox.warning(self, "新增失败", str(exc))

    def rename_class(self) -> None:
        if self.pool is None:
            return
        names = self.pool.classes
        cur, ok = QInputDialog.getItem(self, "选择要重命名的类别", "类别：", names, 0, False)
        if not ok:
            return
        idx = names.index(cur)
        new_name, ok = QInputDialog.getText(self, "重命名类别", "新名称（所有标签中的类别 ID 不变）：", text=cur)
        if ok and new_name.strip():
            try:
                self.pool.rename_class(idx, new_name)
                self._refresh_class_combos()
                self._refresh_box_table()
            except Exception as exc:
                QMessageBox.warning(self, "重命名失败", str(exc))

    def merge_class(self) -> None:
        if self.pool is None:
            return
        names = self.pool.classes
        if len(names) < 2:
            return
        src, ok = QInputDialog.getItem(self, "合并类别 - 来源", "要把哪个类别合并掉？（原类别将从列表移除并重映射 ID）", names, 0, False)
        if not ok:
            return
        dst_choices = [n for n in names if n != src]
        dst, ok = QInputDialog.getItem(self, "合并类别 - 目标", f"把「{src}」合并到哪个类别？", dst_choices, 0, False)
        if not ok:
            return
        ret = QMessageBox.question(self, "确认合并类别", f"将把「{src}」合并到「{dst}」。\n\n合并前会自动备份所有标签 txt 到标注池 backups/。确定继续？")
        if ret == QMessageBox.Yes:
            try:
                changed = self.pool.merge_class(names.index(src), names.index(dst))
                if self.current_filename:
                    self.load_image_item(self.current_filename)
                self.refresh_pool_list(keep_current=True)
                QMessageBox.information(self, "合并完成", f"合并完成，修改了 {changed} 个标签文件；原标签已备份。")
            except Exception as exc:
                QMessageBox.warning(self, "合并失败", str(exc))

    def import_images_dialog(self) -> None:
        pool = self.ensure_pool()
        src = QFileDialog.getExistingDirectory(self, "选择要导入的原图目录（支持 YOLO images/labels 结构自动带标签）", str(self.work_dir))
        if not src:
            return
        self.import_btn.setEnabled(False)
        worker = ImportWorker(pool, src, self)
        self._import_worker = worker
        dlg = QProgressDialog("正在导入图片...", "取消", 0, 100, self)
        dlg.setWindowTitle("导入标注池")
        dlg.setWindowModality(Qt.WindowModal)
        dlg.setMinimumDuration(0)
        dlg.setAutoClose(False)
        dlg.setAutoReset(False)
        self._progress_dialog = dlg
        worker.progress.connect(lambda d, t, name: (dlg.setValue(int(d * 100 / max(t, 1))), dlg.setLabelText(f"{d}/{t}  {name}")))
        dlg.canceled.connect(worker.cancel_event.set)
        worker.done.connect(self.on_import_done)
        worker.failed.connect(self.on_import_failed)
        worker.start()

    def _close_import_dialog(self) -> None:
        self.import_btn.setEnabled(True)
        if self._progress_dialog is not None:
            self._progress_dialog.reset()
            self._progress_dialog.close()
            self._progress_dialog.deleteLater()
            self._progress_dialog = None
        if self._import_worker is not None:
            self._import_worker.deleteLater()
            self._import_worker = None

    def on_import_done(self, result: dict) -> None:
        self._close_import_dialog()
        self.refresh_pool_list(keep_current=True)
        QMessageBox.information(
            self, "导入完成",
            f"扫描图片：{result['total']} 张\n新导入：{result['imported']} 张\n已存在跳过：{result['existing']} 张\n"
            f"自动带入标签：{result['labels_copied']} 个\n非检测框格式（已锁定保护）：{result['complex_labels']} 个\n"
            + ("（用户取消了剩余部分，已导入的图片已保存）" if result["cancelled"] else ""),
        )

    def on_import_failed(self, error: str) -> None:
        self._close_import_dialog()
        QMessageBox.critical(self, "导入失败", error)

    def open_prelabel_dialog(self) -> None:
        pool = self.ensure_pool()
        win = self.window()
        torch_summary = getattr(win, "torch_summary_text", "当前环境使用 ultralytics 推理")
        dlg = PrelabelDialog(pool, getattr(win, "pipeline_config_snapshot")(), torch_summary, self)
        if dlg.exec() == QDialog.Accepted:
            try:
                opts = dlg.options()
            except Exception as exc:
                QMessageBox.warning(self, "参数错误", str(exc))
                return
            self.requestPrelabel.emit(opts)

    def set_prelabel_running(self, running: bool) -> None:
        self.prelabel_btn.setEnabled(not running)
        self.cancel_prelabel_btn.setVisible(running)
        self.prelabel_progress.setVisible(running)
        if running:
            self.prelabel_progress.setRange(0, 0)

    def on_prelabel_event(self, ev: dict) -> None:
        if ev.get("type") == "prelabel_progress":
            done = int(ev.get("done", 0))
            total = max(1, int(ev.get("total", 1)))
            self.prelabel_progress.setRange(0, total)
            self.prelabel_progress.setValue(done)
            self.prelabel_progress.setFormat(f"{done}/{total} (%p%)")

    def on_prelabel_finished(self, ok: bool, cancelled: bool, message: str) -> None:
        self.set_prelabel_running(False)
        if self.pool:
            self.save_current()
            if self.current_filename:
                self._refresh_ai_table()
                self._update_banner()
            self.refresh_pool_list(keep_current=True)
        if ok:
            QMessageBox.information(self, "预标注完成", message + "\n\n紫色候选建议已写入 ai_suggestions/，请在右侧 AI 候选表中复核采纳。")
        elif not cancelled:
            QMessageBox.warning(self, "预标注失败", message)

    def open_build_dialog(self) -> None:
        pool = self.ensure_pool()
        self.save_current()
        defaults = {}
        win = self.window()
        ds_page = getattr(win, "dataset_page", None)
        if ds_page is not None and hasattr(ds_page, "build_defaults"):
            defaults = ds_page.build_defaults()
        task_type = getattr(getattr(win, "config_page", None), "task_combo", None)
        task_text = task_type.currentText() if task_type is not None else "detector"
        dlg = DatasetBuildDialog(pool, defaults, task_type=task_text, parent=self)
        if dlg.exec() != QDialog.Accepted:
            return
        opts = dlg.options()
        try:
            result = build_dataset_snapshot(pool, datasets_root=self.work_dir / "datasets", **opts)
        except Exception as exc:
            QMessageBox.critical(self, "生成数据集失败", str(exc))
            return
        self.datasetSnapshotCreated.emit(result["dataset_dir"])
        extra = ("\n注意：" + "\n".join(result["warnings"])) if result["warnings"] else ""
        QMessageBox.information(
            self, "数据集快照已生成",
            f"已生成：{result['dataset_dir']}\n\ntrain: {result['counts']['train']} 张\nval: {result['counts']['val']} 张\ntest: {result['counts']['test']} 张\n"
            f"类别数：{len(result['classes'])}\n\n已自动填入「训练与转换」页的数据集目录。{extra}",
        )

    def open_external_tool(self) -> None:
        pool = self.ensure_pool()
        settings = QSettings("YOLO2MaixCAM2", "Studio")
        exe = settings.value("external_label_tool", "", str)
        if not exe or not Path(exe).is_file():
            for name in ("xanylabeling", "xanylabeling.exe", "X-AnyLabeling.exe", "labelme", "labelme.exe"):
                found = shutil.which(name)
                if found:
                    exe = found
                    break
        if not exe or not Path(exe).is_file():
            exe, _ = QFileDialog.getOpenFileName(self, "选择外部标注工具可执行文件（如 X-AnyLabeling.exe）", "", "可执行文件 (*.exe);;所有文件 (*)")
        if not exe:
            return
        settings.setValue("external_label_tool", exe)
        try:
            subprocess.Popen([exe], cwd=str(pool.root))
            open_in_explorer(pool.images_dir)
            QMessageBox.information(self, "已启动外部工具", "已在独立进程中启动外部工具并打开标注池 images 目录。\n\n编辑完成后请导出/保存 YOLO txt 到标注池 labels/ 目录（文件名与图片同名），然后回到本页点击「重新扫描」。非检测框标签会被自动锁定保护。")
        except Exception as exc:
            QMessageBox.warning(self, "启动失败", str(exc))

    def open_pool_dir(self) -> None:
        open_in_explorer(self.ensure_pool().root)
