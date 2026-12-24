from __future__ import annotations

import importlib.util
import json
import subprocess
from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QFileDialog, QGridLayout, QHBoxLayout, QHeaderView, QLabel,
    QLineEdit, QMessageBox, QPushButton, QRadioButton, QTableWidget,
    QSizePolicy, QTableWidgetItem, QVBoxLayout, QWidget,
)

from gui.stepper import StepSpinBox as QSpinBox, StepDoubleSpinBox as QDoubleSpinBox
from core.config import OUTPUT_PRESETS, PipelineConfig, config_from_legacy_main, preset_for
from core.onnx_tools import find_netron_command, validate_for_extract
from gui.dialogs import YamlDialog
from gui.onnx_dialog import OnnxNodesDialog
from gui.pages_common import page_header
from gui.widgets import Badge, Card


class ConfigPage(QWidget):
    calibrationChanged = Signal()

    def __init__(self, work_dir: str | Path, parent=None) -> None:
        super().__init__(parent)
        self.work_dir = Path(work_dir).resolve()
        self._loading = False
        self._tag_auto = True
        self._node_shapes: dict[str, int] = {}
        self._last_onnx_path = ""
        self._build_ui()

    def _build_ui(self) -> None:
        lay = QVBoxLayout(self)
        lay.setContentsMargins(18, 14, 18, 16)
        lay.setSpacing(10)
        header, hrow = page_header("训练与转换配置", "所有参数保存为本次运行快照；训练使用独立 data.runtime.yaml，不修改原数据集 data.yaml")
        btn_import_main = QPushButton("读取 main.py 常量")
        btn_import_main.clicked.connect(self.import_main_constants)
        save_btn = QPushButton("保存方案 JSON")
        save_btn.clicked.connect(self.save_profile_dialog)
        load_btn = QPushButton("加载方案 JSON")
        load_btn.clicked.connect(self.load_profile_dialog)
        for b in (btn_import_main, load_btn, save_btn):
            hrow.addWidget(b)
        lay.addWidget(header)

        grid = QHBoxLayout()
        grid.setSpacing(12)
        left_col = QVBoxLayout()
        right_col = QVBoxLayout()

        basic = Card("基础与训练参数")
        f = QGridLayout()
        f.setHorizontalSpacing(10)
        f.setVerticalSpacing(8)
        f.addWidget(QLabel("数据集目录"), 0, 0)
        self.dataset_edit = QLineEdit("drone_dataset")
        ds_browse = QPushButton("浏览")
        ds_browse.clicked.connect(self.browse_dataset)
        ds_open = QPushButton("编辑 data.yaml")
        ds_open.clicked.connect(self.open_dataset_yaml)
        f.addWidget(self.dataset_edit, 0, 1, 1, 2)
        dsb = QHBoxLayout()
        dsb.setContentsMargins(0, 0, 0, 0)
        dsb.setSpacing(8)
        ds_browse.setText("浏览")
        ds_open.setText("YAML")
        ds_open.setProperty("kind", "soft")
        ds_browse.setProperty("compact", True)
        ds_open.setProperty("compact", True)
        ds_browse.setMinimumWidth(0)
        ds_open.setMinimumWidth(0)
        ds_open.setToolTip("查看 / 编辑 data.yaml")
        dsb.addWidget(ds_browse, 1)
        dsb.addWidget(ds_open, 1)
        dw = QWidget()
        dw.setLayout(dsb)
        dw.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        f.addWidget(dw, 0, 3)

        f.addWidget(QLabel("预训练权重"), 1, 0)
        self.model_edit = QComboBox()
        self.model_edit.setEditable(True)
        models_dir = self.work_dir / "models"
        local_models = sorted([p.name for p in models_dir.glob("*.pt")]) if models_dir.is_dir() else []
        preferred_order = ["yolo26n.pt"] + [m for m in local_models if m != "yolo26n.pt"]
        self.model_edit.addItems(preferred_order or ["yolo26n.pt"])
        self.model_edit.setCurrentText("yolo26n.pt")
        self.model_edit.lineEdit().textEdited.connect(self.on_model_text_edited)
        model_browse = QPushButton("浏览")
        model_browse.clicked.connect(self.browse_model)
        self.family_combo = QComboBox()
        self.family_combo.addItems(["yolov8", "yolo11", "yolo26"])
        self.task_combo = QComboBox()
        self.task_combo.setMinimumWidth(78)
        self.task_combo.addItems(["detector", "seg", "pose", "obb"])
        f.addWidget(self.model_edit, 1, 1, 1, 2)
        f.addWidget(model_browse, 1, 3)

        f.addWidget(QLabel("模型系列"), 2, 0)
        f.addWidget(self.family_combo, 2, 1)
        f.addWidget(QLabel("任务类型"), 2, 2)
        f.addWidget(self.task_combo, 2, 3)

        f.addWidget(QLabel("模型前缀"), 3, 0)
        self.prefix_edit = QLineEdit("drone")
        f.addWidget(self.prefix_edit, 3, 1)
        f.addWidget(QLabel("输出名标记"), 3, 2)
        self.model_tag_edit = QLineEdit("")
        self.model_tag_edit.setPlaceholderText("默认取权重名主干")
        self.model_tag_edit.textEdited.connect(lambda _t: setattr(self, "_tag_auto", False))
        f.addWidget(self.model_tag_edit, 3, 3)

        self.epochs_spin = self._spin(f, 4, 0, "EPOCHS", 1, 100000, 100)
        self.batch_spin = self._spin(f, 4, 2, "BATCH", 1, 1024, 16)
        self.img_h_spin = self._spin(f, 5, 0, "输入高 H", 32, 8192, 640)
        self.img_w_spin = self._spin(f, 5, 2, "输入宽 W", 32, 8192, 640)
        f.addWidget(QLabel("DEVICE"), 6, 0)
        self.device_edit = QComboBox()
        self.device_edit.setEditable(True)
        self.device_edit.addItems(["0", "cpu", "0,1"])
        f.addWidget(self.device_edit, 6, 1)
        f.addWidget(QLabel("DEGREES 旋转"), 6, 2)
        self.degrees_spin = QSpinBox()
        self.degrees_spin.setRange(0, 180)
        self.degrees_spin.setValue(180)
        f.addWidget(self.degrees_spin, 6, 3)

        hint = QLabel("尺寸按 YOLO 先高后宽传入（如 480,640）。数字 6/9 等有方向语义的目标建议 DEGREES=0。预训练权重不在本地时会由训练容器尝试按官方名称下载。")
        hint.setObjectName("SubTitle")
        hint.setWordWrap(True)
        f.addWidget(hint, 7, 0, 1, 4)
        basic.body.addLayout(f)
        left_col.addWidget(basic)

        mode_card = Card("运行模式与断点继续")
        self.run_mode_combo = QComboBox()
        self.run_mode_combo.addItem("完整流水线：训练 → ONNX → 裁剪 → 量化/MUD", "full")
        self.run_mode_combo.addItem("从已有 best.pt / .pt 开始（跳过训练）", "from_pt")
        self.run_mode_combo.addItem("从已有原始 .onnx 开始（跳过训练与导出）", "from_onnx")
        self.run_mode_combo.addItem("从已裁剪的 *_extracted.onnx 直接量化", "from_extracted_onnx")
        self.run_mode_combo.currentIndexChanged.connect(self.on_run_mode_changed)
        mode_card.body.addWidget(self.run_mode_combo)
        art_row = QHBoxLayout()
        self.source_artifact_edit = QLineEdit()
        self.source_artifact_edit.setPlaceholderText("选择已有 .pt 或 .onnx 文件")
        art_browse = QPushButton("选择文件")
        art_browse.clicked.connect(self.browse_source_artifact)
        art_row.addWidget(self.source_artifact_edit, 1)
        art_row.addWidget(art_browse)
        mode_card.body.addLayout(art_row)
        self.artifact_label = QLabel("全流程模式无需指定已有中间产物。")
        self.artifact_label.setObjectName("SubTitle")
        mode_card.body.addWidget(self.artifact_label)
        left_col.addWidget(mode_card)

        cal_card = Card("校准集设置", "与「数据集与校准」页联动")
        cr = QHBoxLayout()
        self.auto_calib_radio = QRadioButton("自动从训练集抽取")
        self.manual_calib_radio = QRadioButton("使用手动校准目录/tar")
        self.auto_calib_radio.setChecked(True)
        self.auto_calib_radio.toggled.connect(self.on_calib_widget_changed)
        self.manual_calib_radio.toggled.connect(self.on_calib_widget_changed)
        cr.addWidget(self.auto_calib_radio)
        cr.addWidget(self.manual_calib_radio)
        cal_card.body.addLayout(cr)
        cf = QGridLayout()
        self.calib_count_spin = self._spin(cf, 0, 0, "CALIB_COUNT", 1, 100000, 128, col_span=False)
        self.calib_seed_spin = self._spin(cf, 0, 2, "随机种子", 0, 999999, 42, col_span=False)
        cf.addWidget(QLabel("手动目录/tar"), 1, 0)
        self.calib_dir_edit = QLineEdit("calib")
        cal_browse = QPushButton("选择")
        cal_browse.clicked.connect(self.browse_calib)
        cf.addWidget(self.calib_dir_edit, 1, 1)
        cf.addWidget(cal_browse, 1, 3)
        cal_card.body.addLayout(cf)
        self.calib_note = QLabel()
        self.calib_note.setObjectName("SubTitle")
        self.calib_note.setWordWrap(True)
        cal_card.body.addWidget(self.calib_note)
        self.calib_count_spin.valueChanged.connect(self.on_calib_widget_changed)
        self.calib_seed_spin.valueChanged.connect(self.on_calib_widget_changed)
        self.calib_dir_edit.textChanged.connect(self.on_calib_widget_changed)
        left_col.addWidget(cal_card)
        left_col.addStretch(1)

        node_card = Card("ONNX 输出节点与 Pulsar2 参数", "仅勾选的节点参与裁剪和量化")
        toolbar = QHBoxLayout()
        self.preset_combo = QComboBox()
        self.preset_combo.setMinimumWidth(100)
        self.preset_combo.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        preset_defs = [
            ("预设：yolo26 · detector（6 输出）", ("yolo26", "detector")),
            ("预设：yolo11 · detector（3 输出）", ("yolo11", "detector")),
            ("预设：yolo11 · seg（5 输出）", ("yolo11", "seg")),
            ("yolov8 · detector（请从 ONNX 读取核对）", ("yolov8", "detector")),
        ]
        for text, data in preset_defs:
            self.preset_combo.addItem(text, data)
        apply_preset_btn = QPushButton("应用预设")
        apply_preset_btn.clicked.connect(self.apply_selected_preset)
        onnx_btn = QPushButton("从 ONNX 读取节点")
        onnx_btn.setProperty("kind", "soft")
        onnx_btn.clicked.connect(self.open_onnx_dialog)
        check_btn = QPushButton("预检当前节点")
        check_btn.clicked.connect(self.precheck_nodes)
        toolbar.addWidget(self.preset_combo, 1)
        toolbar.addWidget(apply_preset_btn)
        toolbar.addWidget(onnx_btn)
        toolbar.addWidget(check_btn)
        node_card.body.addLayout(toolbar)

        toolbar2 = QHBoxLayout()
        self.node_status_badge = Badge("预设已匹配", "success")
        add_row_btn = QPushButton("+ 添加节点")
        del_row_btn = QPushButton("删除选中行")
        netron_btn = QPushButton("用 Netron 打开 ONNX")
        add_row_btn.clicked.connect(lambda: self.add_node_row("", "[0,2,3,1]", True))
        del_row_btn.clicked.connect(self.remove_selected_rows)
        netron_btn.clicked.connect(self.open_netron)
        toolbar2.addWidget(self.node_status_badge)
        toolbar2.addStretch(1)
        toolbar2.addWidget(add_row_btn)
        toolbar2.addWidget(del_row_btn)
        toolbar2.addWidget(netron_btn)
        node_card.body.addLayout(toolbar2)

        self.node_table = QTableWidget(0, 4)
        self.node_table.setHorizontalHeaderLabels(["启用", "tensor_name", "dst_perm（排列）", "校验状态"])
        self.node_table.setMinimumWidth(0)
        self.node_table.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.node_table.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Expanding)
        self.node_table.setColumnWidth(0, 46)
        self.node_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Fixed)
        self.node_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
        self.node_table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeToContents)
        self.node_table.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeToContents)
        self.node_table.itemChanged.connect(self.on_node_item_changed)
        node_card.body.addWidget(self.node_table, 1)

        bottom_f = QGridLayout()
        bottom_f.addWidget(QLabel("输入节点（多个用逗号分隔）"), 0, 0)
        self.input_node_edit = QLineEdit("images")
        self.input_node_edit.setMinimumWidth(80)
        bottom_f.addWidget(self.input_node_edit, 0, 1)
        bottom_f.addWidget(QLabel("余弦校验阈值"), 0, 2)
        self.cosine_spin = QDoubleSpinBox()
        self.cosine_spin.setRange(0.01, 1.0)
        self.cosine_spin.setSingleStep(0.01)
        self.cosine_spin.setDecimals(3)
        self.cosine_spin.setValue(0.9)
        bottom_f.addWidget(self.cosine_spin, 0, 3)
        bottom_f.addWidget(QLabel("训练镜像"), 1, 0)
        self.train_image_edit = QLineEdit("ultralytics/ultralytics:latest")
        bottom_f.addWidget(self.train_image_edit, 1, 1)
        bottom_f.addWidget(QLabel("Pulsar2 镜像"), 1, 2)
        self.pulsar_image_edit = QLineEdit("pulsar2:7.0")
        self.pulsar_image_edit.setReadOnly(True)
        self.pulsar_image_edit.setToolTip("固定复用本机已安装的 pulsar2:7.0，流水线不会拉取或安装其他 Pulsar2 镜像")
        bottom_f.addWidget(self.pulsar_image_edit, 1, 3)
        node_card.body.addLayout(bottom_f)

        adv = QLabel("目标硬件 AX620E；NPU2 与 VNPU1 固定双路并行编译并一起写入 .mud（MaixCAM2 部署包同时携带两种模型）。ONNX 导出镜像与 opset 在 core/config.py 的 ONNX_ENV_MAP 中定义。")
        adv.setObjectName("SubTitle")
        adv.setWordWrap(True)
        node_card.body.addWidget(adv)
        right_col.addWidget(node_card, 1)

        self.family_combo.currentIndexChanged.connect(self.on_family_or_task_changed)
        self.task_combo.currentIndexChanged.connect(self.on_family_or_task_changed)

        grid.addLayout(left_col, 5)
        grid.addLayout(right_col, 6)
        lay.addLayout(grid, 1)
        for w in (self.dataset_edit, self.model_edit, self.prefix_edit, self.model_tag_edit, self.source_artifact_edit, self.calib_dir_edit, self.input_node_edit, self.train_image_edit, self.pulsar_image_edit):
            w.setMinimumWidth(0)
        for cb in (self.model_edit, self.device_edit):
            cb.setMinimumWidth(0)
            if cb.lineEdit():
                cb.lineEdit().setMinimumWidth(0)
        for cb in (self.family_combo, self.run_mode_combo, self.preset_combo):
            cb.setMinimumWidth(0)
            cb.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)
        self.setMinimumWidth(0)
        self.load_config(PipelineConfig())
    def _spin(self, layout: QGridLayout, row: int, col: int, label: str, lo: int, hi: int, val: int, col_span: bool = False) -> QSpinBox:
        box = QVBoxLayout() if not col_span else QVBoxLayout()
        lbl = QLabel(label)
        lbl.setObjectName("SubTitle")
        spin = QSpinBox()
        spin.setRange(lo, hi)
        spin.setValue(val)
        holder = QWidget()
        holder_lay = QVBoxLayout(holder)
        holder_lay.setContentsMargins(0, 0, 0, 0)
        holder_lay.addWidget(lbl)
        holder_lay.addWidget(spin)
        _ = box
        layout.addWidget(holder, row, col, 1, 2)
        return spin

    def _add_holder_field(self, layout: QGridLayout, row: int, col: int, label: str, widget: QWidget) -> None:
        holder = QWidget()
        hl = QVBoxLayout(holder)
        hl.setContentsMargins(0, 0, 0, 0)
        lbl = QLabel(label)
        lbl.setObjectName("SubTitle")
        hl.addWidget(lbl)
        hl.addWidget(widget)
        layout.addWidget(holder, row, col)

    def _wrap_grid_form(self) -> None:
        pass

    def on_calib_widget_changed(self) -> None:
        manual = self.manual_calib_radio.isChecked()
        self.calib_count_spin.setEnabled(not manual)
        self.calib_seed_spin.setEnabled(not manual)
        self.calib_dir_edit.setEnabled(manual)
        if not self._loading:
            self.calibrationChanged.emit()

    def on_run_mode_changed(self) -> None:
        mode = self.run_mode_combo.currentData()
        need_file = mode != "full"
        self.source_artifact_edit.setEnabled(need_file)
        self.artifact_label.setText("请指定输入文件（全流程以外的模式必填）。" if need_file else "全流程模式无需指定已有中间产物。")

    def set_run_mode(self, mode: str) -> None:
        idx = self.run_mode_combo.findData(mode)
        if idx >= 0 and idx != self.run_mode_combo.currentIndex():
            self.run_mode_combo.setCurrentIndex(idx)
        self.on_run_mode_changed()

    def get_calibration(self) -> dict:
        return {
            "auto_calib": self.auto_calib_radio.isChecked(),
            "calib_count": self.calib_count_spin.value(),
            "calib_dir": self.calib_dir_edit.text().strip(),
            "calib_seed": self.calib_seed_spin.value(),
        }

    def set_calibration(self, data: dict) -> None:
        self._loading = True
        try:
            self.auto_calib_radio.setChecked(bool(data.get("auto_calib", True)))
            self.manual_calib_radio.setChecked(not bool(data.get("auto_calib", True)))
            self.calib_count_spin.setValue(int(data.get("calib_count", 128)))
            self.calib_dir_edit.setText(str(data.get("calib_dir", "calib")))
            self.calib_seed_spin.setValue(int(data.get("calib_seed", 42)))
        finally:
            self._loading = False
        self.on_calib_widget_changed()

    def browse_dataset(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "选择数据集目录（含 data.yaml）", str(self.resolve_dataset_path()))
        if d:
            self.dataset_edit.setText(d)

    def resolve_dataset_path(self) -> Path:
        p = Path(self.dataset_edit.text().strip()).expanduser()
        return p if p.is_absolute() else (self.work_dir / p)

    def open_dataset_yaml(self) -> None:
        p = self.resolve_dataset_path()
        if p.suffix.lower() == ".yaml" or p.suffix.lower() == ".yml":
            yaml_path = p
        else:
            yaml_path = p / "data.yaml"
        if not yaml_path.is_file():
            QMessageBox.warning(self, "文件不存在", f"找不到 {yaml_path}")
            return
        YamlDialog(yaml_path, self).exec()

    def browse_model(self) -> None:
        p, _ = QFileDialog.getOpenFileName(self, "选择预训练权重", str(self.work_dir / "models"), "PyTorch 权重 (*.pt);;所有文件 (*)")
        if p:
            self.model_edit.setCurrentText(p)
            self.on_model_text_edited(p)

    def browse_source_artifact(self) -> None:
        p, _ = QFileDialog.getOpenFileName(self, "选择已有中间产物", str(self.work_dir), "模型文件 (*.pt *.onnx);;所有文件 (*)")
        if p:
            self.source_artifact_edit.setText(p)

    def browse_calib(self) -> None:
        if Path(self.calib_dir_edit.text().strip()).suffix.lower() == ".tar":
            p, _ = QFileDialog.getOpenFileName(self, "选择校准 tar 包", str(self.work_dir), "tar 包 (*.tar)")
        else:
            p = QFileDialog.getExistingDirectory(self, "选择校准图片目录", str(self.resolve_base_dir_safe()))
        if p:
            self.calib_dir_edit.setText(p)

    def resolve_base_dir_safe(self) -> str:
        return str(self.work_dir)

    def on_model_text_edited(self, text: str) -> None:
        if self._loading:
            return
        stem = Path(text).stem
        import re
        m = re.match(r"(?i)(yolov?\d+)", stem)
        t = re.search(r"-(seg|pose|obb)$", stem, re.IGNORECASE)
        if self._tag_auto:
            self.model_tag_edit.blockSignals(True)
            self.model_tag_edit.setText(stem)
            self.model_tag_edit.blockSignals(False)
        family = m.group(1).lower() if m else None
        task = t.group(1).lower() if t else "detector"
        if family in ("yolov8", "yolo11", "yolo26"):
            self.family_combo.blockSignals(True)
            self.task_combo.blockSignals(True)
            self.family_combo.setCurrentText(family)
            self.task_combo.setCurrentText(task)
            self.family_combo.blockSignals(False)
            self.task_combo.blockSignals(False)
            self._apply_family_preset(family, task, auto=True)

    def on_family_or_task_changed(self) -> None:
        if self._loading:
            return
        self._apply_family_preset(self.family_combo.currentText(), self.task_combo.currentText(), auto=True)

    def _apply_family_preset(self, family: str, task: str, auto: bool) -> None:
        nodes = preset_for(family, task)
        idx = next((i for i in range(self.preset_combo.count()) if self.preset_combo.itemData(i) == (family, task)), -1)
        if idx >= 0:
            self.preset_combo.blockSignals(True)
            self.preset_combo.setCurrentIndex(idx)
            self.preset_combo.blockSignals(False)
        if nodes:
            self._fill_nodes_table(nodes)
            self.node_status_badge.set_status("预设已匹配", "success")
        else:
            self.node_status_badge.set_status("需从 ONNX 读取", "warning")
            self._set_note_bar_color("#b45309" if auto else "#64748b")

    def apply_selected_preset(self) -> None:
        family, task = self.preset_combo.currentData()
        self._loading = True
        try:
            self.family_combo.setCurrentText(family)
            self.task_combo.setCurrentText(task)
        finally:
            self._loading = False
        self._apply_family_preset(family, task, auto=False)
        if not preset_for(family, task):
            QMessageBox.information(self, "未内置固定表", "该项目未为 yolov8 检测硬编码固定节点表。请点击「从 ONNX 读取节点」选择当前导出模型的输出张量。")

    def _set_note_bar_color(self, color: str) -> None:
        self.node_status_badge.setToolTip("预设状态请查看当前 ONNX 预检结果")

    def _fill_nodes_table(self, nodes: list[list]) -> None:
        self.node_table.blockSignals(True)
        self.node_table.setRowCount(0)
        for n, p in nodes:
            self._append_row_widgets(str(n), json.dumps(p), True, "")
        self.node_table.blockSignals(False)
        self.update_node_status_column()

    def add_node_row(self, name: str, perm: str, enabled: bool) -> None:
        self.node_table.blockSignals(True)
        self._append_row_widgets(name, perm, enabled, "待 ONNX 校验")
        self.node_table.blockSignals(False)
        self.update_node_status_column()

    def _append_row_widgets(self, name: str, perm_text: str, enabled: bool, status: str) -> None:
        r = self.node_table.rowCount()
        self.node_table.insertRow(r)
        chk = QTableWidgetItem()
        chk.setFlags(Qt.ItemIsEnabled | Qt.ItemIsUserCheckable)
        chk.setCheckState(Qt.Checked if enabled else Qt.Unchecked)
        self.node_table.setItem(r, 0, chk)
        name_item = QTableWidgetItem(name)
        name_item.setToolTip(name)
        self.node_table.setItem(r, 1, name_item)
        self.node_table.setItem(r, 2, QTableWidgetItem(perm_text))
        self.node_table.setItem(r, 3, QTableWidgetItem(status))

    def remove_selected_rows(self) -> None:
        rows = sorted({i.row() for i in self.node_table.selectedIndexes()}, reverse=True)
        for r in rows:
            self.node_table.removeRow(r)
        if not rows and self.node_table.rowCount():
            self.node_table.removeRow(self.node_table.rowCount() - 1)
        self.update_node_status_column()

    def on_node_item_changed(self, item) -> None:
        if not self._loading:
            self.update_node_status_column()

    def _table_output_nodes(self, only_enabled: bool = True) -> list[list]:
        out = []
        for r in range(self.node_table.rowCount()):
            chk = self.node_table.item(r, 0)
            n_item = self.node_table.item(r, 1)
            p_item = self.node_table.item(r, 2)
            enabled = chk is not None and chk.checkState() == Qt.Checked
            if only_enabled and not enabled:
                continue
            name = n_item.text().strip() if n_item else ""
            ptext = (p_item.text() if p_item else "[]").strip()
            perm = json.loads(ptext)
            if not isinstance(perm, list) or not all(isinstance(x, int) for x in perm):
                raise ValueError(f"第 {r + 1} 行 dst_perm 必须是整数数组，例如 [0, 2, 3, 1]")
            out.append([name, perm])
        return out

    def update_node_status_column(self) -> None:
        bad = 0
        for r in range(self.node_table.rowCount()):
            n_item = self.node_table.item(r, 1)
            p_item = self.node_table.item(r, 2)
            st = self.node_table.item(r, 3)
            if st is None:
                st = QTableWidgetItem("")
                self.node_table.setItem(r, 3, st)
            name = n_item.text().strip() if n_item else ""
            try:
                perm = json.loads((p_item.text() if p_item else "[]").strip())
                valid_perm = isinstance(perm, list) and perm and all(isinstance(x, int) for x in perm) and sorted(perm) == list(range(len(perm)))
            except Exception:
                valid_perm = False
            ok = bool(name) and valid_perm
            detail = ""
            if ok and name in self._node_shapes:
                ok = len(perm) == self._node_shapes[name]
                detail = f"rank {self._node_shapes[name]}"
            st.setText(("通过" if ok else "格式/维度错误") + (f" ({detail})" if detail and ok else ""))
            st.setForeground(QColor("#16a34a" if ok else "#dc2626"))
            if not ok:
                bad += 1
        if bad:
            self.node_status_badge.set_status(f"{bad} 行格式异常", "danger")

    def open_onnx_dialog(self) -> None:
        default = self.find_default_onnx()
        dlg = OnnxNodesDialog(self.to_config(), self.work_dir, default, self)
        if dlg.exec() == QDialog.Accepted:
            nodes = dlg.selected_output_nodes()
            if not nodes:
                QMessageBox.warning(self, "未选择节点", "至少选择一个输出张量。")
                return
            self.input_node_edit.setText(dlg.selected_input_node())
            self._fill_nodes_table(nodes)
            if dlg.info:
                self._node_shapes = {c["name"]: int(c["rank"]) for c in dlg.info["candidates"]}
                for c in dlg.info.get("graph_outputs", []):
                    self._node_shapes[c["name"]] = len(c["shape"])
            self._last_onnx_path = dlg.path_edit.text().strip()
            self.update_node_status_column()
            self.node_status_badge.set_status("已读取 ONNX", "success")

    def find_default_onnx(self) -> str:
        candidates = [self.work_dir / "onnx" / "best.onnx"]
        runs = self.work_dir / "runs"
        if runs.is_dir():
            candidates.extend(sorted(runs.glob("*/onnx/best.onnx"), key=lambda p: p.stat().st_mtime, reverse=True))
        for p in candidates:
            if p.is_file():
                return str(p)
        return str(self.work_dir / "onnx" / "best.onnx")

    def precheck_nodes(self) -> None:
        try:
            cfg = self.to_config()
        except Exception as exc:
            QMessageBox.warning(self, "参数格式错误", str(exc))
            return
        path = self._last_onnx_path if self._last_onnx_path and Path(self._last_onnx_path).is_file() else self.find_default_onnx()
        if not Path(path).is_file():
            path, _ = QFileDialog.getOpenFileName(self, "选择用于预检的原始 ONNX", str(self.work_dir), "ONNX (*.onnx)")
            if not path:
                return
        try:
            result = validate_for_extract(path, cfg.input_nodes, cfg.output_nodes)
        except Exception as exc:
            QMessageBox.critical(self, "预检失败", str(exc))
            return
        self._last_onnx_path = path
        for out in result["outputs"]:
            if out["shape"]:
                self._node_shapes[out["name"]] = len(out["shape"])
        self.update_node_status_column()
        if result["ok"]:
            self.node_status_badge.set_status("ONNX 预检通过", "success")
            QMessageBox.information(self, "预检通过", f"{path}\n\n输入 {cfg.input_nodes} 与 {len(cfg.output_nodes)} 个输出张量均存在，dst_perm 维度匹配。")
        else:
            self.node_status_badge.set_status("ONNX 预检未通过", "danger")
            QMessageBox.warning(self, "ONNX 预检未通过", "\n".join(result["errors"]))

    def open_netron(self) -> None:
        path = self._last_onnx_path or self.find_default_onnx()
        cmd = find_netron_command()
        if cmd and Path(path).is_file():
            subprocess.Popen(cmd + [path])
        else:
            QMessageBox.information(self, "Netron 未安装", "可在 yolo_env 中执行 `pip install netron` 后使用本地 Netron 打开；或手动访问 https://netron.app 并拖入本地文件（界面不会自动上传模型）。")

    def import_main_constants(self) -> None:
        main_path = Path(__file__).resolve().parent.parent / "main.py"
        try:
            spec = importlib.util.spec_from_file_location("y2m_legacy_main", main_path)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            cfg = config_from_legacy_main(mod)
            self.load_config(cfg)
            QMessageBox.information(self, "已读取常量", "已把 main.py 顶部常量导入到当前界面配置。\n\n注意：如果其中 OUTPUT_NODES 与 MODEL_NAME 所属系列不一致，界面已按 main.py 中的数值原样载入，请用「预检当前节点」核对。")
        except Exception as exc:
            QMessageBox.warning(self, "读取失败", str(exc))

    def to_config(self) -> PipelineConfig:
        input_nodes = [x.strip() for x in self.input_node_edit.text().split(",") if x.strip()]
        cfg = PipelineConfig(
            dataset_dir=self.dataset_edit.text().strip(),
            model_prefix=self.prefix_edit.text().strip(),
            model_name=self.model_edit.currentText().strip(),
            model_tag=self.model_tag_edit.text().strip(),
            model_family=self.family_combo.currentText(),
            task_type=self.task_combo.currentText(),
            epochs=self.epochs_spin.value(),
            img_size=f"{self.img_h_spin.value()},{self.img_w_spin.value()}",
            batch=self.batch_spin.value(),
            device=self.device_edit.currentText().strip(),
            degrees=self.degrees_spin.value(),
            auto_calib=self.auto_calib_radio.isChecked(),
            calib_count=self.calib_count_spin.value(),
            calib_dir=self.calib_dir_edit.text().strip(),
            calib_seed=self.calib_seed_spin.value(),
            input_nodes=input_nodes,
            output_nodes=self._table_output_nodes(only_enabled=True),
            cosine_similarity=self.cosine_spin.value(),
            train_image=self.train_image_edit.text().strip(),
            pulsar_image="pulsar2:7.0",
            run_mode=self.run_mode_combo.currentData(),
            source_artifact=self.source_artifact_edit.text().strip(),
            allow_mismatched_preset=True,
        )
        if not cfg.model_name:
            raise ValueError("预训练权重/模型名称不能为空")
        if not input_nodes:
            raise ValueError("至少填写一个输入节点")
        return cfg

    def load_config(self, cfg: PipelineConfig) -> None:
        self._loading = True
        try:
            self.dataset_edit.setText(str(cfg.dataset_dir))
            self.dataset_edit.setCursorPosition(0)
            self.model_edit.setCurrentText(str(cfg.model_name))
            if self.model_edit.lineEdit():
                self.model_edit.lineEdit().setCursorPosition(0)
            self._tag_auto = not bool(cfg.model_tag)
            self.model_tag_edit.setText(cfg.model_tag or "")
            self.family_combo.setCurrentText(cfg.model_family)
            self.task_combo.setCurrentText(cfg.task_type)
            self.prefix_edit.setText(cfg.model_prefix)
            h, w = 640, 640
            try:
                h, w = cfg.image_hw()
            except Exception:
                pass
            self.img_h_spin.setValue(h)
            self.img_w_spin.setValue(w)
            self.epochs_spin.setValue(int(cfg.epochs))
            self.batch_spin.setValue(int(cfg.batch))
            self.device_edit.setCurrentText(str(cfg.device))
            self.degrees_spin.setValue(int(float(cfg.degrees)))
            self.auto_calib_radio.setChecked(bool(cfg.auto_calib))
            self.manual_calib_radio.setChecked(not bool(cfg.auto_calib))
            self.calib_count_spin.setValue(int(cfg.calib_count))
            self.calib_dir_edit.setText(str(cfg.calib_dir))
            self.calib_seed_spin.setValue(int(cfg.calib_seed))
            self.cosine_spin.setValue(float(cfg.cosine_similarity))
            self.train_image_edit.setText(cfg.train_image)
            self.pulsar_image_edit.setText("pulsar2:7.0")
            self.input_node_edit.setText(",".join(cfg.input_nodes))
            self.set_run_mode(cfg.run_mode)
            self.source_artifact_edit.setText(cfg.source_artifact)
            self.source_artifact_edit.setCursorPosition(0)
            self._fill_nodes_table(cfg.output_nodes)
        finally:
            self._loading = False
        self.on_run_mode_changed()
        self.on_calib_widget_changed()
        self.update_node_status_column()
        has_preset = bool(preset_for(cfg.model_family, cfg.task_type))
        self.node_status_badge.set_status("预设已匹配" if has_preset and preset_for(cfg.model_family, cfg.task_type) == cfg.output_nodes else "自定义节点", "success" if has_preset and preset_for(cfg.model_family, cfg.task_type) == cfg.output_nodes else "info")

    def save_profile_dialog(self) -> None:
        try:
            cfg = self.to_config()
        except Exception as exc:
            QMessageBox.warning(self, "配置格式错误", str(exc))
            return
        default_dir = self.work_dir / "profiles"
        default_dir.mkdir(parents=True, exist_ok=True)
        p, _ = QFileDialog.getSaveFileName(self, "保存配置方案", str(default_dir / f"{cfg.model_out_subdir}.json"), "配置 JSON (*.json)")
        if p:
            cfg.save(p)
            QMessageBox.information(self, "已保存", f"配置已保存到：\n{p}")

    def load_profile_dialog(self) -> None:
        p, _ = QFileDialog.getOpenFileName(self, "加载配置方案", str(self.work_dir / "profiles"), "配置 JSON (*.json)")
        if p:
            try:
                self.load_config(PipelineConfig.load(p))
            except Exception as exc:
                QMessageBox.warning(self, "加载失败", str(exc))
