from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QSize, Qt, QTimer, Signal
from PySide6.QtGui import QIcon, QPixmap
from PySide6.QtWidgets import (
    QHeaderView,
    QCheckBox, QComboBox, QDialog, QFileDialog, QGridLayout, QHBoxLayout, QLabel,
    QLineEdit, QListWidget, QListWidgetItem, QMessageBox, QPlainTextEdit, QPushButton,
    QSizePolicy, QRadioButton, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)

from gui.stepper import StepSpinBox as QSpinBox
from core.dataset import load_data_yaml, normalize_class_names, scan_dataset, update_data_yaml_classes
from gui.dialogs import YamlDialog
from gui.image_utils import render_preview_pixmap
from gui.pages_common import page_header
from gui.widgets import Card, ScaledImageLabel, StatCard
from gui.workers import FunctionWorker


class DatasetPage(QWidget):
    datasetUsedForTraining = Signal(str)
    calibrationChanged = Signal(dict)
    openPoolBuilderRequested = Signal()

    def __init__(self, work_dir: str | Path, parent=None) -> None:
        super().__init__(parent)
        self.work_dir = Path(work_dir).resolve()
        self.stats: dict | None = None
        self.worker: FunctionWorker | None = None
        self._preview_queue: list[dict] = []
        self._preview_token = 0
        self._syncing_calib = False
        self.preview_limit = 90
        self._build_ui()
        self.preview_timer = QTimer(self)
        self.preview_timer.setInterval(15)
        self.preview_timer.timeout.connect(self._fill_next_thumbnails)

    def _build_ui(self) -> None:
        lay = QVBoxLayout(self)
        lay.setContentsMargins(18, 14, 18, 16)
        lay.setSpacing(10)
        header, hrow = page_header("数据集与校准", "扫描 YOLO data.yaml、统计 train/val/test 与标注问题、预览样本标注框，并管理量化校准图片")
        self.dataset_edit = QLineEdit(str(self.work_dir / "drone_dataset"))
        self.dataset_edit.setMinimumWidth(260)
        browse = QPushButton("浏览")
        self.scan_btn = QPushButton("扫描数据集")
        self.scan_btn.setProperty("kind", "primary")
        yaml_btn = QPushButton("编辑 data.yaml")
        use_btn = QPushButton("设为训练输入")
        use_btn.setProperty("kind", "soft")
        browse.clicked.connect(self.browse_dataset)
        self.scan_btn.clicked.connect(lambda: self.scan_now())
        yaml_btn.clicked.connect(self.edit_yaml)
        use_btn.clicked.connect(lambda: self.datasetUsedForTraining.emit(str(self.resolve_dataset_dir())))
        lay.addWidget(header)
        top_bar = QHBoxLayout()
        self.dataset_edit.setMinimumWidth(80)
        top_bar.addWidget(self.dataset_edit, 1)
        top_bar.addWidget(browse)
        top_bar.addWidget(self.scan_btn)
        top_bar.addWidget(yaml_btn)
        top_bar.addWidget(use_btn)
        lay.addLayout(top_bar)

        kpi = QHBoxLayout()
        self.kpis = {
            "train": StatCard("训练集 train", "0", "图片 / 标注 / 目标"),
            "val": StatCard("验证集 val", "0", "图片 / 标注 / 目标"),
            "test": StatCard("测试集 test", "0", "图片 / 标注 / 目标"),
            "nc": StatCard("类别 nc", "0", "-"),
        }
        for k in ("train", "val", "test", "nc"):
            kpi.addWidget(self.kpis[k])
        lay.addLayout(kpi)

        body = QHBoxLayout()
        sample_card = Card("样本与标注预览", "绿/蓝等色框对应类别颜色，双击查看大图与原始标签")
        filter_row = QHBoxLayout()
        self.class_filter = QComboBox()
        self.class_filter.currentIndexChanged.connect(self.rebuild_preview_queue)
        more_btn = QPushButton("加载更多预览")
        more_btn.clicked.connect(self.load_more_samples)
        filter_row.addWidget(QLabel("类别筛选："))
        filter_row.addWidget(self.class_filter)
        filter_row.addStretch(1)
        filter_row.addWidget(more_btn)
        sample_card.body.addLayout(filter_row)
        self.sample_list = QListWidget()
        self.sample_list.setViewMode(QListWidget.IconMode)
        self.sample_list.setResizeMode(QListWidget.Adjust)
        self.sample_list.setMovement(QListWidget.Static)
        self.sample_list.setIconSize(QSize(250, 140))
        self.sample_list.setGridSize(QSize(270, 182))
        self.sample_list.setMinimumHeight(330)
        self.sample_list.setMinimumWidth(0)
        self.sample_list.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.sample_list.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Expanding)
        self.sample_list.itemDoubleClicked.connect(self.show_sample_dialog)
        sample_card.body.addWidget(self.sample_list, 1)
        self.preview_status = QLabel("")
        self.preview_status.setObjectName("SubTitle")
        sample_card.body.addWidget(self.preview_status)
        body.addWidget(sample_card, 3)

        right_col = QVBoxLayout()
        check_card = Card("类别与标注检查")
        self.issue_table = QTableWidget(0, 2)
        self.issue_table.setHorizontalHeaderLabels(["检查项", "数量/状态"])
        self.issue_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.issue_table.setMaximumHeight(200)
        self.issue_table.setMinimumWidth(0)
        self.issue_table.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.issue_table.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.issue_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self.issue_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeToContents)
        check_card.body.addWidget(self.issue_table)
        cls_btn_row = QHBoxLayout()
        self.class_summary = QLabel("尚未扫描")
        self.class_summary.setObjectName("SubTitle")
        self.class_summary.setWordWrap(True)
        self.class_summary.setMinimumWidth(0)
        self.class_summary.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Preferred)
        cls_btn_row.addWidget(self.class_summary, 1)
        edit_cls_btn = QPushButton("编辑类别名")
        edit_cls_btn.clicked.connect(self.edit_classes)
        cls_btn_row.addWidget(edit_cls_btn)
        check_card.body.addLayout(cls_btn_row)
        right_col.addWidget(check_card)

        cal_card = Card("量化校准设置", "与训练配置自动同步")
        cr = QHBoxLayout()
        self.auto_calib = QRadioButton("自动抽取")
        self.manual_calib = QRadioButton("手动目录/tar")
        self.auto_calib.setChecked(True)
        cr.addWidget(self.auto_calib)
        cr.addWidget(self.manual_calib)
        cal_card.body.addLayout(cr)
        cf = QGridLayout()
        cf.addWidget(QLabel("抽取数量"), 0, 0)
        self.cal_count = QSpinBox()
        self.cal_count.setRange(1, 100000)
        self.cal_count.setValue(128)
        self.cal_count.setMinimumWidth(80)
        cf.addWidget(self.cal_count, 0, 1)
        cf.addWidget(QLabel("随机种子"), 0, 2)
        self.cal_seed = QSpinBox()
        self.cal_seed.setRange(0, 999999)
        self.cal_seed.setValue(42)
        self.cal_seed.setMinimumWidth(80)
        cf.addWidget(self.cal_seed, 0, 3)
        cf.addWidget(QLabel("手动路径"), 1, 0)
        self.cal_dir = QLineEdit("calib")
        cal_browse = QPushButton("选择")
        cal_browse.clicked.connect(self.browse_calib)
        cf.addWidget(self.cal_dir, 1, 1, 1, 2)
        cf.addWidget(cal_browse, 1, 3)
        cal_card.body.addLayout(cf)
        self.cal_hint = QLabel()
        self.cal_hint.setObjectName("SubTitle")
        self.cal_hint.setWordWrap(True)
        cal_card.body.addWidget(self.cal_hint)
        for w in (self.auto_calib, self.manual_calib):
            w.toggled.connect(self._emit_calib_change)
        self.cal_count.valueChanged.connect(self._emit_calib_change)
        self.cal_seed.valueChanged.connect(self._emit_calib_change)
        self.cal_dir.textChanged.connect(self._emit_calib_change)
        right_col.addWidget(cal_card)
        right_col.addStretch(1)
        body.addLayout(right_col, 2)
        lay.addLayout(body, 1)

        build_card = Card("制作训练数据集（版本快照）", "来自「图片标注」页的标注池；生成快照后再训练可避免边标边改污染训练数据")
        bf = QVBoxLayout()
        bf.setSpacing(8)
        r1 = QHBoxLayout()
        r1.addWidget(QLabel("目录名"))
        self.build_name = QLineEdit("drone_shapes_v001")
        self.build_name.setMinimumWidth(100)
        r1.addWidget(self.build_name, 1)

        ratio_box = QWidget()
        ratio_box.setMinimumWidth(260)
        ratio_box.setMaximumWidth(480)
        rg = QHBoxLayout(ratio_box)
        rg.setContentsMargins(0, 0, 0, 0)
        rg.setSpacing(8)
        self.r_train, self.r_val, self.r_test = QSpinBox(), QSpinBox(), QSpinBox()
        for sp, val, lbl_text in zip((self.r_train, self.r_val, self.r_test), (70, 20, 10), ("train %", "val %", "test %")):
            sp.setRange(0, 100)
            sp.setValue(val)
            sp.setMinimumWidth(78)
            sp.setMaximumWidth(150)
            vb = QVBoxLayout()
            vb.setSpacing(3)
            vl = QLabel(lbl_text)
            vl.setObjectName("SubTitle")
            vl.setAlignment(Qt.AlignCenter)
            vb.addWidget(vl)
            vb.addWidget(sp)
            rg.addLayout(vb)
        r1.addWidget(ratio_box)
        r1.addStretch(1)
        open_pool_builder_btn = QPushButton("打开预览并生成")
        open_pool_builder_btn.setProperty("kind", "primary")
        open_pool_builder_btn.clicked.connect(self.openPoolBuilderRequested.emit)
        r1.addWidget(open_pool_builder_btn)
        bf.addLayout(r1)

        r2 = QHBoxLayout()
        r2.addWidget(QLabel("随机种子"))
        self.build_seed = QSpinBox()
        self.build_seed.setRange(0, 999999)
        self.build_seed.setValue(42)
        self.build_seed.setMinimumWidth(110)
        self.build_seed.setMaximumWidth(180)
        r2.addWidget(self.build_seed)
        self.opt_stratify = QCheckBox("类别分层")
        self.opt_stratify.setChecked(True)
        self.opt_neg = QCheckBox("包含负样本")
        self.opt_neg.setChecked(True)
        self.opt_group = QCheckBox("按来源批次分组")
        for cb in (self.opt_stratify, self.opt_neg, self.opt_group):
            r2.addSpacing(10)
            r2.addWidget(cb)
        r2.addStretch(1)
        bf.addLayout(r2)
        build_card.body.addLayout(bf)
        lay.addWidget(build_card)

    def build_defaults(self) -> dict:
        return {
            "name": self.build_name.text().strip() or "drone_shapes_v001",
            "rt": self.r_train.value(), "rv": self.r_val.value(), "rs": self.r_test.value(),
            "seed": self.build_seed.value(), "stratify": self.opt_stratify.isChecked(),
            "include_negative": self.opt_neg.isChecked(), "group_split": self.opt_group.isChecked(),
        }

    def resolve_dataset_dir(self) -> Path:
        p = Path(self.dataset_edit.text().strip())
        if not p.is_absolute():
            p = self.work_dir / p
        if p.suffix.lower() in {".yaml", ".yml"}:
            return p.parent
        return p

    def browse_dataset(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "选择数据集目录", str(self.resolve_dataset_dir()))
        if d:
            self.dataset_edit.setText(d)
            self.scan_now()

    def edit_yaml(self) -> None:
        p = self.resolve_dataset_dir() / "data.yaml"
        if not p.is_file():
            QMessageBox.warning(self, "文件不存在", str(p))
            return
        dlg = YamlDialog(p, self)
        if dlg.exec() == QDialog.Accepted:
            self.scan_now()

    def edit_classes(self) -> None:
        if not self.stats:
            self.scan_now()
        if not self.stats:
            return
        dlg = QDialog(self)
        dlg.setWindowTitle("编辑类别名称（按行排列，顺序即 class id）")
        dlg.resize(440, 360)
        l = QVBoxLayout(dlg)
        tip = QLabel("顺序决定 class ID；保存会重排 data.yaml 的 names/nc 并自动备份。\n注意：不会自动重映射现有标签的 class ID，请只改名不改行顺序。")
        tip.setWordWrap(True)
        tip.setObjectName("SubTitle")
        l.addWidget(tip)
        editor = QPlainTextEdit("\n".join(self.stats["names"]))
        l.addWidget(editor, 1)
        row = QHBoxLayout()
        cancel = QPushButton("取消")
        cancel.clicked.connect(dlg.reject)
        ok = QPushButton("备份并保存")
        ok.setProperty("kind", "primary")
        row.addWidget(cancel)
        row.addWidget(ok)
        l.addLayout(row)

        def do_save():
            names = [x.strip() for x in editor.toPlainText().splitlines() if x.strip()]
            try:
                update_data_yaml_classes(self.resolve_dataset_dir(), names)
                dlg.accept()
            except Exception as exc:
                QMessageBox.warning(dlg, "保存失败", str(exc))
        ok.clicked.connect(do_save)
        if dlg.exec() == QDialog.Accepted:
            self.scan_now()

    def scan_now(self) -> None:
        if self.worker is not None and self.worker.isRunning():
            return
        ds_dir = str(self.resolve_dataset_dir())
        family_task = "detector"
        win = self.window()
        if hasattr(win, "config_page"):
            family_task = win.config_page.task_combo.currentText()
        self.scan_btn.setEnabled(False)
        self.scan_btn.setText("扫描中...")
        self.worker = FunctionWorker(lambda: scan_dataset(ds_dir, family_task, self.preview_limit), self)
        self.worker.finished_ok.connect(self.on_scan_done)
        self.worker.failed.connect(self.on_scan_failed)
        self.worker.start()

    def on_scan_done(self, stats: dict) -> None:
        self.scan_btn.setEnabled(True)
        self.scan_btn.setText("扫描数据集")
        self.stats = stats
        for split in ("train", "val", "test"):
            s = stats["splits"][split]
            self.kpis[split].set_values(str(s["images"]), f"{s['labels']} 个 txt · {s['boxes']} 个标注行")
        self.kpis["nc"].set_values(str(stats["nc"]), f"names 实际 {len(stats['names'])} 个" + ("（一致）" if stats["nc_match"] else "（与 nc 不一致！）"))
        self.class_filter.blockSignals(True)
        self.class_filter.clear()
        self.class_filter.addItem("全部类别", -1)
        for i, n in enumerate(stats["names"]):
            self.class_filter.addItem(f"{i}: {n}", i)
        self.class_filter.blockSignals(False)
        self.class_summary.setText("类别：" + ", ".join(f"{i}:{n}" for i, n in enumerate(stats["names"])) + "\n（nc 一致，详情可点击编辑类别名查看）" if stats["nc_match"] else "警告：nc 与 names 数量不一致，请点击「编辑类别名」或编辑 data.yaml 修正。")

        labels_cn = {
            "missing_label": "图片无同名 .txt（未标注或负样本）",
            "empty_label": "空 .txt 标签文件",
            "bad_line": "无法解析的标注行",
            "class_out_of_range": "类别 ID 越界",
            "coord_out_of_range": "坐标超出 0~1 或框宽/高异常",
            "unexpected_fields": "字段数与当前任务类型不符",
            "orphan_label": "找不到对应图片的孤立 .txt",
        }
        rows = [(labels_cn[k], v) for k, v in stats["issues"].items()]
        self.issue_table.setRowCount(0)
        for name, val in rows:
            r = self.issue_table.rowCount()
            self.issue_table.insertRow(r)
            self.issue_table.setItem(r, 0, QTableWidgetItem(name))
            item = QTableWidgetItem(str(val))
            item.setForeground(__import__("PySide6.QtGui", fromlist=["QColor"]).QColor("#16a34a" if val == 0 else "#d97706"))
            self.issue_table.setItem(r, 1, item)
        self.rebuild_preview_queue()
        self._refresh_cal_hint()

    def on_scan_failed(self, err: str) -> None:
        self.scan_btn.setEnabled(True)
        self.scan_btn.setText("扫描数据集")
        QMessageBox.warning(self, "数据集扫描失败", err)

    def rebuild_preview_queue(self) -> None:
        self._preview_token += 1
        self.sample_list.clear()
        if not self.stats:
            return
        cls_filter = self.class_filter.currentData()
        samples = []
        for s in self.stats["samples"]:
            if cls_filter in (-1, None) or cls_filter in s.get("cls_ids", set()):
                samples.append(s)
        self._preview_queue = samples
        self._fill_next_thumbnails()

    def _fill_next_thumbnails(self) -> None:
        batch = self._preview_queue[:8]
        del self._preview_queue[:8]
        names = self.stats["names"] if self.stats else []
        for s in batch:
            pix = render_preview_pixmap(s["image"], s.get("raw_lines", []), (250, 140), True, names)
            lw = QListWidgetItem(f"{Path(s['image']).name} ({s['split']})")
            if not pix.isNull():
                lw.setIcon(QIcon(pix))
            lw.setData(Qt.UserRole, s)
            self.sample_list.addItem(lw)
        remaining = len(self._preview_queue)
        self.preview_status.setText(f"已显示 {self.sample_list.count()} 张预览，队列剩余 {remaining}（统计为全量扫描）")
        if self._preview_queue and not self.preview_timer.isActive():
            self.preview_timer.start()
        elif not self._preview_queue and self.preview_timer.isActive():
            self.preview_timer.stop()

    def load_more_samples(self) -> None:
        self.preview_limit += 120
        self.scan_now()

    def show_sample_dialog(self, item: QListWidgetItem) -> None:
        s = item.data(Qt.UserRole)
        dlg = QDialog(self)
        dlg.setWindowTitle(f"样本详情 — {s['image']}")
        dlg.resize(1100, 700)
        l = QHBoxLayout(dlg)
        img = ScaledImageLabel()
        pix = render_preview_pixmap(s["image"], s.get("raw_lines", []), None, True, self.stats["names"] if self.stats else [])
        img.set_image(pix)
        l.addWidget(img, 3)
        txt = QPlainTextEdit("\n".join(s.get("raw_lines", [])) or "（标签为空或不存在）")
        txt.setReadOnly(True)
        txt.setFont(__import__("PySide6.QtGui", fromlist=["QFont"]).QFont("Consolas", 10))
        l.addWidget(txt, 1)
        dlg.exec()

    def get_calibration(self) -> dict:
        return {
            "auto_calib": self.auto_calib.isChecked(),
            "calib_count": self.cal_count.value(),
            "calib_dir": self.cal_dir.text().strip(),
            "calib_seed": self.cal_seed.value(),
        }

    def set_calibration(self, data: dict) -> None:
        self._syncing_calib = True
        self.auto_calib.setChecked(bool(data.get("auto_calib", True)))
        self.manual_calib.setChecked(not bool(data.get("auto_calib", True)))
        self.cal_count.setValue(int(data.get("calib_count", 128)))
        self.cal_dir.setText(str(data.get("calib_dir", "calib")))
        self.cal_seed.setValue(int(data.get("calib_seed", 42)))
        self._syncing_calib = False
        self._refresh_cal_hint()

    def _emit_calib_change(self, *_args) -> None:
        self.manual_calib.setEnabled(True)
        self.cal_count.setEnabled(self.auto_calib.isChecked())
        self.cal_seed.setEnabled(self.auto_calib.isChecked())
        self._refresh_cal_hint()
        if not self._syncing_calib:
            self.calibrationChanged.emit(self.get_calibration())

    def _refresh_cal_hint(self) -> None:
        train_n = self.stats["splits"]["train"]["images"] if self.stats else None
        if self.manual_calib.isChecked():
            self.cal_hint.setText(f"手动模式：使用目录 {self.cal_dir.text()} 中的图片打包到本次运行目录，不会清理原目录。")
        elif train_n is not None and self.cal_count.value() > train_n:
            self.cal_hint.setText(f"训练集共 {train_n} 张：请求 {self.cal_count.value()} 张超出，实际自动使用全部 {train_n} 张。")
        elif train_n is not None:
            self.cal_hint.setText(f"将从 {train_n} 张训练图片中随机抽取 {self.cal_count.value()} 张。")
        else:
            self.cal_hint.setText("校准包每次写入本次运行的 calib/ 子目录，不复用旧 tar。")

    def browse_calib(self) -> None:
        p = QFileDialog.getExistingDirectory(self, "选择手动校准目录", str(self.work_dir))
        if p:
            self.cal_dir.setText(p)

    def set_dataset_dir(self, path: str | Path) -> None:
        self.dataset_edit.setText(str(path))
        self.dataset_edit.setCursorPosition(0)

    def on_page_entered(self) -> None:
        if self.stats is None:
            self.scan_now()
