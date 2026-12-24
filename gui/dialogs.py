from __future__ import annotations

import json
import re
import tempfile
from pathlib import Path

import yaml
from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QFileDialog, QHBoxLayout, QHeaderView, QLabel,
    QLineEdit, QMessageBox, QPlainTextEdit, QPushButton,
    QTableWidget, QTableWidgetItem, QVBoxLayout,
)

from gui.stepper import StepSpinBox as QSpinBox, StepDoubleSpinBox as QDoubleSpinBox
from core.config import IMAGE_EXTENSIONS
from gui.workers import register_thread
from core.dataset import atomic_write_text, validate_class_names, write_yaml_with_backup
from core.dataset_builder import preview_dataset_build


class ModelNamesThread(QThread):
    done = Signal(object)
    failed = Signal(str)

    def __init__(self, model_path: str, parent=None) -> None:
        super().__init__(parent)
        register_thread(self)
        self.model_path = model_path

    def run(self) -> None:
        import subprocess, sys
        code = (
            "import json, sys; from ultralytics import YOLO; "
            "m = YOLO(sys.argv[1]); n = m.names; "
            "print('__NAMES__' + json.dumps(n, ensure_ascii=False))"
        )
        try:
            p = subprocess.run(
                [sys.executable, "-c", code, self.model_path], cwd=tempfile.gettempdir(),
                capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120,
            )
            for line in (p.stdout or "").splitlines():
                if line.startswith("__NAMES__"):
                    self.done.emit(json.loads(line[len("__NAMES__"):]))
                    return
            self.failed.emit((p.stderr or p.stdout or f"退出码 {p.returncode}")[-1500:])
        except Exception as exc:
            self.failed.emit(str(exc))


class PrelabelDialog(QDialog):
    def __init__(self, pool, config, torch_summary: str, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("AI 预标注（模型辅助打标）")
        self.resize(860, 680)
        self.pool = pool
        self.config = config
        self.torch_summary = torch_summary
        self.thread: ModelNamesThread | None = None

        lay = QVBoxLayout(self)
        lay.setContentsMargins(16, 14, 16, 14)
        title = QLabel("AI 预标注 — 只写入独立建议文件，采纳后才进入正式 .txt")
        title.setStyleSheet("font-size: 14pt; font-weight: 700;")
        lay.addWidget(title)
        sub = QLabel("建议流程：先人工标一小批训练初版 → 用 best.pt 预标剩余图片 → 在标注页复核采纳 → 生成数据集快照。")
        sub.setObjectName("SubTitle")
        sub.setWordWrap(True)
        lay.addWidget(sub)

        form = QVBoxLayout()
        self.model_edit = QComboBox()
        self.model_edit.setEditable(True)
        candidates = [
            str(Path(config.resolve_base_dir(self.pool.root)) / "train_results" / "exp" / "weights" / "best.pt"),
            str(Path(config.resolve_base_dir(self.pool.root)) / "models" / f"{config.model_name}"),
        ]
        work = Path(self.pool.root).parent
        candidates = [
            str(work / "train_results" / "exp" / "weights" / "best.pt"),
            str(work / "onnx" / "best.onnx"),
            str(work / "models" / "yolo26n.pt"),
            str(work / "models" / config.model_name),
        ]
        added = set()
        for p in candidates:
            if Path(p).is_file() and p not in added:
                self.model_edit.addItem(p)
                added.add(p)
        if self.model_edit.count() == 0:
            self.model_edit.addItem(config.model_name)
        self.model_edit.setCurrentIndex(0)

        model_row = QHBoxLayout()
        model_row.addWidget(self.model_edit, 1)
        browse = QPushButton("选择模型")
        browse.clicked.connect(self.browse_model)
        self.read_names_btn = QPushButton("读取模型类别")
        self.read_names_btn.clicked.connect(self.load_model_names)
        model_row.addWidget(browse)
        model_row.addWidget(self.read_names_btn)
        form.addLayout(model_row)
        lay.addLayout(form)

        backend_row = QHBoxLayout()
        backend_row.addWidget(QLabel("执行后端："))
        self.backend_combo = QComboBox()
        self.backend_combo.addItem("当前 yolo_env · 本机 CPU 后台进程（免配置）", "local_cpu")
        self.backend_combo.addItem("训练 Docker 容器 · GPU（大批量推荐）", "docker_gpu")
        self.backend_combo.currentIndexChanged.connect(self.update_backend_hint)
        backend_row.addWidget(self.backend_combo, 1)
        backend_row.addWidget(QLabel("置信度："))
        self.conf_spin = QDoubleSpinBox()
        self.conf_spin.setRange(0.01, 0.99)
        self.conf_spin.setSingleStep(0.05)
        self.conf_spin.setValue(0.35)
        self.conf_spin.setDecimals(2)
        backend_row.addWidget(self.conf_spin)
        backend_row.addWidget(QLabel("imgsz："))
        self.imgsz_combo = QComboBox()
        self.imgsz_combo.setEditable(True)
        self.imgsz_combo.addItems(["640", "480", "960", "1280"])
        backend_row.addWidget(self.imgsz_combo)
        lay.addLayout(backend_row)

        self.backend_hint = QLabel()
        self.backend_hint.setWordWrap(True)
        self.backend_hint.setStyleSheet("background:#eff6ff;color:#1e40af;padding:8px;border-radius:6px;")
        lay.addWidget(self.backend_hint)
        self.update_backend_hint()

        scope_row = QHBoxLayout()
        scope_row.addWidget(QLabel("处理范围："))
        self.scope_combo = QComboBox()
        self.scope_combo.addItem("仅正式标签为空的未标注图片（重写其旧 AI 建议）", "unlabeled")
        self.scope_combo.addItem("全部图片（只更新 AI 建议，不改任何已有人工标签）", "all")
        scope_row.addWidget(self.scope_combo, 1)
        lay.addLayout(scope_row)

        map_head = QHBoxLayout()
        map_head.addWidget(QLabel("类别映射（模型类别名 → 标注池类别）："))
        add_map = QPushButton("+ 添加一行")
        add_map.clicked.connect(lambda: self.add_mapping_row("", -1))
        clear_map = QPushButton("清空映射（全部按名称自动匹配）")
        clear_map.clicked.connect(lambda: self.map_table.setRowCount(0))
        map_head.addWidget(add_map)
        map_head.addWidget(clear_map)
        map_head.addStretch(1)
        lay.addLayout(map_head)

        self.map_table = QTableWidget(0, 3)
        self.map_table.verticalHeader().setVisible(False)
        self.map_table.setHorizontalHeaderLabels(["模型类别 ID", "模型类别名（可编辑）", "映射到标注池类别"])
        self.map_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeToContents)
        self.map_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
        self.map_table.horizontalHeader().setSectionResizeMode(2, QHeaderView.Stretch)
        lay.addWidget(self.map_table, 1)

        buttons = QHBoxLayout()
        note = QLabel("候选结果保存到 ai_suggestions/*.json，不会直接改动 labels/*.txt。")
        note.setObjectName("SubTitle")
        cancel = QPushButton("取消")
        cancel.clicked.connect(self.reject)
        start = QPushButton("开始预标注")
        start.setProperty("kind", "primary")
        start.clicked.connect(self.accept)
        buttons.addWidget(note)
        buttons.addStretch(1)
        buttons.addWidget(cancel)
        buttons.addWidget(start)
        lay.addLayout(buttons)

    def browse_model(self) -> None:
        start_dir = str(Path(self.model_edit.currentText()).parent)
        path, _ = QFileDialog.getOpenFileName(self, "选择预标注模型", start_dir, "模型文件 (*.pt *.onnx);;所有文件 (*)")
        if path:
            self.model_edit.setCurrentText(path)

    def update_backend_hint(self) -> None:
        if self.backend_combo.currentData() == "local_cpu":
            self.backend_hint.setText("本机后端：" + self.torch_summary + "。在独立工作进程内运行，不卡主界面。")
        else:
            self.backend_hint.setText("Docker GPU 后端：自动启动一次性训练容器并申请 GPU，输出直接写入标注池 ai_suggestions/ 目录，结束后清理容器。")

    def add_mapping_row(self, model_name: str, pool_cls: int, model_id: str = "-") -> None:
        r = self.map_table.rowCount()
        self.map_table.insertRow(r)
        self.map_table.setItem(r, 0, QTableWidgetItem(str(model_id)))
        self.map_table.setItem(r, 1, QTableWidgetItem(model_name))
        combo = QComboBox()
        combo.addItem("自动按名称匹配（未同名则忽略）", -1)
        combo.addItem("强制忽略此类", -2)
        for idx, name in enumerate(self.pool.classes):
            combo.addItem(f"{idx}: {name}", idx)
        if pool_cls >= 0:
            combo.setCurrentIndex(combo.findData(pool_cls))
        self.map_table.setCellWidget(r, 2, combo)

    def load_model_names(self) -> None:
        model_path = self.model_edit.currentText().strip()
        if not Path(model_path).is_file():
            QMessageBox.warning(self, "模型不存在", f"找不到模型文件：\n{model_path}")
            return
        if self.thread is not None and self.thread.isRunning():
            return
        self.thread = ModelNamesThread(model_path, self)
        self.thread.done.connect(self.on_names_loaded)
        self.thread.failed.connect(lambda err: QMessageBox.warning(self, "读取模型类别失败", err + "\n\n仍可留空映射表按名称自动匹配。"))
        self.read_names_btn.setEnabled(False)
        self.thread.finished.connect(lambda: self.read_names_btn.setEnabled(True))
        self.thread.start()

    def on_names_loaded(self, names) -> None:
        items = sorted(names.items(), key=lambda kv: int(kv[0])) if isinstance(names, dict) else list(enumerate(names))
        lower_pool = {n.lower(): i for i, n in enumerate(self.pool.classes)}
        self.map_table.setRowCount(0)
        for mid, name in items:
            pid = lower_pool.get(str(name).strip().lower(), -1)
            self.add_mapping_row(str(name), pid, str(mid))

    def reject(self) -> None:
        if self.thread is not None and self.thread.isRunning():
            self.thread.wait(2000)
        super().reject()

    def options(self) -> dict:
        mapping = {}
        for r in range(self.map_table.rowCount()):
            name_item = self.map_table.item(r, 1)
            if not name_item or not name_item.text().strip():
                continue
            data = self.map_table.cellWidget(r, 2).currentData()
            key = name_item.text().strip().lower()
            if data is not None and int(data) >= 0:
                mapping[key] = int(data)
            elif data is not None and int(data) == -2:
                mapping[key] = -2
        imgsz_text = self.imgsz_combo.currentText().strip()
        imgsz = int(imgsz_text)
        if imgsz <= 0:
            raise ValueError("imgsz 必须为正整数")
        return {
            "model_path": self.model_edit.currentText().strip(),
            "backend": self.backend_combo.currentData(),
            "conf": self.conf_spin.value(),
            "imgsz": imgsz,
            "scope": self.scope_combo.currentData(),
            "manual_mapping": mapping,
        }


class DatasetBuildDialog(QDialog):
    def __init__(self, pool, defaults: dict | None = None, task_type: str = "detector", parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("从标注池生成训练数据集")
        self.resize(960, 680)
        self.pool = pool
        self.task_type = task_type
        defaults = defaults or {}

        lay = QVBoxLayout(self)
        lay.setContentsMargins(16, 14, 16, 14)
        title = QLabel("生成标准 YOLO 数据集快照")
        title.setStyleSheet("font-size: 14pt; font-weight: 700;")
        lay.addWidget(title)
        sub = QLabel("输出 images/train|val|test、labels/train|val|test 和 data.yaml。已存在同名目录时自动追加编号，绝不覆盖旧数据集。")
        sub.setObjectName("SubTitle")
        sub.setWordWrap(True)
        lay.addWidget(sub)

        self.summary_row = QHBoxLayout()
        self.summary_labels: list[QLabel] = []
        for _ in range(4):
            lb = QLabel()
            self.summary_labels.append(lb)
            self.summary_row.addWidget(lb)
        self.summary_row.addStretch(1)
        lay.addLayout(self.summary_row)

        main_grid = QHBoxLayout()
        left = QVBoxLayout()
        self.name_edit = QLineEdit(defaults.get("name", "drone_shapes_v001"))
        self.name_edit.textChanged.connect(self.refresh_preview)
        left.addWidget(QLabel("数据集目录名（字母/数字/_/-）："))
        left.addWidget(self.name_edit)

        ratio_row = QHBoxLayout()
        self.rt = self._ratio_spin("train", defaults.get("rt", 70), ratio_row)
        self.rv = self._ratio_spin("val", defaults.get("rv", 20), ratio_row)
        self.rs = self._ratio_spin("test", defaults.get("rs", 10), ratio_row)
        left.addLayout(ratio_row)

        seed_row = QHBoxLayout()
        seed_row.addWidget(QLabel("随机种子："))
        self.seed_spin = QSpinBox()
        self.seed_spin.setRange(0, 999999)
        self.seed_spin.setValue(defaults.get("seed", 42))
        self.seed_spin.valueChanged.connect(self.refresh_preview)
        seed_row.addWidget(self.seed_spin)
        seed_row.addStretch(1)
        left.addLayout(seed_row)

        self.stratify_cb = QCheckBox("按类别分层抽样（减少稀有类别只进某一侧）")
        self.stratify_cb.setChecked(defaults.get("stratify", True))
        self.neg_cb = QCheckBox("包含已确认的负样本（空 txt）")
        self.neg_cb.setChecked(defaults.get("include_negative", True))
        self.group_cb = QCheckBox("按来源目录/批次分组划分（防止相邻帧泄漏）")
        self.group_cb.setChecked(defaults.get("group_split", False))
        self.ai_cb = QCheckBox("把未确认 AI 建议一并导出（不推荐，默认先人工复核）")
        self.ai_cb.setChecked(False)
        for cb in (self.stratify_cb, self.neg_cb, self.group_cb, self.ai_cb):
            cb.toggled.connect(self.refresh_preview)
            left.addWidget(cb)
        left.addStretch(1)
        main_grid.addLayout(left, 1)

        right = QVBoxLayout()
        right.addWidget(QLabel("data.yaml 预览："))
        self.yaml_preview = QPlainTextEdit()
        self.yaml_preview.setReadOnly(True)
        self.yaml_preview.setStyleSheet("QPlainTextEdit { background:#0f172a; color:#dbeafe; font-family:Consolas,monospace; border-radius:8px; padding:8px; }")
        right.addWidget(self.yaml_preview, 1)
        self.split_label = QLabel()
        self.split_label.setWordWrap(True)
        right.addWidget(self.split_label)
        main_grid.addLayout(right, 1)
        lay.addLayout(main_grid, 1)

        self.note_label = QLabel()
        self.note_label.setWordWrap(True)
        lay.addWidget(self.note_label)
        buttons = QHBoxLayout()
        cancel = QPushButton("取消")
        cancel.clicked.connect(self.reject)
        self.ok_btn = QPushButton("生成数据集快照")
        self.ok_btn.setProperty("kind", "primary")
        self.ok_btn.clicked.connect(self.accept)
        buttons.addStretch(1)
        buttons.addWidget(cancel)
        buttons.addWidget(self.ok_btn)
        lay.addLayout(buttons)
        self.refresh_preview()

    def _ratio_spin(self, label: str, value: int, parent_layout: QHBoxLayout) -> QSpinBox:
        box = QVBoxLayout()
        spin = QSpinBox()
        spin.setRange(0, 100)
        spin.setValue(int(value))
        spin.valueChanged.connect(self.refresh_preview)
        box.addWidget(spin)
        tip = QLabel(label)
        tip.setAlignment(Qt.AlignCenter)
        tip.setObjectName("SubTitle")
        box.addWidget(tip)
        parent_layout.addLayout(box)
        return spin

    def refresh_preview(self) -> None:

        pv = preview_dataset_build(
            self.pool, (self.rt.value(), self.rv.value(), self.rs.value()), self.seed_spin.value(),
            self.stratify_cb.isChecked(), self.neg_cb.isChecked(), self.group_cb.isChecked(), self.ai_cb.isChecked(), self.task_type,
        )
        cc = pv["candidate_counts"]
        specs = [(f"已标注 {cc['annotated']}", "#15803d"), (f"负样本 {cc['negative']}", "#b45309"), (f"未标注 {cc['unlabeled']}", "#64748b"), (f"含 AI 建议 {cc['ai']}", "#7c3aed")]
        for lb, (text, color) in zip(self.summary_labels, specs):
            lb.setText(text)
            lb.setStyleSheet(f"color:{color};font-weight:700;background:#f8fafc;padding:8px;border:1px solid #e2e8f0;border-radius:7px;")
        c = pv["counts"]
        self.split_label.setText(f"预计分配：train {c['train']} 张 · val {c['val']} 张 · test {c['test']} 张（共 {pv['total']} 张参与导出）")
        data = {
            "path": f"/workspace/datasets/{self.name_edit.text().strip()}",
            "train": "images/train", "val": "images/val", "test": "images/test",
            "nc": len(self.pool.classes), "names": self.pool.classes,
        }
        self.yaml_preview.setPlainText(yaml.safe_dump(data, allow_unicode=True, sort_keys=False))

        name = self.name_edit.text().strip()
        valid_name = bool(re.fullmatch(r"[A-Za-z0-9_-]+", name))
        val_zero = pv["val_zero"]
        self.ok_btn.setEnabled(pv["total"] > 0 and valid_name and not val_zero and (self.rt.value() + self.rv.value() + self.rs.value()) > 0)
        if not valid_name:
            self.note_label.setText("目录名只能包含字母、数字、下划线和中划线。")
            self.note_label.setStyleSheet("color:#dc2626;")
        elif pv["total"] == 0:
            self.note_label.setText("没有可导出的图片，请先标注、采纳 AI 建议或勾选包含负样本。")
            self.note_label.setStyleSheet("color:#dc2626;")
        elif val_zero:
            self.note_label.setText("val 分配为 0 张，训练缺少验证集，请调整比例。")
            self.note_label.setStyleSheet("color:#dc2626;")
        elif c["test"] == 0 and self.rs.value() > 0:
            self.note_label.setText("提示：test 为 0 张，不影响 yolo train 的训练与验证；需要独立测试集时请调大 test 比例。")
            self.note_label.setStyleSheet("color:#b45309;")
        else:
            self.note_label.setText("正式版图片同盘优先 NTFS 硬链接（不占双份空间），标签独立写入；快照与标注池后续修改互不影响。")
            self.note_label.setStyleSheet("color:#475569;")

    def options(self) -> dict:
        return {
            "name": self.name_edit.text().strip(),
            "ratios": (self.rt.value(), self.rv.value(), self.rs.value()),
            "seed": self.seed_spin.value(),
            "stratify": self.stratify_cb.isChecked(),
            "include_negative": self.neg_cb.isChecked(),
            "group_split": self.group_cb.isChecked(),
            "include_ai": self.ai_cb.isChecked(),
            "task_type": self.task_type,
        }


class YamlDialog(QDialog):
    def __init__(self, yaml_path: str | Path, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"查看 / 编辑 data.yaml — {yaml_path}")
        self.resize(760, 600)
        self.yaml_path = Path(yaml_path)
        self.saved = False
        lay = QVBoxLayout(self)
        warn = QLabel("保存前会自动备份为 data.yaml.bak。GUI 训练时会生成独立 data.runtime.yaml，不会临时改动本文件。")
        warn.setWordWrap(True)
        warn.setObjectName("SubTitle")
        lay.addWidget(warn)
        self.editor = QPlainTextEdit()
        if self.yaml_path.is_file():
            self.editor.setPlainText(self.yaml_path.read_text(encoding="utf-8"))
        self.editor.setFont(__import__("PySide6.QtGui", fromlist=["QFont"]).QFont("Consolas", 10))
        lay.addWidget(self.editor, 1)
        row = QHBoxLayout()
        cancel = QPushButton("取消")
        cancel.clicked.connect(self.reject)
        save = QPushButton("备份并保存")
        save.setProperty("kind", "primary")
        save.clicked.connect(self.save_yaml)
        row.addStretch(1)
        row.addWidget(cancel)
        row.addWidget(save)
        lay.addLayout(row)

    def save_yaml(self) -> None:
        try:
            data = yaml.safe_load(self.editor.text()) if hasattr(self.editor, "text") else yaml.safe_load(self.editor.toPlainText())
            if not isinstance(data, dict):
                raise ValueError("data.yaml 顶层必须是键值字典")
            names = data.get("names", [])
            if isinstance(names, dict):
                names = [names[k] for k in sorted(names.keys(), key=lambda x: int(x) if str(x).isdigit() else 9999)]
                data["names"] = names
            if names:
                validate_class_names([str(x) for x in names])
                data["nc"] = len(names)
            write_yaml_with_backup(self.yaml_path, data)
            self.saved = True
            self.accept()
        except Exception as exc:
            QMessageBox.warning(self, "YAML 校验失败", str(exc))
