from __future__ import annotations

import subprocess
from pathlib import Path

from PySide6.QtCore import Qt, QThread, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QFileDialog, QHBoxLayout, QHeaderView, QLabel,
    QLineEdit, QMessageBox, QProgressBar, QPushButton, QTableWidget, QTableWidgetItem, QVBoxLayout,
)

from gui.workers import register_thread
from core.config import default_dst_perm
from core.onnx_tools import find_netron_command, inspect_onnx, validate_for_extract
from core.config import PipelineConfig


class OnnxInspectThread(QThread):
    done = Signal(object)
    failed = Signal(str)

    def __init__(self, path: str, preferred: list[str], parent=None) -> None:
        super().__init__(parent)
        register_thread(self)
        self.path = path
        self.preferred = preferred

    def run(self) -> None:
        try:
            self.done.emit(inspect_onnx(self.path, self.preferred))
        except Exception as exc:
            self.failed.emit(str(exc))


class OnnxNodesDialog(QDialog):
    def __init__(self, config: PipelineConfig, work_dir: str | Path, default_onnx: str = "", parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("ONNX 节点助手")
        self.resize(1120, 720)
        self.config = config
        self.work_dir = Path(work_dir)
        self.info: dict | None = None
        self.worker: OnnxInspectThread | None = None

        lay = QVBoxLayout(self)
        lay.setContentsMargins(16, 14, 16, 14)
        title = QLabel("ONNX 节点助手 — 读取张量 shape 并校验 dst_perm")
        title.setStyleSheet("font-size: 14pt; font-weight: 700;")
        lay.addWidget(title)

        row = QHBoxLayout()
        self.path_edit = QLineEdit(default_onnx or str(self.work_dir / "onnx" / "best.onnx"))
        browse = QPushButton("选择 .onnx")
        browse.clicked.connect(self.browse_onnx)
        self.reload_btn = QPushButton("读取 / 刷新")
        self.reload_btn.setProperty("kind", "primary")
        self.reload_btn.clicked.connect(self.start_inspect)
        row.addWidget(self.path_edit, 1)
        row.addWidget(browse)
        row.addWidget(self.reload_btn)
        lay.addLayout(row)

        meta_row = QHBoxLayout()
        self.input_label = QLabel("输入节点：")
        self.input_combo = QComboBox()
        self.input_combo.setEditable(True)
        self.input_combo.setMinimumWidth(180)
        self.input_combo.addItem(config.input_nodes[0] if config.input_nodes else "images")
        self.input_combo.setCurrentText(config.input_nodes[0] if config.input_nodes else "images")
        self.filter_edit = QLineEdit()
        self.filter_edit.setPlaceholderText("按张量名过滤候选...")
        self.filter_edit.setMaximumWidth(260)
        self.filter_edit.textChanged.connect(self.apply_filter)
        self.summary_label = QLabel("尚未读取模型")
        self.summary_label.setObjectName("SubTitle")
        meta_row.addWidget(self.input_label)
        meta_row.addWidget(self.input_combo)
        meta_row.addWidget(self.summary_label, 1)
        meta_row.addWidget(self.filter_edit)
        lay.addLayout(meta_row)

        self.progress = QProgressBar()
        self.progress.setRange(0, 0)
        self.progress.setVisible(False)
        self.progress.setMaximumHeight(8)
        lay.addWidget(self.progress)

        self.table = QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(["选择", "输出张量名 tensor_name", "shape", "生产者", "dst_perm", "rank 校验"])
        self.table.verticalHeader().setVisible(False)
        self.table.setAlternatingRowColors(True)
        self.table.setShowGrid(False)
        self.table.setColumnWidth(0, 56)
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Fixed)
        self.table.horizontalHeader().setDefaultAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(4, QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(5, QHeaderView.ResizeToContents)
        self.table.itemChanged.connect(self.refresh_validation)
        lay.addWidget(self.table, 1)

        tips = QLabel("提示：常规四维特征图多用 [0, 2, 3, 1]；三维输出多用 [0, 2, 1]；output1 等二维/特殊节点用 [0, 1, 2, 3]。修改 IMG_SIZE 后建议重新读取核对。")
        tips.setWordWrap(True)
        tips.setObjectName("SubTitle")
        lay.addWidget(tips)

        bottom = QHBoxLayout()
        self.netron_btn = QPushButton("用 Netron 打开")
        self.netron_btn.clicked.connect(self.open_netron)
        cancel_btn = QPushButton("取消")
        cancel_btn.clicked.connect(self.reject)
        self.apply_btn = QPushButton("应用所选节点")
        self.apply_btn.setProperty("kind", "primary")
        self.apply_btn.clicked.connect(self.accept)
        bottom.addWidget(self.netron_btn)
        bottom.addStretch(1)
        bottom.addWidget(cancel_btn)
        bottom.addWidget(self.apply_btn)
        lay.addLayout(bottom)
        self.refresh_validation()

    def browse_onnx(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "选择 ONNX 模型", self.path_edit.text(), "ONNX 模型 (*.onnx)")
        if path:
            self.path_edit.setText(path)
            self.start_inspect()

    def start_inspect(self) -> None:
        if self.worker is not None and self.worker.isRunning():
            return
        path = self.path_edit.text().strip()
        if not Path(path).is_file():
            QMessageBox.warning(self, "文件不存在", f"找不到 ONNX 文件：\n{path}")
            return
        preferred = [n for n, _ in self.config.output_nodes]
        self.worker = OnnxInspectThread(path, preferred, self)
        self.worker.done.connect(self.on_inspect_done)
        self.worker.failed.connect(self.on_inspect_failed)
        self.progress.setVisible(True)
        self.reload_btn.setEnabled(False)
        self.worker.start()

    def on_inspect_done(self, info: dict) -> None:
        self.info = info
        self.progress.setVisible(False)
        self.reload_btn.setEnabled(True)
        self.input_combo.blockSignals(True)
        self.input_combo.clear()
        for item in info["inputs"]:
            self.input_combo.addItem(item["name"])
        for item in info["inputs"]:
            if item["name"] == self.config.input_nodes[0]:
                self.input_combo.setCurrentText(item["name"])
                break
        self.input_combo.blockSignals(False)

        preferred_names = {n for n, _ in self.config.output_nodes}
        self.table.blockSignals(True)
        self.table.setRowCount(0)
        for cand in info["candidates"]:
            r = self.table.rowCount()
            self.table.insertRow(r)
            check_item = QTableWidgetItem()
            preselect = cand["recommended"] or cand["name"] in preferred_names
            check_item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsUserCheckable)
            check_item.setCheckState(Qt.Checked if preselect else Qt.Unchecked)
            check_item.setTextAlignment(Qt.AlignCenter)
            self.table.setItem(r, 0, check_item)
            name_item = QTableWidgetItem(cand["name"])
            name_item.setToolTip(cand["name"])
            self.table.setItem(r, 1, name_item)
            self.table.setItem(r, 2, QTableWidgetItem(cand["shape_text"]))
            self.table.setItem(r, 3, QTableWidgetItem(f"{cand['producer']} (#{cand['op_index']})"))
            perm_combo = QComboBox()
            perm_combo.setEditable(True)
            opts = []
            for p in [cand["default_perm"], [0, 2, 3, 1], [0, 2, 1], [0, 1, 2, 3]]:
                s = str(p).replace(" ", "")
                if s not in opts:
                    opts.append(s)
            for p in opts:
                perm_combo.addItem(p)
            perm_combo.setCurrentText(str(cand["default_perm"]).replace(" ", ""))
            perm_combo.currentTextChanged.connect(lambda _t: self.refresh_validation())
            self.table.setCellWidget(r, 4, perm_combo)
            self.table.setItem(r, 5, QTableWidgetItem(""))
        self.table.blockSignals(False)
        self.summary_label.setText(f"图输入 {len(info['inputs'])} 个 · 图节点 {info['node_count']} · 显示候选 {len(info['candidates'])}/{info['tensor_count']} 个张量")
        self.apply_filter()
        self.refresh_validation()

    def on_inspect_failed(self, error: str) -> None:
        self.progress.setVisible(False)
        self.reload_btn.setEnabled(True)
        QMessageBox.critical(self, "读取 ONNX 失败", error)

    def apply_filter(self) -> None:
        q = self.filter_edit.text().strip().lower()
        for r in range(self.table.rowCount()):
            name = self.table.item(r, 1).text().lower() if self.table.item(r, 1) else ""
            self.table.setRowHidden(r, bool(q and q not in name))

    def refresh_validation(self) -> None:
        selected = 0
        bad = 0
        ranks = {}
        if self.info:
            ranks = {c["name"]: c["rank"] for c in self.info["candidates"]}
        for r in range(self.table.rowCount()):
            check = self.table.item(r, 0)
            status_item = self.table.item(r, 5)
            if not check or not status_item:
                continue
            name = self.table.item(r, 1).text().strip()
            pw = self.table.cellWidget(r, 4)
            if pw is None:
                continue
            perm_text = pw.currentText().strip().replace(" ", "")
            try:
                import json
                perm = json.loads(perm_text)
                if not isinstance(perm, list) or sorted(perm) != list(range(len(perm))):
                    raise ValueError
                valid = not ranks.get(name) or len(perm) == ranks[name]
            except Exception:
                valid = False
            if check.checkState() == Qt.Checked:
                selected += 1
                if not valid:
                    bad += 1
            status_item.setText("通过" if valid else "rank/格式不符")
            status_item.setForeground(__import__("PySide6.QtGui", fromlist=["QColor"]).QColor("#16a34a" if valid else "#dc2626"))
        self.apply_btn.setEnabled(selected > 0 and bad == 0 and bool(self.table.rowCount()))
        self.summary_label.setText(f"已勾选 {selected} 个输出 · 异常 {bad} 个" + (f" · 模型图节点 {self.info['node_count']}" if self.info else ""))

    def selected_input_node(self) -> str:
        return self.input_combo.currentText().strip() or "images"

    def selected_output_nodes(self) -> list[list]:
        import json
        out = []
        for r in range(self.table.rowCount()):
            if self.table.item(r, 0).checkState() == Qt.Checked:
                name = self.table.item(r, 1).text().strip()
                perm = json.loads(self.table.cellWidget(r, 4).currentText().replace(" ", ""))
                out.append([name, perm])
        return out

    def open_netron(self) -> None:
        path = self.path_edit.text().strip()
        cmd = find_netron_command()
        if cmd:
            try:
                subprocess.Popen(cmd + [path])
                return
            except Exception as exc:
                QMessageBox.warning(self, "启动 Netron 失败", str(exc))
                return
        ret = QMessageBox.information(
            self, "未找到本地 Netron",
            "未在 PATH 中找到本地 netron 命令。为保护模型文件，不会自动上传。\n\n"
            "可选择：\n1. 在 yolo_env 执行 pip install netron 后重试（推荐）\n2. 手动在浏览器打开 https://netron.app 并拖入本地 ONNX 文件\n\n是否现在打开 netron.app 网页？",
            QMessageBox.Yes | QMessageBox.No,
        )
        if ret == QMessageBox.Yes:
            QDesktopServices.openUrl(QUrl("https://netron.app"))

    def reject(self) -> None:
        if self.worker is not None and self.worker.isRunning():
            QMessageBox.information(self, "正在读取", "ONNX 图解析尚未完成，请稍候再关闭。")
            return
        super().reject()
