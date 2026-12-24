from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import uuid
from datetime import datetime
from pathlib import Path

from PySide6.QtCore import QProcess, QProcessEnvironment, QSettings, QTimer, Qt, Signal
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import (
    QButtonGroup, QCheckBox, QComboBox, QFileDialog, QFrame, QHBoxLayout, QLabel,
    QListWidget, QMessageBox, QPushButton, QScrollArea, QStyle, QSystemTrayIcon,
    QVBoxLayout, QWidget, QMainWindow, QStackedWidget, QSizePolicy, QTableWidget,
)

from core.config import STAGE_LABELS, STAGES, PipelineConfig
from core.dataset import atomic_write_text, load_data_yaml, normalize_class_names
from core.events import EVENT_PREFIX
from core.pipeline import create_run_directory, load_run_state
from gui.config_page import ConfigPage
from gui.console_page import ConsolePage
from gui.dataset_page import DatasetPage
from gui.env_page import EnvPage
from gui.label_page import LabelPage
from gui.results_page import ResultsPage
from gui.theme import app_icon, apply_theme
from gui.widgets import Badge, ElideLabel, open_in_explorer
from gui.workers import FunctionWorker, running_threads

STAGE_FOR_MODE = {
    "full": ["train", "export", "extract", "quant"],
    "from_pt": ["export", "extract", "quant"],
    "from_onnx": ["extract", "quant"],
    "from_extracted_onnx": ["quant"],
}


class MainWindow(QMainWindow):
    def __init__(self, work_dir: str | Path, auto_check_env: bool = True) -> None:
        super().__init__()
        self.work_dir = Path(work_dir).resolve()
        self.code_root = Path(__file__).resolve().parent.parent
        self.current_run_dir: Path | None = None
        self.pipeline_proc: QProcess | None = None
        self.proc_buffer = ""
        self.prelabel_proc: QProcess | None = None
        self.prelabel_job_dir: Path | None = None
        self.prelabel_buffer = ""
        self._prelabel_last_msg = ""
        self._prelabel_last_error = ""
        self._received_finished_event = False
        self._calib_syncing = False
        self._mode_syncing = False
        self._closing = False
        self._close_requested = False
        self._close_timer = None
        self._docker_badge_worker = None
        self._docker_badge_seq = 0
        self.tray_icon: QSystemTrayIcon | None = None
        self._force_timer = QTimer(self)
        self._force_timer.setSingleShot(True)
        self._force_timer.timeout.connect(self._force_kill_pipeline)

        self.setWindowTitle("YOLO2MaixCAM2 Studio — 训练 / 标注 / MaixCAM2 部署工作台")
        self.resize(1440, 940)
        self.setMinimumSize(960, 680)
        icon = app_icon()
        self.setWindowIcon(icon)

        self._build_ui()
        self._load_initial_config()
        self._wire_signals()
        self.results_page.refresh_runs()

        if QSystemTrayIcon.isSystemTrayAvailable():
            try:
                self.tray_icon = QSystemTrayIcon(icon, self)
                self.tray_icon.setToolTip("YOLO2MaixCAM2 Studio")
                self.tray_icon.show()
            except Exception:
                self.tray_icon = None

        self.metrics_timer = QTimer(self)
        self.metrics_timer.setInterval(3000)
        self.metrics_timer.timeout.connect(self._periodic_refresh)

        if auto_check_env:
            QTimer.singleShot(400, self._auto_env_check_once)
            self.docker_badge_timer = QTimer(self)
            self.docker_badge_timer.setInterval(12000)
            self.docker_badge_timer.timeout.connect(self._refresh_docker_badge_light)
            self.docker_badge_timer.start()

    def _refresh_docker_badge_light(self) -> None:
        if self._close_requested or self._closing:
            return
        if self._docker_badge_worker is not None and self._docker_badge_worker.isRunning():
            return
        from core.env_check import is_docker_running
        self._docker_badge_seq += 1
        seq = self._docker_badge_seq
        w = FunctionWorker(is_docker_running, self)
        self._docker_badge_worker = w
        w.finished_ok.connect(lambda ok, s=seq: self._apply_light_docker_badge(ok) if s == self._docker_badge_seq else None)
        w.finished.connect(lambda w=w: setattr(self, "_docker_badge_worker", None) if self._docker_badge_worker is w else None)
        w.start()

    def _apply_light_docker_badge(self, docker_ok: bool) -> None:
        if docker_ok or not self.is_pipeline_running():
            if docker_ok:
                self.top_env_badge.set_status("Docker 正常", "success")
                self.sb_task_label.setText("Docker：运行中 · 7.0 复用")
            elif not self.is_pipeline_running():
                self.top_env_badge.set_status("Docker 未运行", "warning")
                self.sb_task_label.setText("Docker：未运行")

    def _auto_env_check_once(self) -> None:
        if not self._closing and not self._close_requested:
            self.env_page.start_check(False)

    def _finish_close_when_threads_done(self) -> None:
        if not running_threads():
            if self._close_timer is not None:
                self._close_timer.stop()
            self.close()

    def _build_ui(self) -> None:
        root = QWidget()
        root.setObjectName("workspaceRoot")
        self.setCentralWidget(root)
        root_h = QHBoxLayout(root)
        root_h.setContentsMargins(0, 0, 0, 0)
        root_h.setSpacing(0)

        sidebar = QFrame()
        sidebar.setObjectName("SideBar")
        sidebar.setFixedWidth(214)
        sidebar.setStyleSheet("QFrame#SideBar { background: #111c2e; border-right: 1px solid #1f2d44; } QLabel { color: #dbe5f3; } QLabel#BrandSub { color: #8292ab; font-size: 8pt; }")
        sb_lay = QVBoxLayout(sidebar)
        sb_lay.setContentsMargins(11, 12, 11, 12)
        sb_lay.setSpacing(4)

        brand_row = QHBoxLayout()
        brand_icon = QLabel()
        brand_icon.setAlignment(Qt.AlignCenter)
        brand_icon.setFixedSize(38, 38)
        brand_icon.setStyleSheet("background:transparent;")
        brand_icon.setPixmap(self.windowIcon().pixmap(36, 36))
        bt = QVBoxLayout()
        bt.setSpacing(1)
        btitle = QLabel("YOLO2MaixCAM2")
        btitle.setStyleSheet("color:#f8fafc;font-weight:700;font-size:11pt;")
        bsub = QLabel("MODEL STUDIO · AX620E")
        bsub.setObjectName("BrandSub")
        bt.addWidget(btitle)
        bt.addWidget(bsub)
        brand_row.addWidget(brand_icon)
        brand_row.addLayout(bt, 1)
        sb_lay.addLayout(brand_row)
        sb_lay.addSpacing(12)

        self.nav_group = QButtonGroup(self)
        self.nav_group.setExclusive(True)
        self.nav_buttons: dict[str, QPushButton] = {}
        self.stack = QStackedWidget()
        self.scroll_areas: dict[str, QScrollArea] = {}
        self.pages: dict[str, QWidget] = {}

        self.console_page = ConsolePage(self.work_dir)
        self.label_page = LabelPage(self.work_dir)
        self.dataset_page = DatasetPage(self.work_dir)
        self.config_page = ConfigPage(self.work_dir)
        self.results_page = ResultsPage(self.work_dir)
        self.env_page = EnvPage(self.work_dir)

        page_defs = [
            ("dashboard", "流水线控制台", self.console_page, "工作台"),
            ("label", "图片标注", self.label_page, None),
            ("dataset", "数据集与校准", self.dataset_page, None),
            ("config", "训练与转换", self.config_page, None),
            ("results", "结果与历史", self.results_page, "产物与系统"),
            ("env", "环境与镜像", self.env_page, None),
        ]
        current_group = None
        for key, title, page, group in page_defs:
            if group and group != current_group:
                gl = QLabel(group)
                gl.setObjectName("BrandSub")
                gl.setStyleSheet("color:#6f809b;font-size:8pt;padding:8px 10px 3px 10px;")
                sb_lay.addWidget(gl)
                current_group = group
            btn = QPushButton(title)
            btn.setProperty("kind", "nav")
            btn.setCheckable(True)
            btn.clicked.connect(lambda _checked=False, k=key: self.switch_page(k))
            self.nav_group.addButton(btn)
            self.nav_buttons[key] = btn
            sb_lay.addWidget(btn)

            scroll = QScrollArea()
            scroll.setWidgetResizable(True)
            scroll.setFrameShape(QFrame.NoFrame)
            scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
            scroll.setWidget(page)
            self.stack.addWidget(scroll)
            self.scroll_areas[key] = scroll
            self.pages[key] = page

        sb_lay.addStretch(1)
        info_box = QFrame()
        info_box.setObjectName("SideInfo")
        info_box.setStyleSheet("QFrame#SideInfo { background:#172338; border:1px solid #26354d; border-radius:8px; } QLabel { color:#a9b7cc; font-size:8pt; }")
        il = QVBoxLayout(info_box)
        il.setContentsMargins(10, 8, 10, 8)
        il.setSpacing(4)
        self.sb_work_label = ElideLabel(f"目录：{self.work_dir.name}", Qt.ElideRight)
        self.sb_env_label = ElideLabel("Conda：yolo_env", Qt.ElideRight)
        self.sb_task_label = ElideLabel("任务：单任务保护", Qt.ElideRight)
        for w in (self.sb_work_label, self.sb_env_label, self.sb_task_label):
            w.setTextInteractionFlags(Qt.NoTextInteraction)
            il.addWidget(w)
        sb_lay.addWidget(info_box)
        root_h.addWidget(sidebar)

        right = QWidget()
        right_v = QVBoxLayout(right)
        right_v.setContentsMargins(0, 0, 0, 0)
        right_v.setSpacing(0)

        topbar = QFrame()
        topbar.setObjectName("TopBar")
        topbar.setFixedHeight(58)
        topbar.setStyleSheet("QFrame#TopBar { background:#ffffff; border-bottom:1px solid #e2e8f0; }")
        tb = QHBoxLayout(topbar)
        tb.setContentsMargins(14, 0, 14, 0)
        tb.setSpacing(6)
        prof_l = QLabel("配置方案")
        prof_l.setMinimumWidth(0)
        tb.addWidget(prof_l)
        self.profile_combo = QComboBox()
        self.profile_combo.setMinimumWidth(130)
        self.profile_combo.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)
        self.profile_combo.activated.connect(self.on_profile_selected)
        refresh_profile_btn = QPushButton("刷新")
        refresh_profile_btn.setToolTip("刷新配置方案列表")
        refresh_profile_btn.clicked.connect(self.refresh_profiles)
        save_as_btn = QPushButton("另存方案")
        save_as_btn.clicked.connect(self.save_profile_as)
        import_btn = QPushButton("导入方案")
        import_btn.clicked.connect(self.import_profile)
        tb.addWidget(self.profile_combo)
        tb.addWidget(refresh_profile_btn)
        tb.addWidget(import_btn)
        tb.addWidget(save_as_btn)
        tb.addStretch(1)
        self.notify_cb = QCheckBox("完成提醒")
        self.notify_cb.setToolTip("完成后声音与系统托盘提醒")
        self.notify_cb.setChecked(True)
        tb.addWidget(self.notify_cb)
        self.top_env_badge = Badge("环境检测中", "info")
        tb.addWidget(self.top_env_badge)
        right_v.addWidget(topbar)

        body_wrap = QWidget()
        bw = QHBoxLayout(body_wrap)
        bw.setContentsMargins(0, 0, 0, 0)
        bw.addWidget(self.stack)
        right_v.addWidget(body_wrap, 1)

        run_bar = QFrame()
        run_bar.setObjectName("RunBar")
        run_bar.setFixedHeight(68)
        run_bar.setStyleSheet("QFrame#RunBar { background:#ffffff; border-top:1px solid #cfd8e6; }")
        rb = QHBoxLayout(run_bar)
        rb.setContentsMargins(18, 0, 18, 0)
        self.run_badge = Badge("就绪", "success")
        rb.addWidget(self.run_badge)
        status_box = QVBoxLayout()
        self.run_title_label = ElideLabel("就绪 · 检查配置后可开始流水线", Qt.ElideMiddle)
        self.run_title_label.setStyleSheet("font-weight:650;font-size:10pt;")
        self.run_sub_label = ElideLabel("后台在独立工作进程中执行，关闭单个页面不会中断任务", Qt.ElideMiddle)
        self.run_sub_label.setObjectName("SubTitle")
        status_box.addWidget(self.run_title_label)
        status_box.addWidget(self.run_sub_label)
        rb.addLayout(status_box, 1)

        self.open_run_btn = QPushButton("打开运行目录")
        self.open_run_btn.clicked.connect(lambda: open_in_explorer(self.current_run_dir or self.work_dir))
        self.retry_btn = QPushButton("从失败步骤重试")
        self.retry_btn.setEnabled(False)
        self.retry_btn.clicked.connect(lambda: self.retry_pipeline())
        self.cancel_btn = QPushButton("取消任务")
        self.cancel_btn.setProperty("kind", "danger")
        self.cancel_btn.setEnabled(False)
        self.cancel_btn.clicked.connect(self.cancel_pipeline)
        self.start_btn = QPushButton("开始流水线")
        self.start_btn.setProperty("kind", "primary")
        self.start_btn.clicked.connect(self.start_pipeline)
        for b in (self.open_run_btn, self.retry_btn, self.cancel_btn, self.start_btn):
            rb.addWidget(b)
        right_v.addWidget(run_bar)
        root_h.addWidget(right, 1)

        self.statusBar().setStyleSheet("QStatusBar { background:#f8fafc; color:#475569; }")
        for t in self.findChildren(QTableWidget):
            t.verticalHeader().setVisible(False)
            t.setAlternatingRowColors(True)
            t.setShowGrid(False)
            t.setMinimumWidth(0)
            t.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
            t.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Expanding)
        for pg in self.pages.values():
            pg.setMinimumWidth(0)
        self.refresh_profiles()
        self.switch_page("dashboard")

    def _load_initial_config(self) -> None:
        last_path = self.work_dir / "profiles" / "last_gui_config.json"
        cfg = PipelineConfig()
        if last_path.is_file():
            try:
                cfg = PipelineConfig.load(last_path)
            except Exception:
                cfg = PipelineConfig()
        self.config_page.load_config(cfg)
        ds_path = self.config_page.resolve_dataset_path()
        self.dataset_page.set_dataset_dir(str(ds_path))
        self.dataset_page.set_calibration(self.config_page.get_calibration())
        self.console_page.run_mode_combo.blockSignals(True)
        self.console_page.run_mode_combo.setCurrentIndex(max(0, self.console_page.run_mode_combo.findData(cfg.run_mode)))
        self.console_page.run_mode_combo.blockSignals(False)

    def _wire_signals(self) -> None:
        self.config_page.calibrationChanged.connect(lambda: self._sync_calibration("config"))
        self.dataset_page.calibrationChanged.connect(lambda _d: self._sync_calibration("dataset"))
        self.config_page.dataset_edit.textChanged.connect(self._sync_dataset_dir_to_dataset_page)
        self.config_page.run_mode_combo.currentIndexChanged.connect(self._sync_mode_from_config)

        self.console_page.run_mode_combo.currentIndexChanged.connect(self._sync_mode_from_console)

        self.label_page.requestPrelabel.connect(self.start_prelabel)
        self.label_page.cancelPrelabelRequested.connect(self.cancel_prelabel)
        self.label_page.datasetSnapshotCreated.connect(self.on_dataset_snapshot_created)
        self.label_page.logMessage.connect(lambda src, msg: self.console_page.log_panel.append_log(src, msg))

        self.dataset_page.datasetUsedForTraining.connect(self.use_dataset_for_training)
        self.dataset_page.openPoolBuilderRequested.connect(self.open_pool_builder_from_dataset_page)
        self.env_page.logMessage.connect(lambda src, msg: self.console_page.log_panel.append_log(src, msg))

        self.results_page.loadRunRequested.connect(self.load_run_into_console)
        self.results_page.retryRunRequested.connect(self.retry_specific_run)
        self.results_page.continueFromPtRequested.connect(self.continue_from_pt)

    def pipeline_config_snapshot(self) -> PipelineConfig:
        try:
            return self.config_page.to_config()
        except Exception:
            return PipelineConfig()

    @property
    def torch_summary_text(self) -> str:
        return self.env_page.torch_summary_text

    def switch_page(self, key: str) -> None:
        if key not in self.scroll_areas:
            return
        self.stack.setCurrentWidget(self.scroll_areas[key])
        for k, b in self.nav_buttons.items():
            b.blockSignals(True)
            b.setChecked(k == key)
            b.blockSignals(False)
        if key == "label":
            self.label_page.on_page_entered()
        elif key == "dataset":
            self.dataset_page.on_page_entered()
        elif key == "results":
            self.results_page.refresh_runs()
        elif key == "env":
            self.env_page.on_page_entered()

    def _sync_calibration(self, source: str) -> None:
        if self._calib_syncing:
            return
        self._calib_syncing = True
        try:
            if source == "config":
                self.dataset_page.set_calibration(self.config_page.get_calibration())
            else:
                self.config_page.set_calibration(self.dataset_page.get_calibration())
        finally:
            self._calib_syncing = False

    def _sync_dataset_dir_to_dataset_page(self, text: str) -> None:
        if not self._calib_syncing:
            self.dataset_page.dataset_edit.setText(text)

    def _sync_mode_from_config(self) -> None:
        if self._mode_syncing:
            return
        self._mode_syncing = True
        idx = self.console_page.run_mode_combo.findData(self.config_page.run_mode_combo.currentData())
        if idx >= 0:
            self.console_page.run_mode_combo.setCurrentIndex(idx)
        self._mode_syncing = False

    def _sync_mode_from_console(self) -> None:
        if self._mode_syncing:
            return
        self._mode_syncing = True
        self.config_page.set_run_mode(self.console_page.run_mode_combo.currentData())
        self._mode_syncing = False

    def refresh_profiles(self) -> None:
        pdir = self.work_dir / "profiles"
        pdir.mkdir(parents=True, exist_ok=True)
        self.profile_combo.blockSignals(True)
        self.profile_combo.clear()
        self.profile_combo.addItem("当前会话自动记忆配置", "")
        for p in sorted(pdir.glob("*.json")):
            if p.name == "last_gui_config.json":
                continue
            self.profile_combo.addItem(p.stem, str(p))
        self.profile_combo.blockSignals(False)

    def on_profile_selected(self, index: int) -> None:
        path = self.profile_combo.itemData(index)
        if not path:
            return
        try:
            self.config_page.load_config(PipelineConfig.load(path))
            self.statusBar().showMessage(f"已加载配置方案：{path}", 6000)
        except Exception as exc:
            QMessageBox.warning(self, "方案加载失败", str(exc))

    def save_profile_as(self) -> None:
        self.config_page.save_profile_dialog()
        self.refresh_profiles()

    def import_profile(self) -> None:
        self.config_page.load_profile_dialog()
        self.refresh_profiles()

    def refresh_top_env_badge(self, info: dict) -> None:
        if info.get("docker_running"):
            self.top_env_badge.set_status("Docker 正常", "success")
            self.sb_task_label.setText("Docker：运行中 · 单任务保护")
        else:
            self.top_env_badge.set_status("Docker 未运行", "warning")
            self.sb_task_label.setText("Docker：未运行")
        py = info.get("python") or {}
        if py.get("conda_env"):
            self.sb_env_label.setText(f"Conda：{py['conda_env']}")

    def use_dataset_for_training(self, path: str) -> None:
        self.config_page.dataset_edit.setText(path)
        self.statusBar().showMessage(f"已将训练数据集目录设为：{path}", 8000)

    def on_dataset_snapshot_created(self, path: str) -> None:
        self.use_dataset_for_training(path)
        self.dataset_page.set_dataset_dir(path)
        self.dataset_page.scan_now()

    def open_pool_builder_from_dataset_page(self) -> None:
        self.switch_page("label")
        self.label_page.open_build_dialog()

    def is_pipeline_running(self) -> bool:
        return self.pipeline_proc is not None and self.pipeline_proc.state() != QProcess.NotRunning

    def is_prelabel_running(self) -> bool:
        return self.prelabel_proc is not None and self.prelabel_proc.state() != QProcess.NotRunning

    def _child_environment(self) -> QProcessEnvironment:
        env = QProcessEnvironment.systemEnvironment()
        old = env.value("PYTHONPATH", "")
        env.insert("PYTHONPATH", str(self.code_root) + (os.pathsep + old if old else ""))
        env.insert("PYTHONUTF8", "1")
        env.insert("PYTHONIOENCODING", "utf-8")
        env.insert("PYTHONUNBUFFERED", "1")
        return env

    def _persist_last_config(self, cfg: PipelineConfig) -> None:
        try:
            cfg.save(self.work_dir / "profiles" / "last_gui_config.json")
        except Exception:
            pass

    def start_pipeline(self) -> None:
        if self.is_pipeline_running():
            return
        if self.is_prelabel_running():
            QMessageBox.information(self, "预标注运行中", "AI 预标注正在后台运行。为避免 CPU/GPU 争抢，请等待其完成或先取消预标注。")
            return
        if self.env_page.is_busy():
            QMessageBox.information(self, "镜像任务运行中", "环境页正在执行 docker pull/build/load，请等待完成后再启动流水线。")
            return
        cfg = self.config_page.to_config()
        cfg.run_mode = self.console_page.run_mode_combo.currentData() or cfg.run_mode
        errors = cfg.validation_errors(self.work_dir, STAGE_FOR_MODE[cfg.run_mode])
        if errors:
            QMessageBox.warning(self, "运行前检查未通过", "\n".join("- " + e for e in errors))
            self.switch_page("config")
            return
        self._persist_last_config(cfg)
        run_dir = create_run_directory(self.work_dir, cfg)
        self.current_run_dir = run_dir
        self.results_page.active_run_dir = str(run_dir)
        self.console_page.reset_for_run(run_dir, cfg)
        self._launch_pipeline(run_dir, retry=False)

    def _launch_pipeline(self, run_dir: Path, retry: bool) -> None:
        self._received_finished_event = False
        self.proc_buffer = ""
        (run_dir / "CANCEL_REQUESTED").unlink(missing_ok=True)
        self.pipeline_proc = QProcess(self)
        self.pipeline_proc.setWorkingDirectory(str(self.work_dir))
        self.pipeline_proc.setProcessEnvironment(self._child_environment())
        self.pipeline_proc.setProcessChannelMode(QProcess.MergedChannels)
        self.pipeline_proc.readyReadStandardOutput.connect(self._on_pipeline_output)
        self.pipeline_proc.finished.connect(self._on_pipeline_process_finished)
        self.pipeline_proc.errorOccurred.connect(self._on_pipeline_error)
        args = ["-m", "core.worker", "--run-dir", str(run_dir)] + (["--retry"] if retry else [])
        self.pipeline_proc.start(sys.executable, args)
        self.metrics_timer.start()
        self.run_badge.set_status("运行中", "info")
        self.run_title_label.setText(("重试任务" if retry else "启动流水线") + f"：{run_dir.name}")
        self.run_sub_label.setText("独立工作进程运行中，可切换到标注或数据集页面继续工作")
        self.start_btn.setEnabled(False)
        self.cancel_btn.setEnabled(True)
        self.cancel_btn.setText("取消任务")
        self.retry_btn.setEnabled(False)
        self.switch_page("dashboard")

    def _on_pipeline_output(self) -> None:
        if self.pipeline_proc is None:
            return
        data = bytes(self.pipeline_proc.readAllStandardOutput()).decode("utf-8", errors="replace")
        self.proc_buffer += data
        while "\n" in self.proc_buffer:
            line, self.proc_buffer = self.proc_buffer.split("\n", 1)
            self._handle_worker_line(line.rstrip("\r"))

    def _handle_worker_line(self, line: str) -> None:
        if not line.strip():
            return
        if line.startswith(EVENT_PREFIX):
            try:
                ev = json.loads(line[len(EVENT_PREFIX):])
            except Exception:
                self.console_page.log_panel.append_log("system", line)
                return
            self._dispatch_pipeline_event(ev)
        else:
            self.console_page.log_panel.append_log("system", line)
            self.run_sub_label.setText(line[-150:])

    def _dispatch_pipeline_event(self, ev: dict) -> None:
        self.console_page.handle_event(ev)
        t = ev.get("type")
        if t == "log":
            msg = ev.get("message", "")
            if "镜像检查通过" in msg or "容器已启动" in msg:
                self.top_env_badge.set_status("Docker 正常", "success")
            if msg.strip():
                self.run_sub_label.setText(msg[-150:])
        elif t == "stage_started":
            idx = int(ev.get("index", 1))
            total = int(ev.get("total", 4))
            self.run_title_label.setText(f"阶段 {idx}/{total}：{ev.get('label', ev.get('stage'))} · 执行中")
        elif t == "stage_done":
            self.run_title_label.setText(f"已完成：{ev.get('label', ev.get('stage'))}")
        elif t == "pipeline_finished":
            self._received_finished_event = True
            ok = bool(ev.get("ok"))
            cancelled = bool(ev.get("cancelled"))
            if ok:
                self.run_badge.set_status("已完成", "success")
                self.run_title_label.setText("全部完成：已生成 .axmodel 与 .mud")
                self.run_sub_label.setText(f"交付目录：{ev.get('release_dir', '')}")
                self._notify_completion("流水线执行完成", f"MaixCAM2 模型已生成：\n{ev.get('release_dir', '')}", success=True)
            else:
                self.run_badge.set_status("已取消" if cancelled else "失败", "warning" if cancelled else "danger")
                self.run_title_label.setText("任务已取消（前置产物已保留）" if cancelled else "任务执行失败（可从失败步骤重试）")
                self.run_sub_label.setText(ev.get("message", "")[:220])
                if not cancelled:
                    self._notify_completion("流水线执行失败", ev.get("message", "")[:400], success=False)

    def _on_pipeline_error(self, error) -> None:
        self.console_page.log_panel.append_log("system", f"QProcess 错误: {error}")

    def _on_pipeline_process_finished(self, code: int, _status) -> None:
        if self.pipeline_proc is not None:
            rest = bytes(self.pipeline_proc.readAllStandardOutput()).decode("utf-8", errors="replace")
            for line in (self.proc_buffer + rest).split("\n"):
                self._handle_worker_line(line)
        self.proc_buffer = ""
        self.metrics_timer.stop()

        run_dir = self.current_run_dir
        if run_dir and (run_dir / "run_state.json").is_file():
            try:
                state = load_run_state(run_dir)
            except Exception:
                state = {}
            if state.get("status") == "running" or (state.get("status") == "queued" and code != 0):
                state["status"] = "failed" if code != 130 else "cancelled"
                state["error"] = state.get("error") or f"工作进程异常退出，exit code={code}"
                state["finished_at"] = datetime.now().isoformat(timespec="seconds")
                atomic_write_text(run_dir / "run_state.json", json.dumps(state, ensure_ascii=False, indent=2))
            if not self._received_finished_event:
                ok = state.get("status") == "completed"
                cancelled = state.get("status") == "cancelled"
                synthetic = {
                    "type": "pipeline_finished", "time": datetime.now().strftime("%H:%M:%S"),
                    "message": state.get("error") or ("全流程完成" if ok else "任务已结束"),
                    "ok": ok, "cancelled": cancelled, "failed_stage": state.get("failed_stage"),
                    "release_dir": state.get("artifacts", {}).get("release_dir", str(run_dir / "release")),
                }
                self._dispatch_pipeline_event(synthetic)

        self.pipeline_proc = None
        self.start_btn.setEnabled(True)
        self.cancel_btn.setEnabled(False)
        self.cancel_btn.setText("取消任务")
        status = "completed"
        if run_dir and (run_dir / "run_state.json").is_file():
            try:
                status = load_run_state(run_dir).get("status", "completed")
            except Exception:
                status = "failed"
        self.retry_btn.setEnabled(status in ("failed", "cancelled", "interrupted"))
        self.results_page.active_run_dir = ""
        self.results_page.refresh_runs(prefer_key=str(run_dir) if run_dir else "")
        QTimer.singleShot(800, self._refresh_docker_badge_light)

    def cancel_pipeline(self) -> None:
        if not self.is_pipeline_running() or self.current_run_dir is None:
            return
        ret = QMessageBox.question(self, "取消任务", "确定取消当前任务吗？\n\n工作进程会停止并清理本任务的 Docker 容器；已完成的训练与 ONNX 产物会保留，之后可点击「从失败步骤重试」。")
        if ret != QMessageBox.Yes:
            return
        atomic_write_text(self.current_run_dir / "CANCEL_REQUESTED", "1")
        self.cancel_btn.setEnabled(False)
        self.cancel_btn.setText("正在取消...")
        self.run_sub_label.setText("已发送取消请求，正在停止容器并清理...")
        self._force_timer.start(18000)

    def _force_kill_pipeline(self) -> None:
        if self.is_pipeline_running():
            self.console_page.log_panel.append_log("system", "工作进程 18 秒内未退出，执行强制结束并清理标记容器。")
            run_id = self.current_run_dir.name if self.current_run_dir else ""
            try:
                self.pipeline_proc.kill()
            except Exception:
                pass
            if run_id:
                self._cleanup_docker_by_label("yolo2maix.run", run_id)

    @staticmethod
    def _cleanup_docker_by_label(key: str, value: str) -> None:
        try:
            p = subprocess.run(["docker", "ps", "-aq", "--filter", f"label={key}={value}"], capture_output=True, text=True, timeout=6)
            ids = [x.strip() for x in (p.stdout or "").splitlines() if x.strip()]
            if ids:
                subprocess.run(["docker", "rm", "-f", *ids], capture_output=True, timeout=15)
        except Exception:
            pass

    def retry_pipeline(self, explicit_run: Path | None = None) -> None:
        if self.is_pipeline_running() or self.is_prelabel_running():
            return
        rd = explicit_run or self.current_run_dir
        if rd is None or not (rd / "run_state.json").is_file():
            failed = [r for r in self.results_page.records if not r.get("legacy") and self.results_page._effective_status(r) in ("failed", "cancelled", "interrupted")]
            if failed:
                rd = Path(failed[0]["run_dir"])
            else:
                QMessageBox.information(self, "没有可重试任务", "请先选择一个失败或取消的运行记录。")
                return
        st = load_run_state(rd)
        if st.get("status") == "running" and (rd / "RUNNING.lock").exists():
            QMessageBox.information(self, "任务运行中", "该任务仍处于运行状态，不能重复启动。")
            return

        try:
            prior_cfg = PipelineConfig.load(rd / "config.json")
            gui_cfg = self.config_page.to_config()
        except Exception as exc:
            QMessageBox.warning(self, "配置读取失败", str(exc))
            return
        gui_cfg.run_mode = prior_cfg.run_mode
        gui_cfg.source_artifact = prior_cfg.source_artifact

        logs_dir = rd / "logs"
        logs_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        if (rd / "config.json").exists():
            shutil.copy2(rd / "config.json", logs_dir / f"config_before_retry_{stamp}.json")
        gui_cfg.save(rd / "config.json")
        self.current_run_dir = rd
        self.results_page.active_run_dir = str(rd)
        self.console_page.reset_for_run(rd, gui_cfg)
        for stg in st.get("completed_stages", []):
            if stg in self.console_page.stage_cards:
                self.console_page.stage_cards[stg].set_state("done", "已完成", f"复用已有产物：{STAGE_LABELS[stg]}", file_text="来自本运行目录")
        self.console_page.log_panel.append_log("system", f"重试模式：将复用已完成阶段 {st.get('completed_stages', [])}，仅执行剩余阶段")
        self._launch_pipeline(rd, retry=True)

    def retry_specific_run(self, key: str) -> None:
        rd = Path(key)
        try:
            cfg = PipelineConfig.load(rd / "config.json")
            self.config_page.load_config(cfg)
        except Exception as exc:
            QMessageBox.warning(self, "载入任务配置失败", str(exc))
            return
        self.retry_pipeline(rd)

    def load_run_into_console(self, key: str) -> None:
        if self.is_pipeline_running():
            QMessageBox.information(self, "任务运行中", "当前有流水线正在运行，请等待结束后再载入历史运行到控制台。")
            return
        rd = Path(key)
        if not (rd / "run_state.json").is_file():
            return
        st = load_run_state(rd)
        try:
            cfg = PipelineConfig.load(rd / "config.json")
        except Exception:
            cfg = None
        self.current_run_dir = rd
        self.console_page.reset_for_run(rd, cfg)
        completed = st.get("completed_stages", [])
        for s, card in self.console_page.stage_cards.items():
            if s in completed:
                card.set_state("done", "已完成", "此阶段产物已生成（历史记录）", file_text="已生成")
        failed_stage = st.get("failed_stage")
        if failed_stage in self.console_page.stage_cards and st.get("status") == "failed":
            self.console_page.stage_cards[failed_stage].set_state("error", "失败", "此步骤失败", file_text=st.get("error", ""))
        if "quant" in completed:
            self.console_page.npu_box.set_status("done", "NPU2 .axmodel 已生成")
            self.console_page.vnpu_box.set_status("done", "VNPU1 .axmodel 已生成")
        self.console_page.run_info_label.setText(f"历史运行：{rd}（只读查看；底部重试会以当前配置页参数继续未完成步骤）")
        log_file = rd / "logs" / "pipeline.log"
        if log_file.is_file():
            lines = log_file.read_text(encoding="utf-8", errors="replace").splitlines()[-900:]
            pattern = re.compile(r"^(\d\d:\d\d:\d\d) \[([^\]]+)\] (.*)$")
            for ln in lines:
                m = pattern.match(ln)
                if m:
                    self.console_page.log_panel.append_log(m.group(2), m.group(3), m.group(1))
                else:
                    self.console_page.log_panel.append_log("system", ln)
        self.console_page.refresh_metrics_from_run()
        st_key = st.get("status", "")
        self.run_badge.set_status({"completed": "已完成", "failed": "失败", "cancelled": "已取消", "running": "运行中"}.get(st_key, st_key), {"completed": "success", "failed": "danger", "cancelled": "warning", "running": "info"}.get(st_key, "neutral"))
        self.run_title_label.setText(f"查看历史运行：{rd.name}")
        self.run_sub_label.setText(st.get("error") or f"已完成阶段：{', '.join(completed)}")
        self.retry_btn.setEnabled((not self.is_pipeline_running()) and st_key in ("failed", "cancelled", "interrupted"))
        self.switch_page("dashboard")

    def continue_from_pt(self, best_pt: str) -> None:
        p = Path(best_pt)
        self.config_page.set_run_mode("from_pt")
        self.config_page.source_artifact_edit.setText(str(p))
        self.console_page.run_mode_combo.setCurrentIndex(self.console_page.run_mode_combo.findData("from_pt"))
        self.switch_page("config")
        self.statusBar().showMessage(f"已设置从权重继续导出与量化：{best_pt}", 8000)

    def start_prelabel(self, opts: dict) -> None:
        if self.is_pipeline_running() or self.is_prelabel_running():
            QMessageBox.information(self, "已有任务运行", "请等待当前流水线或预标注任务结束后再启动预标注。")
            return
        if self.env_page.is_busy():
            QMessageBox.information(self, "镜像任务运行中", "环境页正在执行 Docker 命令，请稍后重试。")
            return
        pool = self.label_page.ensure_pool()
        items = [it for it in pool.list_items() if it["editable"]]
        if opts.get("scope", "unlabeled") == "unlabeled":
            targets = [it for it in items if it["base_status"] == "unlabeled"]
        else:
            targets = items
        if not targets:
            QMessageBox.information(self, "无需预标注", "所选范围内没有可处理的未标注检测框图片。")
            return
        model_path = Path(opts["model_path"])
        if not model_path.is_absolute():
            model_path = (self.work_dir / model_path).resolve()
        else:
            model_path = model_path.resolve()
        if not model_path.is_file():
            QMessageBox.warning(self, "模型不存在", f"找不到预标注模型：\n{model_path}")
            return

        job_id = datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:5]
        job_dir = self.work_dir / "runs" / "prelabel_jobs" / job_id
        job_dir.mkdir(parents=True, exist_ok=True)
        cancel_file = job_dir / "CANCEL_REQUESTED"
        cfg = self.pipeline_config_snapshot()
        job = dict(opts)
        job.update({
            "pool_root": str(pool.root),
            "work_dir": str(self.work_dir),
            "model_path": str(model_path),
            "train_image": cfg.train_image,
            "cancel_file": str(cancel_file),
            "device": "cpu",
            "targets": [{"filename": it["filename"], "image_path": it["image_path"]} for it in targets],
        })
        job_file = job_dir / "job.json"
        atomic_write_text(job_file, json.dumps(job, ensure_ascii=False, indent=2))

        self.prelabel_job_dir = job_dir
        self.prelabel_buffer = ""
        self._prelabel_last_msg = f"预标注已启动，共 {len(targets)} 张图片"
        self._prelabel_last_error = ""
        self.prelabel_proc = QProcess(self)
        self.prelabel_proc.setWorkingDirectory(str(self.work_dir))
        self.prelabel_proc.setProcessEnvironment(self._child_environment())
        self.prelabel_proc.setProcessChannelMode(QProcess.MergedChannels)
        self.prelabel_proc.readyReadStandardOutput.connect(self._on_prelabel_output)
        self.prelabel_proc.finished.connect(self._on_prelabel_finished)
        self.label_page.set_prelabel_running(True)
        self.label_page.logMessage.emit("prelabel", f"开始 AI 预标注：{model_path.name}，{len(targets)} 张目标图片")
        self.prelabel_proc.start(sys.executable, ["-m", "core.prelabel", "--job", str(job_file)])

    def _on_prelabel_output(self) -> None:
        if self.prelabel_proc is None:
            return
        data = bytes(self.prelabel_proc.readAllStandardOutput()).decode("utf-8", errors="replace")
        self.prelabel_buffer += data
        while "\n" in self.prelabel_buffer:
            line, self.prelabel_buffer = self.prelabel_buffer.split("\n", 1)
            self._handle_prelabel_line(line.rstrip("\r"))

    def _handle_prelabel_line(self, line: str) -> None:
        if not line.strip():
            return
        if line.startswith(EVENT_PREFIX):
            try:
                ev = json.loads(line[len(EVENT_PREFIX):])
            except Exception:
                return
            self.label_page.on_prelabel_event(ev)
            t = ev.get("type")
            if t == "log":
                self.label_page.logMessage.emit("prelabel", ev.get("message", ""))
            elif t == "prelabel_progress":
                self.label_page.logMessage.emit("prelabel", ev.get("message", ""))
            elif t == "job_finished":
                self._prelabel_last_error = ev.get("error", "")
                self._prelabel_last_msg = ev.get("message", self._prelabel_last_msg)
        else:
            self.label_page.logMessage.emit("prelabel", line)

    def cancel_prelabel(self) -> None:
        if not self.is_prelabel_running() or self.prelabel_job_dir is None:
            return
        atomic_write_text(self.prelabel_job_dir / "CANCEL_REQUESTED", "1")
        self.label_page.logMessage.emit("prelabel", "已发送预标注取消请求...")

    def _on_prelabel_finished(self, code: int, _status) -> None:
        if self.prelabel_proc is not None:
            rest = bytes(self.prelabel_proc.readAllStandardOutput()).decode("utf-8", errors="replace")
            for line in (self.prelabel_buffer + rest).split("\n"):
                self._handle_prelabel_line(line)
        cancel_requested = bool(self.prelabel_job_dir and (self.prelabel_job_dir / "CANCEL_REQUESTED").exists())
        ok = code == 0 and not cancel_requested
        cancelled = cancel_requested or code == 130
        self.prelabel_proc = None
        msg = self._prelabel_last_msg if ok else (self._prelabel_last_error or ("已取消，已生成的建议仍保留在建议文件中" if cancelled else f"预标注进程退出码 {code}"))
        self.label_page.on_prelabel_finished(ok, cancelled, msg)
        self.results_page.refresh_runs()
        self._notify_completion("AI 预标注结束" if ok else ("AI 预标注已取消" if cancelled else "AI 预标注失败"), msg, success=ok)

    def _periodic_refresh(self) -> None:
        if self.is_pipeline_running():
            self.console_page.refresh_metrics_from_run()

    def _notify_completion(self, title: str, message: str, success: bool) -> None:
        self.statusBar().showMessage(f"{title} — {message[:120]}", 12000)
        if not self.notify_cb.isChecked():
            return
        try:
            from PySide6.QtWidgets import QApplication
            QApplication.beep()
            if self.tray_icon is not None and self.tray_icon.isVisible():
                icon = QSystemTrayIcon.MessageIcon.Information if success else QSystemTrayIcon.MessageIcon.Warning
                self.tray_icon.showMessage(title, message[:400], icon, 10000)
        except Exception:
            pass

    def closeEvent(self, event) -> None:
        if self._closing:
            event.accept()
            return
        busy = self.is_pipeline_running() or self.is_prelabel_running()
        if busy:
            ret = QMessageBox.question(self, "任务仍在后台运行", "训练流水线或 AI 预标注仍在运行。退出将请求取消并等待容器清理（最多 8 秒）。\n\n确定退出吗？")
            if ret != QMessageBox.Yes:
                event.ignore()
                return
            if self.current_run_dir and self.is_pipeline_running():
                atomic_write_text(self.current_run_dir / "CANCEL_REQUESTED", "1")
            if self.prelabel_job_dir and self.is_prelabel_running():
                atomic_write_text(self.prelabel_job_dir / "CANCEL_REQUESTED", "1")
            for proc in (self.pipeline_proc, self.prelabel_proc):
                if proc is not None and proc.state() != QProcess.NotRunning:
                    proc.waitForFinished(7000)
                    if proc.state() != QProcess.NotRunning:
                        proc.kill()
                        proc.waitForFinished(2000)
            if self.current_run_dir:
                self._cleanup_docker_by_label("yolo2maix.run", self.current_run_dir.name)
        if self.env_page.is_busy():
            self.env_page.cancel_command()
        for worker in (self.label_page._import_worker,):
            if worker is not None and worker.isRunning() and hasattr(worker, "cancel_event"):
                worker.cancel_event.set()
        pending = running_threads()
        if pending:
            if self._close_timer is None:
                self._close_timer = QTimer(self)
                self._close_timer.setInterval(200)
                self._close_timer.timeout.connect(self._finish_close_when_threads_done)
            self._close_requested = True
            self.setEnabled(False)
            self.statusBar().showMessage("正在等待后台环境/扫描线程结束，随后自动关闭窗口...", 0)
            self._close_timer.start()
            event.ignore()
            return
        self._closing = True
        try:
            self._persist_last_config(self.config_page.to_config())
        except Exception:
            pass
        event.accept()
