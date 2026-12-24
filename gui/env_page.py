from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QProcess, QThread, Qt, Signal
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (
    QCheckBox, QGridLayout, QHBoxLayout, QLabel, QMessageBox, QPlainTextEdit,
    QPushButton, QSizePolicy, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget, QHeaderView,
)

from core.config import PipelineConfig
from core.env_check import check_environment, is_docker_running, start_docker_desktop
from gui.pages_common import page_header
from gui.widgets import Badge, Card, StatCard
from gui.workers import FunctionWorker, register_thread, running_threads


class DockerDesktopWorker(QThread):
    log = Signal(str)
    done = Signal(bool)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        register_thread(self)

    def run(self) -> None:
        try:
            self.done.emit(start_docker_desktop(lambda m: self.log.emit(m)))
        except Exception:
            self.done.emit(False)


class EnvPage(QWidget):
    logMessage = Signal(str, str)

    def __init__(self, work_dir: str | Path, parent=None) -> None:
        super().__init__(parent)
        self.work_dir = Path(work_dir).resolve()
        self.check_thread: FunctionWorker | None = None
        self.docker_thread: DockerDesktopWorker | None = None
        self.proc: QProcess | None = None
        self.proc_buffer = ""
        self.last_info: dict | None = None
        self.torch_summary_text = "正在检测 yolo_env 中 torch / ultralytics / onnxruntime 信息..."
        self._action_buttons: list[QPushButton] = []
        self._deep_gpu_next = False
        self._check_seq = 0
        self._build_ui()

    def _build_ui(self) -> None:
        lay = QVBoxLayout(self)
        lay.setContentsMargins(18, 14, 18, 16)
        lay.setSpacing(10)
        header, hrow = page_header("环境与镜像", "检查 Miniconda yolo_env、Docker Desktop、宿主机 GPU、训练容器 GPU 与四类 Docker 镜像；支持一键拉取/构建/导入")
        self.recheck_btn = QPushButton("重新检测全部")
        self.recheck_btn.clicked.connect(lambda: self.start_check(False))
        self.gpu_check_btn = QPushButton("容器 GPU 深度自检")
        self.gpu_check_btn.setProperty("kind", "soft")
        self.gpu_check_btn.clicked.connect(lambda: self.start_check(True))
        self.start_docker_btn = QPushButton("启动 Docker Desktop")
        self.start_docker_btn.clicked.connect(self.start_docker_desktop_action)
        for b in (self.start_docker_btn, self.gpu_check_btn, self.recheck_btn):
            hrow.addWidget(b)
        lay.addWidget(header)

        self.interp_banner = QLabel("当前解释器信息检测中...")
        self.interp_banner.setWordWrap(True)
        self.interp_banner.setStyleSheet("background:#eff6ff;color:#1e40af;border:1px solid #bfdbfe;border-radius:7px;padding:8px 10px;")
        lay.addWidget(self.interp_banner)

        kpis = QHBoxLayout()
        self.k_docker = StatCard("Docker Desktop", "检测中", "docker info")
        self.k_gpu = StatCard("GPU 状态", "检测中", "宿主机 / 训练容器")
        self.k_env = StatCard("Conda 环境", "检测中", "目标：yolo_env")
        self.k_disk = StatCard("磁盘与工作目录", "检测中", "-")
        for w in (self.k_docker, self.k_gpu, self.k_env, self.k_disk):
            kpis.addWidget(w)
        lay.addLayout(kpis)

        body = QHBoxLayout()
        left_col = QVBoxLayout()
        img_card = Card("Docker 镜像清单", "状态来自 docker image inspect")
        self.image_table = QTableWidget(0, 4)
        self.image_table.setHorizontalHeaderLabels(["用途", "镜像名称", "状态", "操作"])
        self.image_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeToContents)
        self.image_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
        self.image_table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeToContents)
        self.image_table.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeToContents)
        self.image_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.image_table.setMinimumWidth(0)
        self.image_table.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.image_table.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        img_card.body.addWidget(self.image_table)

        self.pulsar_status_note = QLabel("正在检测本机 pulsar2:7.0 状态...")
        self.pulsar_status_note.setWordWrap(True)
        self.pulsar_status_note.setMinimumWidth(0)
        self.pulsar_status_note.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Preferred)
        self.pulsar_status_note.setObjectName("SubTitle")
        img_card.body.addWidget(self.pulsar_status_note)
        pulsar_row = QHBoxLayout()
        pulsar_row.addWidget(QLabel("离线 tar："))
        self.pulsar_tar_edit = __import__("PySide6.QtWidgets", fromlist=["QLineEdit"]).QLineEdit(str(self.work_dir / "ax_pulsar2_7.0.tar"))
        self.pulsar_pick_btn = QPushButton("选择 .tar")
        self.pulsar_pick_btn.clicked.connect(self.pick_pulsar_tar)
        self.pulsar_pick_btn.setProperty("fixed_disabled", True)
        self.pulsar_pick_btn.setEnabled(False)
        self.pulsar_load_btn = QPushButton("docker load 导入")
        self.pulsar_load_btn.setProperty("kind", "soft")
        self.pulsar_load_btn.setProperty("fixed_disabled", True)
        self.pulsar_load_btn.setEnabled(False)
        self.pulsar_load_btn.clicked.connect(self.import_pulsar_tar)
        self._action_buttons.extend([self.pulsar_pick_btn, self.pulsar_load_btn])
        self.pulsar_tar_edit.setMinimumWidth(50)
        pulsar_row.addWidget(self.pulsar_tar_edit, 1)
        pulsar_row.addWidget(self.pulsar_pick_btn)
        pulsar_row.addWidget(self.pulsar_load_btn)
        img_card.body.addLayout(pulsar_row)
        left_col.addWidget(img_card)

        log_card = Card("环境操作输出", "docker pull / build / load 实时输出")
        self.console = QPlainTextEdit()
        self.console.setReadOnly(True)
        self.console.document().setMaximumBlockCount(4000)
        self.console.setFont(QFont("Consolas", 9))
        self.console.setStyleSheet("QPlainTextEdit { background:#0f172a;color:#dbe5f3;border-radius:8px;padding:8px; }")
        self.console.setMinimumHeight(230)
        self.console.setMinimumWidth(0)
        self.console.setLineWrapMode(QPlainTextEdit.WidgetWidth)
        self.console.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        log_card.body.addWidget(self.console)
        cancel_btn = QPushButton("终止当前本地命令")
        cancel_btn.setProperty("kind", "danger")
        cancel_btn.clicked.connect(self.cancel_command)
        log_card.body.addWidget(cancel_btn, alignment=Qt.AlignRight)
        left_col.addWidget(log_card)
        body.addLayout(left_col, 3)

        pre_card = Card("运行前检查说明与依赖状态")
        self.detail_text = QPlainTextEdit()
        self.detail_text.setReadOnly(True)
        self.detail_text.setMinimumWidth(0)
        self.detail_text.setFont(QFont("Microsoft YaHei UI", 9))
        pre_card.body.addWidget(self.detail_text, 1)
        body.addWidget(pre_card, 2)
        lay.addLayout(body, 1)

    def is_busy(self) -> bool:
        return self.proc is not None and self.proc.state() != QProcess.NotRunning

    def start_check(self, deep_gpu: bool = False) -> None:
        if self.check_thread is not None and self.check_thread.isRunning():
            return
        self._check_seq += 1
        seq = self._check_seq
        win = self.window()
        cfg = win.pipeline_config_snapshot() if hasattr(win, "pipeline_config_snapshot") else PipelineConfig()
        self.recheck_btn.setEnabled(False)
        self.gpu_check_btn.setEnabled(False)
        self.recheck_btn.setText("检测中（含导入 torch，约数秒）...")
        self.check_thread = FunctionWorker(lambda: check_environment(self.work_dir, cfg, True, deep_gpu), self)
        self.check_thread.finished_ok.connect(lambda info, s=seq: self.on_check_done(info) if s == self._check_seq else None)
        self.check_thread.failed.connect(lambda err, s=seq: self.on_check_failed(err) if s == self._check_seq else None)
        self.check_thread.start()

    def on_check_done(self, info: dict) -> None:
        self.last_info = info
        self.recheck_btn.setEnabled(True)
        self.gpu_check_btn.setEnabled(True)
        self.recheck_btn.setText("重新检测全部")
        self.k_docker.set_values("运行中" if info["docker_running"] else "未运行", (info["docker_cli"] or "未找到 docker CLI"))
        gpu_sub = info["gpu_text"] or "nvidia-smi 不可用"
        if info.get("container_gpu") is not None:
            gpu_sub += "\n容器 GPU: " + ("通过" if info["container_gpu"]["ok"] else "失败")
        self.k_gpu.set_values("可用" if info["gpu_host"] else "未检测到", gpu_sub)
        py = info.get("python") or {}
        conda_env = py.get("conda_env") or ("yolo_env" if "yolo_env" in py.get("executable", "") else "非 yolo_env")
        self.k_env.set_values(conda_env if py else "未知", f"Python {py.get('python', '?')}\n{Path(py.get('executable', '')).name}")
        self.k_disk.set_values(f"{info['disk_free_gb']} GB 可用", info["work_dir"])

        if py:
            pkgs = py.get("packages", {})
            torch_desc = f"torch {pkgs.get('torch')}" + ("（CUDA 可用）" if py.get("torch_cuda") else "（CPU 版，本机预标注用 CPU）")
            self.torch_summary_text = f"当前解释器 {py.get('python')} 中 {torch_desc}，ultralytics={pkgs.get('ultralytics')}，onnxruntime={pkgs.get('onnxruntime')}"
            if Path(py.get("executable", "")).resolve() == Path(__import__("sys").executable).resolve():
                self.torch_summary_text = self.torch_summary_text.replace(f"当前解释器 {py.get('python')}", "yolo_env 检测")
            ok_core = all(pkgs.get(k) for k in ("onnx", "docker", "PyYAML", "PySide6"))
            exe = py.get("executable", "")
            banner_style = "background:#ecfdf3;color:#166534;border:1px solid #bbf7d0;" if ok_core and "yolo_env" in exe.lower() else "background:#fffbeb;color:#92400e;border:1px solid #fde68a;"
            self.interp_banner.setStyleSheet(banner_style + "border-radius:7px;padding:8px 10px;")
            self.interp_banner.setText(f"运行解释器：{exe} · Python {py.get('python')} · Conda 环境：{conda_env} · 核心包(onnx/docker/PyYAML/PySide6)：{'齐全' if ok_core else '有缺失'}")

        win = self.window()
        cfg = win.pipeline_config_snapshot() if hasattr(win, "pipeline_config_snapshot") else PipelineConfig()
        rows = [
            ("YOLO 训练", cfg.train_image, "pull"),
            ("YOLOv8 / 11 ONNX 导出", cfg.onnx_env_map["yolov8"]["image"], "build_v8"),
            ("YOLO26 ONNX 导出", cfg.onnx_env_map["yolo26"]["image"], "build_y26"),
            ("Pulsar2 量化", "pulsar2:7.0", "load"),
        ]
        self.image_table.setRowCount(0)
        self._action_buttons = [self.pulsar_pick_btn, self.pulsar_load_btn]
        pulsar_ready = bool(info["docker_running"] and info["images"].get("pulsar2:7.0", info["images"].get(cfg.pulsar_image, False)))
        for purpose, image, action in rows:
            r = self.image_table.rowCount()
            self.image_table.insertRow(r)
            self.image_table.setItem(r, 0, QTableWidgetItem(purpose))
            self.image_table.setItem(r, 1, QTableWidgetItem(image))
            exists = info["images"].get(image, False)
            is_pulsar_row = action == "load"
            if is_pulsar_row and pulsar_ready:
                st_text = "本机 7.0 已就绪"
            else:
                st_text = "已就绪" if exists and info["docker_running"] else ("Docker 未运行" if not info["docker_running"] else "未安装")
            st = QTableWidgetItem(st_text)
            from PySide6.QtGui import QColor
            st.setForeground(QColor("#16a34a" if (exists or pulsar_ready) and info["docker_running"] else "#d97706"))
            self.image_table.setItem(r, 2, st)
            if is_pulsar_row:
                btn = QPushButton("直接复用 7.0" if pulsar_ready else "导入离线 tar")
                btn.setProperty("fixed_disabled", pulsar_ready)
                if not pulsar_ready:
                    btn.clicked.connect(self.import_pulsar_tar)
            else:
                btn = QPushButton("拉取/更新" if action == "pull" else "一键构建")
                btn.setProperty("fixed_disabled", False)
                if action == "pull":
                    btn.clicked.connect(lambda _c=False, im=image: self.pull_image(im))
                elif action == "build_v8":
                    btn.clicked.connect(lambda: self.build_image("docker/yolov8.Dockerfile", cfg.onnx_env_map["yolov8"]["image"]))
                elif action == "build_y26":
                    btn.clicked.connect(lambda: self.build_image("docker/yolo26.Dockerfile", cfg.onnx_env_map["yolo26"]["image"]))
            btn.setEnabled(not self.is_busy() and not bool(btn.property("fixed_disabled")))
            self.image_table.setCellWidget(r, 3, btn)
            self._action_buttons.append(btn)

        for b in (self.pulsar_load_btn, self.pulsar_pick_btn):
            b.setProperty("fixed_disabled", pulsar_ready or not info["docker_running"])
        self.pulsar_load_btn.setEnabled((not pulsar_ready) and info["docker_running"] and not self.is_busy())
        self.pulsar_pick_btn.setEnabled((not pulsar_ready) and not self.is_busy())
        self.pulsar_load_btn.setText("本机已有，无需导入" if pulsar_ready else "docker load 导入")
        self.pulsar_status_note.setText(
            "已检测到本机 pulsar2:7.0：量化和 MUD 直接复用该镜像，不拉取、不导入、不重装。" if pulsar_ready
            else "未在运行中的 Docker 检测到 pulsar2:7.0。请先启动 Docker；若确实未导入镜像，再用上方离线 tar 导入。"
        )
        self.pulsar_status_note.setStyleSheet("color:#15803d;font-weight:600;" if pulsar_ready else "color:#b45309;font-weight:600;")

        details = []
        if py:
            for k, v in py.get("packages", {}).items():
                details.append(f"{k}: {v or '未安装'}")
            details.append(f"torch.cuda.is_available(): {py.get('torch_cuda')}")
            details.append(f"onnxruntime providers: {', '.join(py.get('ort_providers', []))}")
        if info.get("container_gpu"):
            details.append("\n容器 GPU 自检输出：\n" + info["container_gpu"]["detail"][:600])
        details.append("\n提示：训练使用 ultralytics 镜像并申请 GPU；两个自定义 ONNX 导出 Dockerfile 使用 CPU torch，只负责导出，无需 GPU。")
        self.detail_text.setPlainText("\n".join(details))
        if hasattr(win, "refresh_top_env_badge"):
            win.refresh_top_env_badge(info)

    def on_check_failed(self, err: str) -> None:
        self.recheck_btn.setEnabled(True)
        self.gpu_check_btn.setEnabled(True)
        self.recheck_btn.setText("重新检测全部")
        self.console.appendPlainText("环境检测异常: " + err)

    def start_docker_desktop_action(self) -> None:
        if self.docker_thread is not None and self.docker_thread.isRunning():
            return
        self.docker_thread = DockerDesktopWorker(self)
        self.docker_thread.log.connect(lambda m: self.console.appendPlainText(m))
        self.docker_thread.done.connect(lambda ok: (self.console.appendPlainText("Docker 启动结果: " + ("成功" if ok else "失败，请手动启动")), self.start_check(False)))
        self.docker_thread.start()

    def pull_image(self, image: str) -> None:
        ret = QMessageBox.question(self, "拉取 Docker 镜像", f"将从镜像仓库拉取/更新：\n{image}\n\n镜像较大时耗时较长。确定继续？")
        if ret == QMessageBox.Yes:
            self.run_command(["docker", "pull", image], f"拉取 {image}")

    def build_image(self, dockerfile: str, image: str) -> None:
        if not (self.work_dir / dockerfile).is_file():
            QMessageBox.warning(self, "Dockerfile 不存在", str(self.work_dir / dockerfile))
            return
        ret = QMessageBox.question(self, "构建 ONNX 导出镜像", f"将执行：\n\ndocker build -f {dockerfile} -t {image} .\n\n构建过程需联网下载 Python/PyTorch/Ultralytics 包，可能耗时较久。确定构建？")
        if ret == QMessageBox.Yes:
            self.run_command(["docker", "build", "-f", dockerfile, "-t", image, "."], f"构建 {image}")

    def pick_pulsar_tar(self) -> None:
        from PySide6.QtWidgets import QFileDialog
        p, _ = QFileDialog.getOpenFileName(self, "选择 Pulsar2 离线镜像包", str(self.work_dir), "tar 镜像包 (*.tar)")
        if p:
            self.pulsar_tar_edit.setText(p)

    def import_pulsar_tar(self) -> None:
        if self.last_info and self.last_info.get("docker_running") and self.last_info.get("images", {}).get("pulsar2:7.0"):
            QMessageBox.information(self, "本机已有 pulsar2:7.0", "已检测到本机安装好的 pulsar2:7.0，流水线直接复用它，不需要重新导入。")
            return
        tar = Path(self.pulsar_tar_edit.text().strip())
        if not tar.is_file():
            QMessageBox.warning(self, "文件不存在", f"找不到离线包：\n{tar}")
            return
        size_gb = tar.stat().st_size / (1024 ** 3)
        ret = QMessageBox.question(self, "导入 Pulsar2 镜像", f"将执行 docker load -i：\n{tar}\n（文件大小约 {size_gb:.2f} GB）\n\n确定导入？")
        if ret == QMessageBox.Yes:
            self.run_command(["docker", "load", "-i", str(tar)], f"导入 {tar.name}")

    def run_command(self, args: list[str], title: str) -> None:
        if self.is_busy():
            QMessageBox.information(self, "已有命令运行", "请等待当前 Docker 命令完成或先终止它。")
            return
        self.proc_buffer = ""
        self.proc = QProcess(self)
        self.proc.setWorkingDirectory(str(self.work_dir))
        self.proc.setProcessChannelMode(QProcess.MergedChannels)
        self.proc.readyReadStandardOutput.connect(self._read_proc)
        self.proc.finished.connect(self._on_proc_finished)
        self.proc.errorOccurred.connect(lambda err: self.console.appendPlainText(f"进程错误: {err}"))
        self._set_actions_enabled(False)
        self.console.appendPlainText(f"\n$ {' '.join(args)}")
        self.logMessage.emit("env", f"开始：{title}")
        self.proc.start(args[0], args[1:])

    def _read_proc(self) -> None:
        if self.proc is None:
            return
        data = bytes(self.proc.readAllStandardOutput()).decode("utf-8", errors="replace")
        self.proc_buffer += data.replace("\r", "\n")
        while "\n" in self.proc_buffer:
            line, self.proc_buffer = self.proc_buffer.split("\n", 1)
            if line.strip():
                self.console.appendPlainText(line)
                self.logMessage.emit("env", line)

    def _on_proc_finished(self, code: int, _status) -> None:
        self._read_proc()
        if self.proc_buffer.strip():
            self.console.appendPlainText(self.proc_buffer)
            self.proc_buffer = ""
        self.console.appendPlainText(f"[进程结束] exit code = {code}")
        self._set_actions_enabled(True)
        self.proc = None
        self.start_check(False)

    def _set_actions_enabled(self, enabled: bool) -> None:
        for b in self._action_buttons:
            try:
                b.setEnabled(enabled and not bool(b.property("fixed_disabled")))
            except RuntimeError:
                pass

    def cancel_command(self) -> None:
        if self.proc is not None and self.proc.state() != QProcess.NotRunning:
            self.console.appendPlainText("[取消] 正在终止本地 docker CLI 进程（Docker daemon 内已开始的构建/导入可能仍会继续）。")
            self.proc.kill()

    def on_page_entered(self) -> None:
        if self.last_info is None and (self.check_thread is None or not self.check_thread.isRunning()):
            self.start_check(False)
