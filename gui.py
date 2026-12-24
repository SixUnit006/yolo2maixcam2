from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="YOLO2MaixCAM2 PySide6 图形工作台")
    parser.add_argument("--work-dir", default=str(root), help="数据集、models、runs 等所在的工作目录（默认项目根目录）")
    parser.add_argument("--reset-config", action="store_true", help="忽略上次 GUI 记忆配置，使用默认 yolo26 配置启动")
    args = parser.parse_args(argv)

    work_dir = Path(args.work_dir).resolve()
    sys.path.insert(0, str(root))
    os.chdir(work_dir)

    if sys.platform == "win32":
        try:
            import ctypes
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("YOLO2MaixCAM2.Studio")
        except Exception:
            pass

    from PySide6.QtWidgets import QApplication
    from gui.theme import app_icon, apply_theme
    from gui.main_window import MainWindow

    app = QApplication.instance() or QApplication(sys.argv[:1] + (argv if argv is not None else sys.argv[1:]))
    app.setApplicationName("YOLO2MaixCAM2 Studio")
    app.setOrganizationName("YOLO2MaixCAM2")
    app.setWindowIcon(app_icon())
    apply_theme(app)

    win = MainWindow(work_dir)
    if args.reset_config:
        from core.config import PipelineConfig
        win.config_page.load_config(PipelineConfig())
        win.dataset_page.set_dataset_dir(str(win.config_page.resolve_dataset_path()))
        win.dataset_page.set_calibration(win.config_page.get_calibration())
    win.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
