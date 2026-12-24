from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QFont, QIcon, QPalette
from PySide6.QtWidgets import QApplication, QStyleFactory
from pathlib import Path


def app_icon() -> QIcon:
    icon_dir = Path(__file__).resolve().parent / "icons"
    for name in ("app_icon.ico", "app_icon.png"):
        p = icon_dir / name
        if p.is_file():
            return QIcon(str(p))
    return QIcon()


def build_light_palette() -> QPalette:
    p = QPalette()
    p.setColor(QPalette.Window, QColor("#f3f6fb"))
    p.setColor(QPalette.WindowText, QColor("#172033"))
    p.setColor(QPalette.Base, QColor("#ffffff"))
    p.setColor(QPalette.AlternateBase, QColor("#f8fafc"))
    p.setColor(QPalette.ToolTipBase, QColor("#ffffff"))
    p.setColor(QPalette.ToolTipText, QColor("#172033"))
    p.setColor(QPalette.Text, QColor("#172033"))
    p.setColor(QPalette.Button, QColor("#ffffff"))
    p.setColor(QPalette.ButtonText, QColor("#334155"))
    p.setColor(QPalette.BrightText, QColor("#ffffff"))
    p.setColor(QPalette.Highlight, QColor("#dbeafe"))
    p.setColor(QPalette.HighlightedText, QColor("#0f172a"))
    p.setColor(QPalette.Light, QColor("#ffffff"))
    p.setColor(QPalette.Midlight, QColor("#e2e8f0"))
    p.setColor(QPalette.Mid, QColor("#cbd5e1"))
    p.setColor(QPalette.Dark, QColor("#94a3b8"))
    p.setColor(QPalette.Shadow, QColor("#64748b"))
    p.setColor(QPalette.Link, QColor("#2563eb"))
    p.setColor(QPalette.LinkVisited, QColor("#1d4ed8"))
    p.setColor(QPalette.PlaceholderText, QColor("#94a3b8"))
    p.setColor(QPalette.Disabled, QPalette.WindowText, QColor("#94a3b8"))
    p.setColor(QPalette.Disabled, QPalette.Text, QColor("#94a3b8"))
    p.setColor(QPalette.Disabled, QPalette.ButtonText, QColor("#94a3b8"))
    p.setColor(QPalette.Disabled, QPalette.Highlight, QColor("#e2e8f0"))
    p.setColor(QPalette.Disabled, QPalette.HighlightedText, QColor("#64748b"))
    return p


QSS = """
QWidget {
    font-family: "Microsoft YaHei UI", "Microsoft YaHei", "Segoe UI", sans-serif;
    font-size: 9pt;
    color: #172033;
}
QMainWindow, #workspaceRoot, QScrollArea, QScrollArea > QWidget#qt_scrollarea_viewport {
    background-color: #f3f6fb;
}
QFrame#Card {
    background-color: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 10px;
}
QLabel { background-color: transparent; color: #172033; }
QLabel#PageTitle { font-size: 18pt; font-weight: 700; color: #111827; }
QLabel#SubTitle, QLabel#Muted { color: #5b6475; font-size: 8.5pt; }
QLabel#CardTitle { font-size: 10pt; font-weight: 600; color: #1e293b; }

QPushButton {
    background-color: #ffffff;
    border: 1px solid #cbd5e1;
    border-radius: 6px;
    padding: 6px 12px;
    min-height: 18px;
    color: #1f2937;
}
QPushButton:hover:!disabled { background-color: #f1f5f9; border-color: #94a3b8; }
QPushButton:pressed:!disabled { background-color: #e2e8f0; }
QPushButton:checked:!disabled { background-color: #dbeafe; border-color: #60a5fa; color: #1e3a8a; }
QPushButton:disabled { color: #94a3b8; background-color: #f8fafc; border-color: #e5eaf2; }
QPushButton[kind="primary"] { background-color: #2563eb; border-color: #2563eb; color: #ffffff; font-weight: 600; }
QPushButton[kind="primary"]:hover:!disabled { background-color: #1d4ed8; border-color: #1d4ed8; }
QPushButton[kind="soft"] { background-color: #eff6ff; border-color: #bfdbfe; color: #1d4ed8; }
QPushButton[kind="soft"]:hover:!disabled { background-color: #dbeafe; }
QPushButton[kind="danger"] { background-color: #ffffff; border-color: #fecaca; color: #dc2626; }
QPushButton[kind="danger"]:hover:!disabled { background-color: #fef2f2; }
QPushButton[compact="true"] { padding: 6px 5px; }
QPushButton[kind="nav"] {
    background-color: transparent; border: 0; color: #c3cede; text-align: left;
    padding: 10px 12px; border-radius: 8px; font-size: 10pt; font-weight: 500;
}
QPushButton[kind="nav"]:hover { background-color: #1a2a44; color: #ffffff; }
QPushButton[kind="nav"]:checked { background-color: #1f3b73; color: #ffffff; font-weight: 600; border-left: 3px solid #38bdf8; }

QLineEdit {
    background-color: #ffffff;
    color: #172033;
    border: 1px solid #cbd5e1;
    border-radius: 6px;
    padding: 5px 8px;
    min-height: 20px;
    selection-background-color: #bfdbfe;
    selection-color: #0f172a;
}
QLineEdit:hover:!disabled { border-color: #94a3b8; }
QLineEdit:focus { border-color: #2563eb; }
QLineEdit:disabled { background-color: #f1f5f9; color: #94a3b8; }

QComboBox {
    background-color: #ffffff;
    color: #172033;
    border: 1px solid #cbd5e1;
    border-radius: 6px;
    padding: 5px 6px 5px 9px;
    min-height: 20px;
}
QComboBox:hover:!disabled { background-color: #f8fafc; border-color: #94a3b8; }
QComboBox:focus, QComboBox:on { background-color: #ffffff; border-color: #2563eb; }
QComboBox:disabled { background-color: #f1f5f9; color: #94a3b8; border-color: #e2e8f0; }
QComboBox::down-arrow { image: url("@ICON_DIR@/combo_down.svg"); width: 12px; height: 12px; }
QComboBox::down-arrow:disabled { image: url("@ICON_DIR@/combo_down_dis.svg"); }
QComboBox::drop-down {
    subcontrol-origin: padding;
    subcontrol-position: top right;
    width: 24px;
    border: 0;
    border-left: 1px solid #eef2f7;
    background-color: #f8fafc;
    border-top-right-radius: 6px;
    border-bottom-right-radius: 6px;
}
QComboBox QLineEdit {
    background-color: #ffffff;
    color: #172033;
    border: 0;
    selection-background-color: #bfdbfe;
    selection-color: #0f172a;
}
QComboBox QAbstractItemView, QComboBox QListView {
    background-color: #ffffff;
    color: #172033;
    border: 1px solid #cbd5e1;
    border-radius: 6px;
    padding: 4px;
    outline: none;
    selection-background-color: #dbeafe;
    selection-color: #0f172a;
}
QComboBox QAbstractItemView::item, QComboBox QListView::item {
    background-color: #ffffff;
    color: #172033;
    min-height: 25px;
    padding: 4px 8px;
    border-radius: 4px;
}
QComboBox QAbstractItemView::item:hover, QComboBox QListView::item:hover {
    background-color: #f1f5f9;
    color: #0f172a;
}
QComboBox QAbstractItemView::item:selected, QComboBox QListView::item:selected {
    background-color: #dbeafe;
    color: #0f172a;
}


QFrame#StepperFrame {
    background-color: #ffffff; border: 1px solid #cbd5e1; border-radius: 7px;
    min-height: 32px; max-height: 32px;
}
QFrame#StepperFrame:hover { border-color: #94a3b8; }
QFrame#StepperFrame:disabled { background-color: #f1f5f9; border-color: #e2e8f0; }
QFrame#StepperFrame QLineEdit {
    background-color: #ffffff; color: #0f172a; border: 0;
    padding: 0px 4px 0px 10px; margin: 0px; min-height: 30px; max-height: 30px;
    font-size: 10.5pt; selection-background-color: #bfdbfe; selection-color: #0f172a;
}
QFrame#StepperFrame QLineEdit:disabled { background-color: #f1f5f9; color: #94a3b8; }
QFrame#StepperFrame QPushButton {
    background-color: #f8fafc; color: #1e293b; border: 0; border-left: 1px solid #e2e8f0; border-radius: 0px;
    padding: 0px; margin: 0px; min-width: 30px; max-width: 30px; min-height: 30px; max-height: 30px;
    font-family: "Segoe UI", "Microsoft YaHei UI", sans-serif; font-size: 15pt; font-weight: 600;
}
QFrame#StepperFrame QPushButton#stepPlus { border-top-right-radius: 6px; border-bottom-right-radius: 6px; }
QFrame#StepperFrame QPushButton:hover:!disabled { background-color: #e2e8f0; color: #1d4ed8; }
QFrame#StepperFrame QPushButton:pressed:!disabled { background-color: #dbeafe; }
QFrame#StepperFrame QPushButton:disabled { background-color: #f1f5f9; color: #94a3b8; }

QMenu {
    background-color: #ffffff;
    color: #172033;
    border: 1px solid #cbd5e1;
    padding: 4px;
}
QMenu::item { background-color: #ffffff; color: #172033; padding: 6px 20px; border-radius: 4px; }
QMenu::item:selected { background-color: #dbeafe; color: #0f172a; }

QTableWidget {
    background-color: #ffffff;
    alternate-background-color: #f8fafc;
    color: #172033;
    border: 1px solid #e2e8f0;
    border-radius: 7px;
    gridline-color: #eef2f7;
    selection-background-color: #dbeafe;
    selection-color: #0f172a;
}
QTableWidget::item { color: #172033; background-color: transparent; }
QTableWidget::item:selected { background-color: #dbeafe; color: #0f172a; }
QHeaderView::section {
    background-color: #f8fafc; color: #475569; border: 0;
    border-bottom: 1px solid #e2e8f0; padding: 7px 6px; font-weight: 600;
}

QListWidget {
    background-color: #ffffff; color: #172033;
    border: 1px solid #e2e8f0; border-radius: 8px; outline: none;
}
QListWidget::item { color: #172033; background-color: #ffffff; border-radius: 6px; padding: 4px; margin: 2px; }
QListWidget::item:hover { background-color: #f8fafc; color: #0f172a; }
QListWidget::item:selected { background-color: #dbeafe; color: #0f172a; border: 1px solid #93c5fd; }

QPlainTextEdit, QTextEdit {
    color: #172033;
    selection-background-color: #bfdbfe;
    selection-color: #0f172a;
}

QTabWidget::pane { border: 1px solid #e2e8f0; border-radius: 8px; background-color: #ffffff; top: -1px; }
QTabBar::tab { background-color: transparent; color: #475569; padding: 8px 14px; margin-right: 4px; border-bottom: 2px solid transparent; }
QTabBar::tab:selected { color: #2563eb; font-weight: 600; border-bottom-color: #2563eb; }

QCheckBox, QRadioButton { spacing: 6px; color: #172033; background-color: transparent; }
QCheckBox::indicator { width: 16px; height: 16px; border: 0; background-color: transparent; image: url("@ICON_DIR@/checkbox_unchecked.svg"); }
QCheckBox::indicator:checked { image: url("@ICON_DIR@/checkbox_checked.svg"); }
QRadioButton::indicator { width: 16px; height: 16px; border: 0; background-color: transparent; image: url("@ICON_DIR@/radio_unchecked.svg"); }
QRadioButton::indicator:checked { image: url("@ICON_DIR@/radio_checked.svg"); }

QProgressBar {
    background-color: #e2e8f0;
    border: 0;
    border-radius: 4px;
    min-height: 6px;
    max-height: 10px;
    color: #172033;
    text-align: center;
}
QProgressBar::chunk { background-color: #2563eb; border-radius: 4px; }

QScrollBar:vertical { background-color: #f1f5f9; width: 10px; margin: 0; border-radius: 5px; }
QScrollBar::handle:vertical { background-color: #cbd5e1; min-height: 28px; border-radius: 5px; }
QScrollBar::handle:vertical:hover { background-color: #94a3b8; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; border: 0; background-color: transparent; }
QScrollBar:horizontal { background-color: #f1f5f9; height: 10px; margin: 0; border-radius: 5px; }
QScrollBar::handle:horizontal { background-color: #cbd5e1; min-width: 28px; border-radius: 5px; }
QScrollBar::handle:horizontal:hover { background-color: #94a3b8; }
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal { width: 0; border: 0; background-color: transparent; }

QSplitter::handle { background-color: #e2e8f0; }
QSplitter::handle:horizontal { width: 3px; }
QGroupBox { border: 1px solid #e2e8f0; border-radius: 8px; margin-top: 10px; background-color: #ffffff; font-weight: 600; }
QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 4px; color: #334155; }
QToolTip { background-color: #ffffff; color: #172033; border: 1px solid #94a3b8; padding: 4px; }
"""


def apply_theme(app: QApplication) -> None:
    app.setStyle(QStyleFactory.create("Fusion"))
    app.styleHints().setColorScheme(Qt.ColorScheme.Light)
    app.setPalette(build_light_palette())
    app.setFont(QFont("Microsoft YaHei UI", 9))
    icon_dir = (Path(__file__).resolve().parent / "icons").as_posix()
    app.setStyleSheet(QSS.replace("@ICON_DIR@", icon_dir))
