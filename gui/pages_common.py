from __future__ import annotations

from PySide6.QtWidgets import QHBoxLayout, QLabel, QSizePolicy, QVBoxLayout, QWidget


def page_header(title: str, subtitle: str = "") -> tuple[QWidget, QHBoxLayout]:
    box = QWidget()
    box.setMinimumWidth(0)
    outer = QHBoxLayout(box)
    outer.setContentsMargins(0, 0, 0, 2)
    left = QVBoxLayout()
    left.setSpacing(3)
    t = QLabel(title)
    t.setObjectName("PageTitle")
    t.setMinimumWidth(0)
    left.addWidget(t)
    if subtitle:
        from gui.widgets import ElideLabel
        s = ElideLabel(subtitle, __import__("PySide6.QtCore", fromlist=["Qt"]).Qt.ElideMiddle)
        s.setObjectName("SubTitle")
        s.setStyleSheet("color: #5b6475; font-size: 8.5pt;")
        left.addWidget(s)
    outer.addLayout(left, 1)
    return box, outer
