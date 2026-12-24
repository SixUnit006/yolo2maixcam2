from __future__ import annotations

from PySide6.QtCore import QEvent, QPointF, QSize, Qt, Signal
from PySide6.QtGui import QFocusEvent
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLineEdit, QPushButton, QSizePolicy, QWidget


class _BaseStepper(QFrame):
    valueChanged = Signal(object)
    editingFinished = Signal()

    def __init__(self, is_float: bool, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("StepperFrame")
        self.setFrameShape(QFrame.NoFrame)
        self._is_float = is_float
        self._decimals = 3 if is_float else 0
        self._minimum = 0.0 if is_float else 0
        self._maximum = 100000.0 if is_float else 100000
        self._step = 0.001 if is_float else 1
        self._value = self._minimum
        self._syncing = False

        self.setMinimumHeight(32)
        self.setMaximumHeight(32)
        self.setMinimumWidth(98)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)

        self._edit = QLineEdit(self)
        self._edit.setFrame(False)
        self._edit.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        self._edit.setFixedHeight(30)
        self._edit.setMinimumWidth(0)
        self._edit.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self._edit.installEventFilter(self)

        self._minus = QPushButton("−", self)
        self._plus = QPushButton("+", self)
        self._minus.setObjectName("stepMinus")
        self._plus.setObjectName("stepPlus")
        for b in (self._minus, self._plus):
            b.setFixedSize(30, 30)
            b.setFocusPolicy(Qt.NoFocus)
            b.setCursor(Qt.PointingHandCursor)
            b.setAutoRepeat(True)
            b.setAutoRepeatDelay(350)
            b.setAutoRepeatInterval(65)

        self._minus.clicked.connect(lambda _checked=False: self.stepBy(-1))
        self._plus.clicked.connect(lambda _checked=False: self.stepBy(1))
        self._edit.editingFinished.connect(self._commit_text)

        lay.addWidget(self._edit, 1)
        lay.addWidget(self._minus)
        lay.addWidget(self._plus)
        self._refresh_display()

    def _coerce(self, value):
        v = float(value)
        if self._is_float:
            return round(v, self._decimals)
        return int(round(v))

    def _clamp(self, value):
        v = self._coerce(value)
        lo = self._coerce(self._minimum)
        hi = self._coerce(self._maximum)
        if v < lo:
            v = lo
        elif v > hi:
            v = hi
        return v

    def _format(self, value) -> str:
        if self._is_float:
            return f"{float(value):.{self._decimals}f}"
        return str(int(value))

    def _refresh_display(self) -> None:
        self._syncing = True
        self._edit.setText(self._format(self._value))
        self._syncing = False

    def _set_value(self, value, emit: bool = True) -> bool:
        new_val = self._clamp(value)
        changed = new_val != self._value
        self._value = new_val
        self._refresh_display()
        if changed and emit:
            self.valueChanged.emit(self._value)
        return changed

    def value(self):
        return self._value

    def setValue(self, value) -> None:
        self._set_value(value, emit=True)

    def text(self) -> str:
        return self._edit.text()

    def cleanText(self) -> str:
        return self._edit.text()

    def setRange(self, minimum, maximum) -> None:
        lo = self._coerce(minimum)
        hi = self._coerce(maximum)
        if lo > hi:
            lo, hi = hi, lo
        self._minimum, self._maximum = lo, hi
        self._set_value(self._value, emit=True)

    def setMinimum(self, minimum) -> None:
        self.setRange(minimum, self._maximum)

    def setMaximum(self, maximum) -> None:
        self.setRange(self._minimum, maximum)

    def setSingleStep(self, step) -> None:
        s = abs(float(step))
        if s <= 0:
            s = 1.0
        self._step = self._coerce(s) if self._is_float else max(1, int(round(s)))

    def setDecimals(self, decimals: int) -> None:
        if not self._is_float:
            return
        self._decimals = max(0, int(decimals))
        self._step = 10 ** (-self._decimals) if self._step < 10 ** (-self._decimals) else self._step
        self._set_value(round(float(self._value), self._decimals), emit=True)

    def stepBy(self, steps: int) -> None:
        target = float(self._value) + float(steps) * float(self._step)
        changed = self._set_value(target, emit=True)
        if changed:
            self.editingFinished.emit()

    def _commit_text(self) -> None:
        if self._syncing:
            return
        raw = self._edit.text().strip()
        try:
            val = float(raw)
        except Exception:
            self._refresh_display()
            return
        changed = self._set_value(val, emit=True)
        _ = changed
        self.editingFinished.emit()

    def setEnabled(self, enabled: bool) -> None:
        super().setEnabled(enabled)
        self._edit.setEnabled(enabled)
        self._minus.setEnabled(enabled)
        self._plus.setEnabled(enabled)

    def setReadOnly(self, read_only: bool) -> None:
        self._edit.setReadOnly(read_only)
        self._minus.setDisabled(read_only)
        self._plus.setDisabled(read_only)

    def selectAll(self) -> None:
        self._edit.selectAll()

    def sizeHint(self) -> QSize:
        return QSize(130, 32)

    def minimumSizeHint(self) -> QSize:
        return QSize(98, 32)

    def eventFilter(self, watched, event) -> bool:
        if watched is self._edit and event.type() == QEvent.KeyPress:
            key = event.key()
            if key == Qt.Key_Up:
                self.stepBy(1)
                return True
            if key == Qt.Key_Down:
                self.stepBy(-1)
                return True
        return super().eventFilter(watched, event)

    def wheelEvent(self, event) -> None:
        event.ignore()


class StepSpinBox(_BaseStepper):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(False, parent)


class StepDoubleSpinBox(_BaseStepper):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(True, parent)
