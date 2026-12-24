from __future__ import annotations

import traceback

from PySide6.QtCore import QThread, Signal

LIVE_THREADS: set[QThread] = set()


def register_thread(t: QThread) -> None:
    LIVE_THREADS.add(t)
    t.finished.connect(lambda t=t: LIVE_THREADS.discard(t))


def running_threads() -> list[QThread]:
    return [t for t in list(LIVE_THREADS) if t.isRunning()]


class FunctionWorker(QThread):
    finished_ok = Signal(object)
    failed = Signal(str)

    def __init__(self, fn, parent=None) -> None:
        super().__init__(parent)
        register_thread(self)
        self.fn = fn

    def run(self) -> None:
        try:
            self.finished_ok.emit(self.fn())
        except Exception as exc:
            traceback.print_exc()
            self.failed.emit(str(exc))
