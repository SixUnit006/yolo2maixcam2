from __future__ import annotations

import json
import sys
from datetime import datetime
from typing import Any, Callable


EVENT_PREFIX = "__Y2M_EVENT__"


def make_event(event_type: str, source: str = "system", message: str = "", **extra: Any) -> dict[str, Any]:
    return {
        "type": event_type,
        "source": source,
        "message": message,
        "time": datetime.now().strftime("%H:%M:%S"),
        **extra,
    }


def emit_stdout(event: dict[str, Any]) -> None:
    try:
        sys.stdout.write(EVENT_PREFIX + json.dumps(event, ensure_ascii=False, default=str) + "\n")
        sys.stdout.flush()
    except BrokenPipeError:
        pass


EventCallback = Callable[[dict[str, Any]], None]
