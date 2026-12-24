from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QImageReader, QPainter, QPen, QPixmap, QPolygonF


DEFAULT_COLORS = ["#22c55e", "#38bdf8", "#f59e0b", "#a855f7", "#ef4444", "#14b8a6", "#ec4899", "#84cc16"]


def load_oriented_pixmap(path: str | Path) -> QPixmap:
    reader = QImageReader(str(path))
    reader.setAutoTransform(True)
    image = reader.read()
    if image.isNull():
        return QPixmap()
    return QPixmap.fromImage(image)


def color_for_class(cls: int, colors: list[str] | None = None) -> QColor:
    palette = colors or DEFAULT_COLORS
    return QColor(palette[int(cls) % len(palette)])


def render_preview_pixmap(image_path: str | Path, lines: list[str], target_size: tuple[int, int] | None = None, draw_text: bool = True, class_names: list[str] | None = None) -> QPixmap:
    src = load_oriented_pixmap(image_path)
    if src.isNull():
        return src
    if target_size:
        pix = src.scaled(target_size[0], target_size[1], Qt.KeepAspectRatio, Qt.SmoothTransformation)
    else:
        max_w = 1100
        pix = src.scaledToWidth(max_w, Qt.SmoothTransformation) if src.width() > max_w else QPixmap(src)
    painter = QPainter(pix)
    painter.setRenderHint(QPainter.Antialiasing, True)
    w, h = pix.width(), pix.height()
    for line in lines[:100]:
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        try:
            cls = int(parts[0])
            vals = [float(x) for x in parts[1:]]
        except Exception:
            continue
        c = color_for_class(cls)
        pen = QPen(c, max(1.6, w / 450.0))
        painter.setPen(pen)
        painter.setBrush(Qt.NoBrush)
        label_text = class_names[cls] if class_names and 0 <= cls < len(class_names) else str(cls)
        if len(vals) == 4:
            cx, cy, bw, bh = vals
            x, y, rw, rh = (cx - bw / 2) * w, (cy - bh / 2) * h, bw * w, bh * h
            painter.drawRect(QRectF(x, y, rw, rh))
        elif len(vals) % 2 == 0 and len(vals) >= 6:
            pts = [QPointF(vals[i] * w, vals[i + 1] * h) for i in range(0, len(vals), 2)]
            poly = QPolygonF(pts)
            painter.drawPolygon(poly)
            x, y = pts[0].x(), pts[0].y()
            bw, bh = 0, 0
        else:
            cx, cy, bw, bh = vals[:4]
            x, y, rw, rh = (cx - bw / 2) * w, (cy - bh / 2) * h, bw * w, bh * h
            painter.drawRect(QRectF(x, y, rw, rh))
        if draw_text:
            font = painter.font()
            font.setPixelSize(max(9, int(w / 55)))
            painter.setFont(font)
            fm_h = font.pixelSize() + 3
            text = label_text
            tw = painter.fontMetrics().horizontalAdvance(text) + 8
            tx, ty = max(0.0, x), y - fm_h
            if ty < 0:
                ty = max(0.0, y)
            painter.fillRect(QRectF(tx, ty, tw, fm_h), c)
            painter.setPen(QPen(Qt.white))
            painter.drawText(QRectF(tx + 3, ty, tw, fm_h), Qt.AlignVCenter, text)
            painter.setPen(pen)
    painter.end()
    return pix
