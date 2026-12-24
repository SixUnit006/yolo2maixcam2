from __future__ import annotations

from PySide6.QtCore import QPoint, QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QFontMetricsF, QMouseEvent, QPainter, QPainterPath, QPen, QPixmap, QWheelEvent
from PySide6.QtWidgets import QGraphicsItem, QGraphicsPixmapItem, QGraphicsRectItem, QGraphicsScene, QGraphicsView


class BBoxItem(QGraphicsItem):
    Handles = ("nw", "n", "ne", "e", "se", "s", "sw", "w")

    def __init__(self, uid: int, cls_id: int, rect: QRectF, color: QColor, label: str, editable: bool, scale_factor: float, show_label: bool, callbacks, is_suggestion: bool = False, suggestion_index: int = -1, on_suggestion_double=None) -> None:
        super().__init__()
        self.is_suggestion = is_suggestion
        self.suggestion_index = suggestion_index
        self.on_suggestion_double = on_suggestion_double
        self.uid = uid
        self.cls_id = cls_id
        self.rect = QRectF(rect)
        self.color = QColor(color)
        self.label = label
        self.editable = editable
        self.scale_factor = max(scale_factor, 0.01)
        self.show_label = show_label
        self.cb_begin, self.cb_live, self.cb_finish = callbacks
        self._mode = ""
        self._handle = ""
        self._start_scene = QPointF()
        self._orig_rect = QRectF()
        self._changed = False
        if self.is_suggestion:
            self.setFlags(QGraphicsItem.GraphicsItemFlags(0))
            self.setZValue(8)
            self.setCursor(Qt.PointingHandCursor)
        else:
            self.setFlags(QGraphicsItem.ItemIsSelectable | QGraphicsItem.ItemIsFocusable)
            self.setZValue(5)
            self.setCursor(Qt.SizeAllCursor)

    def _u(self) -> float:
        return 1.0 / max(self.scale_factor, 0.01)

    def _handle_positions(self) -> dict[str, QPointF]:
        r = self.rect
        return {
            "nw": r.topLeft(), "n": QPointF(r.center().x(), r.top()), "ne": r.topRight(),
            "e": QPointF(r.right(), r.center().y()), "se": r.bottomRight(),
            "s": QPointF(r.center().x(), r.bottom()), "sw": r.bottomLeft(), "w": QPointF(r.left(), r.center().y()),
        }

    def _handle_at(self, pos: QPointF) -> str:
        tol = 10.0 * self._u()
        for name, p in self._handle_positions().items():
            if abs(pos.x() - p.x()) <= tol and abs(pos.y() - p.y()) <= tol:
                return name
        return ""

    def set_view_scale(self, scale: float) -> None:
        self.scale_factor = max(scale, 0.01)
        self.update()

    def set_label_visible(self, visible: bool) -> None:
        self.show_label = visible
        self.prepareGeometryChange()
        self.update()

    def set_scene_rect(self, rect: QRectF) -> None:
        self.prepareGeometryChange()
        self.rect = QRectF(rect)
        self.update()

    def boundingRect(self) -> QRectF:
        u = self._u()
        return self.rect.adjusted(-14 * u, -30 * u, 14 * u, 14 * u)

    def shape(self) -> QPainterPath:
        path = QPainterPath()
        path.addRect(self.rect)
        return path

    def paint(self, painter: QPainter, option, widget=None) -> None:
        painter.setRenderHint(QPainter.Antialiasing, True)
        pen = QPen(QColor("#9333ea") if self.is_suggestion else self.color, 2.0)
        if self.is_suggestion:
            pen.setStyle(Qt.DashLine)
        pen.setCosmetic(True)
        painter.setPen(pen)
        fill = QColor("#9333ea" if self.is_suggestion else self.color)
        fill.setAlpha(20)
        painter.setBrush(fill)
        painter.drawRect(self.rect)

        u = self._u()
        if self.isSelected() and self.editable and not self.is_suggestion:
            painter.save()
            hp = QPen(QColor("#2563eb"), 1.5)
            hp.setCosmetic(True)
            painter.setPen(hp)
            painter.setBrush(Qt.white)
            size = 7.0 * u
            for p in self._handle_positions().values():
                painter.drawRect(QRectF(p.x() - size / 2, p.y() - size / 2, size, size))
            painter.restore()

        if self.show_label and self.label:
            painter.save()
            label_bg = QColor("#9333ea") if self.is_suggestion else self.color
            ly = self.rect.top() - 19 * u if self.rect.top() >= 22 * u else self.rect.top() + 2 * u
            painter.translate(self.rect.left(), ly)
            painter.scale(u, u)
            font = QFont("Microsoft YaHei UI")
            font.setPixelSize(11)
            font.setWeight(QFont.Medium)
            painter.setFont(font)
            fm = QFontMetricsF(font)
            w = fm.horizontalAdvance(self.label) + 10.0
            h = 17.0
            painter.setPen(Qt.NoPen)
            painter.setBrush(label_bg)
            painter.drawRect(QRectF(0, 0, w, h))
            painter.setPen(QColor("#ffffff"))
            painter.drawText(QRectF(4.0, 0, w, h), Qt.AlignVCenter, self.label)
            painter.restore()

    def mouseDoubleClickEvent(self, event) -> None:
        if self.is_suggestion and self.on_suggestion_double is not None and event.button() == Qt.LeftButton:
            self.on_suggestion_double(self.suggestion_index)
            event.accept()
            return
        super().mouseDoubleClickEvent(event)

    def mousePressEvent(self, event) -> None:
        if self.is_suggestion:
            event.accept()
            return
        if event.button() != Qt.LeftButton:
            super().mousePressEvent(event)
            return
        self.setSelected(True)
        self.setFocus()
        if not self.editable:
            event.accept()
            return
        pos = event.scenePos()
        self._handle = self._handle_at(pos)
        self._mode = "resize" if self._handle else "move"
        self._start_scene = QPointF(pos)
        self._orig_rect = QRectF(self.rect)
        self._changed = False
        self.cb_begin(self.uid)
        event.accept()

    def mouseMoveEvent(self, event) -> None:
        if not self._mode or not self.editable:
            event.accept()
            return
        pos = event.scenePos()
        dx = pos.x() - self._start_scene.x()
        dy = pos.y() - self._start_scene.y()
        o = self._orig_rect
        scene_r = self.scene().sceneRect()
        W, H = scene_r.width(), scene_r.height()
        min_s = max(2.5 * self._u(), min(W, H) * 0.002)
        if self._mode == "move":
            nx = max(0.0, min(o.left() + dx, W - o.width()))
            ny = max(0.0, min(o.top() + dy, H - o.height()))
            new_r = QRectF(nx, ny, o.width(), o.height())
        else:
            x1, y1, x2, y2 = o.left(), o.top(), o.right(), o.bottom()
            h = self._handle
            if "w" in h:
                x1 = max(0.0, min(x1 + dx, x2 - min_s))
            if "e" in h:
                x2 = min(W, max(x2 + dx, x1 + min_s))
            if "n" in h:
                y1 = max(0.0, min(y1 + dy, y2 - min_s))
            if "s" in h:
                y2 = min(H, max(y2 + dy, y1 + min_s))
            new_r = QRectF(x1, y1, x2 - x1, y2 - y1)
        self.set_scene_rect(new_r)
        self._changed = True
        self.cb_live(self.uid)
        event.accept()

    def mouseReleaseEvent(self, event) -> None:
        if self._mode and self._changed:
            cb_finish = self.cb_finish
            self._mode = ""
            self._handle = ""
            cb_finish(self.uid)
        else:
            self._mode = ""
            self._handle = ""
        event.accept()


class AnnotationCanvas(QGraphicsView):
    boxDrawn = Signal(object)
    suggestionDoubleClicked = Signal(int)
    selectionChangedId = Signal(int)
    boxEditBegin = Signal(object)
    boxGeomLive = Signal(object)
    boxEditFinished = Signal(object)
    mouseNormMoved = Signal(float, float)
    viewScaleChanged = Signal(float)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._scene = QGraphicsScene(self)
        self.setScene(self._scene)
        self.setRenderHint(QPainter.Antialiasing, True)
        self.setRenderHint(QPainter.SmoothPixmapTransform, True)
        self.setStyleSheet("QGraphicsView { background: #182334; border: 1px solid #cbd5e1; border-radius: 8px; }")
        self.setDragMode(QGraphicsView.NoDrag)
        self.setMouseTracking(True)
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.pixmap_item: QGraphicsPixmapItem | None = None
        self.box_items: dict[int, BBoxItem] = {}
        self.suggestion_items: list[BBoxItem] = []
        self.mode = "draw"
        self.editable = True
        self.show_labels = True
        self.image_w = 1920
        self.image_h = 1080
        self._auto_fit = True
        self._rubber: QGraphicsRectItem | None = None
        self._draw_start: QPointF | None = None
        self._panning = False
        self._pan_last = QPoint()
        self.space_held = False
        self._suppress_sel_signal = False
        self._begin_rects: dict[int, QRectF] = {}
        self._scene.selectionChanged.connect(self._on_scene_selection)

    def set_image(self, pixmap: QPixmap) -> None:
        self._suppress_sel_signal = True
        self.box_items.clear()
        self.suggestion_items.clear()
        self._scene.blockSignals(True)
        self._scene.clear()
        self._scene.blockSignals(False)
        self._suppress_sel_signal = False
        self._rubber = None
        self._draw_start = None
        self.pixmap_item = self._scene.addPixmap(pixmap)
        self.pixmap_item.setZValue(0)
        self.pixmap_item.setAcceptedMouseButtons(Qt.NoButton)
        self.image_w = max(pixmap.width(), 1)
        self.image_h = max(pixmap.height(), 1)
        self._scene.setSceneRect(QRectF(0, 0, self.image_w, self.image_h))
        self.fit_to_window()

    def set_editable(self, editable: bool) -> None:
        self.editable = editable

    def set_tool(self, mode: str) -> None:
        self.mode = mode
        if mode == "draw":
            self.viewport().setCursor(Qt.CrossCursor)
        elif mode == "pan":
            self.viewport().setCursor(Qt.OpenHandCursor)
        else:
            self.viewport().setCursor(Qt.ArrowCursor)

    def set_show_labels(self, show: bool) -> None:
        self.show_labels = show
        for item in self.box_items.values():
            item.set_label_visible(show)

    def set_boxes(self, boxes: list[tuple[int, int, QRectF]], colors: list[str], names: list[str], selected_id: int = -1) -> None:
        old_items = list(self.box_items.values())
        self.box_items.clear()
        self._suppress_sel_signal = True
        self._scene.blockSignals(True)
        for item in old_items:
            self._scene.removeItem(item)
        self._scene.blockSignals(False)
        scale = max(self.transform().m11(), 0.01)
        for uid, cls_id, rect in boxes:
            color = QColor(colors[cls_id % len(colors)]) if colors else QColor("#22c55e")
            label = names[cls_id] if 0 <= cls_id < len(names) else str(cls_id)
            item = BBoxItem(uid, cls_id, rect, color, label, self.editable, scale, self.show_labels, (self._item_begin, self._item_live, self._item_finish))
            item.setSelected(uid == selected_id)
            self._scene.addItem(item)
            self.box_items[uid] = item
        self._suppress_sel_signal = False
        self.selectionChangedId.emit(self.selected_id())

    def set_suggestions(self, suggestions: list[dict], names: list[str]) -> None:
        old = list(self.suggestion_items)
        self.suggestion_items.clear()
        self._scene.blockSignals(True)
        for item in old:
            self._scene.removeItem(item)
        self._scene.blockSignals(False)
        scale = max(self.transform().m11(), 0.01)
        W, H = self.image_w, self.image_h
        for idx, s in enumerate(suggestions):
            cls = int(s["cls"])
            cx, cy, w, h = float(s["cx"]), float(s["cy"]), float(s["w"]), float(s["h"])
            rect = QRectF((cx - w / 2) * W, (cy - h / 2) * H, w * W, h * H)
            cname = names[cls] if 0 <= cls < len(names) else str(cls)
            conf = float(s.get("conf", 0))
            label = f"{cname} · AI {conf:.2f}"
            item = BBoxItem(-(10000 + idx), cls, rect, QColor("#9333ea"), label, False, scale, self.show_labels, (lambda _u: None, lambda _u: None, lambda _u: None), True, idx, lambda i: self.suggestionDoubleClicked.emit(i))
            self._scene.addItem(item)
            self.suggestion_items.append(item)

    def selected_id(self) -> int:
        for uid, item in list(self.box_items.items()):
            try:
                if item.isSelected():
                    return uid
            except RuntimeError:
                continue
        return -1

    def select_box(self, uid: int) -> None:
        self._suppress_sel_signal = True
        for iu, item in self.box_items.items():
            item.setSelected(iu == uid)
        self._suppress_sel_signal = False
        self.selectionChangedId.emit(uid)

    def fit_to_window(self) -> None:
        if self.image_w <= 0:
            return
        self.resetTransform()
        self.fitInView(self._scene.sceneRect(), Qt.KeepAspectRatio)
        self._auto_fit = True
        self._notify_scale()

    def zoom_by(self, factor: float) -> None:
        current = self.transform().m11()
        target = max(0.03, min(40.0, current * factor))
        self.scale(target / current, target / current)
        self._auto_fit = False
        self._notify_scale()

    def _notify_scale(self) -> None:
        scale = self.transform().m11()
        for item in self.box_items.values():
            item.set_view_scale(scale)
        self.viewScaleChanged.emit(scale)

    def _item_begin(self, uid: int) -> None:
        item = self.box_items.get(uid)
        if item:
            self._begin_rects[uid] = QRectF(item.rect)
            self.boxEditBegin.emit(uid)

    def _item_live(self, uid: int) -> None:
        item = self.box_items.get(uid)
        if item:
            self.boxGeomLive.emit((uid, QRectF(item.rect)))

    def _item_finish(self, uid: int) -> None:
        item = self.box_items.get(uid)
        before = self._begin_rects.pop(uid, None)
        if item and before is not None:
            self.boxEditFinished.emit((uid, before, QRectF(item.rect)))

    def _on_scene_selection(self) -> None:
        if not self._suppress_sel_signal:
            self.selectionChangedId.emit(self.selected_id())

    def wheelEvent(self, event: QWheelEvent) -> None:
        delta = event.angleDelta().y()
        if delta == 0:
            return
        self.zoom_by(1.15 if delta > 0 else 1 / 1.15)
        event.accept()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        want_pan = event.button() == Qt.MiddleButton or self.space_held or self.mode == "pan"
        if want_pan:
            self._panning = True
            self._pan_last = event.position().toPoint()
            self.viewport().setCursor(Qt.ClosedHandCursor)
            event.accept()
            return
        if event.button() == Qt.LeftButton and self.mode == "draw" and self.editable:
            scene_pos = self.mapToScene(event.position().toPoint())
            item = self.itemAt(event.position().toPoint())
            if isinstance(item, BBoxItem):
                super().mousePressEvent(event)
                return
            sr = self._scene.sceneRect()
            sx = max(sr.left(), min(scene_pos.x(), sr.right()))
            sy = max(sr.top(), min(scene_pos.y(), sr.bottom()))
            self._draw_start = QPointF(sx, sy)
            pen = QPen(QColor("#38bdf8"), 2, Qt.DashLine)
            pen.setCosmetic(True)
            self._rubber = self._scene.addRect(QRectF(sx, sy, 0, 0), pen, QColor(56, 189, 248, 28))
            self._rubber.setZValue(20)
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        pos_screen = event.position().toPoint()
        scene_pos = self.mapToScene(pos_screen)
        self.mouseNormMoved.emit(
            max(0.0, min(1.0, scene_pos.x() / max(self.image_w, 1))),
            max(0.0, min(1.0, scene_pos.y() / max(self.image_h, 1))),
        )
        if self._panning:
            now = event.globalPosition().toPoint()
            last_global = getattr(self, "_pan_global_last", now)
            dx = now.x() - last_global.x()
            dy = now.y() - last_global.y()
            self.horizontalScrollBar().setValue(self.horizontalScrollBar().value() - dx)
            self.verticalScrollBar().setValue(self.verticalScrollBar().value() - dy)
            self._pan_global_last = now
            event.accept()
            return
        if self._draw_start is not None and self._rubber is not None:
            sr = self._scene.sceneRect()
            x = max(sr.left(), min(scene_pos.x(), sr.right()))
            y = max(sr.top(), min(scene_pos.y(), sr.bottom()))
            r = QRectF(self._draw_start, QPointF(x, y)).normalized()
            self._rubber.setRect(r)
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if self._panning:
            self._panning = False
            self._pan_global_last = None
            self.set_tool(self.mode)
            event.accept()
            return
        if self._draw_start is not None:
            scene_pos = self.mapToScene(event.position().toPoint())
            sr = self._scene.sceneRect()
            x = max(sr.left(), min(scene_pos.x(), sr.right()))
            y = max(sr.top(), min(scene_pos.y(), sr.bottom()))
            rect = QRectF(self._draw_start, QPointF(x, y)).normalized().intersected(sr)
            if self._rubber is not None:
                self._scene.removeItem(self._rubber)
            self._rubber = None
            self._draw_start = None
            if rect.width() >= 2.0 and rect.height() >= 2.0:
                self.boxDrawn.emit(rect)
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if self._auto_fit:
            self.fit_to_window()

    def keyPressEvent(self, event) -> None:
        if event.key() == Qt.Key_Space and not event.isAutoRepeat():
            self.space_held = True
            self.viewport().setCursor(Qt.OpenHandCursor)
            event.accept()
            return
        super().keyPressEvent(event)

    def keyReleaseEvent(self, event) -> None:
        if event.key() == Qt.Key_Space and not event.isAutoRepeat():
            self.space_held = False
            self.set_tool(self.mode)
            event.accept()
            return
        super().keyReleaseEvent(event)
