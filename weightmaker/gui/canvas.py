"""Annotation canvas: draw and edit boxes, polygons and pose keypoints on one image."""

from __future__ import annotations

import colorsys
import math

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QFont, QImage, QPainter, QPen, QPixmap, QPolygonF
from PySide6.QtWidgets import QWidget

from weightmaker.annotate.labels import Annotation
from weightmaker.gui import theme

TOOLS = ("select", "box", "poly", "pose", "sam")
HANDLE_PX = 6
CLOSE_PX = 10
MAX_UNDO = 100


def class_color(i: int) -> QColor:
    h = (i * 0.618033988749895) % 1.0
    r, g, b = colorsys.hsv_to_rgb(h, 0.85, 1.0)
    return QColor(int(r * 255), int(g * 255), int(b * 255))


def _point_in_poly(x: float, y: float, pts: list[tuple[float, float]]) -> bool:
    inside = False
    n = len(pts)
    for i in range(n):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % n]
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / ((y2 - y1) or 1e-9) + x1:
            inside = not inside
    return inside


def _dist_to_segment(p, a, b) -> tuple[float, float]:
    """Distance from p to segment ab and the projection parameter t."""
    ax, ay = a
    bx, by = b
    dx, dy = bx - ax, by - ay
    L = dx * dx + dy * dy
    t = 0.0 if L == 0 else max(0.0, min(1.0, ((p[0] - ax) * dx + (p[1] - ay) * dy) / L))
    qx, qy = ax + t * dx, ay + t * dy
    return math.hypot(p[0] - qx, p[1] - qy), t


class Canvas(QWidget):
    changed = Signal()  # annotations were edited
    selection_changed = Signal(int)
    status = Signal(str)
    sam_request = Signal(list, list, object)  # points, labels, box or None
    tool_finished = Signal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setMinimumSize(400, 300)
        self.setCursor(Qt.CrossCursor)

        self.pixmap: QPixmap | None = None
        self.img_w = self.img_h = 0
        self.anns: list[Annotation] = []
        self.selected = -1
        self.tool = "box"
        self.task = "detect"
        self.current_class = 0
        self.class_names: list[str] = []
        self.kpt_names: list[str] = []
        self.skeleton: list[list[int]] = []
        self.show_labels = True
        self.fill_alpha = 60

        self.scale = 1.0
        self.offset = QPointF(0, 0)
        self._mouse_img = QPointF(-1, -1)
        self._pan_last: QPointF | None = None
        self._space = False

        self._drag_start: QPointF | None = None  # box creation / sam box
        self._drag_now: QPointF | None = None
        self._edit: tuple | None = None  # (kind, index, ...) for select-tool drags
        self._edit_moved = False
        self._poly_pts: list[tuple[float, float]] = []
        self._pose_idx = -1  # annotation index receiving keypoints
        self._sam_pts: list[tuple[float, float]] = []
        self._sam_lbls: list[int] = []
        self._sam_box: list[float] | None = None
        self.sam_preview: list[tuple[float, float]] = []

        self._undo: list[list[Annotation]] = []
        self._redo: list[list[Annotation]] = []

    # ------------------------------------------------------------------ setup
    def set_image(self, image: QImage | None, anns: list[Annotation]) -> None:
        self.cancel_drawing()
        self.pixmap = QPixmap.fromImage(image) if image is not None else None
        self.img_w = image.width() if image is not None else 0
        self.img_h = image.height() if image is not None else 0
        self.anns = [a.copy() for a in anns]
        self.selected = -1
        self._undo.clear()
        self._redo.clear()
        self.fit()
        self.selection_changed.emit(-1)

    def set_tool(self, tool: str) -> None:
        if tool not in TOOLS:
            return
        self.cancel_drawing()
        self.tool = tool
        hints = {
            "select": "Select: click to pick, drag shapes or handles, Delete to remove, double-click an edge to add a point",
            "box": "Box: drag a rectangle",
            "poly": "Polygon: click points, click the first point or press Enter to close, Backspace undoes a point",
            "pose": "Pose: drag the person box, then click each keypoint (Shift+click = occluded, right-click or N = skip)",
            "sam": "Smart segment: left-click object, right-click background, or drag a box. Enter accepts, Esc cancels",
        }
        self.status.emit(hints[tool])
        self.update()

    def fit(self) -> None:
        if not self.img_w:
            return
        s = min(self.width() / self.img_w, self.height() / self.img_h) * 0.98
        self.scale = max(s, 0.01)
        self.offset = QPointF((self.width() - self.img_w * self.scale) / 2,
                              (self.height() - self.img_h * self.scale) / 2)
        self.update()

    # ------------------------------------------------------------- undo/redo
    def _push_undo(self) -> None:
        self._undo.append([a.copy() for a in self.anns])
        if len(self._undo) > MAX_UNDO:
            self._undo.pop(0)
        self._redo.clear()

    def undo(self) -> None:
        if self._poly_pts:
            self._poly_pts.pop()
            self.update()
            return
        if not self._undo:
            return
        self._redo.append([a.copy() for a in self.anns])
        self.anns = self._undo.pop()
        self._pose_idx = -1
        self._select(-1)
        self.changed.emit()

    def redo(self) -> None:
        if not self._redo:
            return
        self._undo.append([a.copy() for a in self.anns])
        self.anns = self._redo.pop()
        self._select(-1)
        self.changed.emit()

    # --------------------------------------------------------------- editing
    def add_annotations(self, anns: list[Annotation]) -> None:
        if not anns:
            return
        self._push_undo()
        self.anns.extend(a.copy() for a in anns)
        self._select(len(self.anns) - 1)
        self.changed.emit()

    def replace_annotations(self, anns: list[Annotation]) -> None:
        self._push_undo()
        self.anns = [a.copy() for a in anns]
        self._select(-1)
        self.changed.emit()

    def delete_selected(self) -> None:
        if 0 <= self.selected < len(self.anns):
            self._push_undo()
            del self.anns[self.selected]
            self._pose_idx = -1
            self._select(-1)
            self.changed.emit()

    def set_selected_class(self, cls: int) -> None:
        if 0 <= self.selected < len(self.anns) and self.anns[self.selected].cls != cls:
            self._push_undo()
            self.anns[self.selected].cls = cls
            self.changed.emit()
            self.update()

    def _select(self, i: int) -> None:
        self.selected = i
        self.selection_changed.emit(i)
        self.update()

    def select(self, i: int) -> None:
        self._select(i if 0 <= i < len(self.anns) else -1)

    def cancel_drawing(self) -> None:
        self._drag_start = self._drag_now = None
        self._poly_pts = []
        self._pose_idx = -1
        self._edit = None
        self._sam_pts, self._sam_lbls, self._sam_box = [], [], None
        self.sam_preview = []
        self.update()

    def set_sam_preview(self, poly: list[tuple[float, float]]) -> None:
        self.sam_preview = poly
        self.update()

    def accept_sam(self) -> None:
        if len(self.sam_preview) >= 3:
            self.add_annotations([Annotation(self.current_class, "poly", poly=list(self.sam_preview))])
        self._sam_pts, self._sam_lbls, self._sam_box = [], [], None
        self.sam_preview = []
        self.update()

    # ---------------------------------------------------------- coordinates
    def to_img(self, p: QPointF) -> QPointF:
        return QPointF((p.x() - self.offset.x()) / self.scale, (p.y() - self.offset.y()) / self.scale)

    def to_screen(self, x: float, y: float) -> QPointF:
        return QPointF(x * self.scale + self.offset.x(), y * self.scale + self.offset.y())

    def _clamp(self, p: QPointF) -> tuple[float, float]:
        return (min(max(p.x(), 0.0), float(self.img_w)), min(max(p.y(), 0.0), float(self.img_h)))

    # ------------------------------------------------------------ hit tests
    def _handles(self, i: int) -> list[tuple[str, int, float, float]]:
        a = self.anns[i]
        hs: list[tuple[str, int, float, float]] = []
        if a.kind == "poly":
            hs += [("vertex", j, x, y) for j, (x, y) in enumerate(a.poly)]
        else:
            x1, y1, x2, y2 = a.bbox()
            hs += [("corner", 0, x1, y1), ("corner", 1, x2, y1), ("corner", 2, x2, y2), ("corner", 3, x1, y2)]
        if a.kind == "pose":
            hs = [("kpt", j, x, y) for j, (x, y, v) in enumerate(a.kpts) if v > 0] + hs
        return hs

    def _hit_handle(self, p: QPointF, i: int):
        if not (0 <= i < len(self.anns)):
            return None
        r = (HANDLE_PX + 3) / self.scale
        for kind, j, x, y in self._handles(i):
            if abs(p.x() - x) <= r and abs(p.y() - y) <= r:
                return kind, j
        return None

    def _hit_body(self, p: QPointF) -> int:
        best, best_area = -1, float("inf")
        for i, a in enumerate(self.anns):
            x1, y1, x2, y2 = a.bbox()
            if a.kind == "poly":
                hit = _point_in_poly(p.x(), p.y(), a.poly)
            else:
                hit = x1 <= p.x() <= x2 and y1 <= p.y() <= y2
            if hit:
                area = (x2 - x1) * (y2 - y1)
                if area < best_area:  # prefer the smallest shape under the cursor
                    best, best_area = i, area
        return best

    # ------------------------------------------------------------- painting
    def paintEvent(self, _ev) -> None:
        p = QPainter(self)
        p.fillRect(self.rect(), theme.color("canvas"))
        if not self.pixmap:
            p.setPen(theme.color("canvas_text"))
            p.drawText(self.rect(), Qt.AlignCenter, "Open a project and pick a frame to annotate")
            return
        p.setRenderHint(QPainter.SmoothPixmapTransform, self.scale < 1)
        p.drawPixmap(QRectF(self.offset.x(), self.offset.y(), self.img_w * self.scale, self.img_h * self.scale),
                     self.pixmap, QRectF(self.pixmap.rect()))
        p.setRenderHint(QPainter.Antialiasing, True)

        for i, a in enumerate(self.anns):
            self._paint_ann(p, a, i, i == self.selected)

        # in-progress shapes
        pen = QPen(class_color(self.current_class), 2, Qt.DashLine)
        p.setPen(pen)
        p.setBrush(Qt.NoBrush)
        if self._drag_start is not None and self._drag_now is not None and self.tool in ("box", "pose", "sam"):
            a, b = self.to_screen(self._drag_start.x(), self._drag_start.y()), \
                self.to_screen(self._drag_now.x(), self._drag_now.y())
            p.drawRect(QRectF(a, b).normalized())
        if self._poly_pts:
            pts = [self.to_screen(x, y) for x, y in self._poly_pts]
            m = self.to_screen(self._mouse_img.x(), self._mouse_img.y())
            p.drawPolyline(QPolygonF(pts + [m]))
            for q in pts:
                p.drawEllipse(q, 3, 3)
            p.drawEllipse(pts[0], CLOSE_PX, CLOSE_PX)
        if self.sam_preview:
            col = QColor(class_color(self.current_class))
            col.setAlpha(90)
            p.setBrush(QBrush(col))
            p.setPen(QPen(Qt.white, 2, Qt.DashLine))
            p.drawPolygon(QPolygonF([self.to_screen(x, y) for x, y in self.sam_preview]))
        for (x, y), lbl in zip(self._sam_pts, self._sam_lbls):
            p.setPen(QPen(Qt.black, 1))
            p.setBrush(QColor(40, 220, 80) if lbl else QColor(230, 50, 50))
            p.drawEllipse(self.to_screen(x, y), 5, 5)
        if self._sam_box and self._drag_start is None:
            p.setPen(QPen(Qt.white, 1, Qt.DashLine))
            p.setBrush(Qt.NoBrush)
            p.drawRect(QRectF(self.to_screen(*self._sam_box[:2]), self.to_screen(*self._sam_box[2:])))

        # crosshair while drawing boxes
        if self.tool in ("box", "pose") and self._pose_idx < 0 and 0 <= self._mouse_img.x() <= self.img_w \
                and 0 <= self._mouse_img.y() <= self.img_h:
            m = self.to_screen(self._mouse_img.x(), self._mouse_img.y())
            p.setPen(QPen(QColor(255, 255, 255, 120), 1, Qt.DashLine))
            p.drawLine(QPointF(self.offset.x(), m.y()), QPointF(self.offset.x() + self.img_w * self.scale, m.y()))
            p.drawLine(QPointF(m.x(), self.offset.y()), QPointF(m.x(), self.offset.y() + self.img_h * self.scale))

        if self._pose_idx >= 0:
            k = len(self.anns[self._pose_idx].kpts) if self._pose_idx < len(self.anns) else 0
            name = self.kpt_names[k] if k < len(self.kpt_names) else "?"
            p.setPen(Qt.white)
            p.setFont(QFont("Segoe UI", 11, QFont.Bold))
            p.drawText(QPointF(12, 24), f"Click keypoint {k + 1}/{len(self.kpt_names)}: {name}")

    def _paint_ann(self, p: QPainter, a: Annotation, i: int, selected: bool) -> None:
        col = class_color(a.cls)
        fill = QColor(col)
        fill.setAlpha(self.fill_alpha + (40 if selected else 0))
        p.setPen(QPen(col, 3 if selected else 2))
        if a.kind == "poly":
            p.setBrush(QBrush(fill))
            p.drawPolygon(QPolygonF([self.to_screen(x, y) for x, y in a.poly]))
        else:
            x1, y1, x2, y2 = a.bbox()
            p.setBrush(QBrush(fill) if selected else Qt.NoBrush)
            p.drawRect(QRectF(self.to_screen(x1, y1), self.to_screen(x2, y2)))
        if a.kind == "pose":
            p.setPen(QPen(QColor(255, 255, 255, 200), 2))
            for s in self.skeleton:
                if len(s) == 2 and max(s) < len(a.kpts) and a.kpts[s[0]][2] > 0 and a.kpts[s[1]][2] > 0:
                    p.drawLine(self.to_screen(*a.kpts[s[0]][:2]), self.to_screen(*a.kpts[s[1]][:2]))
            for j, (x, y, v) in enumerate(a.kpts):
                if v <= 0:
                    continue
                kc = class_color(j + 3)
                p.setPen(QPen(Qt.black, 1))
                p.setBrush(kc if v == 2 else Qt.NoBrush)
                if v == 1:
                    p.setPen(QPen(kc, 2))
                p.drawEllipse(self.to_screen(x, y), 4, 4)
        if self.show_labels:
            x1, y1, _, _ = a.bbox()
            name = self.class_names[a.cls] if a.cls < len(self.class_names) else str(a.cls)
            q = self.to_screen(x1, y1)
            p.setFont(QFont("Segoe UI", 9, QFont.Bold))
            w = p.fontMetrics().horizontalAdvance(name) + 8
            p.fillRect(QRectF(q.x(), q.y() - 16, w, 16), col)
            p.setPen(Qt.black)
            p.drawText(QPointF(q.x() + 4, q.y() - 4), name)
        if selected:
            p.setPen(QPen(Qt.black, 1))
            p.setBrush(Qt.white)
            for _k, _j, x, y in self._handles(i):
                q = self.to_screen(x, y)
                p.drawRect(QRectF(q.x() - HANDLE_PX / 2, q.y() - HANDLE_PX / 2, HANDLE_PX, HANDLE_PX))

    # ---------------------------------------------------------------- mouse
    def wheelEvent(self, ev) -> None:
        if not self.pixmap:
            return
        pos = ev.position()
        before = self.to_img(pos)
        factor = 1.0015 ** ev.angleDelta().y()
        self.scale = min(40.0, max(0.02, self.scale * factor))
        self.offset = QPointF(pos.x() - before.x() * self.scale, pos.y() - before.y() * self.scale)
        self.update()

    def mousePressEvent(self, ev) -> None:
        if not self.pixmap:
            return
        self.setFocus()
        pos = ev.position()
        ip = self.to_img(pos)
        if ev.button() == Qt.MiddleButton or (ev.button() == Qt.LeftButton and self._space):
            self._pan_last = pos
            self.setCursor(Qt.ClosedHandCursor)
            return

        # Placing keypoints for a new pose instance.
        if self._pose_idx >= 0:
            if ev.button() == Qt.LeftButton:
                v = 1 if ev.modifiers() & (Qt.ShiftModifier | Qt.ControlModifier) else 2
                self._add_kpt((*self._clamp(ip), v))
            elif ev.button() == Qt.RightButton:
                self._add_kpt((0.0, 0.0, 0))
            return

        if self.tool == "select":
            self._press_select(ev, ip)
        elif self.tool in ("box", "pose") and ev.button() == Qt.LeftButton:
            self._drag_start = QPointF(*self._clamp(ip))
            self._drag_now = self._drag_start
        elif self.tool == "poly":
            if ev.button() == Qt.LeftButton:
                if len(self._poly_pts) >= 3:
                    fx, fy = self._poly_pts[0]
                    if math.hypot(ip.x() - fx, ip.y() - fy) * self.scale <= CLOSE_PX:
                        self._close_poly()
                        return
                self._poly_pts.append(self._clamp(ip))
            elif ev.button() == Qt.RightButton and self._poly_pts:
                self._poly_pts.pop()
            self.update()
        elif self.tool == "sam":
            if ev.button() == Qt.LeftButton:
                self._drag_start = QPointF(*self._clamp(ip))
                self._drag_now = self._drag_start
            elif ev.button() == Qt.RightButton:
                self._sam_pts.append(self._clamp(ip))
                self._sam_lbls.append(0)
                self.sam_request.emit(list(self._sam_pts), list(self._sam_lbls), self._sam_box)
                self.update()

    def _press_select(self, ev, ip: QPointF) -> None:
        h = self._hit_handle(ip, self.selected)
        if h and ev.button() == Qt.RightButton:
            kind, j = h
            a = self.anns[self.selected]
            self._push_undo()
            if kind == "vertex" and len(a.poly) > 3:
                del a.poly[j]
            elif kind == "kpt":  # cycle visible -> occluded -> unlabeled
                x, y, v = a.kpts[j]
                a.kpts[j] = (x, y, {2: 1, 1: 0}.get(v, 2))
            self.changed.emit()
            self.update()
            return
        if ev.button() != Qt.LeftButton:
            return
        if h:
            self._edit = (h[0], self.selected, h[1])
        else:
            i = self._hit_body(ip)
            self._select(i)
            if i >= 0:
                self._edit = ("move", i, (ip.x(), ip.y()))
        if self._edit:
            self._push_undo()
            self._edit_moved = False

    def mouseMoveEvent(self, ev) -> None:
        pos = ev.position()
        self._mouse_img = self.to_img(pos)
        if self._pan_last is not None:
            self.offset += pos - self._pan_last
            self._pan_last = pos
            self.update()
            return
        if self._drag_start is not None:
            self._drag_now = QPointF(*self._clamp(self._mouse_img))
        elif self._edit:
            self._drag_edit(self._mouse_img)
        if self.img_w:
            x, y = self._mouse_img.x(), self._mouse_img.y()
            if 0 <= x <= self.img_w and 0 <= y <= self.img_h:
                self.status.emit(f"x={x:.0f} y={y:.0f}  zoom {self.scale * 100:.0f}%")
        self.update()

    def _drag_edit(self, ip: QPointF) -> None:
        kind, i, ref = self._edit
        a = self.anns[i]
        x, y = self._clamp(ip)
        self._edit_moved = True
        if kind == "vertex":
            a.poly[ref] = (x, y)
        elif kind == "kpt":
            a.kpts[ref] = (x, y, a.kpts[ref][2])
        elif kind == "corner":
            x1, y1, x2, y2 = a.bbox()
            if ref in (0, 3):
                x1 = x
            else:
                x2 = x
            if ref in (0, 1):
                y1 = y
            else:
                y2 = y
            a.box = [x1, y1, x2, y2]
        elif kind == "move":
            dx, dy = ip.x() - ref[0], ip.y() - ref[1]
            x1, y1, x2, y2 = a.bbox()
            dx = min(max(dx, -x1), self.img_w - x2)
            dy = min(max(dy, -y1), self.img_h - y2)
            if a.kind == "poly":
                a.poly = [(px + dx, py + dy) for px, py in a.poly]
            else:
                a.box = [a.box[0] + dx, a.box[1] + dy, a.box[2] + dx, a.box[3] + dy]
            a.kpts = [(px + dx, py + dy, v) if v > 0 else (px, py, v) for px, py, v in a.kpts]
            self._edit = ("move", i, (ref[0] + dx, ref[1] + dy))

    def mouseReleaseEvent(self, ev) -> None:
        if self._pan_last is not None:
            self._pan_last = None
            self.setCursor(Qt.CrossCursor)
            return
        if self._edit:
            if self._edit_moved:
                a = self.anns[self._edit[1]]
                if a.kind != "poly":
                    a.box = list(a.bbox())
                self.changed.emit()
            else:
                self._undo.pop()  # nothing changed
            self._edit = None
            self.update()
            return
        if self._drag_start is None or ev.button() != Qt.LeftButton:
            return
        a, b = self._drag_start, self._drag_now or self._drag_start
        self._drag_start = self._drag_now = None
        x1, y1, x2, y2 = min(a.x(), b.x()), min(a.y(), b.y()), max(a.x(), b.x()), max(a.y(), b.y())
        big = (x2 - x1) * self.scale >= 4 and (y2 - y1) * self.scale >= 4
        if self.tool == "sam":
            if big:
                self._sam_box = [x1, y1, x2, y2]
            else:
                self._sam_pts.append((a.x(), a.y()))
                self._sam_lbls.append(1)
            self.sam_request.emit(list(self._sam_pts), list(self._sam_lbls), self._sam_box)
        elif big:
            kind = "pose" if (self.tool == "pose" or self.task == "pose") and self.kpt_names else "box"
            self.add_annotations([Annotation(self.current_class, kind, box=[x1, y1, x2, y2])])
            if kind == "pose":
                self._pose_idx = len(self.anns) - 1
        self.update()

    def mouseDoubleClickEvent(self, ev) -> None:
        ip = self.to_img(ev.position())
        if self.tool == "poly" and len(self._poly_pts) >= 3:
            self._close_poly()
            return
        if self.tool == "select" and 0 <= self.selected < len(self.anns):
            a = self.anns[self.selected]
            if a.kind != "poly":
                return
            best, best_j = float("inf"), -1
            for j in range(len(a.poly)):
                d, _ = _dist_to_segment((ip.x(), ip.y()), a.poly[j], a.poly[(j + 1) % len(a.poly)])
                if d < best:
                    best, best_j = d, j
            if best * self.scale <= HANDLE_PX * 2:
                self._push_undo()
                a.poly.insert(best_j + 1, self._clamp(ip))
                self.changed.emit()
                self.update()

    # ------------------------------------------------------------- keyboard
    def keyPressEvent(self, ev) -> None:
        k = ev.key()
        if k == Qt.Key_Space and not ev.isAutoRepeat():
            self._space = True
            self.setCursor(Qt.OpenHandCursor)
        elif k == Qt.Key_Escape:
            if self._pose_idx >= 0:
                self._pose_idx = -1
                self.status.emit("Keypoint entry stopped; remaining keypoints are unlabeled")
            self.cancel_drawing()
            self._select(-1)
        elif k in (Qt.Key_Return, Qt.Key_Enter):
            if self.tool == "poly" and len(self._poly_pts) >= 3:
                self._close_poly()
            elif self.tool == "sam":
                self.accept_sam()
        elif k == Qt.Key_Backspace:
            if self._pose_idx >= 0 and self.anns[self._pose_idx].kpts:
                self.anns[self._pose_idx].kpts.pop()
                self.update()
            elif self._poly_pts:
                self._poly_pts.pop()
                self.update()
            else:
                self.delete_selected()
        elif k == Qt.Key_Delete:
            self.delete_selected()
        elif k == Qt.Key_N and self._pose_idx >= 0:
            self._add_kpt((0.0, 0.0, 0))
        elif k == Qt.Key_F:
            self.fit()
        else:
            super().keyPressEvent(ev)

    def keyReleaseEvent(self, ev) -> None:
        if ev.key() == Qt.Key_Space and not ev.isAutoRepeat():
            self._space = False
            self.setCursor(Qt.CrossCursor)
        else:
            super().keyReleaseEvent(ev)

    def resizeEvent(self, ev) -> None:
        super().resizeEvent(ev)
        if self.pixmap and self.scale > 0:
            self.fit()

    # -------------------------------------------------------------- helpers
    def _close_poly(self) -> None:
        pts = list(self._poly_pts)
        self._poly_pts = []
        self.add_annotations([Annotation(self.current_class, "poly", poly=pts)])
        self.update()

    def _add_kpt(self, kp: tuple[float, float, int]) -> None:
        a = self.anns[self._pose_idx]
        a.kpts.append(kp)
        if len(a.kpts) >= len(self.kpt_names):
            self._pose_idx = -1
            self.status.emit("Pose done")
            self.tool_finished.emit()
        self.changed.emit()
        self.update()
