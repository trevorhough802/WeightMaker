"""The small shortcut key shown at the bottom of every page: keycaps with what they do."""
from __future__ import annotations

from PySide6.QtCore import QPoint, QRect, QSize, Qt
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QLayout, QPushButton, QWidget

# Per page: (keys, what they do). Several keys in one entry show as separate keycaps.
PAGE_KEYS: dict[str, list[tuple[tuple[str, ...], str]]] = {
    "annotate": [
        (("V",), "Select"), (("B",), "Box"), (("P",), "Polygon"), (("K",), "Pose"), (("S",), "Smart segment"),
        (("A", "D"), "Prev / next frame"), (("1–9",), "Class"), (("C",), "Copy previous"),
        (("E",), "Mark empty"), (("Del",), "Delete shape"), (("Ctrl", "Z"), "Undo"), (("F",), "Fit"),
        (("Space",), "Drag to pan"), (("Ctrl", "L"), "Auto-label"),
    ],
}
COMMON_KEYS: list[tuple[tuple[str, ...], str]] = [
    (("Ctrl", "1–5"), "Switch step"), (("Ctrl", "O"), "Open project"),
]


class FlowLayout(QLayout):
    """Lays items out left to right and wraps onto new rows when the page is narrow."""

    def __init__(self, parent=None, h_spacing: int = 16, v_spacing: int = 6) -> None:
        super().__init__(parent)
        self._items = []
        self.h, self.v = h_spacing, v_spacing

    def addItem(self, item) -> None:  # noqa: N802 (Qt API)
        self._items.append(item)

    def count(self) -> int:
        return len(self._items)

    def itemAt(self, i):  # noqa: N802
        return self._items[i] if 0 <= i < len(self._items) else None

    def takeAt(self, i):  # noqa: N802
        return self._items.pop(i) if 0 <= i < len(self._items) else None

    def expandingDirections(self):  # noqa: N802
        return Qt.Orientation(0)

    def hasHeightForWidth(self) -> bool:  # noqa: N802
        return True

    def heightForWidth(self, width: int) -> int:  # noqa: N802
        return self._layout(QRect(0, 0, width, 0), apply=False)

    def setGeometry(self, rect: QRect) -> None:  # noqa: N802
        super().setGeometry(rect)
        self._layout(rect, apply=True)

    def sizeHint(self) -> QSize:  # noqa: N802
        return self.minimumSize()

    def minimumSize(self) -> QSize:  # noqa: N802
        s = QSize()
        for it in self._items:
            s = s.expandedTo(it.minimumSize())
        m = self.contentsMargins()
        return s + QSize(m.left() + m.right(), m.top() + m.bottom())

    def _layout(self, rect: QRect, apply: bool) -> int:
        m = self.contentsMargins()
        r = rect.adjusted(m.left(), m.top(), -m.right(), -m.bottom())
        x, y, row_h = r.x(), r.y(), 0
        for it in self._items:
            if it.widget() is not None and it.widget().isHidden():
                continue
            hint = it.sizeHint()
            if x + hint.width() > r.right() + 1 and row_h > 0:
                x, y, row_h = r.x(), y + row_h + self.v, 0
            if apply:
                it.setGeometry(QRect(QPoint(x, y), hint))
            x += hint.width() + self.h
            row_h = max(row_h, hint.height())
        return y + row_h - rect.y() + m.bottom()


def _keycap(text: str) -> QLabel:
    k = QLabel(text)
    k.setObjectName("Keycap")
    k.setAlignment(Qt.AlignmentFlag.AlignCenter)
    return k


def _entry(keys: tuple[str, ...], text: str) -> QWidget:
    w = QWidget()
    lay = QHBoxLayout(w)
    lay.setContentsMargins(0, 0, 0, 0)
    lay.setSpacing(3)
    for k in keys:
        lay.addWidget(_keycap(k))
    d = QLabel(text)
    d.setObjectName("KeyText")
    lay.addSpacing(4)
    lay.addWidget(d)
    return w


class KeyStrip(QFrame):
    """A row of keycaps for one page, ending with a button that opens the full list (F1)."""

    def __init__(self, page_key: str, on_all=None, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("KeyStrip")
        self.entries = PAGE_KEYS.get(page_key, []) + COMMON_KEYS
        outer = QHBoxLayout(self)
        outer.setContentsMargins(28, 7, 20, 7)
        outer.setSpacing(12)
        flow_host = QWidget()
        flow = FlowLayout(flow_host)
        flow.setContentsMargins(0, 0, 0, 0)
        for keys, text in self.entries:
            flow.addWidget(_entry(keys, text))
        outer.addWidget(flow_host, 1)
        more = QPushButton("All shortcuts  (F1)")
        more.setObjectName("KeyMore")
        more.setToolTip("Show every keyboard shortcut (F1)")
        more.setCursor(Qt.CursorShape.PointingHandCursor)
        if on_all is not None:
            more.clicked.connect(on_all)
        outer.addWidget(more, 0, Qt.AlignmentFlag.AlignTop)
