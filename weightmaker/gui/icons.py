"""Line icons drawn on a 24x24 grid, tinted from the active theme at paint time.

``icon("play")`` returns a QIcon whose colour follows the current light/dark theme, so
switching appearance repaints every icon without rebuilding widgets. Checked buttons
(QIcon.On) use the accent colour; ``tone="on_accent"`` is for icons on filled accent buttons.
"""
from __future__ import annotations

from PySide6.QtCore import QByteArray, QRectF, QSize, Qt
from PySide6.QtGui import QIcon, QIconEngine, QPainter, QPixmap
from PySide6.QtSvg import QSvgRenderer

_P = {
    # navigation
    "film": '<rect x="3" y="4" width="18" height="16" rx="3"/><path d="M7 4v16M17 4v16M3 9h4M3 15h4M17 9h4M17 15h4"/>',
    "annotate": '<path d="M4 8V5.5A1.5 1.5 0 0 1 5.5 4H8M16 4h2.5A1.5 1.5 0 0 1 20 5.5V8M20 16v2.5a1.5 1.5 0 0 1-1.5 1.5H16M8 20H5.5A1.5 1.5 0 0 1 4 18.5V16"/><rect x="8.5" y="8.5" width="7" height="7" rx="1"/>',
    "layers": '<path d="M12 3 3 7.5 12 12l9-4.5L12 3Z"/><path d="m3 12 9 4.5 9-4.5"/><path d="m3 16.5 9 4.5 9-4.5"/>',
    "sparkles": '<path d="M10 3.5 11.6 8a2 2 0 0 0 1.2 1.2L17.5 11l-4.7 1.7a2 2 0 0 0-1.2 1.2L10 18.5 8.4 13.9a2 2 0 0 0-1.2-1.2L2.5 11l4.7-1.8A2 2 0 0 0 8.4 8L10 3.5Z"/><path d="M18.5 3v4M16.5 5h4M19 16v3M17.5 17.5h3"/>',
    "chip": '<rect x="6" y="6" width="12" height="12" rx="2"/><rect x="9.5" y="9.5" width="5" height="5" rx=".8"/><path d="M9 2.5V6M15 2.5V6M9 18v3.5M15 18v3.5M2.5 9H6M2.5 15H6M18 9h3.5M18 15h3.5"/>',
    # general
    "folder": '<path d="M3 7.5A2.5 2.5 0 0 1 5.5 5h3.6l2 2.2h7.4A2.5 2.5 0 0 1 21 9.7v7.8A2.5 2.5 0 0 1 18.5 20h-13A2.5 2.5 0 0 1 3 17.5v-10Z"/>',
    "folder-open": '<path d="M4 18.5 6.4 11a2 2 0 0 1 1.9-1.4H21l-2.6 8.2A2 2 0 0 1 16.5 19.2H5.5A2.5 2.5 0 0 1 3 16.7V6.5A2.5 2.5 0 0 1 5.5 4h3.3l2 2.2h6.4A2.3 2.3 0 0 1 19.5 8.5v1.1"/>',
    "file": '<path d="M14 3H7.5A2.5 2.5 0 0 0 5 5.5v13A2.5 2.5 0 0 0 7.5 21h9a2.5 2.5 0 0 0 2.5-2.5V8l-5-5Z"/><path d="M14 3v5h5"/>',
    "link": '<path d="M10 13.5a4 4 0 0 0 6 .4l2.6-2.6a4 4 0 0 0-5.7-5.7l-1.4 1.4"/><path d="M14 10.5a4 4 0 0 0-6-.4l-2.6 2.6a4 4 0 0 0 5.7 5.7l1.4-1.4"/>',
    "download": '<path d="M12 4v11M7.5 10.5 12 15l4.5-4.5"/><path d="M4.5 16.5v1A2.5 2.5 0 0 0 7 20h10a2.5 2.5 0 0 0 2.5-2.5v-1"/>',
    "export": '<path d="M12 15V4M7.5 8.5 12 4l4.5 4.5"/><path d="M4.5 13.5v4A2.5 2.5 0 0 0 7 20h10a2.5 2.5 0 0 0 2.5-2.5v-4"/>',
    "play": '<path d="M7.5 5.2v13.6a1 1 0 0 0 1.5.9l10.7-6.8a1 1 0 0 0 0-1.7L9 4.3a1 1 0 0 0-1.5.9Z"/>',
    "stop": '<rect x="6" y="6" width="12" height="12" rx="2.5"/>',
    "refresh": '<path d="M20 11.5A8 8 0 0 0 5.6 7M4 4v3.8h3.8"/><path d="M4 12.5A8 8 0 0 0 18.4 17M20 20v-3.8h-3.8"/>',
    "rotate-ccw": '<path d="M4 4v5h5"/><path d="M4.6 14a8 8 0 1 0 1.9-8.3L4 9"/>',
    "plus": '<path d="M12 5v14M5 12h14"/>',
    "pencil": '<path d="M15.5 4.5a2.1 2.1 0 0 1 3 3L8 18l-4 1 1-4 10.5-10.5Z"/>',
    "trash": '<path d="M4 7h16M9.5 7V4.8a.8.8 0 0 1 .8-.8h3.4a.8.8 0 0 1 .8.8V7M6.5 7l.9 12a1.5 1.5 0 0 0 1.5 1.4h6.2a1.5 1.5 0 0 0 1.5-1.4l.9-12"/><path d="M10 11v5.5M14 11v5.5"/>',
    "check": '<path d="m5 12.5 4.5 4.5L19 7.5"/>',
    "x": '<path d="M6 6l12 12M18 6 6 18"/>',
    "chevron-down": '<path d="m6 9.5 6 6 6-6"/>',
    "chevron-up": '<path d="m6 14.5 6-6 6 6"/>',
    "chevron-left": '<path d="m14.5 6-6 6 6 6"/>',
    "chevron-right": '<path d="m9.5 6 6 6-6 6"/>',
    "sun": '<circle cx="12" cy="12" r="4"/><path d="M12 2.5v2M12 19.5v2M2.5 12h2M19.5 12h2M5.3 5.3l1.4 1.4M17.3 17.3l1.4 1.4M5.3 18.7l1.4-1.4M17.3 6.7l1.4-1.4"/>',
    "moon": '<path d="M20 14.5A8 8 0 1 1 9.5 4a6.5 6.5 0 0 0 10.5 10.5Z"/>',
    "monitor": '<rect x="3" y="4" width="18" height="12.5" rx="2.5"/><path d="M8.5 20h7M12 16.5V20"/>',
    "info": '<circle cx="12" cy="12" r="9"/><path d="M12 11v5.5M12 7.6v.2"/>',
    "keyboard": '<rect x="2.5" y="6" width="19" height="12" rx="2.5"/><path d="M6.5 10h.01M10 10h.01M14 10h.01M17.5 10h.01M8 14.5h8"/>',
    "gauge": '<path d="M4.2 17a9 9 0 1 1 15.6 0"/><path d="m12 13.5 4-4.5"/><circle cx="12" cy="13.5" r="1.2"/>',
    "image": '<rect x="3" y="4" width="18" height="16" rx="2.5"/><circle cx="9" cy="9.5" r="1.8"/><path d="m21 15.5-4.5-4.5L6 20"/>',
    "shuffle": '<path d="M3 7h3.5a4 4 0 0 1 3.3 1.8l4.4 6.4A4 4 0 0 0 17.5 17H21M3 17h3.5a4 4 0 0 0 3.3-1.8M14.2 8.8A4 4 0 0 1 17.5 7H21"/><path d="m18 4 3 3-3 3M18 14l3 3-3 3"/>',
    # annotation tools
    "cursor": '<path d="M5 3.5 18.5 10l-5.8 1.9a1.5 1.5 0 0 0-.9.9L9.9 18.5 5 3.5Z"/>',
    "square": '<rect x="4.5" y="4.5" width="15" height="15" rx="1.5" stroke-dasharray="0"/>',
    "polygon": '<path d="M12 3.5 20 9.3l-3 9.7H7L4 9.3 12 3.5Z"/><circle cx="12" cy="3.5" r="1.1"/><circle cx="20" cy="9.3" r="1.1"/><circle cx="17" cy="19" r="1.1"/><circle cx="7" cy="19" r="1.1"/><circle cx="4" cy="9.3" r="1.1"/>',
    "pose": '<circle cx="12" cy="4.5" r="1.8"/><path d="M12 6.5v7M12 9l-5 2.5M12 9l5 2.5M12 13.5l-3.5 6.5M12 13.5l3.5 6.5"/>',
    "wand": '<path d="m4 20 11-11M13.5 7.5l3 3"/><path d="M17 2.5v3M15.5 4h3M20.5 8v3M19 9.5h3M9 2.5v2M8 3.5h2"/>',
    "copy": '<rect x="8.5" y="8.5" width="12" height="12" rx="2.5"/><path d="M15.5 8.5V6a2.5 2.5 0 0 0-2.5-2.5H6A2.5 2.5 0 0 0 3.5 6v7A2.5 2.5 0 0 0 6 15.5h2.5"/>',
    "empty": '<circle cx="12" cy="12" r="8.5"/><path d="m6 18 12-12"/>',
    "undo": '<path d="M9 14 4 9l5-5"/><path d="M4 9h10.5a5.5 5.5 0 0 1 0 11H11"/>',
    "redo": '<path d="m15 14 5-5-5-5"/><path d="M20 9H9.5a5.5 5.5 0 0 0 0 11H13"/>',
    "eye": '<path d="M2.5 12S6 5.5 12 5.5 21.5 12 21.5 12 18 18.5 12 18.5 2.5 12 2.5 12Z"/><circle cx="12" cy="12" r="3"/>',
    "tag": '<path d="M3.5 12.6V5a1.5 1.5 0 0 1 1.5-1.5h7.6l8 8a1.5 1.5 0 0 1 0 2.1l-7.5 7.5a1.5 1.5 0 0 1-2.1 0l-7.5-8.5Z"/><circle cx="8" cy="8" r="1.4"/>',
    "dot": '<circle cx="12" cy="12" r="2.2" fill="currentColor"/>',
}

_TONES = {"normal": "icon", "muted": "text_tertiary", "accent": "accent", "on_accent": "on_accent",
          "danger": "danger", "success": "success"}


def svg(name: str, color: str, width: float = 1.75) -> bytes:
    body = _P[name].replace("currentColor", color)
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="{color}" '
            f'stroke-width="{width}" stroke-linecap="round" stroke-linejoin="round">{body}</svg>').encode()


class _Engine(QIconEngine):
    def __init__(self, name: str, tone: str):
        super().__init__()
        self.name, self.tone = name, tone

    def _color(self, mode, state) -> str:
        from weightmaker.gui import theme

        t = theme.tokens()
        if mode == QIcon.Mode.Disabled:
            return t["text_disabled"]
        if self.tone == "normal" and state == QIcon.State.On:
            return t["accent"]
        return t[_TONES[self.tone]]

    def paint(self, painter: QPainter, rect, mode, state) -> None:
        r = QSvgRenderer(QByteArray(svg(self.name, self._color(mode, state))))
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        r.render(painter, QRectF(rect))
        painter.restore()

    def pixmap(self, size: QSize, mode, state) -> QPixmap:
        pm = QPixmap(size)
        pm.fill(Qt.GlobalColor.transparent)
        p = QPainter(pm)
        self.paint(p, pm.rect(), mode, state)
        p.end()
        return pm

    def scaledPixmap(self, size: QSize, mode, state, scale: float) -> QPixmap:  # noqa: N802 (Qt API)
        pm = self.pixmap(QSize(round(size.width() * scale), round(size.height() * scale)), mode, state)
        pm.setDevicePixelRatio(scale)
        return pm

    def clone(self) -> QIconEngine:
        return _Engine(self.name, self.tone)


def icon(name: str, tone: str = "normal") -> QIcon:
    if name not in _P:
        raise KeyError(name)
    return QIcon(_Engine(name, tone))


def names() -> list[str]:
    return list(_P)
