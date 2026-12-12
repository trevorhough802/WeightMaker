"""WeightMaker design system: colour tokens, typography, light/dark appearance and the app stylesheet.

Everything visual lives here so pages only say *what* a widget is (a primary button, a hint,
a card) and the theme decides how it looks:

* ``apply_theme(app, mode)`` with mode ``"system"``, ``"light"`` or ``"dark"``.
* ``set_role(widget, "primary")`` tags a widget for the stylesheet. Roles: buttons
  ``primary`` / ``destructive`` / ``ghost``; labels ``title`` / ``subtitle`` / ``section`` / ``hint`` /
  ``muted`` / ``badge``; ``console`` for log views; ``card`` for frames; ``subtle`` progress bars.
* ``tokens()`` gives the active colours for custom painting (canvas, icons).
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

from PySide6.QtCore import QEvent, QObject, QSettings, Qt
from PySide6.QtGui import QColor, QFont, QFontDatabase, QGuiApplication, QPalette
from PySide6.QtWidgets import QApplication, QWidget

from weightmaker.gui import icons

LIGHT = {
    "window": "#F5F5F7", "sidebar": "#ECECF0", "card": "#FFFFFF", "input": "#FFFFFF",
    "control": "#FFFFFF", "control_hover": "#F3F3F6", "control_pressed": "#E8E8EC",
    "border": "#D9D9DE", "border_strong": "#C4C4CA", "separator": "#E3E3E8",
    "text": "#1D1D1F", "text_secondary": "#6E6E73", "text_tertiary": "#8E8E93", "text_disabled": "#B9B9BF",
    "icon": "#3A3A3C", "accent": "#007AFF", "accent_hover": "#1A88FF", "accent_pressed": "#0064D1",
    "accent_soft": "rgba(0, 122, 255, 0.12)", "accent_soft_hex": "#E0EEFF", "on_accent": "#FFFFFF",
    "success": "#28A745", "warning": "#E08600", "danger": "#E5352B", "danger_soft": "rgba(229, 53, 43, 0.10)",
    "hover": "rgba(0, 0, 0, 0.045)", "canvas": "#E6E6EA", "canvas_text": "#6E6E73",
    "tooltip": "#FFFFFF", "tooltip_text": "#1D1D1F", "console": "#FBFBFD", "track": "#E3E3E8",
    "focus": "rgba(0, 122, 255, 0.45)",
}
DARK = {
    "window": "#1C1C1E", "sidebar": "#242427", "card": "#29292C", "input": "#1F1F22",
    "control": "#38383C", "control_hover": "#424247", "control_pressed": "#2F2F33",
    "border": "#3A3A3F", "border_strong": "#4A4A50", "separator": "#323236",
    "text": "#F2F2F4", "text_secondary": "#A1A1A8", "text_tertiary": "#76767E", "text_disabled": "#56565C",
    "icon": "#D1D1D6", "accent": "#0A84FF", "accent_hover": "#3395FF", "accent_pressed": "#0070E0",
    "accent_soft": "rgba(10, 132, 255, 0.20)", "accent_soft_hex": "#1B3352", "on_accent": "#FFFFFF",
    "success": "#30D158", "warning": "#FF9F0A", "danger": "#FF453A", "danger_soft": "rgba(255, 69, 58, 0.16)",
    "hover": "rgba(255, 255, 255, 0.06)", "canvas": "#141416", "canvas_text": "#8E8E93",
    "tooltip": "#3A3A3E", "tooltip_text": "#F2F2F4", "console": "#18181A", "track": "#3A3A3F",
    "focus": "rgba(10, 132, 255, 0.55)",
}

MODES = ("system", "light", "dark")
_state = {"mode": "system", "dark": True, "tokens": DARK, "assets": None, "filter": None}

UI_FONTS = ("Segoe UI Variable Text", "Segoe UI Variable", "SF Pro Text", ".AppleSystemUIFont", "Inter",
            "Segoe UI", "Helvetica Neue", "Noto Sans", "DejaVu Sans")
MONO_FONTS = ("Cascadia Mono", "Cascadia Code", "SF Mono", "JetBrains Mono", "Consolas", "Menlo",
              "DejaVu Sans Mono", "Monospace")


def tokens() -> dict:
    return _state["tokens"]


def is_dark() -> bool:
    return _state["dark"]


def mode() -> str:
    return _state["mode"]


def color(name: str) -> QColor:
    return QColor(tokens()[name])


def _pick(families: tuple[str, ...]) -> str:
    have = set(QFontDatabase.families())
    return next((f for f in families if f in have), "")


def ui_font_family() -> str:
    return _pick(UI_FONTS)


def mono_font_family() -> str:
    return _pick(MONO_FONTS) or "monospace"


def set_role(widget: QWidget, role: str) -> QWidget:
    """Tag a widget for the stylesheet; re-polishes if it is already styled."""
    widget.setProperty("role", role)
    st = widget.style()
    st.unpolish(widget)
    st.polish(widget)
    return widget


def saved_mode() -> str:
    m = str(QSettings("WeightMaker", "WeightMaker").value("appearance", "system"))
    return m if m in MODES else "system"


def _system_is_dark() -> bool:
    try:
        scheme = QGuiApplication.styleHints().colorScheme()
        if scheme == Qt.ColorScheme.Light:
            return False
        if scheme == Qt.ColorScheme.Dark:
            return True
    except AttributeError:  # Qt < 6.5
        pass
    return True  # unknown: the app has always been dark


def _assets(t: dict, dark: bool) -> dict[str, str]:
    """Write the small SVGs the stylesheet needs (check marks, arrows) and return their paths."""
    if _state["assets"] is None:
        _state["assets"] = Path(tempfile.mkdtemp(prefix="weightmaker-theme-"))
    d: Path = _state["assets"]
    tag = "d" if dark else "l"
    out = {}
    for key, name, col, width in (
        ("check", "check", t["on_accent"], 3.0), ("down", "chevron-down", t["text_secondary"], 2.4),
        ("up", "chevron-up", t["text_secondary"], 2.4), ("down_dis", "chevron-down", t["text_disabled"], 2.4),
        ("up_dis", "chevron-up", t["text_disabled"], 2.4), ("dot", "dot", t["on_accent"], 0),
    ):
        p = d / f"{key}_{tag}.svg"
        if not p.exists():
            p.write_bytes(icons.svg(name, col, width))
        out[key] = p.as_posix()
    return out


def stylesheet(t: dict, a: dict[str, str]) -> str:
    mono = mono_font_family()
    return f"""
* {{ outline: none; }}
QMainWindow, QDialog {{ background: {t['window']}; }}
QWidget {{ color: {t['text']}; }}
QWidget:disabled {{ color: {t['text_disabled']}; }}
QToolTip {{ background: {t['tooltip']}; color: {t['tooltip_text']}; border: 1px solid {t['border']};
    border-radius: 6px; padding: 5px 8px; }}

/* ---------- sidebar & chrome */
#Sidebar {{ background: {t['sidebar']}; border-right: 1px solid {t['separator']}; }}
#Sidebar QLabel {{ background: transparent; }}
#AppName {{ font-size: 15px; font-weight: 600; }}
#AppVersion {{ color: {t['text_tertiary']}; font-size: 11px; }}
#ProjectCard {{ background: {t['card']}; border: 1px solid {t['border']}; border-radius: 10px; }}
#ProjectName {{ font-weight: 600; font-size: 13px; }}
#ProjectPath {{ color: {t['text_secondary']}; font-size: 11px; }}
QPushButton#NavItem {{ text-align: left; padding: 7px 10px; border: none; border-radius: 8px;
    background: transparent; color: {t['text']}; font-size: 13px; min-height: 20px; }}
QPushButton#NavItem:hover {{ background: {t['hover']}; }}
QPushButton#NavItem:checked {{ background: {t['accent_soft']}; color: {t['accent']}; font-weight: 600; }}
QPushButton#NavItem:disabled {{ color: {t['text_disabled']}; }}
QLabel#NavBadge {{ color: {t['text_secondary']}; font-size: 11px; background: transparent; }}
QLabel#NavBadge[state="done"] {{ color: {t['success']}; }}
#KeyStrip {{ background: {t['sidebar']}; border-top: 1px solid {t['separator']}; }}
#KeyStrip QWidget {{ background: transparent; }}
QLabel#Keycap {{ background: {t['card']}; color: {t['text']}; border: 1px solid {t['border']};
    border-bottom: 2px solid {t['border_strong']}; border-radius: 5px; padding: 0 5px; min-width: 12px;
    font-family: "{mono}"; font-size: 11px; }}
QLabel#KeyText {{ color: {t['text_secondary']}; font-size: 12px; }}
QPushButton#KeyMore {{ background: transparent; border: none; color: {t['accent']}; font-size: 12px;
    padding: 2px 4px; min-height: 16px; }}
QPushButton#KeyMore:hover {{ text-decoration: underline; }}
#PageHeader {{ background: {t['window']}; border-bottom: 1px solid {t['separator']}; }}
QLabel[role="title"] {{ font-size: 21px; font-weight: 600; }}
QLabel[role="subtitle"] {{ color: {t['text_secondary']}; font-size: 13px; }}
QLabel[role="section"] {{ color: {t['text_secondary']}; font-size: 11px; font-weight: 600;
    letter-spacing: 0.4px; padding: 2px 2px 0 2px; }}
QLabel[role="hint"] {{ color: {t['text_secondary']}; font-size: 12px; }}
QLabel[role="muted"] {{ color: {t['text_tertiary']}; }}
QLabel[role="badge"] {{ background: {t['accent_soft']}; color: {t['accent']}; border-radius: 9px;
    padding: 1px 8px; font-size: 11px; font-weight: 600; }}
QLabel[role="status"] {{ color: {t['text_secondary']}; font-size: 12px; padding: 2px 2px; }}
QStatusBar {{ background: {t['window']}; color: {t['text_secondary']}; border-top: 1px solid {t['separator']};
    padding-left: 10px; font-size: 12px; }}
QStatusBar QLabel {{ color: {t['text_secondary']}; }}
QStatusBar::item {{ border: none; }}
QMenuBar {{ background: {t['window']}; border-bottom: 1px solid {t['separator']}; padding: 2px 6px; }}
QMenuBar::item {{ background: transparent; padding: 4px 10px; border-radius: 6px; }}
QMenuBar::item:selected {{ background: {t['hover']}; }}
QMenu {{ background: {t['card']}; border: 1px solid {t['border']}; border-radius: 10px; padding: 5px; }}
QMenu::item {{ padding: 6px 28px 6px 12px; border-radius: 6px; }}
QMenu::item:selected {{ background: {t['accent']}; color: {t['on_accent']}; }}
QMenu::item:disabled {{ color: {t['text_disabled']}; }}
QMenu::separator {{ height: 1px; background: {t['separator']}; margin: 5px 8px; }}
QMenu::indicator {{ width: 14px; height: 14px; left: 6px; }}
QMenu::indicator:checked {{ image: url({a['check']}); background: {t['accent']}; border-radius: 4px; }}

/* ---------- cards */
QGroupBox {{ background: {t['card']}; border: 1px solid {t['border']}; border-radius: 12px;
    margin-top: 28px; padding: 12px 14px 12px 14px; font-weight: 600; }}
QGroupBox::title {{ subcontrol-origin: margin; subcontrol-position: top left; left: 4px; top: 2px;
    padding: 0 2px; color: {t['text']}; }}
QGroupBox QWidget {{ font-weight: 400; }}
QFrame[role="card"] {{ background: {t['card']}; border: 1px solid {t['border']}; border-radius: 12px; }}
QFrame[role="card"] QLabel {{ background: transparent; }}
QLabel#ImageView {{ background: {t['canvas']}; color: {t['canvas_text']}; border-radius: 10px;
    border: 1px solid {t['border']}; }}
QScrollArea {{ background: transparent; border: none; }}
QScrollArea > QWidget > QWidget {{ background: transparent; }}

/* ---------- buttons */
QPushButton, QToolButton {{ background: {t['control']}; border: 1px solid {t['border']}; border-radius: 8px;
    padding: 6px 14px; min-height: 18px; color: {t['text']}; }}
QPushButton:hover, QToolButton:hover {{ background: {t['control_hover']}; border-color: {t['border_strong']}; }}
QPushButton:pressed, QToolButton:pressed {{ background: {t['control_pressed']}; }}
QPushButton:disabled, QToolButton:disabled {{ color: {t['text_disabled']}; background: {t['control']};
    border-color: {t['separator']}; }}
QPushButton:focus {{ border-color: {t['accent']}; }}
QPushButton[role="primary"] {{ background: {t['accent']}; border: 1px solid {t['accent']}; color: {t['on_accent']};
    font-weight: 600; padding: 7px 18px; }}
QPushButton[role="primary"]:hover {{ background: {t['accent_hover']}; border-color: {t['accent_hover']}; }}
QPushButton[role="primary"]:pressed {{ background: {t['accent_pressed']}; }}
QPushButton[role="primary"]:disabled {{ background: {t['control']}; border-color: {t['separator']};
    color: {t['text_disabled']}; }}
QPushButton[role="primary"]:focus {{ border-color: {t['accent_pressed']}; }}
QPushButton[role="destructive"] {{ color: {t['danger']}; }}
QPushButton[role="destructive"]:hover {{ background: {t['danger_soft']}; border-color: {t['danger']}; }}
QPushButton[role="destructive"]:disabled {{ color: {t['text_disabled']}; }}
QPushButton[role="ghost"], QToolButton[role="ghost"] {{ background: transparent; border: 1px solid transparent; }}
QPushButton[role="ghost"]:hover, QToolButton[role="ghost"]:hover {{ background: {t['hover']}; }}
QPushButton[role="link"] {{ background: transparent; border: none; color: {t['accent']}; padding: 2px 4px; }}
QPushButton[role="link"]:hover {{ text-decoration: underline; }}
QPushButton[role="segment"] {{ background: transparent; border: none; border-radius: 6px; padding: 4px 6px;
    color: {t['text_secondary']}; }}
QPushButton[role="segment"]:hover {{ color: {t['text']}; }}
QPushButton[role="segment"]:checked {{ background: {t['control']}; color: {t['text']};
    border: 1px solid {t['border']}; }}
#Segmented {{ background: {t['hover']}; border-radius: 8px; }}

/* ---------- annotate toolbar */
QToolBar {{ background: transparent; border: none; spacing: 2px; padding: 0; }}
QToolBar::separator {{ background: {t['separator']}; width: 1px; margin: 6px 6px; }}
QToolBar QToolButton {{ background: transparent; border: 1px solid transparent; border-radius: 7px;
    padding: 5px 8px; }}
QToolBar QToolButton:hover {{ background: {t['hover']}; }}
QToolBar QToolButton:checked {{ background: {t['accent_soft']}; color: {t['accent']}; font-weight: 600; }}
QToolBar QToolButton:disabled {{ background: transparent; border-color: transparent; }}
#ToolStrip {{ background: {t['card']}; border: 1px solid {t['border']}; border-radius: 10px; }}

/* ---------- inputs */
QLineEdit, QAbstractSpinBox, QComboBox, QPlainTextEdit, QTextEdit {{ background: {t['input']};
    border: 1px solid {t['border']}; border-radius: 7px; padding: 5px 8px;
    selection-background-color: {t['accent']}; selection-color: {t['on_accent']}; }}
QLineEdit, QAbstractSpinBox, QComboBox {{ min-height: 20px; }}
QLineEdit:hover, QAbstractSpinBox:hover, QComboBox:hover {{ border-color: {t['border_strong']}; }}
QLineEdit:focus, QAbstractSpinBox:focus, QComboBox:focus, QPlainTextEdit:focus {{ border: 1px solid {t['accent']}; }}
QLineEdit:disabled, QAbstractSpinBox:disabled, QComboBox:disabled {{ background: {t['window']};
    color: {t['text_disabled']}; border-color: {t['separator']}; }}
QLineEdit[readOnly="true"] {{ background: {t['window']}; }}
QComboBox {{ padding-right: 26px; }}
QComboBox::drop-down {{ subcontrol-origin: padding; subcontrol-position: center right; width: 24px; border: none; }}
QComboBox::down-arrow {{ image: url({a['down']}); width: 12px; height: 12px; }}
QComboBox::down-arrow:disabled {{ image: url({a['down_dis']}); }}
QComboBox QAbstractItemView {{ background: {t['card']}; border: 1px solid {t['border']}; border-radius: 8px;
    padding: 4px; selection-background-color: {t['accent']}; selection-color: {t['on_accent']}; outline: none; }}
QComboBox QAbstractItemView::item {{ min-height: 26px; padding: 0 8px; border-radius: 5px; }}
QAbstractSpinBox {{ padding-right: 22px; }}
QAbstractSpinBox::up-button, QAbstractSpinBox::down-button {{ subcontrol-origin: border; width: 20px;
    border: none; background: transparent; }}
QAbstractSpinBox::up-button {{ subcontrol-position: top right; margin: 2px 2px 0 0; }}
QAbstractSpinBox::down-button {{ subcontrol-position: bottom right; margin: 0 2px 2px 0; }}
QAbstractSpinBox::up-button:hover, QAbstractSpinBox::down-button:hover {{ background: {t['hover']};
    border-radius: 4px; }}
QAbstractSpinBox::up-arrow {{ image: url({a['up']}); width: 9px; height: 9px; }}
QAbstractSpinBox::down-arrow {{ image: url({a['down']}); width: 9px; height: 9px; }}
QAbstractSpinBox::up-arrow:disabled, QAbstractSpinBox::up-arrow:off {{ image: url({a['up_dis']}); }}
QAbstractSpinBox::down-arrow:disabled, QAbstractSpinBox::down-arrow:off {{ image: url({a['down_dis']}); }}
QPlainTextEdit[role="console"] {{ background: {t['console']}; font-family: "{mono}"; font-size: 12px;
    padding: 8px 10px; border-radius: 10px; color: {t['text_secondary']}; }}

/* ---------- check boxes, radios, sliders */
QCheckBox, QRadioButton {{ spacing: 8px; background: transparent; }}
QCheckBox::indicator, QRadioButton::indicator {{ width: 16px; height: 16px; background: {t['input']};
    border: 1px solid {t['border_strong']}; }}
QCheckBox::indicator {{ border-radius: 5px; }}
QRadioButton::indicator {{ border-radius: 9px; }}
QCheckBox::indicator:hover, QRadioButton::indicator:hover {{ border-color: {t['accent']}; }}
QCheckBox::indicator:checked {{ background: {t['accent']}; border-color: {t['accent']}; image: url({a['check']}); }}
QRadioButton::indicator:checked {{ background: {t['accent']}; border-color: {t['accent']}; image: url({a['dot']}); }}
QCheckBox::indicator:disabled, QRadioButton::indicator:disabled {{ background: {t['window']};
    border-color: {t['separator']}; }}
QCheckBox::indicator:checked:disabled, QRadioButton::indicator:checked:disabled {{
    background: {t['text_disabled']}; border-color: {t['text_disabled']}; }}
QSlider {{ background: transparent; min-height: 22px; }}
QSlider::groove:horizontal {{ height: 4px; background: {t['track']}; border-radius: 2px; }}
QSlider::sub-page:horizontal {{ background: {t['accent']}; border-radius: 2px; }}
QSlider::sub-page:horizontal:disabled {{ background: {t['text_disabled']}; }}
QSlider::handle:horizontal {{ background: #FFFFFF; border: 1px solid {t['border_strong']}; width: 16px;
    height: 16px; margin: -7px 0; border-radius: 9px; }}
QSlider::handle:horizontal:hover {{ border-color: {t['accent']}; }}

/* ---------- progress */
QProgressBar {{ background: {t['track']}; border: none; border-radius: 3px; max-height: 6px; min-height: 6px;
    text-align: center; color: transparent; }}
QProgressBar::chunk {{ background: {t['accent']}; border-radius: 3px; }}

/* ---------- lists */
QListWidget, QListView, QTreeView, QTableView {{ background: {t['card']}; border: 1px solid {t['border']};
    border-radius: 10px; padding: 4px; outline: none; }}
QListWidget::item, QListView::item {{ padding: 4px 8px; border-radius: 6px; margin: 0; }}
QListWidget::item:hover, QListView::item:hover {{ background: {t['hover']}; }}
QListWidget::item:selected, QListView::item:selected {{ background: {t['accent_soft']}; color: {t['text']}; }}
QListWidget:disabled {{ background: {t['window']}; }}

/* ---------- scroll bars */
QScrollBar:vertical {{ background: transparent; width: 11px; margin: 2px; }}
QScrollBar:horizontal {{ background: transparent; height: 11px; margin: 2px; }}
QScrollBar::handle {{ background: {t['border_strong']}; border-radius: 3px; }}
QScrollBar::handle:hover {{ background: {t['text_tertiary']}; }}
QScrollBar::handle:vertical {{ min-height: 32px; margin: 0 1px; }}
QScrollBar::handle:horizontal {{ min-width: 32px; margin: 1px 0; }}
QScrollBar::add-line, QScrollBar::sub-line {{ width: 0; height: 0; border: none; background: none; }}
QScrollBar::add-page, QScrollBar::sub-page {{ background: none; }}

/* ---------- splitters, tabs, dialogs */
QSplitter::handle {{ background: transparent; }}
QSplitter::handle:horizontal {{ width: 8px; }}
QSplitter::handle:vertical {{ height: 8px; }}
QTabWidget::pane {{ border: none; top: -1px; }}
QTabBar::tab {{ background: transparent; border: none; padding: 7px 14px; margin: 4px 2px; border-radius: 7px;
    color: {t['text_secondary']}; }}
QTabBar::tab:hover {{ background: {t['hover']}; color: {t['text']}; }}
QTabBar::tab:selected {{ background: {t['accent_soft']}; color: {t['accent']}; font-weight: 600; }}
QDialogButtonBox QPushButton {{ min-width: 76px; }}
QMessageBox QLabel {{ font-size: 13px; }}
QProgressDialog QLabel {{ font-size: 13px; }}
"""


def _palette(t: dict) -> QPalette:
    pal = QPalette()
    c = QColor
    roles = {
        QPalette.Window: t["window"], QPalette.WindowText: t["text"], QPalette.Base: t["input"],
        QPalette.AlternateBase: t["card"], QPalette.ToolTipBase: t["tooltip"], QPalette.ToolTipText: t["tooltip_text"],
        QPalette.Text: t["text"], QPalette.Button: t["control"], QPalette.ButtonText: t["text"],
        QPalette.Highlight: t["accent"], QPalette.HighlightedText: t["on_accent"], QPalette.Link: t["accent"],
        QPalette.PlaceholderText: t["text_tertiary"], QPalette.Mid: t["border"], QPalette.Midlight: t["separator"],
        QPalette.Dark: t["border_strong"], QPalette.Light: t["card"], QPalette.BrightText: t["danger"],
    }
    for role, val in roles.items():
        pal.setColor(role, c(val))
    for role in (QPalette.Text, QPalette.ButtonText, QPalette.WindowText):
        pal.setColor(QPalette.Disabled, role, c(t["text_disabled"]))
    pal.setColor(QPalette.Disabled, QPalette.Base, c(t["window"]))
    return pal


class _TitleBarFilter(QObject):
    """Windows 11: tint every top-level window's title bar to match the theme."""

    def eventFilter(self, obj, ev):  # noqa: N802 (Qt API)
        if ev.type() == QEvent.Type.Show and isinstance(obj, QWidget) and obj.isWindow():
            style_title_bar(obj)
        return False


def style_title_bar(win: QWidget) -> None:
    if sys.platform != "win32":
        return
    try:
        import ctypes
        from ctypes import wintypes

        hwnd = wintypes.HWND(int(win.winId()))
        dwm = ctypes.windll.dwmapi

        def setattr_(attr: int, value: int) -> None:
            v = ctypes.c_int(value)
            dwm.DwmSetWindowAttribute(hwnd, attr, ctypes.byref(v), ctypes.sizeof(v))

        def colorref(hexstr: str) -> int:
            q = QColor(hexstr)
            return q.red() | (q.green() << 8) | (q.blue() << 16)

        t = tokens()
        setattr_(20, 1 if is_dark() else 0)          # DWMWA_USE_IMMERSIVE_DARK_MODE
        setattr_(33, 2)                               # DWMWA_WINDOW_CORNER_PREFERENCE: round
        setattr_(35, colorref(t["window"]))           # DWMWA_CAPTION_COLOR (Windows 11)
        setattr_(36, colorref(t["text"]))             # DWMWA_TEXT_COLOR
        setattr_(34, colorref(t["separator"]))        # DWMWA_BORDER_COLOR
    except Exception:  # noqa: BLE001 (older Windows: keep the default title bar)
        pass


def apply_theme(app: QApplication | None = None, mode_: str | None = None) -> None:
    """Apply the light/dark theme to the whole app. ``mode_`` None uses the saved preference."""
    app = app or QApplication.instance()
    m = mode_ or saved_mode()
    _state["mode"] = m
    dark = _system_is_dark() if m == "system" else m == "dark"
    _state["dark"] = dark
    t = _state["tokens"] = DARK if dark else LIGHT
    if app.style().objectName().lower() != "fusion":
        app.setStyle("Fusion")
    fam = ui_font_family()
    if fam:
        f = QFont(fam)
        f.setPointSizeF(10 if sys.platform == "win32" else 10.5)
        f.setHintingPreference(QFont.HintingPreference.PreferNoHinting)
        app.setFont(f)
    app.setPalette(_palette(t))
    app.setStyleSheet(stylesheet(t, _assets(t, dark)))
    if _state["filter"] is None:
        _state["filter"] = _TitleBarFilter(app)
        app.installEventFilter(_state["filter"])
        try:
            QGuiApplication.styleHints().colorSchemeChanged.connect(
                lambda *_: _state["mode"] == "system" and apply_theme(app, "system"))
        except AttributeError:
            pass
    for w in app.topLevelWidgets():
        if w.isVisible():
            style_title_bar(w)
        w.update()


def set_mode(mode_: str) -> None:
    QSettings("WeightMaker", "WeightMaker").setValue("appearance", mode_)
    apply_theme(None, mode_)
