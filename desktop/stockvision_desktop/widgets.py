"""Small reusable widgets shared by the chart view and the DEV lab."""

from PySide6.QtCore import QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QFont, QPainter
from PySide6.QtWidgets import QButtonGroup, QFrame, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from . import theme


class SegmentedControl(QFrame):
    """A row of mutually exclusive pill buttons, like TradingView's interval bar."""

    changed = Signal(object)

    def __init__(self, options, current=None, on_change=None, parent=None):
        """``options``: {value: label} or {value: (label, tooltip)}."""
        super().__init__(parent)
        self.setObjectName("segments")
        self._group = QButtonGroup(self)
        self._group.setExclusive(True)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(3, 3, 3, 3)
        layout.setSpacing(2)
        for value, spec in options.items():
            label, tooltip = spec if isinstance(spec, tuple) else (spec, "")
            button = QPushButton(label)
            button.setObjectName("segment")
            button.setCheckable(True)
            button.setCursor(Qt.PointingHandCursor)
            button.setToolTip(tooltip)
            button.setProperty("value", value)
            button.setChecked(value == current)
            self._group.addButton(button)
            layout.addWidget(button)
        if self._group.checkedButton() is None and self._group.buttons():
            self._group.buttons()[0].setChecked(True)
        self._group.buttonClicked.connect(lambda button: self.changed.emit(button.property("value")))
        if on_change is not None:
            self.changed.connect(on_change)

    def value(self):
        button = self._group.checkedButton()
        return button.property("value") if button else None

    def set_value(self, value):
        for button in self._group.buttons():
            if button.property("value") == value:
                button.setChecked(True)
                return True
        return False


class Card(QFrame):
    """A rounded panel with a title, an optional hint line and a body layout."""

    def __init__(self, title, hint="", parent=None):
        super().__init__(parent)
        self.setObjectName("card")
        outer = QVBoxLayout(self)
        outer.setContentsMargins(18, 16, 18, 18)
        outer.setSpacing(10)
        header = QHBoxLayout()
        header.setSpacing(8)
        self.title = QLabel(title)
        self.title.setObjectName("cardTitle")
        header.addWidget(self.title)
        header.addStretch(1)
        self.header = header
        outer.addLayout(header)
        if hint:
            self.hint = QLabel(hint)
            self.hint.setObjectName("cardHint")
            self.hint.setWordWrap(True)
            outer.addWidget(self.hint)
        self.body = QVBoxLayout()
        self.body.setSpacing(10)
        outer.addLayout(self.body)


class StatTile(QFrame):
    """A big number with a caption underneath."""

    def __init__(self, caption, parent=None):
        super().__init__(parent)
        self.setObjectName("stat")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 10, 14, 10)
        layout.setSpacing(2)
        self.value = QLabel("—")
        self.value.setObjectName("statValue")
        self.caption = QLabel(caption)
        self.caption.setObjectName("statCaption")
        layout.addWidget(self.value)
        layout.addWidget(self.caption)

    def set(self, text, tone=None, caption=None):
        self.value.setText(text)
        self.value.setStyleSheet(f"color: {tone};" if tone else "")
        if caption is not None:
            self.caption.setText(caption)


class CorrelationBars(QWidget):
    """Horizontal bars of ρ per sector; suggested sectors are highlighted."""

    ROW = 30

    def __init__(self, parent=None):
        super().__init__(parent)
        self._rows = []  # (sector, rho, suggested, own)
        self._threshold = 0.6

    def set_ranking(self, ranking, suggested, threshold):
        chosen = set(suggested)
        self._rows = [(r["sector"], r["rho"], r["sector"] in chosen, r.get("own", False)) for r in ranking]
        self._threshold = threshold
        self.updateGeometry()
        self.update()

    def sizeHint(self):
        return QSize(420, max(1, len(self._rows)) * self.ROW + 8)

    def minimumSizeHint(self):
        return self.sizeHint()

    def paintEvent(self, _event):
        if not self._rows:
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        width = self.width()
        label_w = 220
        value_w = 52
        bar_left = label_w
        bar_w = max(40, width - label_w - value_w - 8)
        zero_x = bar_left + bar_w * 0.5  # bars span ρ in [-1, 1]
        threshold_x = zero_x + bar_w * 0.5 * self._threshold
        painter.setPen(theme.color(theme.SUBTLE, 0.6))
        painter.drawLine(int(threshold_x), 0, int(threshold_x), self.height())
        for i, (sector, rho, suggested, own) in enumerate(self._rows):
            y = 4 + i * self.ROW
            painter.setFont(theme.ui_font(10, QFont.DemiBold if suggested else QFont.Normal))
            painter.setPen(QColor(theme.TEXT if suggested else theme.MUTED))
            name = sector + ("  (own)" if own else "")
            painter.drawText(QRectF(0, y, label_w - 10, self.ROW - 6), Qt.AlignVCenter | Qt.AlignLeft, name)
            track = QRectF(bar_left, y + 6, bar_w, self.ROW - 18)
            painter.setPen(Qt.NoPen)
            painter.setBrush(QColor(theme.RAISED))
            painter.drawRoundedRect(track, 4, 4)
            if rho is not None:
                end = zero_x + bar_w * 0.5 * rho
                bar = QRectF(min(zero_x, end), track.top(), abs(end - zero_x), track.height())
                painter.setBrush(theme.color(theme.ACCENT if suggested else theme.SUBTLE, 0.9 if suggested else 0.6))
                painter.drawRoundedRect(bar, 4, 4)
            painter.setFont(theme.ui_font(10))
            painter.setPen(QColor(theme.TEXT if suggested else theme.MUTED))
            painter.drawText(
                QRectF(bar_left + bar_w + 8, y, value_w, self.ROW - 6),
                Qt.AlignVCenter | Qt.AlignLeft,
                "—" if rho is None else f"{rho:+.2f}",
            )
