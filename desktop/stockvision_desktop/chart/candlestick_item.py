"""A pyqtgraph item that draws OHLC candles at x = 0, 1, 2, ..."""

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QPointF, QRectF
from PySide6.QtGui import QPainter, QPicture

from .. import theme

BODY_HALF_WIDTH = 0.32  # leaves a little air between neighbouring candles
BODY_ALPHA = 0.88
WICK_ALPHA = 0.7


class CandlestickItem(pg.GraphicsObject):
    """Candles are pre-rendered into a QPicture, so panning and zooming are cheap.

    Bodies and wicks are slightly translucent so the chart reads softer than
    fully saturated blocks, while staying clearly green/red.
    """

    def __init__(self, up_color=theme.UP, down_color=theme.DOWN):
        super().__init__()
        self._styles = {
            True: self._style(up_color),
            False: self._style(down_color),
        }
        self._picture = QPicture()
        self._bounds = QRectF()

    @staticmethod
    def _style(hex_color):
        body = theme.color(hex_color, BODY_ALPHA)
        return (
            pg.mkPen(theme.color(hex_color, WICK_ALPHA), width=1),  # wick
            pg.mkPen(body, width=1),  # body outline, keeps flat candles visible
            pg.mkBrush(body),
        )

    def set_data(self, opens, highs, lows, closes):
        opens, highs, lows, closes = (np.asarray(a, dtype=float) for a in (opens, highs, lows, closes))
        picture = QPicture()
        painter = QPainter(picture)
        painter.setRenderHint(QPainter.Antialiasing)
        w = BODY_HALF_WIDTH
        for i, (o, h, l, c) in enumerate(zip(opens, highs, lows, closes)):
            wick_pen, body_pen, brush = self._styles[c >= o]
            painter.setPen(wick_pen)
            painter.drawLine(QPointF(i, l), QPointF(i, min(o, c)))
            painter.drawLine(QPointF(i, max(o, c)), QPointF(i, h))
            painter.setPen(body_pen)
            painter.setBrush(brush)
            if o == c:
                painter.drawLine(QPointF(i - w, o), QPointF(i + w, c))
            else:
                painter.drawRect(QRectF(i - w, min(o, c), 2 * w, abs(c - o)))
        painter.end()

        self.prepareGeometryChange()
        self._picture = picture
        if len(closes):
            low, high = float(np.nanmin(lows)), float(np.nanmax(highs))
            self._bounds = QRectF(-w, low, len(closes) - 1 + 2 * w, high - low)
        else:
            self._bounds = QRectF()
        self.update()

    def paint(self, painter, *args):
        painter.drawPicture(0, 0, self._picture)

    def boundingRect(self):
        return self._bounds
