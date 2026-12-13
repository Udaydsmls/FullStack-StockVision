"""A form generated from ``stockvision.models.hyperparams.Param`` specs."""

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QGridLayout,
    QLabel,
    QSpinBox,
    QWidget,
)


class ParamForm(QWidget):
    changed = Signal()

    COLUMNS = 2

    def __init__(self, parent=None):
        super().__init__(parent)
        self._specs = []
        self._editors = {}
        self._grid = QGridLayout(self)
        self._grid.setContentsMargins(0, 0, 0, 0)
        self._grid.setHorizontalSpacing(14)
        self._grid.setVerticalSpacing(8)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        columns = 2 if self.width() >= 620 else 1
        if columns != self.COLUMNS and self._specs:
            values = self.values()
            self.COLUMNS = columns
            self.set_specs(self._specs, values)

    def set_specs(self, specs, values=None):
        """Rebuild the editors for ``specs`` and fill them with ``values`` (defaults otherwise)."""
        while self._grid.count():
            item = self._grid.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        self._specs = list(specs)
        self._editors = {}
        for i, spec in enumerate(self._specs):
            row, col = divmod(i, self.COLUMNS)
            label = QLabel(spec.label)
            label.setObjectName("formLabel")
            label.setToolTip(spec.help)
            editor = self._make_editor(spec)
            editor.setToolTip(spec.help)
            self._editors[spec.name] = editor
            self._grid.addWidget(label, row, col * 2)
            self._grid.addWidget(editor, row, col * 2 + 1)
        for col in range(4):
            self._grid.setColumnStretch(col, 1 if col % 2 and col // 2 < self.COLUMNS else 0)
        if not self._specs:
            note = QLabel("This model has no architecture settings.")
            note.setObjectName("mutedLabel")
            self._grid.addWidget(note, 0, 0, 1, self.COLUMNS * 2)
        self.set_values(values or {})

    def _make_editor(self, spec):
        if spec.kind == "int":
            editor = QSpinBox()
            editor.setRange(int(spec.low), int(spec.high))
            editor.setSingleStep(int(spec.step or 1))
            editor.valueChanged.connect(self.changed)
        elif spec.kind == "float":
            editor = QDoubleSpinBox()
            if spec.log:
                editor.setDecimals(5)
                editor.setSingleStep(float(spec.low))
            else:
                editor.setDecimals(3)
                editor.setSingleStep((float(spec.high) - float(spec.low)) / 50)
            editor.setRange(float(spec.low), float(spec.high))
            editor.valueChanged.connect(self.changed)
        elif spec.kind == "bool":
            editor = QCheckBox()
            editor.toggled.connect(self.changed)
        else:
            editor = QComboBox()
            for choice in spec.choices:
                editor.addItem(str(choice), choice)
            editor.currentIndexChanged.connect(self.changed)
        return editor

    def values(self):
        out = {}
        for spec in self._specs:
            editor = self._editors[spec.name]
            if spec.kind == "int":
                out[spec.name] = editor.value()
            elif spec.kind == "float":
                out[spec.name] = float(editor.value())
            elif spec.kind == "bool":
                out[spec.name] = editor.isChecked()
            else:
                out[spec.name] = editor.currentData()
        return out

    def set_values(self, values):
        for spec in self._specs:
            value = spec.coerce(values[spec.name]) if spec.name in values else spec.default
            editor = self._editors[spec.name]
            if spec.kind in ("int", "float"):
                editor.setValue(value)
            elif spec.kind == "bool":
                editor.setChecked(bool(value))
            else:
                index = editor.findData(value)
                editor.setCurrentIndex(max(0, index))

    def reset(self):
        self.set_values({})
