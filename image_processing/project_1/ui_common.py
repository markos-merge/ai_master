"""Widgets shared by the Part 1 and Part 2 pages."""

import numpy as np
from PyQt6 import QtCore, QtWidgets
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QImage, QPainter, QPixmap
from PyQt6.QtWidgets import QLabel

# Filter for the open-image dialogs.  It lists the formats Qt's own image
# readers load; the PPM family is what HPatches sequences ship as.  The
# folder comparison tab scans for the same extensions.
IMAGE_EXTENSIONS = (
    ".png", ".jpg", ".jpeg", ".bmp", ".gif", ".tif", ".tiff",
    ".ppm", ".pgm", ".pnm",
)
IMAGE_FILTER = (
    "Images (" + " ".join("*" + extension for extension in IMAGE_EXTENSIONS)
    + ");;All files (*)"
)


class CollapsiblePanel(QtWidgets.QWidget):
    """A bold title button that shows or hides its body."""

    def __init__(self, title, parent=None):
        super().__init__(parent)
        self.toggle = QtWidgets.QToolButton(self)
        self.toggle.setText(title)
        self.toggle.setCheckable(True)
        self.toggle.setArrowType(Qt.ArrowType.RightArrow)
        self.toggle.setToolButtonStyle(
            Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.toggle.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Expanding,
            QtWidgets.QSizePolicy.Policy.Fixed)
        self.toggle.setStyleSheet(
            "QToolButton { border: none; text-align: left; font-weight: bold; }")
        self.toggle.toggled.connect(self.on_toggled)

        self.body = QtWidgets.QWidget(self)
        self.body.setVisible(False)

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self.toggle)
        layout.addWidget(self.body)

    def set_body_layout(self, layout):
        self.body.setLayout(layout)

    def on_toggled(self, expanded):
        self.body.setVisible(expanded)
        self.toggle.setArrowType(
            Qt.ArrowType.DownArrow if expanded else Qt.ArrowType.RightArrow)


class ScaledPixmapLabel(QLabel):
    """QLabel that draws its pixmap scaled to fit, keeping the aspect ratio.

    The pixmap is never modified, so a label squeezed by the layout still
    holds the full-resolution image.
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self._source = None
        self.setAlignment(
            Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)

    def setPixmap(self, pixmap):
        self._source = QPixmap(pixmap)
        self.setText("")
        self.updateGeometry()
        self.update()

    def clear(self):
        """Remove the pixmap and fall back to the label text."""
        self._source = None
        self.setText("")
        self.updateGeometry()
        self.update()

    def sourceSize(self):
        if self._source is None or self._source.isNull():
            return QtCore.QSize()
        return self._source.size()

    def sizeHint(self):
        if self._source is not None and not self._source.isNull():
            return self._source.size()
        return super().sizeHint()

    def minimumSizeHint(self):
        return QtCore.QSize(1, 1)

    def paintEvent(self, event):
        if self._source is None or self._source.isNull():
            super().paintEvent(event)
            return
        rect = self.contentsRect()
        pixmap = self._source.scaled(
            rect.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation)
        painter = QPainter(self)
        painter.drawPixmap(rect.topLeft(), pixmap)


def array_to_pixmap(array):
    """Wrap a uint8 (H, W) or (H, W, 3) numpy array in a QPixmap."""
    array = np.ascontiguousarray(array)
    if array.ndim == 2:
        height, width = array.shape
        image = QImage(array.tobytes(), width, height, width,
                       QImage.Format.Format_Grayscale8)
    else:
        height, width, channels = array.shape
        image = QImage(array.tobytes(), width, height, width * channels,
                       QImage.Format.Format_RGB888)
    return QPixmap.fromImage(image.copy())
