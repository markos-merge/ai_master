import sys

import numpy as np
import image_filters
from PyQt6 import QtCore, QtWidgets
from PyQt6.QtCore import Qt
from PyQt6.QtDataVisualization import (
    Q3DCamera, Q3DSurface, QHeightMapSurfaceDataProxy, QSurface3DSeries,
)
from PyQt6.QtGui import QImage, QPixmap, QSurfaceFormat
from PyQt6.QtWidgets import (
    QLabel, QGridLayout, QWidget, QLineEdit, QVBoxLayout, QHBoxLayout,
    QApplication, QMainWindow, QPushButton,
)

from part2 import Part2Page
from part3 import Part3Page
from ui_common import (
    IMAGE_FILTER, CollapsiblePanel, ScaledPixmapLabel, array_to_pixmap,
)


class TableModel(QtCore.QAbstractTableModel):
    def __init__(self, data):
        super().__init__()
        self._data = data

    def data(self, index, role):
        if role == Qt.ItemDataRole.DisplayRole:
            value = self._data[index.row(), index.column()]
            if np.issubdtype(self._data.dtype, np.floating):
                return f"{value:.3f}"
            return str(value)

    def rowCount(self, index):
        return self._data.shape[0]

    def columnCount(self, index):
        return self._data.shape[1]

    def flags(self, index):
        # ItemIsEditable is what makes the view open an editor on the cell
        return (Qt.ItemFlag.ItemIsSelectable
                | Qt.ItemFlag.ItemIsEnabled
                | Qt.ItemFlag.ItemIsEditable)

    def setData(self, index, value, role=Qt.ItemDataRole.EditRole):
        if role != Qt.ItemDataRole.EditRole or not index.isValid():
            return False
        try:
            if np.issubdtype(self._data.dtype, np.floating):
                number = float(str(value).strip())
            else:
                number = int(str(value).strip())
        except ValueError:
            return False
        self._data[index.row(), index.column()] = number
        self.dataChanged.emit(index, index,
                              [Qt.ItemDataRole.DisplayRole, Qt.ItemDataRole.EditRole])
        return True

    def set_data(self, data):
        self.beginResetModel()
        self._data = np.array(data, dtype=float, copy=True)
        self.endResetModel()

    def set_size(self, n, fill=0):
        old = self._data
        new = np.full((n, n), fill, dtype=old.dtype)
        rows = min(old.shape[0], n)
        cols = min(old.shape[1], n)
        new[:rows, :cols] = old[:rows, :cols]
        self.beginResetModel()
        self._data = new
        self.endResetModel()


class PowerOfTwoSpinBox(QtWidgets.QSpinBox):
    def __init__(self, maximum, parent=None):
        super().__init__(parent)
        self._allowed = []
        value = 1
        while value <= maximum:
            self._allowed.append(value)
            value *= 2
        self.setRange(1, self._allowed[-1])
        self.setKeyboardTracking(False)

    def _allowed_index(self, value):
        if value in self._allowed:
            return self._allowed.index(value)
        return min(range(len(self._allowed)),
                   key=lambda index: abs(self._allowed[index] - value))

    def stepBy(self, steps):
        index = self._allowed_index(self.value()) + steps
        index = max(0, min(len(self._allowed) - 1, index))
        self.setValue(self._allowed[index])

    def valueFromText(self, text):
        try:
            value = int(text.strip())
        except ValueError:
            return self.value()
        return min(self._allowed, key=lambda allowed: abs(allowed - value))

    def textFromValue(self, value):
        return str(value)

    def fixup(self, text):
        return str(self.valueFromText(text))


def scale_passes(factor):
    factor = int(factor)
    if factor < 1 or factor & (factor - 1):
        raise ValueError("scale factor must be a positive power of two")
    return factor.bit_length() - 1


class MainWindow(QMainWindow):
    def __init__(self, on_click_run=None):
        super().__init__()

        self.setWindowTitle("Image show filter")
        self.image_path = "lenna.bmp"
        self.label_width = 100
        self.on_click_run = on_click_run

        self.create_widgets()
        self.configure_widgets()
        self.layout_widgets()
        self.connect_signals()

        self.on_startup()

    def create_widgets(self):
        self.source_pixmap = QPixmap()
        self.photo_page = QWidget(self)
        self.photo_layout = QVBoxLayout(self.photo_page)
        self.photo_layout.setContentsMargins(0, 0, 0, 0)
        self.image_label = ScaledPixmapLabel(self.photo_page)
        self.result_label = ScaledPixmapLabel(self.photo_page)

        self.info_page = QWidget(self)
        self.info_layout = QVBoxLayout(self.info_page)
        self.info_layout.setContentsMargins(12, 12, 12, 12)
        self.info_label = QLabel("No image loaded.", self.info_page)
        self.info_label.setAlignment(
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        self.info_label.setWordWrap(True)
        self.info_label.setTextFormat(Qt.TextFormat.RichText)
        self.info_label.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse)
        self.info_layout.addWidget(self.info_label)
        self.info_layout.addStretch(1)

        self.main_tabs = QtWidgets.QTabWidget(self)
        self.part1_page = QWidget(self)
        self.part2_page = Part2Page(self.image_path, self)
        self.part3_page = Part3Page(self)

        self.tabs = QtWidgets.QTabWidget(self)
        self.surface_page = QWidget(self)
        self.surface_layout = QVBoxLayout(self.surface_page)
        self.surface_layout.setContentsMargins(0, 0, 0, 0)
        self.surface = None
        self.surface_view = None
        self.surface_proxy = None
        self.surface_series = None
        self.result_surface = None
        self.result_surface_view = None
        self.result_surface_proxy = None
        self.result_surface_series = None
        self.result_caption = None
        self._camera_sync = False
        self.height_result = None
        self.result_format = None
        self.last_process = None
        self.last_result = None

        self.path_label = QLabel("File path", self)
        self.line_edit = QLineEdit(self)
        self.browse_btn = QtWidgets.QToolButton(self)

        self.slider = QtWidgets.QSlider(self)
        self.slider_label = QLabel("Window size", self)
        self.slider_value = QLabel(self)

        self.boundary_label = QLabel("Boundary mode", self)
        self.boundary_combo = QtWidgets.QComboBox(self)

        self.filter_panel = QtWidgets.QGroupBox("Filter", self)

        self.table = QtWidgets.QTableView(self)
        data = np.array([
            [1, 9, 2],
            [1, 0, -1],
            [3, 5, 2],
            [3, 3, 2],
            [5, 8, 9],
        ])
        self.model = TableModel(data)

        self.gaussian_panel = CollapsiblePanel("Gaussian filter", self)
        self.sigma_label = QLabel("Sigma", self)
        self.sigma_spin = QtWidgets.QDoubleSpinBox(self)
        self.build_btn = QPushButton("Build kernel", self)

        self.apply_label = QLabel("Apply recursively", self)
        self.apply_spin = QtWidgets.QSpinBox(self)

        self.mode_label = QLabel("Mode", self)
        self.mode_combo = QtWidgets.QComboBox(self)

        self.downsample_row = QWidget(self)
        self.downsample_label = QLabel("Downsample factor", self)
        self.downsample_spin = PowerOfTwoSpinBox(16, self)

        self.upsample_row = QWidget(self)
        self.upsample_label = QLabel("Upsample factor", self)
        self.upsample_spin = PowerOfTwoSpinBox(8, self)

        self.upsample_method_row = QWidget(self)
        self.upsample_method_label = QLabel("Interpolation", self)
        self.upsample_method_combo = QtWidgets.QComboBox(self)

        self.run_btn = QPushButton("Run", self)

    def configure_widgets(self):
        self.result_label.setStyleSheet(
            "color: gray; border: 1px solid palette(mid);")
        self.result_label.setText("Filtered photo")
        self.result_label.hide()
        self.path_label.setMinimumWidth(self.label_width)
        self.path_label.setAlignment(
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        self.line_edit.setPlaceholderText("Enter a path")
        self.browse_btn.setIcon(self.style().standardIcon(
            QtWidgets.QStyle.StandardPixmap.SP_DirOpenIcon))
        self.browse_btn.setToolTip("Browse for an image file")

        self.slider.setMinimum(3)
        self.slider.setMaximum(9)
        self.slider.setSingleStep(2)
        self.slider.setPageStep(2)
        self.slider.setTickInterval(2)
        self.slider.setTickPosition(QtWidgets.QSlider.TickPosition.TicksBelow)
        self.slider.setOrientation(Qt.Orientation.Horizontal)
        self.slider_label.setMinimumWidth(self.label_width)
        self.slider_label.setAlignment(
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        self.slider_value.setText(str(self.slider.value()))
        self.slider_value.setMinimumWidth(20)
        self.slider_value.setAlignment(
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

        self.boundary_label.setMinimumWidth(self.label_width)
        self.boundary_label.setAlignment(
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        boundary_tips = {
            "constant": "Zero padding: pixels outside the image count as black, "
                        "so the border tends to darken.",
            "edge": "Replicate: the outermost pixels are repeated outwards, "
                    "no colour that is not already in the image is added.",
            "reflect": "Mirror: the image is reflected at the border without "
                       "duplicating the edge pixel.",
            "crop": "Valid: no padding at all, the result is (window size - 1) "
                    "pixels smaller in both directions.",
            "untouched": "Only the interior is filtered, the original border "
                         "pixels are copied back unchanged.",
        }
        self.boundary_combo.addItems(list(boundary_tips))
        for index, tip in enumerate(boundary_tips.values()):
            self.boundary_combo.setItemData(index, tip, Qt.ItemDataRole.ToolTipRole)
        self.boundary_combo.setToolTip("How the filter treats pixels outside "
                                       "the image:\n" + "\n".join(
                                           f"{mode} - {tip}"
                                           for mode, tip in boundary_tips.items()))
        self.boundary_combo.setCurrentText("edge")

        self.sigma_spin.setRange(0.1, 10.0)
        self.sigma_spin.setSingleStep(0.1)
        self.sigma_spin.setDecimals(2)
        self.sigma_spin.setValue(1.0)
        self.sigma_spin.setToolTip("Standard deviation of the Gaussian")

        self.apply_label.setMinimumWidth(self.label_width)
        self.apply_label.setAlignment(
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        self.apply_spin.setRange(1, 20)
        self.apply_spin.setValue(1)
        self.apply_spin.setToolTip(
            "Apply the filter repeatedly, each pass on the previous result")

        self.mode_label.setMinimumWidth(self.label_width)
        self.mode_label.setAlignment(
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        self.mode_combo.addItems(
            ["Plain filtering", "Downsampling", "Downsample + Upsample", "Upsampling"])
        self.mode_combo.setToolTip(
            "Plain filtering - convolve the image with the kernel.\n"
            "Downsampling - filter with the kernel, then halve by a power-of-two factor.\n"
            "Downsample + Upsample - filter and halve like Downsampling, then enlarge like Upsampling; PSNR shown on Info after Run.\n"
            "Upsampling - enlarge the image by a power-of-two factor, no filtering.")

        for label in (self.downsample_label, self.upsample_label,
                      self.upsample_method_label):
            label.setMinimumWidth(self.label_width)
            label.setAlignment(
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)

        self.downsample_spin.setRange(1, 16)
        self.downsample_spin.setValue(2)
        self.downsample_spin.setToolTip(
            "Linear reduction factor (power of two): 1 = unchanged, "
            "2 = one halving (2x), 4 = two halvings (4x), 8 = three halvings "
            "(8x), 16 = four halvings (16x). The filter is applied first, "
            "then each halving.")

        self.upsample_spin.setRange(1, 8)
        self.upsample_spin.setValue(2)
        self.upsample_spin.setToolTip(
            "Linear enlargement factor (power of two): 1 = unchanged, "
            "2 = one doubling (2x), 4 = two doublings (4x), 8 = three "
            "doublings (8x).")

        self.upsample_method_combo.addItems(["nearest neighbours", "bilinear"])
        self.upsample_method_combo.setToolTip(
            "nearest neighbours - repeat pixels, blocky result\n"
            "bilinear - blend the four nearest pixels, smoother result")

        self.table.setModel(self.model)
        self.table.horizontalHeader().setSectionResizeMode(
            QtWidgets.QHeaderView.ResizeMode.Stretch)
        self.table.horizontalHeader().setMinimumSectionSize(12)
        self.table.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Expanding,
            QtWidgets.QSizePolicy.Policy.Maximum,
        )

    def layout_widgets(self):
        master_layout = QVBoxLayout()
        master_layout.setContentsMargins(0, 0, 0, 0)

        part1_layout = QVBoxLayout(self.part1_page)
        grid_layout = QGridLayout()
        ver_layout = QVBoxLayout()

        self.photo_layout.addWidget(
            self.image_label, 0,
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        self.photo_layout.addWidget(
            self.result_label, 0,
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        self.photo_layout.addStretch(1)
        self.tabs.addTab(self.photo_page, "Photo")
        self.tabs.addTab(self.info_page, "Info")
        self.tabs.addTab(self.surface_page, "3D (Y)")
        grid_layout.addWidget(self.tabs, 0, 0)
        grid_layout.addLayout(ver_layout, 0, 1)

        path_row = QHBoxLayout()
        path_row.addWidget(self.path_label)
        path_row.addWidget(self.line_edit, 1)
        path_row.addWidget(self.browse_btn)
        ver_layout.addLayout(path_row)

        mode_row = QHBoxLayout()
        mode_row.addWidget(self.mode_label)
        mode_row.addWidget(self.mode_combo, 1)
        ver_layout.addLayout(mode_row)

        downsample_layout = QHBoxLayout()
        downsample_layout.setContentsMargins(0, 0, 0, 0)
        downsample_layout.addWidget(self.downsample_label)
        downsample_layout.addWidget(self.downsample_spin, 1)
        self.downsample_row.setLayout(downsample_layout)
        ver_layout.addWidget(self.downsample_row)

        upsample_layout = QHBoxLayout()
        upsample_layout.setContentsMargins(0, 0, 0, 0)
        upsample_layout.addWidget(self.upsample_label)
        upsample_layout.addWidget(self.upsample_spin, 1)
        self.upsample_row.setLayout(upsample_layout)
        ver_layout.addWidget(self.upsample_row)

        upsample_method_layout = QHBoxLayout()
        upsample_method_layout.setContentsMargins(0, 0, 0, 0)
        upsample_method_layout.addWidget(self.upsample_method_label)
        upsample_method_layout.addWidget(self.upsample_method_combo, 1)
        self.upsample_method_row.setLayout(upsample_method_layout)
        ver_layout.addWidget(self.upsample_method_row)

        slider_row = QHBoxLayout()
        slider_row.addWidget(self.slider_label)
        slider_row.addWidget(self.slider, 1)
        slider_row.addWidget(self.slider_value)

        filter_layout = QVBoxLayout()
        filter_layout.addLayout(slider_row)
        filter_layout.addWidget(self.table)

        gaussian_row = QHBoxLayout()
        gaussian_row.addWidget(self.sigma_label)
        gaussian_row.addWidget(self.sigma_spin, 1)
        gaussian_row.addWidget(self.build_btn)
        self.gaussian_panel.set_body_layout(gaussian_row)
        filter_layout.addWidget(self.gaussian_panel)

        apply_row = QHBoxLayout()
        apply_row.addWidget(self.apply_label)
        apply_row.addWidget(self.apply_spin, 1)
        filter_layout.addLayout(apply_row)

        boundary_row = QHBoxLayout()
        boundary_row.addWidget(self.boundary_label)
        boundary_row.addWidget(self.boundary_combo, 1)
        filter_layout.addLayout(boundary_row)

        self.filter_panel.setLayout(filter_layout)
        ver_layout.addWidget(self.filter_panel)

        ver_layout.addStretch(1)

        grid_layout.addWidget(self.run_btn, 1, 0, 1, 2)
        part1_layout.addLayout(grid_layout)
        part1_layout.addStretch(1)

        self.main_tabs.addTab(self.part1_page, "Part 1")
        self.main_tabs.addTab(self.part2_page, "Part 2")
        self.main_tabs.addTab(self.part3_page, "Part 3")
        master_layout.addWidget(self.main_tabs)

        central = QWidget()
        central.setLayout(master_layout)
        self.setCentralWidget(central)

    def connect_signals(self):
        self.browse_btn.clicked.connect(self.on_browse)
        self.slider.valueChanged.connect(self.on_slider_changed)
        self.line_edit.editingFinished.connect(self.update_image)
        self.run_btn.clicked.connect(self.run_clicked)
        self.build_btn.clicked.connect(self.build_gaussian)
        self.tabs.currentChanged.connect(self.on_tab_changed)
        self.mode_combo.currentIndexChanged.connect(self.on_mode_changed)

        self.result_label.setContextMenuPolicy(
            Qt.ContextMenuPolicy.CustomContextMenu)
        self.result_label.customContextMenuRequested.connect(
            self.on_result_context_menu)

    def on_startup(self):
        self.line_edit.setText(self.image_path)
        self.update_image()
        self.on_slider_changed(self.slider.value())
        self.on_mode_changed()

        pixmap = self.source_pixmap
        if not pixmap.isNull():
            # leave room for the outer tab bar above the photo
            self.resize(pixmap.width(),
                        pixmap.height()
                        + self.main_tabs.tabBar().sizeHint().height())

    def mode(self):
        return self.mode_combo.currentText()

    def on_mode_changed(self, index=0):
        mode = self.mode()
        plain = mode == "Plain filtering"
        down = mode == "Downsampling"
        up = mode == "Upsampling"
        combined = mode == "Downsample + Upsample"

        self.filter_panel.setVisible(plain or down or combined)
        self.downsample_row.setVisible(down or combined)
        self.upsample_row.setVisible(up or combined)
        self.upsample_method_row.setVisible(up or combined)

        self.last_process = None
        self._update_image_info()

    def run_clicked(self):
        self.update_image()
        if callable(self.on_click_run):
            self.on_click_run()

    def on_browse(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "Open image",
            self.line_edit.text(),
            IMAGE_FILTER,
        )
        if path:
            self.line_edit.setText(path)
            self.update_image()

    def on_slider_changed(self, value):
        # a mouse drag can land on any value; snap it to the next odd one
        if value % 2 == 0:
            value = value + 1 if value + 1 <= self.slider.maximum() else value - 1
            self.slider.blockSignals(True)
            self.slider.setValue(value)
            self.slider.blockSignals(False)
        self.slider_value.setText(str(value))
        self.model.set_size(value)
        self.fit_table_height(value)

    def boundary_mode(self):
        return self.boundary_combo.currentText()

    def boundary_mode_int(self):
        ret = -1

        match self.boundary_mode():
            case "constant":
                ret = 0
            case "edge":
                ret = 1
            case "reflect":
                ret = 2
            case "crop":
                ret = 3
            case "untouched":
                ret = 4
            case other:
                ret = -1

        return ret


    def build_gaussian(self):
        n = self.slider.value()
        sigma = self.sigma_spin.value()
        axis = np.arange(n) - (n - 1) / 2
        xx, yy = np.meshgrid(axis, axis)
        kernel = np.exp(-(xx ** 2 + yy ** 2) / (2 * sigma ** 2))
        self.model.set_data(kernel / kernel.sum())

    def on_tab_changed(self, index):
        if index != 1:
            return
        if self.surface is None:
            self.create_surface()
        else:
            self.update_surface()
            self.update_result_surface()

    def create_surface(self):
        (self.surface, self.surface_proxy, self.surface_series,
         self.surface_view, _) = self.add_height_surface(
             "Original heightmap")
        (self.result_surface, self.result_surface_proxy,
         self.result_surface_series, self.result_surface_view,
         self.result_caption) = self.add_height_surface(
             "Filtered heightmap")
        self.update_surface()
        self.update_result_surface()
        self.link_cameras(self.surface.scene().activeCamera(),
                          self.result_surface.scene().activeCamera())

    def link_cameras(self, first, second):
        for source, target in ((first, second), (second, first)):
            source.xRotationChanged.connect(
                lambda value, target=target: self.mirror_camera(
                    target, "setXRotation", value))
            source.yRotationChanged.connect(
                lambda value, target=target: self.mirror_camera(
                    target, "setYRotation", value))
            source.zoomLevelChanged.connect(
                lambda value, target=target: self.mirror_camera(
                    target, "setZoomLevel", value))
            source.targetChanged.connect(
                lambda value, target=target: self.mirror_camera(
                    target, "setTarget", value))

    def mirror_camera(self, camera, setter, value):
        # The mirrored setter emits its own signal; the guard stops the ping-pong.
        if self._camera_sync:
            return
        self._camera_sync = True
        try:
            getattr(camera, setter)(value)
        finally:
            self._camera_sync = False

    def add_height_surface(self, title):
        caption = QLabel(title, self.surface_page)
        caption.setStyleSheet("font-weight: bold;")

        surface = Q3DSurface()
        proxy = QHeightMapSurfaceDataProxy()
        series = QSurface3DSeries(proxy)
        surface.addSeries(series)
        surface.activeTheme().setBackgroundEnabled(False)
        surface.scene().activeCamera().setCameraPreset(
            Q3DCamera.CameraPreset.CameraPresetIsometricLeftHigh)
        surface.axisX().setTitle("x")
        surface.axisZ().setTitle("y")
        surface.axisY().setTitle("Y")
        surface.axisY().setRange(0.0, 255.0)

        view = QWidget.createWindowContainer(surface, self.surface_page)
        view.setMinimumHeight(160)
        self.surface_layout.addWidget(caption)
        self.surface_layout.addWidget(view, 1)
        return surface, proxy, series, view, caption

    @staticmethod
    def heightmap_image(luminance):
        step = max(1, max(luminance.shape) // 160)
        luminance = luminance[::step, ::step]
        height, width = luminance.shape
        image = QImage(np.ascontiguousarray(luminance).tobytes(),
                       width, height, width,
                       QImage.Format.Format_Grayscale8).copy()
        return image, width, height

    @classmethod
    def set_heightmap(cls, proxy, luminance):
        image, width, height = cls.heightmap_image(luminance)
        proxy.setHeightMap(image)
        proxy.setValueRanges(0.0, float(width - 1),
                             0.0, float(height - 1))

    def update_surface(self):
        luminance = self.y_component()
        if luminance is None:
            return
        self.set_heightmap(self.surface_proxy, luminance)

    def update_result_surface(self):
        if self.result_surface_proxy is None:
            return
        if self.height_result is None:
            self.result_surface_view.hide()
            self.result_caption.hide()
            return
        self.set_heightmap(self.result_surface_proxy, self.height_result)
        self.result_caption.show()
        self.result_surface_view.show()

    def y_component(self):
        pixmap = self.source_pixmap
        if pixmap.isNull():
            return None
        image = pixmap.toImage().convertToFormat(QImage.Format.Format_RGB888)
        width, height = image.width(), image.height()
        ptr = image.bits()
        ptr.setsize(image.sizeInBytes())
        rows = np.frombuffer(ptr, dtype=np.uint8).reshape(height, image.bytesPerLine())
        rgb = rows[:, :width * 3].reshape(height, width, 3).astype(np.float64)
        return (0.299 * rgb[..., 0]
                + 0.587 * rgb[..., 1]
                + 0.114 * rgb[..., 2]).astype(np.uint8)

    def update_image(self):
        path = self.line_edit.text().strip()
        if not path:
            return False
        pixmap = QPixmap(path)
        if pixmap.isNull():
            print(f"cannot load image: {path}")
            return False
        self.image_path = path
        self.source_pixmap = pixmap
        self.image_label.setPixmap(pixmap)
        self.height_result = None
        self.result_format = None
        self.last_process = None
        self.last_result = None
        self.result_label.hide()
        self._fit_photo_labels()
        self._update_image_info()
        if self.surface is not None:
            self.update_surface()
            self.update_result_surface()
        return True

    def fit_table_height(self, rows):
        rows_height = sum(self.table.rowHeight(r) for r in range(rows))
        header_height = self.table.horizontalHeader().sizeHint().height()
        self.table.setFixedHeight(
            header_height + rows_height + 2 * self.table.frameWidth())

    def pixmap_to_numpy(self, pixmap):
        if pixmap is None or pixmap.isNull():
            return None
        image = pixmap.toImage().convertToFormat(QImage.Format.Format_RGB888)
        width, height = image.width(), image.height()
        ptr = image.bits()
        ptr.setsize(image.sizeInBytes())
        rows = np.frombuffer(ptr, dtype=np.uint8).reshape(height, image.bytesPerLine())
        # .copy() detaches from Qt memory and makes the result contiguous
        return rows[:, : width * 3].reshape(height, width, 3).copy()

    def get_image(self):
        ret = None
        pixmap = self.source_pixmap

        if not pixmap.isNull():
            ret = self.pixmap_to_numpy( pixmap )

        return ret

    def get_filter(self):
        return self.model._data.astype(np.float64, copy=True)

    def _fit_photo_labels(self):
        """Draw both images at a common scale capped at 1.0."""
        image_size = self.image_label.sourceSize()
        if image_size.isEmpty():
            return

        if self.result_label.isHidden():
            result_size = QtCore.QSize()
        else:
            result_size = self.result_label.sourceSize()

        largest_width = max(image_size.width(), result_size.width())
        available_width = max(1, self.photo_page.width())
        scale = min(1.0, available_width / largest_width)

        image_w = max(1, round(image_size.width() * scale))
        image_h = max(1, round(image_size.height() * scale))
        self.image_label.setFixedSize(image_w, image_h)

        if not result_size.isEmpty():
            result_w = max(1, round(result_size.width() * scale))
            result_h = max(1, round(result_size.height() * scale))
            self.result_label.setFixedSize(result_w, result_h)

    def _update_image_info(self):
        if self.source_pixmap.isNull():
            self.info_label.setText("No image loaded.")
            return

        image = self.source_pixmap.toImage()
        file_format = (self.image_path.rsplit(".", 1)[-1].upper()
                       if "." in self.image_path else "unknown")
        pixel_format = image.format().name
        if pixel_format.startswith("Format_"):
            pixel_format = pixel_format[len("Format_"):]

        parts = [
            "<h3>Original image</h3>",
            f"<b>Width:</b> {image.width()} px<br>",
            f"<b>Height:</b> {image.height()} px<br>",
            f"<b>Format:</b> {file_format} ({pixel_format})",
        ]

        if self.result_label.isHidden():
            parts += [
                "<h3>Filtered result</h3>",
                "Not available yet — press Run.",
            ]
        else:
            size = self.result_label.sourceSize()
            parts += [
                "<h3>Filtered result</h3>",
                f"<b>Width:</b> {size.width()} px<br>",
                f"<b>Height:</b> {size.height()} px<br>",
                f"<b>Format:</b> {self.result_format or 'unknown'}",
            ]

        process = self.last_process
        if process:
            parts += [
                "<h3>Process: Downsample + Upsample</h3>",
                f"<b>Downsample:</b> factor {process['down_factor']}<br>",
                f"<b>Upsample:</b> factor {process['up_factor']} ({process['method']})<br>",
                f"<b>Result size:</b> {process['size'][0]} x {process['size'][1]} px",
                f" (original {process['orig_size'][0]} x {process['orig_size'][1]} px)<br>",
            ]
            if process.get("matches"):
                psnr = process["psnr"]
                psnr_text = "inf" if psnr == float("inf") else f"{psnr:.2f} dB"
                parts += [
                    f"<b>PSNR:</b> {psnr_text}<br>",
                    f"<b>MSE:</b> {process['mse']:.4f}",
                ]
            else:
                parts += ["<b>PSNR:</b> n/a (size mismatch)"]

        self.info_label.setText("".join(parts))

    def set_photo_result(self, result):
        self.result_format = ("Grayscale8" if result.ndim == 2
                              else "RGB888")
        self.last_result = result
        self.result_label.setPixmap(array_to_pixmap(result))
        self.result_label.show()
        self._fit_photo_labels()
        self._update_image_info()

    def on_result_context_menu(self, pos):
        if self.last_result is None:
            return
        menu = QtWidgets.QMenu(self)
        save_action = menu.addAction("Save image")
        if menu.exec(self.result_label.mapToGlobal(pos)) is save_action:
            self.save_result_image()

    def save_result_image(self):
        if self.last_result is None:
            return
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Save image", "result.png",
            "PNG image (*.png);;JPEG image (*.jpg *.jpeg);;BMP image (*.bmp)")
        if not path:
            return
        array_to_pixmap(self.last_result).save(path)

    def set_height_result(self, result):
        self.height_result = result
        self.update_result_surface()

    def showEvent(self, event):
        super().showEvent(event)
        QtCore.QTimer.singleShot(0, self._fit_photo_labels)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if hasattr(self, "result_label"):
            self._fit_photo_labels()

    class FilterProps:
        def __init__(self, window):
            self.kernel = window.get_filter()
            self.policy = window.boundary_mode_int()
            self.count = window.apply_spin.value()

    def build_filter(self):
        return self.FilterProps(self)


class Pipeline:
    def reconstruct(self, image):
        return image

    def warp(self, image):
        return image

    def prefilter(self, image):
        return image

    def sample(self, image):
        return image

    def run(self, image):
        return self.sample( self.prefilter( self.warp( self.reconstruct( image ) ) ) )

class Downsampling(Pipeline):
    def __init__(self, kernel, policy, count, factor):
        self.kernel = kernel
        self.policy = policy
        self.count = count
        self.factor = factor

    def prefilter(self, image):
        for pass_index in range(self.count):
            try:
                image = image_filters.convolve_with_filter(
                    image, self.kernel, self.policy)
            except RuntimeError as exc:
                print(f"filter failed on pass "
                      f"{pass_index + 1}/{self.count}: {exc}")
                return image
        return image

    def sample(self, image):
        passes = scale_passes(self.factor)
        for pass_index in range(passes):
            try:
                image = image_filters.downsample(image)
            except RuntimeError as exc:
                print(f"downsample failed on pass "
                      f"{pass_index + 1}/{passes}: {exc}")
                return image
        return image


class PlainFiltering(Pipeline):
    def __init__(self, kernel, policy, count):
        self.kernel = kernel
        self.policy = policy
        self.count = count

    def prefilter(self, image):
        for pass_index in range(self.count):
            try:
                image = image_filters.convolve_with_filter(
                    image, self.kernel, self.policy)
            except RuntimeError as exc:
                print(f"filter failed on pass "
                      f"{pass_index + 1}/{self.count}: {exc}")
                return image
        return image


class Upsampling(Pipeline):
    NEAREST = "nearest neighbours"
    BILINEAR = "bilinear"

    def __init__(self, factor, method):
        self.factor = factor
        self.method = method

    def reconstruct(self, image):
        if self.method == self.NEAREST:
            return self._nearest(image)
        if self.method == self.BILINEAR:
            return self._bilinear(image)
        raise ValueError(f"unknown interpolation method: {self.method!r}")

    def _nearest(self, image):
        return self._upsample(image, image_filters.upsample2nn)

    def _bilinear(self, image):
        return self._upsample(image, image_filters.upsample2bilinear)

    def _upsample(self, image, routine):
        for _ in range(scale_passes(self.factor)):
            image = routine(image)
        return image


class DownsampleUpsample(Pipeline):
    def __init__(self, kernel, policy, count, down_factor, up_factor, method):
        self.down = Downsampling(kernel, policy, count, down_factor)
        self.up = Upsampling(up_factor, method)

    def prefilter(self, image):
        return self.down.prefilter(image)

    def sample(self, image):
        return self.up.reconstruct( self.down.sample( image ) )


def pipeline_factory(window):
    for spin in (getattr(window, "downsample_spin", None),
                 getattr(window, "upsample_spin", None)):
        if spin is not None:
            spin.interpretText()
    mode = window.mode()

    if mode == "Plain filtering":
        props = window.build_filter()
        return PlainFiltering(props.kernel, props.policy, props.count)

    if mode == "Downsampling":
        props = window.build_filter()
        return Downsampling(props.kernel, props.policy, props.count, window.downsample_spin.value() )

    if mode == "Downsample + Upsample":
        props = window.build_filter()
        return DownsampleUpsample(props.kernel, props.policy, props.count,
                                  window.downsample_spin.value(),
                                  window.upsample_spin.value(),
                                  window.upsample_method_combo.currentText())

    if mode == "Upsampling":
        return Upsampling(window.upsample_spin.value(),
                          window.upsample_method_combo.currentText())

    return None


def _process_psnr(original, result):
    diff = result.astype(np.float64) - original.astype(np.float64)
    mse = float(np.mean(diff ** 2))
    psnr = float(10.0 * np.log10(255.0 ** 2 / mse)) if mse > 0 else float("inf")
    return psnr, mse


def on_run(window):
    image = window.get_image()
    height = window.y_component()
    if image is None or height is None:
        return

    pipeline = pipeline_factory(window)
    if pipeline is None:
        return

    result = pipeline.run(image)

    if window.mode() == "Downsample + Upsample":
        window.last_process = {
            "matches": result.shape == image.shape,
            "size": (result.shape[1], result.shape[0]),
            "orig_size": (image.shape[1], image.shape[0]),
            "down_factor": window.downsample_spin.value(),
            "up_factor": window.upsample_spin.value(),
            "method": window.upsample_method_combo.currentText(),
        }
        if window.last_process["matches"]:
            psnr, mse = _process_psnr(image, result)
            window.last_process["psnr"] = psnr
            window.last_process["mse"] = mse
    else:
        window.last_process = None

    window.set_photo_result(result)
    window.set_height_result(pipeline.run(height))


if __name__ == "__main__":
    surface_format = QSurfaceFormat()
    surface_format.setDepthBufferSize(24)
    surface_format.setStencilBufferSize(8)
    surface_format.setVersion(3, 3)
    surface_format.setProfile(QSurfaceFormat.OpenGLContextProfile.CoreProfile)
    QSurfaceFormat.setDefaultFormat(surface_format)

    app = QApplication(sys.argv)

    window = MainWindow(on_click_run=lambda: on_run( window ) )
    window.show()

    app.exec()
