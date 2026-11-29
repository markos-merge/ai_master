"""Part 2: ORB basics from the OpenCV tutorial, plus a feature-matching demo.

The detector side stays deliberately close to
https://docs.opencv.org/4.13.0/d1/d89/tutorial_py_orb.html:

    orb = cv2.ORB_create(nfeatures=500, scaleFactor=1.2, nlevels=8)
    kp = orb.detect(gray, None)
    kp, des = orb.compute(gray, kp)

The page then needs a second image, which comes from one of two sources:

    Same   a transformed copy of the first image (scale, rotation, brightness)
    Other  a second image file, chosen with its own path field and browse
           button exactly like the first one, and used as it is

The same ORB pipeline runs on both images and the descriptors are matched.  The
single "Matches" view uses cv2.drawMatches, so the result is one image: the two
images side by side, with a line for every kept correspondence — the
notebook-style plot.
"""

from __future__ import annotations

import csv
import html
import os
from concurrent.futures import (
    ThreadPoolExecutor, as_completed,
)
from dataclasses import dataclass

import cv2
import numpy as np
from PyQt6 import QtCore, QtWidgets
from PyQt6.QtCore import Qt
from PyQt6.QtGui import (
    QBrush, QColor, QIcon, QImage, QImageReader, QPixmap,
)
from PyQt6.QtWidgets import (
    QComboBox, QDoubleSpinBox, QGridLayout, QGroupBox, QHBoxLayout,
    QLabel, QLineEdit, QPushButton, QSpinBox, QVBoxLayout, QWidget,
)

from matchers import MATCHERS
from ui_common import (
    IMAGE_EXTENSIONS, IMAGE_FILTER, ScaledPixmapLabel, array_to_pixmap,
)

# Display names for the matcher keys in MATCHERS.
MATCHER_LABELS = {"manual": "Manual brute force"}


def matcher_label(key):
    return MATCHER_LABELS.get(key, key.replace("_", " ").capitalize())


@dataclass
class OrbResult:
    """Everything one ORB run produces."""

    original: np.ndarray          # grayscale image passed to ORB
    keypoints: list
    descriptors: np.ndarray | None
    params: dict


@dataclass
class MatchResult:
    """The two ORB runs plus the matches between them."""

    first: OrbResult
    second: OrbResult
    matches: list
    match_image: np.ndarray       # RGB cv2.drawMatches output
    params: dict


class OrbPipeline:
    """ORB detection + description with the tutorial's basic settings."""

    def __init__(self, nfeatures=500, scale_factor=1.2, nlevels=8):
        self.nfeatures = nfeatures
        self.scale_factor = scale_factor
        self.nlevels = nlevels

    def params(self):
        return {
            "nfeatures": self.nfeatures,
            "scale_factor": self.scale_factor,
            "nlevels": self.nlevels,
        }

    def run(self, image):
        gray = self._to_gray(image)

        orb = cv2.ORB_create(
            nfeatures=self.nfeatures,
            scaleFactor=self.scale_factor,
            nlevels=self.nlevels,
        )
        keypoints = orb.detect(gray, None)
        keypoints, descriptors = orb.compute(gray, keypoints)

        return OrbResult(original=gray, keypoints=keypoints,
                         descriptors=descriptors, params=self.params())

    @staticmethod
    def _to_gray(image):
        if image.ndim == 2:
            return image.copy()
        return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)


def transform_image(gray, scale=1.0, angle=0.0, brightness=0):
    """Return a scaled, rotated and brightened copy of a grayscale image.

    Rotation and scale are applied around the image centre.  The output canvas
    grows (or shrinks) to fit the transformed rectangle, so rotating or
    enlarging the image does not crop its corners.  Brightness is an additive
    offset in gray levels applied before the warp, which keeps the constant
    border black.
    """
    if scale == 1.0 and angle == 0.0 and brightness == 0:
        return gray.copy()

    if brightness:
        adjusted = cv2.convertScaleAbs(
            gray, alpha=1.0, beta=float(brightness))
    else:
        adjusted = gray

    height, width = adjusted.shape[:2]
    centre = (width / 2.0, height / 2.0)
    matrix = cv2.getRotationMatrix2D(centre, angle, scale)

    cos = abs(matrix[0, 0])
    sin = abs(matrix[0, 1])
    new_width = max(1, int(round(height * sin + width * cos)))
    new_height = max(1, int(round(height * cos + width * sin)))

    matrix[0, 2] += new_width / 2.0 - centre[0]
    matrix[1, 2] += new_height / 2.0 - centre[1]

    return cv2.warpAffine(
        adjusted, matrix, (new_width, new_height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )


def build_match_canvas(first_gray, first_keypoints, second_gray,
                       second_keypoints, matches, second_label):
    """Side-by-side drawMatches canvas, labelled on both halves."""
    canvas = cv2.drawMatches(
        first_gray, first_keypoints,
        second_gray, second_keypoints,
        matches, None,
        matchColor=(0, 255, 0),        # BGR green: kept matches
        singlePointColor=(0, 0, 255),  # BGR red: unmatched keypoints
        flags=0,
    )
    canvas = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
    for text, x in (("Original", 10),
                    (second_label, first_gray.shape[1] + 10)):
        cv2.putText(canvas, text, (x, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4,
                    cv2.LINE_AA)
        cv2.putText(canvas, text, (x, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2,
                    cv2.LINE_AA)
    return canvas


def read_gray(path):
    """Read an image as 8-bit grayscale; safe off the GUI thread."""
    return cv2.imread(path, cv2.IMREAD_GRAYSCALE)


def list_image_files(folder, recursive=True):
    """Image files under folder, sorted by path relative to it.

    With recursive=False only the files directly inside folder are listed.
    Hidden directories are skipped in both modes.
    """
    if not os.path.isdir(folder):
        return []

    files = []
    for root, dirs, names in os.walk(folder):
        if recursive:
            dirs[:] = sorted(name for name in dirs
                             if not name.startswith("."))
        else:
            dirs[:] = []
        for name in names:
            extension = os.path.splitext(name)[1].lower()
            path = os.path.join(root, name)
            if extension in IMAGE_EXTENSIONS and os.path.isfile(path):
                files.append(path)
    files.sort(key=lambda path: os.path.relpath(path, folder).lower())
    return files


def display_name(path, root):
    """Path relative to the chosen folder, for labels and the CSV."""
    if not root:
        return os.path.basename(path)
    try:
        relative = os.path.relpath(path, root)
    except ValueError:
        return os.path.basename(path)
    return os.path.basename(path) if relative == "." else relative


class FolderCompareWorker(QtCore.QThread):
    """Detect, describe and match every pair of images in one folder."""

    progress = QtCore.pyqtSignal(int, int, str)
    done = QtCore.pyqtSignal(object)
    failed = QtCore.pyqtSignal(str)
    cancelled = QtCore.pyqtSignal()

    def __init__(self, paths, orb_params, matcher, ratio, workers=1,
                 parent=None):
        super().__init__(parent)
        self.paths = paths
        self.orb_params = orb_params
        self.matcher = matcher
        self.ratio = ratio
        self.workers = max(1, int(workers))
        self._stop = False

    def request_stop(self):
        self._stop = True

    def run(self):
        try:
            count = len(self.paths)
            pipeline = OrbPipeline(**self.orb_params)
            keypoints, descriptors = [], []

            for index, path in enumerate(self.paths):
                if self._stop:
                    self.cancelled.emit()
                    return
                self.progress.emit(
                    index, count,
                    f"Detecting features: {os.path.basename(path)}")
                gray = read_gray(path)
                if gray is None:
                    raise RuntimeError(f"cannot load image: {path}")
                result = pipeline.run(gray)
                keypoints.append(result.keypoints)
                descriptors.append(result.descriptors)

            pairs = []
            total_pairs = count * (count - 1) // 2
            if self.workers <= 1:
                for i in range(count - 1):
                    if self._stop:
                        self.cancelled.emit()
                        return
                    for j in range(i + 1, count):
                        if self._stop:
                            self.cancelled.emit()
                            return
                        pairs.append((i, j, self._count_matches(
                            descriptors[i], descriptors[j])))
                    self.progress.emit(i + 1, count - 1, "Matching pairs")
            else:
                # Parallel only at this level: every task is one full call to
                # the matcher, whose own body stays single-threaded.
                futures = {}
                with ThreadPoolExecutor(
                        max_workers=self.workers) as pool:
                    for i in range(count - 1):
                        for j in range(i + 1, count):
                            futures[pool.submit(
                                self._count_pair, descriptors[i],
                                descriptors[j])] = (i, j)
                    finished = 0
                    for future in as_completed(futures):
                        if self._stop:
                            pool.shutdown(wait=False, cancel_futures=True)
                            self.cancelled.emit()
                            return
                        i, j = futures[future]
                        pairs.append((i, j, future.result()))
                        finished += 1
                        if finished % 16 == 0 or finished == total_pairs:
                            self.progress.emit(finished, total_pairs,
                                               "Matching pairs")
                pairs.sort()

            self.done.emit({
                "paths": self.paths,
                "keypoints": keypoints,
                "descriptors": descriptors,
                "pairs": pairs,
            })
        except Exception as exc:
            self.failed.emit(str(exc))

    def _count_pair(self, des1, des2):
        """One matcher call; used as a task when running in parallel."""
        return self._count_matches(des1, des2)

    def _count_matches(self, des1, des2):
        if des1 is None or des2 is None or len(des1) == 0 or len(des2) == 0:
            return 0
        return len(self.matcher(des1, des2, self.ratio))


class Part2Page(QWidget):
    """The ORB + matching workspace shown in the Part 2 tab."""

    def __init__(self, image_path="lenna.bmp", parent=None):
        super().__init__(parent)

        self.image_path = image_path
        self.label_width = 100
        self.source_pixmap = QPixmap()
        self.gray_image = None

        # Second image: either derived from the first one or loaded from a
        # file of its own.
        self.second_image_path = None
        self.second_gray_image = None

        # Folder comparison state.
        self.folder_worker = None
        self.folder_result = None
        self.folder_match = None          # (matcher, ratio) of the last run
        self.folder_root = None           # folder labels are relative to it
        self.thumbs = {}                  # path -> QPixmap
        self.pair_counts = {}             # (i, j) -> kept matches
        self.query_index = None

        # The match canvas contains both copies side by side; without a
        # minimum width the outer window can squeeze it to a few pixels when
        # it is first opened.
        self.setMinimumWidth(1000)

        # Coalesce quick successive control changes into one ORB run.
        self._run_timer = QtCore.QTimer(self)
        self._run_timer.setSingleShot(True)
        self._run_timer.setInterval(150)
        self._run_timer.timeout.connect(self.run)

        self.create_widgets()
        self.configure_widgets()
        self.layout_widgets()
        self.connect_signals()

        self.on_startup()

        app = QtWidgets.QApplication.instance()
        if app is not None:
            app.aboutToQuit.connect(self._stop_folder_worker)

    # ------------------------------------------------------------------
    # Widget construction
    # ------------------------------------------------------------------
    def create_widgets(self):
        # One canvas: original and transformed images side by side, with a
        # line for every matched pair (the notebook-style drawMatches view).
        self.matches_page = QWidget(self)
        self.matches_layout = QVBoxLayout(self.matches_page)
        self.matches_layout.setContentsMargins(0, 0, 0, 0)
        self.matches_caption = QLabel("Matches", self.matches_page)
        self.matches_legend = QLabel(
            '<span style="color:#00a000;">●</span> green = kept matches'
            ' &nbsp;&nbsp; '
            '<span style="color:#d00000;">●</span> red = unmatched keypoints',
            self.matches_page)
        self.matches_legend.setTextFormat(Qt.TextFormat.RichText)
        self.matches_legend.setWordWrap(True)
        self.matches_label = ScaledPixmapLabel(self.matches_page)
        self.matches_layout.addWidget(self.matches_caption)
        self.matches_layout.addWidget(self.matches_legend)
        self.matches_layout.addWidget(
            self.matches_label, 1,
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        self.matches_layout.addStretch(1)

        # Info tab.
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

        self.tabs = QtWidgets.QTabWidget(self)
        self.tabs.addTab(self.matches_page, "Matches")
        self.tabs.addTab(self.info_page, "Info")

        # File path.
        self.path_label = QLabel("File path", self)
        self.line_edit = QLineEdit(self)
        self.browse_btn = QtWidgets.QToolButton(self)

        # Second image source: "Same" derives it from the first image,
        # "Other" reveals the path row for a file of its own.
        self.second_group = QGroupBox("Second image", self)
        self.second_source_label = QLabel("Source", self)
        self.second_source_combo = QComboBox(self)
        self.second_path_row = QWidget(self)
        self.second_path_layout = QHBoxLayout(self.second_path_row)
        self.second_path_label = QLabel("File path", self)
        self.second_line_edit = QLineEdit(self)
        self.second_browse_btn = QtWidgets.QToolButton(self)

        # ORB basics only.
        self.orb_group = QGroupBox("ORB detector", self)
        self.nfeatures_label = QLabel("Max features", self)
        self.nfeatures_spin = QSpinBox(self)
        self.scale_label = QLabel("Scale factor", self)
        self.scale_spin = QDoubleSpinBox(self)
        self.levels_label = QLabel("Pyramid levels", self)
        self.levels_spin = QSpinBox(self)

        # The second image is a transformed copy of the first one.
        self.transform_group = QGroupBox("Image transform", self)
        self.image_scale_label = QLabel("Image scale", self)
        self.image_scale_spin = QDoubleSpinBox(self)
        self.rotation_label = QLabel("Rotation", self)
        self.rotation_spin = QDoubleSpinBox(self)
        self.brightness_label = QLabel("Brightness", self)
        self.brightness_spin = QSpinBox(self)
        self.reset_btn = QPushButton("Reset transform", self)

        # One matcher entry: the manual brute-force matcher.
        self.matcher_group = QGroupBox("Matching", self)
        self.matcher_label = QLabel("Matcher", self)
        self.matcher_combo = QComboBox(self)
        self.ratio_label = QLabel("Ratio", self)
        self.ratio_spin = QDoubleSpinBox(self)
        self.matcher_hint = QLabel(
            "Implement match_manual() in matchers.py to enable matching.",
            self)

        self.run_btn = QPushButton("Run", self)

        # The path field and every control below it live on the
        # "Single Comparison" page; the folder workflow gets its own page.
        self.single_page = QWidget(self)

        # --------------------------------------------------------------
        # Folder comparison page
        # --------------------------------------------------------------
        self.folder_page = QWidget(self)

        self.folder_label = QLabel("Folder", self.folder_page)
        self.folder_edit = QLineEdit(self.folder_page)
        self.folder_browse_btn = QtWidgets.QToolButton(self.folder_page)
        self.subfolders_check = QtWidgets.QCheckBox("Include subfolders",
                                                    self.folder_page)

        self.folder_orb_group = QGroupBox("Detection and matching",
                                          self.folder_page)
        self.folder_nfeatures_label = QLabel("Max features", self.folder_page)
        self.folder_nfeatures_spin = QSpinBox(self.folder_page)
        self.folder_scale_label = QLabel("Scale factor", self.folder_page)
        self.folder_scale_spin = QDoubleSpinBox(self.folder_page)
        self.folder_levels_label = QLabel("Pyramid levels", self.folder_page)
        self.folder_levels_spin = QSpinBox(self.folder_page)
        self.folder_matcher_label = QLabel("Matcher", self.folder_page)
        self.folder_matcher_combo = QComboBox(self.folder_page)
        self.folder_ratio_label = QLabel("Ratio", self.folder_page)
        self.folder_ratio_spin = QDoubleSpinBox(self.folder_page)
        self.folder_workers_label = QLabel("Workers", self.folder_page)
        self.folder_workers_spin = QSpinBox(self.folder_page)

        self.compare_btn = QPushButton("Compare folder", self.folder_page)
        self.stop_btn = QPushButton("Stop", self.folder_page)
        self.export_btn = QPushButton("Export CSV", self.folder_page)
        self.folder_progress = QtWidgets.QProgressBar(self.folder_page)
        self.folder_summary = QLabel("", self.folder_page)

        # Drill-down: folder images -> one image against every other -> the
        # match canvas of the chosen pair.
        self.back_btn = QPushButton("Back", self.folder_page)
        self.breadcrumb = QLabel("", self.folder_page)
        self.browser_stack = QtWidgets.QStackedWidget(self.folder_page)
        self.empty_label = QLabel("", self.folder_page)
        self.images_list = QtWidgets.QListWidget(self.folder_page)
        self.comparisons_page = QWidget(self.folder_page)
        self.retrieval_status = QLabel("", self.comparisons_page)
        self.pairs_list = QtWidgets.QListWidget(self.comparisons_page)
        self.canvas_page = QWidget(self.folder_page)
        self.canvas_caption = QLabel("", self.canvas_page)
        self.canvas_label = ScaledPixmapLabel(self.canvas_page)

    def configure_widgets(self):
        self.matches_caption.setWordWrap(True)
        self.matches_label.setText("Press Run")
        self.matches_label.setStyleSheet("color: gray;")

        self.path_label.setMinimumWidth(self.label_width)
        self.path_label.setAlignment(
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        self.line_edit.setPlaceholderText("Enter a path")
        self.browse_btn.setIcon(self.style().standardIcon(
            QtWidgets.QStyle.StandardPixmap.SP_DirOpenIcon))
        self.browse_btn.setToolTip("Browse for an image file")

        self.second_source_combo.addItem("Same", "same")
        self.second_source_combo.addItem("Other", "other")
        self.second_source_combo.setToolTip(
            "Where the second image comes from. Same: a transformed copy of "
            "the first image. Other: a second image file, matched as it is.")
        self.second_line_edit.setPlaceholderText("Enter a path")
        self.second_browse_btn.setIcon(self.style().standardIcon(
            QtWidgets.QStyle.StandardPixmap.SP_DirOpenIcon))
        self.second_browse_btn.setToolTip("Browse for the second image")
        # Hidden until the source is switched to Other.
        self.second_path_row.setVisible(False)

        self.nfeatures_spin.setRange(1, 20000)
        self.nfeatures_spin.setSingleStep(50)
        self.nfeatures_spin.setValue(500)
        self.nfeatures_spin.setToolTip(
            "Maximum number of ORB keypoints to retain. OpenCV keeps the "
            "strongest ones; the tutorial default is 500.")

        self.scale_spin.setRange(1.01, 2.0)
        self.scale_spin.setSingleStep(0.05)
        self.scale_spin.setDecimals(2)
        self.scale_spin.setValue(1.20)
        self.scale_spin.setToolTip(
            "ORB pyramid decimation ratio. 1.2 is OpenCV's default; a value "
            "close to 1 needs more pyramid levels to cover the same scale "
            "range.")

        self.levels_spin.setRange(1, 32)
        self.levels_spin.setValue(8)
        self.levels_spin.setToolTip(
            "Number of ORB pyramid levels. OpenCV's default is 8.")

        self.image_scale_spin.setRange(0.25, 2.0)
        self.image_scale_spin.setSingleStep(0.05)
        self.image_scale_spin.setDecimals(2)
        self.image_scale_spin.setValue(0.80)
        self.image_scale_spin.setToolTip(
            "Resize the second image before ORB. 1.00 keeps the original "
            "size; smaller values shrink it.")

        self.rotation_spin.setRange(-180.0, 180.0)
        self.rotation_spin.setSingleStep(5.0)
        self.rotation_spin.setDecimals(0)
        self.rotation_spin.setSuffix("°")
        self.rotation_spin.setValue(15.0)
        self.rotation_spin.setToolTip(
            "Rotate the second image around its centre, in degrees.")

        self.brightness_spin.setRange(-100, 100)
        self.brightness_spin.setSingleStep(5)
        self.brightness_spin.setValue(20)
        self.brightness_spin.setToolTip(
            "Add a constant to every pixel of the second image before ORB. "
            "Negative values darken it; positive values brighten it.")

        self.matcher_combo.addItem("Manual brute force", "manual")
        self.matcher_combo.setToolTip(
            "Hand-written brute-force matcher in matchers.py.")

        self.ratio_spin.setRange(0.50, 0.95)
        self.ratio_spin.setSingleStep(0.05)
        self.ratio_spin.setDecimals(2)
        self.ratio_spin.setValue(0.75)
        self.ratio_spin.setToolTip(
            "Lowe's ratio test: keep a match only when its distance is below "
            "this fraction of the second-best distance. Lower is stricter.")

        self.matcher_hint.setWordWrap(True)
        self.matcher_hint.setStyleSheet("color: gray;")
        self.matcher_hint.setToolTip(
            "match_manual(des1, des2, ratio) must return a list of "
            "cv2.DMatch objects.")

        # Folder comparison page.
        self.folder_label.setMinimumWidth(self.label_width)
        self.folder_label.setAlignment(
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        self.folder_edit.setPlaceholderText("Choose a folder of images")
        self.folder_browse_btn.setIcon(self.style().standardIcon(
            QtWidgets.QStyle.StandardPixmap.SP_DirOpenIcon))
        self.folder_browse_btn.setToolTip("Browse for a folder of images")
        self.subfolders_check.setChecked(True)
        self.subfolders_check.setToolTip(
            "Also list images inside subfolders, at any depth. Useful for "
            "HPatches, whose sequences are one folder per scene.")

        self.folder_nfeatures_spin.setRange(1, 20000)
        self.folder_nfeatures_spin.setSingleStep(50)
        self.folder_nfeatures_spin.setValue(500)
        self.folder_scale_spin.setRange(1.01, 2.0)
        self.folder_scale_spin.setSingleStep(0.05)
        self.folder_scale_spin.setDecimals(2)
        self.folder_scale_spin.setValue(1.20)
        self.folder_levels_spin.setRange(1, 32)
        self.folder_levels_spin.setValue(8)
        self.folder_ratio_spin.setRange(0.50, 0.95)
        self.folder_ratio_spin.setSingleStep(0.05)
        self.folder_ratio_spin.setDecimals(2)
        self.folder_ratio_spin.setValue(0.75)
        self.folder_workers_spin.setRange(1, 32)
        self.folder_workers_spin.setValue(min(8, os.cpu_count() or 1))
        self.folder_workers_spin.setToolTip(
            "Pairs matched at the same time. 1 runs them one after another; "
            "more only helps when the matcher spends its time in numpy or "
            "OpenCV code that releases the GIL.")
        for key in MATCHERS:
            self.folder_matcher_combo.addItem(matcher_label(key), key)

        self.compare_btn.setToolTip(
            "Detect and describe every image in the folder, match every "
            "pair, and fill the table with the best match of each image.")
        self.stop_btn.setToolTip("Stop the comparison after the current pair.")
        self.stop_btn.setEnabled(False)
        self.export_btn.setToolTip(
            "Write every pair and its match count to a CSV file.")
        self.export_btn.setEnabled(False)

        self.folder_progress.setVisible(False)
        self.folder_progress.setTextVisible(True)
        self.folder_summary.setWordWrap(True)
        self.folder_summary.setText(
            "Choose a folder with at least two images, then press "
            "Compare folder.")

        self.back_btn.setToolTip("Go one level up.")
        self.back_btn.setVisible(False)
        self.breadcrumb.setWordWrap(True)

        self.empty_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.empty_label.setWordWrap(True)
        self.empty_label.setStyleSheet("color: gray;")

        self.images_list.setViewMode(
            QtWidgets.QListView.ViewMode.IconMode)
        self.images_list.setResizeMode(
            QtWidgets.QListView.ResizeMode.Adjust)
        self.images_list.setMovement(
            QtWidgets.QListView.Movement.Static)
        self.images_list.setIconSize(QtCore.QSize(160, 120))
        self.images_list.setGridSize(QtCore.QSize(180, 156))
        self.images_list.setUniformItemSizes(True)
        self.images_list.setWordWrap(True)
        self.images_list.setSpacing(6)
        self.images_list.setToolTip(
            "Click an image to compare it with every other image.")

        self.retrieval_status.setWordWrap(True)
        self.retrieval_status.setAlignment(
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        self.pairs_list.setViewMode(QtWidgets.QListView.ViewMode.ListMode)
        self.pairs_list.setIconSize(QtCore.QSize(96, 72))
        self.pairs_list.setUniformItemSizes(True)
        self.pairs_list.setSpacing(2)
        self.pairs_list.setToolTip(
            "Click a comparison to see the matched keypoints.")

        self.canvas_caption.setWordWrap(True)
        self.canvas_label.setText("No comparison selected")

        self.thumb_size = QtCore.QSize(160, 120)

    def _row(self, label, widget):
        label.setMinimumWidth(self.label_width)
        label.setAlignment(
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        row = QHBoxLayout()
        row.addWidget(label)
        row.addWidget(widget, 1)
        return row

    def layout_widgets(self):
        outer_layout = QVBoxLayout(self)
        outer_layout.setContentsMargins(12, 12, 12, 12)

        # The path field and every control below it are the Single
        # Comparison page; the folder workflow is its own page.
        single_layout = QVBoxLayout(self.single_page)
        single_layout.setContentsMargins(0, 0, 0, 0)

        grid_layout = QGridLayout()
        ver_layout = QVBoxLayout()
        grid_layout.setColumnStretch(0, 1)

        grid_layout.addWidget(self.tabs, 0, 0)
        grid_layout.addLayout(ver_layout, 0, 1)

        path_row = QHBoxLayout()
        path_row.addWidget(self.path_label)
        path_row.addWidget(self.line_edit, 1)
        path_row.addWidget(self.browse_btn)
        ver_layout.addLayout(path_row)

        second_layout = QVBoxLayout()
        second_layout.addLayout(
            self._row(self.second_source_label, self.second_source_combo))
        self.second_path_layout.setContentsMargins(0, 0, 0, 0)
        self.second_path_label.setMinimumWidth(self.label_width)
        self.second_path_label.setAlignment(
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        self.second_path_layout.addWidget(self.second_path_label)
        self.second_path_layout.addWidget(self.second_line_edit, 1)
        self.second_path_layout.addWidget(self.second_browse_btn)
        second_layout.addWidget(self.second_path_row)
        self.second_group.setLayout(second_layout)
        ver_layout.addWidget(self.second_group)

        orb_layout = QVBoxLayout()
        orb_layout.addLayout(
            self._row(self.nfeatures_label, self.nfeatures_spin))
        orb_layout.addLayout(self._row(self.scale_label, self.scale_spin))
        orb_layout.addLayout(self._row(self.levels_label, self.levels_spin))
        self.orb_group.setLayout(orb_layout)
        ver_layout.addWidget(self.orb_group)

        transform_layout = QVBoxLayout()
        transform_layout.addLayout(
            self._row(self.image_scale_label, self.image_scale_spin))
        transform_layout.addLayout(
            self._row(self.rotation_label, self.rotation_spin))
        transform_layout.addLayout(
            self._row(self.brightness_label, self.brightness_spin))
        reset_row = QHBoxLayout()
        reset_row.addStretch(1)
        reset_row.addWidget(self.reset_btn)
        transform_layout.addLayout(reset_row)
        self.transform_group.setLayout(transform_layout)
        ver_layout.addWidget(self.transform_group)

        matcher_layout = QVBoxLayout()
        matcher_layout.addLayout(
            self._row(self.matcher_label, self.matcher_combo))
        matcher_layout.addLayout(
            self._row(self.ratio_label, self.ratio_spin))
        matcher_layout.addWidget(self.matcher_hint)
        self.matcher_group.setLayout(matcher_layout)
        ver_layout.addWidget(self.matcher_group)

        ver_layout.addStretch(1)

        grid_layout.addWidget(self.run_btn, 1, 0, 1, 2)
        single_layout.addLayout(grid_layout)
        single_layout.addStretch(1)

        # Folder comparison page.
        folder_layout = QVBoxLayout(self.folder_page)
        folder_layout.setContentsMargins(12, 12, 12, 12)

        folder_row = QHBoxLayout()
        folder_row.addWidget(self.folder_label)
        folder_row.addWidget(self.folder_edit, 1)
        folder_row.addWidget(self.folder_browse_btn)
        folder_row.addWidget(self.subfolders_check)
        folder_layout.addLayout(folder_row)

        settings_layout = QVBoxLayout()
        settings_layout.addLayout(
            self._row(self.folder_nfeatures_label,
                      self.folder_nfeatures_spin))
        settings_layout.addLayout(
            self._row(self.folder_scale_label, self.folder_scale_spin))
        settings_layout.addLayout(
            self._row(self.folder_levels_label, self.folder_levels_spin))
        settings_layout.addLayout(
            self._row(self.folder_matcher_label, self.folder_matcher_combo))
        settings_layout.addLayout(
            self._row(self.folder_ratio_label, self.folder_ratio_spin))
        settings_layout.addLayout(
            self._row(self.folder_workers_label, self.folder_workers_spin))
        self.folder_orb_group.setLayout(settings_layout)
        folder_layout.addWidget(self.folder_orb_group)

        buttons_row = QHBoxLayout()
        buttons_row.addWidget(self.export_btn)
        buttons_row.addStretch(1)
        buttons_row.addWidget(self.stop_btn)
        buttons_row.addWidget(self.compare_btn)
        folder_layout.addLayout(buttons_row)

        folder_layout.addWidget(self.folder_progress)
        folder_layout.addWidget(self.folder_summary)

        crumb_row = QHBoxLayout()
        crumb_row.addWidget(self.back_btn)
        crumb_row.addWidget(self.breadcrumb, 1)
        folder_layout.addLayout(crumb_row)

        comparisons_layout = QVBoxLayout(self.comparisons_page)
        comparisons_layout.setContentsMargins(0, 0, 0, 0)
        comparisons_layout.addWidget(self.retrieval_status)
        comparisons_layout.addWidget(self.pairs_list, 1)

        canvas_layout = QVBoxLayout(self.canvas_page)
        canvas_layout.setContentsMargins(0, 0, 0, 0)
        canvas_layout.addWidget(self.canvas_caption)
        canvas_layout.addWidget(self.canvas_label, 1)

        self.browser_stack.addWidget(self.empty_label)
        self.browser_stack.addWidget(self.images_list)
        self.browser_stack.addWidget(self.comparisons_page)
        self.browser_stack.addWidget(self.canvas_page)
        folder_layout.addWidget(self.browser_stack, 1)

        self.empty_label.setText(
            "Choose a folder with at least two images, then press "
            "Compare folder.\n\nClicking an image then compares it with "
            "every other image, and clicking a comparison shows the "
            "matched keypoints.")
        self.browser_stack.setCurrentIndex(0)

        self.compare_tabs = QtWidgets.QTabWidget(self)
        self.compare_tabs.addTab(self.single_page, "Single Comparison")
        self.compare_tabs.addTab(self.folder_page, "Folder Comparison")
        outer_layout.addWidget(self.compare_tabs)

    def connect_signals(self):
        self.browse_btn.clicked.connect(self.on_browse)
        self.line_edit.editingFinished.connect(self.on_path_edited)
        self.second_browse_btn.clicked.connect(self.on_second_browse)
        self.second_line_edit.editingFinished.connect(
            self.on_second_path_edited)
        self.second_source_combo.currentIndexChanged.connect(
            self.on_second_source_changed)
        self.run_btn.clicked.connect(self.run)
        self.reset_btn.clicked.connect(self.reset_transform)
        self.tabs.currentChanged.connect(self.on_tab_changed)
        self.compare_tabs.currentChanged.connect(self.on_compare_tab_changed)

        self.folder_browse_btn.clicked.connect(self.on_folder_browse)
        self.compare_btn.clicked.connect(self.run_folder_compare)
        self.stop_btn.clicked.connect(self.stop_folder_compare)
        self.export_btn.clicked.connect(self.export_matches)
        self.back_btn.clicked.connect(self.browser_back)
        self.images_list.itemClicked.connect(self.on_image_clicked)
        self.pairs_list.itemClicked.connect(self.on_pair_clicked)

        for widget in (self.nfeatures_spin, self.scale_spin,
                       self.levels_spin, self.image_scale_spin,
                       self.rotation_spin, self.brightness_spin,
                       self.ratio_spin):
            widget.valueChanged.connect(self.schedule_run)
        self.matcher_combo.currentIndexChanged.connect(self.schedule_run)

    def on_tab_changed(self, index):
        """Refit the match canvas after its tab becomes visible."""
        if self.tabs.widget(index) is self.matches_page:
            QtCore.QTimer.singleShot(0, self._fit_matches_label)

    def on_compare_tab_changed(self, index):
        """Refit the match canvas when the single comparison page returns."""
        if self.compare_tabs.widget(index) is self.single_page:
            QtCore.QTimer.singleShot(0, self._fit_matches_label)

    # ------------------------------------------------------------------
    # Image loading and page state
    # ------------------------------------------------------------------
    def on_startup(self):
        self.line_edit.setText(self.image_path)
        self.on_second_source_changed()
        if self.update_image():
            self.run()

    def on_path_edited(self):
        if self.update_image():
            self.run()

    def on_browse(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "Open image",
            self.line_edit.text(),
            IMAGE_FILTER,
        )
        if path:
            self.line_edit.setText(path)
            if self.update_image():
                self.run()

    def reset_transform(self):
        self.image_scale_spin.setValue(1.0)
        self.rotation_spin.setValue(0.0)
        self.brightness_spin.setValue(0)
        self.run()

    # ------------------------------------------------------------------
    # Second image
    # ------------------------------------------------------------------
    def second_source(self):
        return self.second_source_combo.currentData()

    def on_second_source_changed(self, *_):
        """Show the second path row only when the source is another file."""
        is_other = self.second_source() == "other"
        self.second_path_row.setVisible(is_other)
        # The transform block only generates the second image from the first
        # one, so it does not apply to a file that is loaded as it is.
        self.transform_group.setEnabled(not is_other)
        if is_other:
            self.second_line_edit.setFocus()
        # Run at once: the canvas must not keep showing the old second image
        # under a changed source.
        if self.gray_image is not None:
            self.run()

    def on_second_browse(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "Open second image",
            self.second_line_edit.text(),
            IMAGE_FILTER,
        )
        if path:
            self.second_line_edit.setText(path)
            self.update_second_image()
            self.run()

    def on_second_path_edited(self):
        # An invalid or empty path still re-runs, so the canvas explains why
        # there is nothing to match instead of keeping the previous result.
        self.update_second_image()
        self.run()

    def update_second_image(self):
        """Load the chosen second file; False when it is missing or invalid."""
        path = self.second_line_edit.text().strip()
        if not path:
            self.second_image_path = None
            self.second_gray_image = None
            return False

        pixmap = QPixmap(path)
        if pixmap.isNull():
            print(f"cannot load second image: {path}")
            self.second_image_path = None
            self.second_gray_image = None
            return False

        self.second_image_path = path
        self.second_gray_image = self.pixmap_to_gray(pixmap)
        return True

    def get_second_image(self):
        if self.second_gray_image is None:
            return None
        return self.second_gray_image.copy()

    # ------------------------------------------------------------------
    # Folder comparison
    # ------------------------------------------------------------------
    def _stop_folder_worker(self):
        worker = self.folder_worker
        if worker is not None and worker.isRunning():
            worker.request_stop()
            worker.wait(3000)

    @staticmethod
    def matcher_ready(matcher, ratio):
        """False when the matcher is still a NotImplementedError stub."""
        probe = np.zeros((2, 32), dtype=np.uint8)
        try:
            matcher(probe, probe, ratio)
        except NotImplementedError:
            return False
        except Exception:
            # A real matcher may dislike this degenerate probe; let the
            # actual run report whatever it raises.
            return True
        return True

    def on_folder_browse(self):
        folder = QtWidgets.QFileDialog.getExistingDirectory(
            self,
            "Choose a folder of images",
            self.folder_edit.text().strip() or os.getcwd(),
        )
        if folder:
            # Results belong to the old folder; drop them.
            self.folder_edit.setText(folder)
            self.folder_result = None
            self.folder_match = None
            self.folder_root = None
            self.export_btn.setEnabled(False)
            self.reset_browser()
            self.folder_summary.setText(
                f"{folder}: press Compare folder to match every pair.")

    def run_folder_compare(self):
        if self.folder_worker is not None and self.folder_worker.isRunning():
            return

        folder = self.folder_edit.text().strip()
        if not os.path.isdir(folder):
            self.folder_summary.setText(
                "Choose an existing folder of images first.")
            return

        recursive = self.subfolders_check.isChecked()
        paths = list_image_files(folder, recursive=recursive)
        if len(paths) < 2:
            self.folder_summary.setText(
                f"Folder has {len(paths)} image(s); at least two are needed.")
            return

        matcher = MATCHERS.get(self.folder_matcher_combo.currentData(),
                               MATCHERS["manual"])
        ratio = self.folder_ratio_spin.value()
        orb_params = {
            "nfeatures": self.folder_nfeatures_spin.value(),
            "scale_factor": self.folder_scale_spin.value(),
            "nlevels": self.folder_levels_spin.value(),
        }

        # Fail before detecting every image if the matcher is still a stub.
        if not self.matcher_ready(matcher, ratio):
            self.folder_summary.setText(
                "Matching is not implemented yet — write match_manual() in "
                "matchers.py, then press Compare folder.")
            return

        self.folder_match = (matcher, ratio)
        self.folder_root = folder
        self.folder_result = None
        self.reset_browser("Detecting and matching …")
        self.export_btn.setEnabled(False)

        self.folder_progress.setVisible(True)
        self.folder_progress.setRange(0, len(paths))
        self.folder_progress.setValue(0)
        self.folder_progress.setFormat("Detecting features (%v/%m)")
        scope = " with subfolders" if recursive else ""
        self.folder_summary.setText(
            f"Comparing {len(paths)} images{scope} …")
        self.compare_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)

        worker = FolderCompareWorker(
            paths, orb_params, matcher, ratio,
            workers=self.folder_workers_spin.value(), parent=self)
        worker.progress.connect(self.on_folder_progress)
        worker.done.connect(self.on_folder_done)
        worker.failed.connect(self.on_folder_failed)
        worker.cancelled.connect(self.on_folder_cancelled)
        worker.finished.connect(worker.deleteLater)
        self.folder_worker = worker
        worker.start()

    def stop_folder_compare(self):
        worker = self.folder_worker
        if worker is not None and worker.isRunning():
            worker.request_stop()
            self.stop_btn.setEnabled(False)
            self.folder_summary.setText("Stopping after the current pair …")

    def on_folder_progress(self, value, total, text):
        self.folder_progress.setRange(0, max(1, total))
        self.folder_progress.setValue(value)
        self.folder_progress.setFormat(f"{text} (%v/%m)")

    def on_folder_done(self, result):
        self.folder_worker = None
        self.folder_result = result
        self._reset_folder_buttons()
        self.folder_progress.setVisible(False)
        self.populate_browser(result)

    def on_folder_failed(self, message):
        self.folder_worker = None
        self._reset_folder_buttons()
        self.folder_progress.setVisible(False)
        self.folder_summary.setText(f"Comparison failed: {message}")
        self.reset_browser(f"Comparison failed: {message}")

    def on_folder_cancelled(self):
        self.folder_worker = None
        self._reset_folder_buttons()
        self.folder_progress.setVisible(False)
        self.folder_summary.setText("Comparison stopped.")
        self.reset_browser("Comparison stopped.")

    def _reset_folder_buttons(self):
        self.compare_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)

    def export_matches(self):
        result = self.folder_result
        if not result:
            return

        default = os.path.join(self.folder_edit.text().strip(),
                               "folder_matches.csv")
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Export matches", default, "CSV (*.csv);;All files (*)")
        if not path:
            return

        paths = result["paths"]
        pairs = sorted(result["pairs"], key=lambda pair: pair[2],
                       reverse=True)
        try:
            with open(path, "w", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle)
                writer.writerow(["image_a", "image_b", "matches"])
                for i, j, matches in pairs:
                    writer.writerow([
                        display_name(paths[i], self.folder_root),
                        display_name(paths[j], self.folder_root),
                        matches])
        except OSError as exc:
            self.folder_summary.setText(f"Cannot write {path}: {exc}")
            return

        self.folder_summary.setText(f"Wrote {len(pairs)} pairs to {path}.")

    def group_key(self, path):
        """The folder whose pictures count as the same scene."""
        root = self.folder_root
        if not root:
            return ""
        return os.path.dirname(os.path.relpath(path, root))

    def group_size(self, index):
        result = self.folder_result
        if not result:
            return 1
        paths = result["paths"]
        group = self.group_key(paths[index])
        return sum(1 for path in paths if self.group_key(path) == group)

    def ranked_others(self, index):
        """Every other image, best match first, ties broken by name."""
        result = self.folder_result
        paths = result["paths"]
        rows = []
        for other in range(len(paths)):
            if other == index:
                continue
            key = (min(index, other), max(index, other))
            rows.append((other, self.pair_counts.get(key, 0)))
        rows.sort(key=lambda row: (
            -row[1],
            display_name(paths[row[0]], self.folder_root).lower()))
        return rows

    def retrieval_summary(self, index):
        """(passed, found, needed): all same-folder images ranked first?"""
        needed = self.group_size(index) - 1
        if needed <= 0:
            return True, 0, 0
        result = self.folder_result
        paths = result["paths"]
        group = self.group_key(paths[index])
        found = sum(
            1 for other, _ in self.ranked_others(index)[:needed]
            if self.group_key(paths[other]) == group)
        return found == needed, found, needed

    def reset_browser(self, message=None):
        """Drop the drill-down back to its empty page."""
        self.images_list.clear()
        self.pairs_list.clear()
        self.canvas_label.clear()
        self.canvas_label.setText("No comparison selected")
        self.canvas_caption.setText("")
        self.retrieval_status.setText("")
        self.retrieval_status.setStyleSheet("")
        self.breadcrumb.setText("")
        self.back_btn.setVisible(False)
        self.thumbs = {}
        self.pair_counts = {}
        self.query_index = None
        self.browser_stack.setCurrentIndex(0)
        self.folder_orb_group.setVisible(True)
        self.empty_label.setText(message or (
            "Choose a folder with at least two images, then press "
            "Compare folder.\n\nClicking an image then compares it with "
            "every other image, and clicking a comparison shows the "
            "matched keypoints."))

    def populate_browser(self, result):
        """Fill the image grid and the pair counts for the drill-down."""
        paths = result["paths"]
        pairs = result["pairs"]
        folder = self.folder_edit.text().strip()

        self.thumbs = {}
        self.images_list.clear()
        self.pair_counts = {(i, j): matches for i, j, matches in pairs}

        complete = judged = 0
        for index, path in enumerate(paths):
            thumb = self.thumbnail(path)
            self.thumbs[path] = thumb
            passed, found, needed = self.retrieval_summary(index)
            if needed:
                judged += 1
                complete += 1 if passed else 0
            name = display_name(path, self.folder_root)
            if not needed:
                mark, colour = "–", "#555555"
                tip = "Only image in its folder"
            elif passed:
                mark, colour = "✓", "#1a7f37"
                tip = f"All {needed} folder images in the top {needed}"
            else:
                mark, colour = "✗", "#c62828"
                tip = (f"Only {found} of {needed} folder images in the "
                       f"top {needed}")
            item = QtWidgets.QListWidgetItem(QIcon(thumb), f"{mark} {name}")
            item.setData(Qt.ItemDataRole.UserRole, index)
            item.setForeground(QBrush(QColor(colour)))
            item.setToolTip(f"{path}\n{tip}")
            self.images_list.addItem(item)

        total = sum(matches for _, _, matches in pairs)
        mean = total / len(pairs) if pairs else 0.0
        ranking = (f" · {complete}/{judged} images retrieve their folder"
                   if judged else "")
        self.folder_summary.setText(
            f"{len(paths)} images · {len(pairs)} pairs · {total} matches · "
            f"{mean:.1f} per pair{ranking}. Click an image to compare it "
            f"with all the others.")
        scope = " (with subfolders)" if self.subfolders_check.isChecked() \
            else ""
        self.breadcrumb.setText(f"{folder} — {len(paths)} images{scope}")
        self.back_btn.setVisible(False)
        self.browser_stack.setCurrentIndex(1)
        self.export_btn.setEnabled(bool(pairs))

    def thumbnail(self, path):
        """Small preview, decoded at the target size."""
        reader = QImageReader(path)
        reader.setAutoTransform(True)
        size = reader.size()
        if size.isValid():
            reader.setScaledSize(size.scaled(
                self.thumb_size, Qt.AspectRatioMode.KeepAspectRatio))
        image = reader.read()
        if image.isNull():
            return QPixmap(path).scaled(
                self.thumb_size, Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation)
        return QPixmap.fromImage(image.scaled(
            self.thumb_size, Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation))

    def on_image_clicked(self, item):
        self.show_comparisons(item.data(Qt.ItemDataRole.UserRole))

    def show_comparisons(self, index):
        """One image against every other image in the folder."""
        result = self.folder_result
        if not result:
            return
        paths = result["paths"]
        self.query_index = index
        self.pairs_list.clear()

        rows = self.ranked_others(index)
        group = self.group_key(paths[index])
        needed = self.group_size(index) - 1

        for position, (other, matches) in enumerate(rows):
            same = self.group_key(paths[other]) == group
            label = (f"{display_name(paths[other], self.folder_root)} — "
                     f"{matches} matches")
            item = QtWidgets.QListWidgetItem(
                QIcon(self.thumbs.get(paths[other], QPixmap())), label)
            item.setData(Qt.ItemDataRole.UserRole, (index, other))
            if same:
                item.setForeground(QBrush(QColor("#1a7f37")))
                item.setToolTip("Same folder")
            elif position < needed:
                item.setForeground(QBrush(QColor("#c62828")))
                item.setToolTip(
                    "Different folder, but ranked inside the top matches")
            else:
                item.setToolTip("Different folder")
            self.pairs_list.addItem(item)

        passed, found, needed = self.retrieval_summary(index)
        group_label = group or "the root folder"
        if needed <= 0:
            text = f"No other image in {group_label} to retrieve."
            colour = "#555555"
        elif passed:
            if needed == 1:
                text = (f"✓ The other image of {group_label} is in the "
                        f"top 1.")
            else:
                text = (f"✓ All {needed} other images of {group_label} are "
                        f"in the top {needed}.")
            colour = "#1a7f37"
        else:
            noun = "image" if needed == 1 else "images"
            text = (f"✗ Only {found} of {needed} {noun} of {group_label} "
                    f"are in the top {needed}.")
            colour = "#c62828"
        self.retrieval_status.setText(text)
        self.retrieval_status.setStyleSheet(
            f"color: {colour}; font-weight: bold;")

        self.browser_stack.setCurrentIndex(2)
        # The settings stay out of the way while browsing results.
        self.folder_orb_group.setVisible(False)
        self.breadcrumb.setText(
            f"{display_name(paths[index], self.folder_root)} compared with "
            f"{len(rows)} images")
        self.back_btn.setVisible(True)

    def on_pair_clicked(self, item):
        i, j = item.data(Qt.ItemDataRole.UserRole)
        self.show_pair_canvas(i, j)

    def show_pair_canvas(self, i, j):
        """The matched keypoints of one pair, shown inside the tab."""
        result = self.folder_result
        if not result:
            return
        paths = result["paths"]
        first_gray = read_gray(paths[i])
        second_gray = read_gray(paths[j])
        if first_gray is None or second_gray is None:
            self.folder_summary.setText("Cannot reload one of the images.")
            return

        matcher, ratio = self.folder_match
        des1 = result["descriptors"][i]
        des2 = result["descriptors"][j]
        if (des1 is None or des2 is None
                or len(des1) == 0 or len(des2) == 0):
            matches = []
        else:
            matches = matcher(des1, des2, ratio)

        canvas = build_match_canvas(
            first_gray, result["keypoints"][i],
            second_gray, result["keypoints"][j],
            matches, os.path.basename(paths[j]))
        self.canvas_label.setPixmap(array_to_pixmap(canvas))
        first_name = display_name(paths[i], self.folder_root)
        second_name = display_name(paths[j], self.folder_root)
        self.canvas_caption.setText(
            f"{first_name} ↔ {second_name} — {len(matches)} matches · "
            f"keypoints {len(result['keypoints'][i])} / "
            f"{len(result['keypoints'][j])}")
        self.breadcrumb.setText(
            f"{first_name} compared with {len(paths) - 1} images")
        self.browser_stack.setCurrentIndex(3)
        self.folder_orb_group.setVisible(False)
        self.back_btn.setVisible(True)

    def browser_back(self):
        """Canvas -> comparisons -> image grid."""
        current = self.browser_stack.currentIndex()
        if current == 3:
            self.browser_stack.setCurrentIndex(2)
        elif current == 2:
            self.browser_stack.setCurrentIndex(1)
            self.folder_orb_group.setVisible(True)
            result = self.folder_result
            path_count = len(result["paths"]) if result else 0
            scope = (" (with subfolders)"
                     if self.subfolders_check.isChecked() else "")
            root = self.folder_root or self.folder_edit.text().strip()
            self.breadcrumb.setText(
                f"{root} — {path_count} images{scope}")
            self.query_index = None
            self.back_btn.setVisible(False)

    def schedule_run(self, *_):
        if self.gray_image is not None:
            self._run_timer.start()

    def params(self):
        return {
            "nfeatures": self.nfeatures_spin.value(),
            "scale_factor": self.scale_spin.value(),
            "nlevels": self.levels_spin.value(),
            "image_scale": self.image_scale_spin.value(),
            "rotation": self.rotation_spin.value(),
            "brightness": self.brightness_spin.value(),
            "matcher": self.matcher_combo.currentData(),
            "matcher_name": self.matcher_combo.currentText(),
            "ratio": self.ratio_spin.value(),
            "second_source": self.second_source(),
            "second_path": self.second_image_path,
        }

    # ------------------------------------------------------------------
    # Running ORB + matching
    # ------------------------------------------------------------------
    def run(self):
        self._run_timer.stop()
        image = self.get_image()
        if image is None:
            return

        params = self.params()
        if params["second_source"] == "other":
            second_image = self.get_second_image()
            if second_image is None:
                self.matches_label.clear()
                self.matches_label.setText("Choose a second image")
                self.matches_caption.setText("No second image selected")
                self.info_label.setText(
                    "<h3>Second image</h3>"
                    "The source is <b>Other</b>, but no image is loaded. "
                    "Browse for a file or type its path, or set the source "
                    "back to <b>Same</b>.")
                return
            second_label = "Second image"
        else:
            second_image = transform_image(
                image,
                scale=params["image_scale"],
                angle=params["rotation"],
                brightness=params["brightness"],
            )
            second_label = "Transformed"

        try:
            pipeline = OrbPipeline(
                nfeatures=params["nfeatures"],
                scale_factor=params["scale_factor"],
                nlevels=params["nlevels"],
            )
            original = pipeline.run(image)
            transformed = pipeline.run(second_image)

            des1 = (original.descriptors
                    if original.descriptors is not None
                    else np.empty((0, 32), dtype=np.uint8))
            des2 = (transformed.descriptors
                    if transformed.descriptors is not None
                    else np.empty((0, 32), dtype=np.uint8))
            if des1.size == 0 or des2.size == 0:
                matches = []
            else:
                matcher = MATCHERS.get(params["matcher"], MATCHERS["manual"])
                matches = matcher(des1, des2, params["ratio"])

            match_image = build_match_canvas(
                original.original, original.keypoints,
                transformed.original, transformed.keypoints,
                matches, second_label)
        except NotImplementedError as exc:
            # The matcher is the student's exercise; say so instead of
            # showing a stack trace.
            self.matches_label.clear()
            self.matches_label.setText("Matching not implemented yet")
            self.matches_caption.setText(
                "Open matchers.py and write match_manual()")
            self.info_label.setText(
                "<h3>Matching not implemented</h3>"
                f"<pre>{html.escape(str(exc))}</pre>"
                "<p>Write <code>match_manual(des1, des2, ratio)</code> in "
                "<code>matchers.py</code>: mutual nearest neighbours plus "
                "the ratio test, returning <code>cv2.DMatch</code> "
                "objects. Detection runs first, so ORB itself is fine.</p>")
            return
        except Exception as exc:
            # Keep the window alive while the student matcher is being written;
            # the Info tab shows the actual exception text.
            print(f"ORB/matching failed: {exc}")
            self.matches_label.clear()
            self.matches_label.setText("Matching failed — see Info")
            self.matches_caption.setText("Matching failed")
            self.info_label.setText(
                "<h3>ORB/matching failed</h3>"
                f"<pre>{html.escape(str(exc))}</pre>")
            return

        self.set_result(MatchResult(
            first=original,
            second=transformed,
            matches=matches,
            match_image=match_image,
            params=params,
        ))

    def set_result(self, result):
        params = result.params
        if params["second_source"] == "other":
            source = ("second image: "
                      f"{os.path.basename(params['second_path'] or '')}")
        else:
            source = (f"image {params['image_scale']:.2f}× / "
                      f"{params['rotation']:.0f}° / "
                      f"{params['brightness']:+d}")
        self.matches_label.setPixmap(array_to_pixmap(result.match_image))
        self.matches_caption.setText(
            f"{params['matcher_name']} — {len(result.matches)} matches "
            f"after the ratio test ({params['ratio']:.2f}) · {source}")

        self._fit_matches_label()
        self._update_info(result)

    # ------------------------------------------------------------------
    # Layout fitting
    # ------------------------------------------------------------------
    def _fit_matches_label(self):
        """Scale the wide drawMatches canvas down to the tab size."""
        size = self.matches_label.sourceSize()
        if size.isEmpty():
            return

        available = self.matches_page.contentsRect().size()
        if available.width() < 20 or available.height() < 20:
            return

        caption_height = max(
            self.matches_caption.heightForWidth(available.width()),
            self.matches_caption.sizeHint().height(),
        )
        legend_height = max(
            self.matches_legend.heightForWidth(available.width()),
            self.matches_legend.sizeHint().height(),
        )
        header_height = (caption_height + legend_height
                         + 2 * self.matches_layout.spacing())
        available_height = available.height() - header_height
        if available_height < 20:
            return
        scale = min(1.0,
                    available.width() / size.width(),
                    available_height / size.height())
        self.matches_label.setFixedSize(
            max(1, round(size.width() * scale)),
            max(1, round(size.height() * scale)))

    # ------------------------------------------------------------------
    # Info tab
    # ------------------------------------------------------------------
    @staticmethod
    def _descriptor_text(descriptors):
        if descriptors is None:
            return "none"
        rows, columns = descriptors.shape
        return f"{rows} × {columns} uint8 ({columns * 8} bits)"

    def _update_info(self, result=None):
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
            f"<b>Format:</b> {file_format} ({pixel_format})<br>",
            "<b>ORB input:</b> 8-bit grayscale",
        ]

        if result is None:
            parts += [
                "<h3>ORB + matching</h3>",
                "Not available yet — press Run.",
            ]
        else:
            params = result.params
            second_height, second_width = result.second.original.shape[:2]
            parts += ["<h3>Second image</h3>"]
            if params["second_source"] == "other":
                second_name = os.path.basename(params["second_path"] or "")
                parts += [
                    "<b>Source:</b> Other file<br>",
                    f"<b>File:</b> {html.escape(second_name)}<br>",
                    f"<b>Size:</b> {second_width} × {second_height} px",
                ]
            else:
                parts += [
                    "<b>Source:</b> Same image (transformed)<br>",
                    f"<b>Image scale:</b> {params['image_scale']:.2f}×<br>",
                    f"<b>Rotation:</b> {params['rotation']:.0f}°<br>",
                    f"<b>Brightness:</b> {params['brightness']:+d}<br>",
                    f"<b>Size:</b> {second_width} × {second_height} px",
                ]
            parts += [
                "<h3>ORB</h3>",
                f"<b>Keypoints (first):</b> "
                f"{len(result.first.keypoints)}<br>",
                f"<b>Keypoints (second):</b> "
                f"{len(result.second.keypoints)}<br>",
                f"<b>Descriptors (first):</b> "
                f"{self._descriptor_text(result.first.descriptors)}<br>",
                f"<b>Descriptors (second):</b> "
                f"{self._descriptor_text(result.second.descriptors)}<br>",
                f"<b>Max features:</b> {params['nfeatures']}<br>",
                f"<b>Scale factor:</b> {params['scale_factor']:.2f}<br>",
                f"<b>Pyramid levels:</b> {params['nlevels']}<br>",
                "<b>Matching distance:</b> NORM_HAMMING<br>",
                "<h3>Matching</h3>",
                f"<b>Matcher:</b> "
                f"{html.escape(params['matcher_name'])}<br>",
                f"<b>Ratio test:</b> {params['ratio']:.2f}<br>",
                f"<b>Matches kept:</b> {len(result.matches)}",
            ]
            if not result.matches:
                if params["second_source"] == "other":
                    advice = "a less strict ratio"
                else:
                    advice = ("a less strict ratio or a smaller "
                              "transformation")
                parts.append(
                    f"<br><br>No matches passed the ratio test — try "
                    f"{advice}.")

        self.info_label.setText("".join(parts))

    # ------------------------------------------------------------------
    # Image loading helpers
    # ------------------------------------------------------------------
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
        self.gray_image = self.pixmap_to_gray(pixmap)
        self.matches_label.clear()
        self.matches_label.setText("Press Run")
        self.matches_caption.setText("Matches")
        self._fit_matches_label()
        self._update_info()
        return True

    def get_image(self):
        if self.gray_image is None:
            return None
        return self.gray_image.copy()

    @staticmethod
    def pixmap_to_rgb(pixmap):
        if pixmap is None or pixmap.isNull():
            return None
        image = pixmap.toImage().convertToFormat(QImage.Format.Format_RGB888)
        width, height = image.width(), image.height()
        ptr = image.bits()
        ptr.setsize(image.sizeInBytes())
        rows = np.frombuffer(ptr, dtype=np.uint8).reshape(
            height, image.bytesPerLine())
        # .copy() detaches from Qt memory and makes the result contiguous
        return rows[:, : width * 3].reshape(height, width, 3).copy()

    @classmethod
    def pixmap_to_gray(cls, pixmap):
        rgb = cls.pixmap_to_rgb(pixmap)
        if rgb is None:
            return None
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    # ------------------------------------------------------------------
    # Qt events
    # ------------------------------------------------------------------
    def showEvent(self, event):
        super().showEvent(event)
        QtCore.QTimer.singleShot(0, self._fit_matches_label)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if hasattr(self, "matches_label"):
            self._fit_matches_label()
