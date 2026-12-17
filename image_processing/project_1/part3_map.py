"""SIFT descriptor map: UMAP projection, DBSCAN clusters and QPainter scatter."""

from __future__ import annotations

import os
import tempfile
import time
import traceback

import cv2
import numpy as np
from PyQt6 import QtCore, QtWidgets
from PyQt6.QtCore import QPointF, QRectF, Qt
from PyQt6.QtGui import QColor, QPainter, QPen, QPolygonF
from PyQt6.QtWidgets import (
    QCheckBox, QDoubleSpinBox, QHBoxLayout, QLabel, QPushButton,
    QSpinBox, QVBoxLayout, QWidget,
)

from part2 import list_image_files, read_gray

# Numba caches its compiled UMAP kernels next to the source files by default.
# A read-only environment (or a packaged install) makes that fail; a writable
# cache directory also makes the second UMAP run much faster.
_CACHE_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), ".numba_cache")
try:
    os.makedirs(_CACHE_DIR, exist_ok=True)
except OSError:
    _CACHE_DIR = os.path.join(tempfile.gettempdir(), "part3_numba_cache")
    os.makedirs(_CACHE_DIR, exist_ok=True)
os.environ.setdefault("NUMBA_CACHE_DIR", _CACHE_DIR)

CLUSTER_COLORS = (
    "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
    "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf",
    "#aec7e8", "#ffbb78", "#98df8a", "#ff9896", "#c5b0d5",
)


def extract_sift(gray, max_features):
    detector = cv2.SIFT_create(nfeatures=int(max_features))
    _keypoints, descriptors = detector.detectAndCompute(gray, None)
    if descriptors is None:
        return np.empty((0, 128), dtype=np.float32)
    return np.ascontiguousarray(descriptors, dtype=np.float32)


def l2_normalise(descriptors):
    norms = np.linalg.norm(descriptors, axis=1, keepdims=True)
    return descriptors / np.maximum(norms, 1e-12)


class DescriptorMapWorker(QtCore.QThread):
    progress = QtCore.pyqtSignal(int, int, str)
    done = QtCore.pyqtSignal(object)
    failed = QtCore.pyqtSignal(str)
    cancelled = QtCore.pyqtSignal()

    def __init__(self, folder, max_features, sample_size, n_neighbors,
                 min_dist, eps, min_samples, centers=None, parent=None):
        super().__init__(parent)
        self.folder = folder
        self.max_features = int(max_features)
        self.sample_size = int(sample_size)
        self.n_neighbors = int(n_neighbors)
        self.min_dist = float(min_dist)
        self.eps = float(eps)
        self.min_samples = int(min_samples)
        self.centers = centers
        self._stop = False

    def request_stop(self):
        self._stop = True

    def run(self):
        try:
            paths = list_image_files(self.folder, recursive=True)
            if not paths:
                raise RuntimeError(
                    "The Build folder has no image files. Choose a Build "
                    "folder first.")
            total_units = len(paths) + 3
            rng = np.random.default_rng(0)
            per_image_cap = max(1, self.sample_size // max(1, len(paths)))
            pieces = []
            total_descriptors = 0
            empty_images = 0

            for index, path in enumerate(paths):
                if self._stop:
                    self.cancelled.emit()
                    return
                self.progress.emit(
                    index, total_units,
                    f"Extracting SIFT: {os.path.basename(path)}")
                gray = read_gray(path)
                if gray is None:
                    empty_images += 1
                    continue
                descriptors = extract_sift(gray, self.max_features)
                total_descriptors += len(descriptors)
                if len(descriptors) > per_image_cap:
                    descriptors = descriptors[rng.choice(
                        len(descriptors), size=per_image_cap, replace=False)]
                if len(descriptors):
                    pieces.append(descriptors)

            if not pieces:
                raise RuntimeError(
                    "No SIFT descriptors were found in the Build folder.")
            descriptors = np.vstack(pieces).astype(np.float32, copy=False)
            if len(descriptors) > self.sample_size:
                descriptors = descriptors[rng.choice(
                    len(descriptors), size=self.sample_size, replace=False)]
            descriptors = l2_normalise(
                np.ascontiguousarray(descriptors, dtype=np.float32))
            if len(descriptors) <= self.n_neighbors:
                raise RuntimeError(
                    f"Only {len(descriptors)} descriptors were sampled, but "
                    f"UMAP n_neighbors is {self.n_neighbors}. Increase the "
                    "sample size or lower n_neighbors.")

            if self._stop:
                self.cancelled.emit()
                return
            self.progress.emit(
                len(paths), total_units, "Running UMAP (first run compiles) …")
            umap_started = time.perf_counter()
            try:
                import umap
            except Exception as exc:
                raise RuntimeError(
                    "UMAP is not available. Install it with:\n"
                    "  ~/.conda/envs/torch-clean/bin/python -m pip install "
                    "umap-learn\n"
                    f"Import error: {exc}") from exc

            reducer = umap.UMAP(
                n_components=2,
                n_neighbors=self.n_neighbors,
                min_dist=self.min_dist,
                metric="euclidean",
                random_state=0,
                n_jobs=1,
                compatibility_layout=True,
                verbose=False,
            )
            embedding = reducer.fit_transform(descriptors).astype(np.float32)
            umap_seconds = time.perf_counter() - umap_started

            if self._stop:
                self.cancelled.emit()
                return
            self.progress.emit(
                len(paths) + 1, total_units, "Running DBSCAN on the 2-D map …")
            from sklearn.cluster import DBSCAN
            dbscan_started = time.perf_counter()
            labels = DBSCAN(
                eps=self.eps, min_samples=self.min_samples
            ).fit_predict(embedding)
            dbscan_seconds = time.perf_counter() - dbscan_started

            centers_2d = None
            warnings = []
            if self.centers is not None and len(self.centers):
                centers = np.asarray(self.centers, dtype=np.float32)
                if centers.ndim == 2 and centers.shape[1] == 128:
                    centers = l2_normalise(centers)
                    try:
                        self.progress.emit(
                            len(paths) + 2, total_units,
                            "Projecting visual-word centres …")
                        centers_2d = reducer.transform(centers).astype(np.float32)
                    except Exception as exc:
                        warnings.append(
                            f"Could not project vocabulary centres: {exc}")
                else:
                    warnings.append(
                        "The loaded vocabulary is not SIFT (128-D), so its "
                        "centres were not overlaid.")
            if empty_images:
                warnings.append(f"{empty_images} image(s) had no descriptors.")

            self.progress.emit(total_units, total_units, "Descriptor map ready")
            self.done.emit({
                "embedding": embedding,
                "labels": labels,
                "centers_2d": centers_2d,
                "n_points": len(embedding),
                "n_images": len(paths),
                "n_clusters": int(len(set(labels.tolist())) - (1 if -1 in labels else 0)),
                "n_noise": int(np.count_nonzero(labels == -1)),
                "total_descriptors": total_descriptors,
                "sampled_descriptors": len(descriptors),
                "empty_images": empty_images,
                "umap_seconds": umap_seconds,
                "dbscan_seconds": dbscan_seconds,
                "params": {
                    "n_neighbors": self.n_neighbors,
                    "min_dist": self.min_dist,
                    "eps": self.eps,
                    "min_samples": self.min_samples,
                    "sample_size": self.sample_size,
                },
                "warnings": warnings,
            })
        except Exception as exc:
            self.failed.emit(f"{exc}\n{traceback.format_exc(limit=3)}")


class ScatterMap(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._embedding = np.empty((0, 2), dtype=np.float32)
        self._labels = np.empty(0, dtype=np.int32)
        self._centers = None
        self._title = ""
        self.setMinimumHeight(300)
        self.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Expanding,
            QtWidgets.QSizePolicy.Policy.Expanding)

    def set_data(self, embedding, labels, centers=None, title=""):
        self._embedding = np.asarray(embedding, dtype=np.float32)
        self._labels = np.asarray(labels, dtype=np.int32)
        self._centers = (
            None if centers is None else np.asarray(centers, dtype=np.float32))
        self._title = title
        self.update()

    def _bounds(self, values, padding=0.08):
        low = float(values.min())
        high = float(values.max())
        span = high - low
        if span <= 0:
            span = 1.0
        return low - padding * span, high + padding * span

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(self.rect(), self.palette().base())
        if len(self._embedding) == 0:
            painter.setPen(QPen(self.palette().mid().color(), 1))
            painter.drawText(
                self.rect(), Qt.AlignmentFlag.AlignCenter,
                "Press Plot descriptors to build the SIFT map")
            return

        left, top, right, bottom = 60, 34, 24, 48
        plot = QRectF(
            left, top,
            max(1, self.width() - left - right),
            max(1, self.height() - top - bottom))
        x_low, x_high = self._bounds(self._embedding[:, 0])
        y_low, y_high = self._bounds(self._embedding[:, 1])

        def to_point(x, y):
            px = plot.left() + (
                (float(x) - x_low) / max(1e-12, x_high - x_low)) * plot.width()
            py = plot.bottom() - (
                (float(y) - y_low) / max(1e-12, y_high - y_low)) * plot.height()
            return QPointF(px, py)

        mid = self.palette().mid().color()
        text = self.palette().text().color()
        painter.setPen(QPen(mid, 1))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRect(plot)

        cluster_ids = [int(label) for label in np.unique(self._labels)]
        for position, label in enumerate(cluster_ids):
            mask = self._labels == label
            points = QPolygonF([
                to_point(x, y)
                for x, y in self._embedding[mask]
            ])
            if label == -1:
                colour = QColor(150, 150, 150, 150)
            else:
                colour = QColor(CLUSTER_COLORS[position % len(CLUSTER_COLORS)])
                colour.setAlpha(190)
            painter.setPen(QPen(colour, 2))
            painter.drawPoints(points)

        if self._centers is not None and len(self._centers):
            painter.setPen(QPen(QColor("#000000"), 2))
            for x, y in self._centers:
                point = to_point(x, y)
                painter.drawLine(
                    QPointF(point.x() - 5, point.y()),
                    QPointF(point.x() + 5, point.y()))
                painter.drawLine(
                    QPointF(point.x(), point.y() - 5),
                    QPointF(point.x(), point.y() + 5))

        painter.setPen(QPen(text, 1))
        painter.drawText(
            QRectF(plot.left(), self.height() - 24, plot.width(), 20),
            Qt.AlignmentFlag.AlignCenter, "UMAP-1")
        painter.save()
        painter.translate(16, plot.center().y())
        painter.rotate(-90)
        painter.drawText(
            QRectF(-plot.height() / 2, -10, plot.height(), 20),
            Qt.AlignmentFlag.AlignCenter, "UMAP-2")
        painter.restore()

        if self._title:
            painter.drawText(
                QRectF(plot.left(), 8, plot.width(), 20),
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                self._title)


class DescriptorMapWidget(QWidget):
    def __init__(self, source_provider, parent=None):
        super().__init__(parent)
        self.source_provider = source_provider
        self.worker = None
        self.result = None

        self.create_widgets()
        self._configure()
        self.layout_widgets()
        self.connect_signals()

        app = QtWidgets.QApplication.instance()
        if app is not None:
            app.aboutToQuit.connect(self.stop)

    def create_widgets(self):
        self.source_label = QLabel("Source: (choose a Build folder)", self)
        self.source_label.setWordWrap(True)
        self.sample_label = QLabel("Sample size", self)
        self.sample_spin = QSpinBox(self)
        self.neighbors_label = QLabel("UMAP neighbours", self)
        self.neighbors_spin = QSpinBox(self)
        self.min_dist_label = QLabel("UMAP min_dist", self)
        self.min_dist_spin = QDoubleSpinBox(self)
        self.eps_label = QLabel("DBSCAN eps", self)
        self.eps_spin = QDoubleSpinBox(self)
        self.min_samples_label = QLabel("DBSCAN min_samples", self)
        self.min_samples_spin = QSpinBox(self)
        self.overlay_check = QCheckBox("Overlay vocabulary centres", self)
        self.plot_btn = QPushButton("Plot descriptors", self)
        self.stop_btn = QPushButton("Stop", self)
        self.progress = QtWidgets.QProgressBar(self)
        self.status = QLabel(
            "Samples SIFT from the Build folder, projects it with UMAP, then "
            "clusters the 2-D map with DBSCAN.", self)
        self.status.setWordWrap(True)
        self.scatter = ScatterMap(self)

    def layout_widgets(self):
        outer = QVBoxLayout(self)
        outer.setContentsMargins(8, 8, 8, 8)
        outer.addWidget(self.source_label)

        first_row = QHBoxLayout()
        for label, widget in (
                (self.sample_label, self.sample_spin),
                (self.neighbors_label, self.neighbors_spin),
                (self.min_dist_label, self.min_dist_spin)):
            first_row.addWidget(label)
            first_row.addWidget(widget)
            first_row.addSpacing(8)
        first_row.addWidget(self.overlay_check)
        first_row.addStretch(1)
        outer.addLayout(first_row)

        second_row = QHBoxLayout()
        for label, widget in (
                (self.eps_label, self.eps_spin),
                (self.min_samples_label, self.min_samples_spin)):
            second_row.addWidget(label)
            second_row.addWidget(widget)
            second_row.addSpacing(8)
        second_row.addStretch(1)
        second_row.addWidget(self.stop_btn)
        second_row.addWidget(self.plot_btn)
        outer.addLayout(second_row)
        outer.addWidget(self.progress)
        outer.addWidget(self.status)
        outer.addWidget(self.scatter, 1)

    def connect_signals(self):
        self.plot_btn.clicked.connect(self.start)
        self.stop_btn.clicked.connect(self.stop_requested)

    def _configure(self):
        self.sample_spin.setRange(500, 50000)
        self.sample_spin.setSingleStep(500)
        self.sample_spin.setValue(5000)
        self.sample_spin.setToolTip(
            "Descriptors sampled from the Build folder. UMAP is slow on very "
            "large samples.")

        self.neighbors_spin.setRange(2, 200)
        self.neighbors_spin.setValue(15)
        self.neighbors_spin.setToolTip(
            "UMAP n_neighbors: larger keeps more global structure.")

        self.min_dist_spin.setRange(0.0, 1.0)
        self.min_dist_spin.setSingleStep(0.05)
        self.min_dist_spin.setDecimals(2)
        self.min_dist_spin.setValue(0.10)
        self.min_dist_spin.setToolTip(
            "UMAP min_dist: smaller packs points more tightly.")

        self.eps_spin.setRange(0.01, 10.0)
        self.eps_spin.setSingleStep(0.05)
        self.eps_spin.setDecimals(2)
        self.eps_spin.setValue(0.50)
        self.eps_spin.setToolTip(
            "DBSCAN neighbourhood radius in the UMAP embedding. Tune it; "
            "0.3–0.8 is a common starting range.")

        self.min_samples_spin.setRange(1, 200)
        self.min_samples_spin.setValue(10)
        self.min_samples_spin.setToolTip(
            "DBSCAN min_samples: higher marks more points as noise.")

        self.overlay_check.setChecked(True)
        self.overlay_check.setToolTip(
            "Project the loaded SIFT k-means centres with the same UMAP model "
            "and draw them as black crosses.")

        self.stop_btn.setEnabled(False)
        self.progress.setVisible(False)
        self.progress.setTextVisible(True)
        self.status.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse)

    def refresh_source(self):
        folder, vocabulary, _max_features = self.source_provider()
        if folder:
            suffix = ""
            if vocabulary is not None and vocabulary.k_values:
                suffix = f" · vocabulary K={max(vocabulary.k_values)}"
            self.source_label.setText(f"Source: {folder}{suffix}")
        else:
            self.source_label.setText("Source: (choose a Build folder)")

    def _centers(self, vocabulary):
        if vocabulary is None or not self.overlay_check.isChecked():
            return None
        if vocabulary.descriptor != "sift" or not vocabulary.k_values:
            return None
        k = max(vocabulary.k_values)
        return vocabulary.centers_by_k[k]

    def start(self):
        if self.worker is not None and self.worker.isRunning():
            return
        folder, vocabulary, max_features = self.source_provider()
        if not folder or not os.path.isdir(folder):
            self.status.setText("Choose an existing Build folder first.")
            return
        centers = self._centers(vocabulary)
        self.worker = DescriptorMapWorker(
            folder=folder,
            max_features=max_features,
            sample_size=self.sample_spin.value(),
            n_neighbors=self.neighbors_spin.value(),
            min_dist=self.min_dist_spin.value(),
            eps=self.eps_spin.value(),
            min_samples=self.min_samples_spin.value(),
            centers=centers,
            parent=self,
        )
        worker = self.worker
        worker.progress.connect(self.on_progress)
        worker.done.connect(self.on_done)
        worker.failed.connect(self.on_failed)
        worker.cancelled.connect(self.on_cancelled)
        worker.finished.connect(worker.deleteLater)
        self.progress.setVisible(True)
        self.progress.setRange(0, 0)
        self.progress.setFormat("Preparing descriptor map …")
        self.status.setText(
            "Extracting SIFT and running UMAP; the first run compiles numba "
            "kernels and can take a while.")
        self.plot_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)
        self.refresh_source()
        worker.start()

    def on_progress(self, value, total, text):
        if total <= 0:
            self.progress.setRange(0, 0)
            self.progress.setFormat(text)
            return
        self.progress.setRange(0, total)
        self.progress.setValue(min(value, total))
        self.progress.setFormat(f"{text} (%v/%m)")

    def on_done(self, result):
        self.worker = None
        self.result = result
        self.progress.setVisible(False)
        self.plot_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self.scatter.set_data(
            result["embedding"], result["labels"],
            centers=result["centers_2d"],
            title=(f"{result['n_points']} SIFT descriptors · "
                   f"{result['n_clusters']} clusters · "
                   f"{result['n_noise']} noise · "
                   f"UMAP {result['umap_seconds']:.1f}s · "
                   f"DBSCAN {result['dbscan_seconds']:.2f}s"))
        text = (f"Plotted {result['n_points']} of "
                f"{result['total_descriptors']} descriptors from "
                f"{result['n_images']} images. "
                f"{result['n_clusters']} DBSCAN clusters, "
                f"{result['n_noise']} noise points.")
        if result["warnings"]:
            text += " " + " ".join(result["warnings"])
        self.status.setText(text)

    def on_failed(self, message):
        self.worker = None
        self.progress.setVisible(False)
        self.plot_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self.status.setText(message.splitlines()[0])
        self.status.setToolTip(message)

    def on_cancelled(self):
        self.worker = None
        self.progress.setVisible(False)
        self.plot_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self.status.setText("Descriptor map stopped.")

    def stop_requested(self):
        if self.worker is not None and self.worker.isRunning():
            self.worker.request_stop()
            self.stop_btn.setEnabled(False)
            self.status.setText("Stopping after the current step …")

    def stop(self):
        if self.worker is not None and self.worker.isRunning():
            self.worker.request_stop()
            self.worker.wait(3000)
