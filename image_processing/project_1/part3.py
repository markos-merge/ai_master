"""Part 3 GUI: bag-of-visual-words vocabulary build, retrieval and evaluation."""

from __future__ import annotations

import csv
import html
import json
import os
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field

import cv2
import numpy as np
from PyQt6 import QtCore, QtWidgets
from PyQt6.QtCore import QPointF, QRectF, QSize, Qt, QUrl
from PyQt6.QtGui import (
    QBrush, QColor, QDesktopServices, QIcon, QImageReader, QPainter, QPen,
    QPixmap,
)
from PyQt6.QtWidgets import (
    QCheckBox, QComboBox, QGridLayout, QGroupBox, QHBoxLayout,
    QLabel, QLineEdit, QListWidget, QListWidgetItem, QPushButton,
    QSpinBox, QSplitter, QTableWidget, QTableWidgetItem, QToolButton,
    QVBoxLayout, QWidget,
)

import part3_algorithms as algorithms
from matchers import MATCHERS
from part2 import OrbPipeline, display_name, list_image_files, read_gray
from part3_map import DescriptorMapWidget
from ui_common import ScaledPixmapLabel

DEFAULT_VOCAB_SIZE = 25
DEFAULT_MAX_FEATURES = 1000
DEFAULT_SAMPLE_CAP = 100_000
DEFAULT_BASELINE_IMAGES = 120
DEFAULT_BASELINE_WORKERS = 1
MAX_VOCAB_SIZE = 2000

BASELINE_NFEATURES = 500
BASELINE_SCALE = 1.2
BASELINE_LEVELS = 8
BASELINE_RATIO = 0.75

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
VOCAB_DIR = os.path.join(PROJECT_DIR, "vocabulary")
DEFAULT_VOCAB_PATH = os.path.join(VOCAB_DIR, "bow_vocabulary.npz")
ALGORITHMS_PATH = os.path.join(PROJECT_DIR, "part3_algorithms.py")


def sift_available():
    return hasattr(cv2, "SIFT_create")


def descriptor_dim(descriptor):
    return 128 if descriptor == "sift" else 32


def extract_descriptors(gray, descriptor, max_features):
    if descriptor == "sift":
        detector = cv2.SIFT_create(nfeatures=int(max_features))
    else:
        detector = cv2.ORB_create(
            nfeatures=int(max_features),
            scaleFactor=BASELINE_SCALE,
            nlevels=BASELINE_LEVELS,
        )
    _keypoints, descriptors = detector.detectAndCompute(gray, None)
    if descriptors is None:
        return np.empty((0, descriptor_dim(descriptor)), dtype=np.float32)
    return np.ascontiguousarray(descriptors, dtype=np.float32)


def extract_descriptors_parallel(gray, max_features, selected=None):
    """Run ORB and SIFT extraction concurrently for one image."""
    kinds = ["orb"]
    if sift_available():
        kinds.append("sift")
    if len(kinds) == 1:
        return {kinds[0]: extract_descriptors(gray, kinds[0], max_features)}

    results = {}
    with ThreadPoolExecutor(max_workers=len(kinds)) as pool:
        futures = {
            kind: pool.submit(
                extract_descriptors, gray, kind, max_features)
            for kind in kinds
        }
        for kind, future in futures.items():
            try:
                results[kind] = future.result()
            except Exception:
                if kind == selected:
                    raise
                results[kind] = np.empty(
                    (0, descriptor_dim(kind)), dtype=np.float32)
    return results


def group_key(path, root):
    if not root:
        return os.path.basename(os.path.dirname(path))
    try:
        relative = os.path.relpath(path, root)
    except ValueError:
        return ""
    directory = os.path.dirname(relative)
    return directory.replace(os.sep, "/")


def group_size(groups, index):
    group = groups[index]
    return sum(1 for value in groups if value == group)


def evaluate_orders(orders, groups):
    """Return top-N accuracy and mAP for query rankings."""
    judged = passed = 0
    average_precisions = []
    for query, order in orders.items():
        if not 0 <= int(query) < len(groups):
            continue
        group = groups[int(query)]
        needed = sum(1 for value in groups if value == group) - 1
        if needed <= 0:
            continue
        judged += 1
        order = np.asarray(order).reshape(-1)
        found = sum(
            1 for index in order[:needed]
            if 0 <= int(index) < len(groups) and groups[int(index)] == group
        )
        if found == needed:
            passed += 1

        hits = 0
        average_precision = 0.0
        for rank, index in enumerate(order, start=1):
            if 0 <= int(index) < len(groups) and groups[int(index)] == group:
                hits += 1
                average_precision += hits / rank
        average_precisions.append(average_precision / needed)

    return {
        "judged": judged,
        "passed": passed,
        "accuracy": passed / judged if judged else None,
        "mAP": float(np.mean(average_precisions)) if average_precisions else None,
    }


def validate_assignments(words, count, k):
    words = np.asarray(words)
    if words.ndim != 1 or words.shape[0] != count:
        raise ValueError(
            f"quantize() returned shape {words.shape}; expected ({count},)")
    if count and (not np.issubdtype(words.dtype, np.integer)
                  or words.min() < 0 or words.max() >= k):
        raise ValueError(
            f"quantize() returned values outside [0, {k}) or a non-integer "
            "array")
    return words.astype(np.int32, copy=False)


def validate_histograms(histograms, idf, images, k):
    histograms = np.asarray(histograms, dtype=np.float32)
    if histograms.shape != (images, k):
        raise ValueError(
            "tf_idf_histograms() returned "
            f"{histograms.shape}; expected ({images}, {k})")
    if not np.all(np.isfinite(histograms)):
        raise ValueError("tf_idf_histograms() returned NaN or infinite values")
    idf = np.asarray(idf, dtype=np.float32).reshape(-1)
    if idf.shape != (k,):
        raise ValueError(
            f"tf_idf_histograms() returned idf shape {idf.shape}; "
            f"expected ({k},)")
    if not np.all(np.isfinite(idf)):
        raise ValueError("tf_idf_histograms() returned a non-finite idf")
    return histograms, idf


def validate_ranking(order, scores, images, query):
    order = np.asarray(order).reshape(-1)
    scores = np.asarray(scores, dtype=np.float32).reshape(-1)
    expected_entries = images - 1
    if order.shape != (expected_entries,):
        raise ValueError(
            f"rank_histograms() returned order shape {order.shape}; "
            f"expected ({expected_entries},)")
    if scores.shape != (expected_entries,):
        raise ValueError(
            f"rank_histograms() returned scores shape {scores.shape}; "
            f"expected ({expected_entries},)")
    if not np.all(np.isfinite(scores)):
        raise ValueError("rank_histograms() returned NaN or infinite scores")
    order = order.astype(np.int64, copy=False)
    expected = np.array(
        [index for index in range(images) if index != query], dtype=np.int64)
    if not np.array_equal(np.sort(order), expected):
        raise ValueError(
            "rank_histograms() must return every other image exactly once")
    return order, scores


def make_thumbnail(path, size):
    reader = QImageReader(path)
    reader.setAutoTransform(True)
    source_size = reader.size()
    if source_size.isValid():
        reader.setScaledSize(source_size.scaled(
            size, Qt.AspectRatioMode.KeepAspectRatio))
    image = reader.read()
    if image.isNull():
        return QPixmap(path).scaled(
            size, Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation)
    return QPixmap.fromImage(image.scaled(
        size, Qt.AspectRatioMode.KeepAspectRatio,
        Qt.TransformationMode.SmoothTransformation))


def count_pair_matches(des1, des2):
    if des1 is None or des2 is None or len(des1) < 2 or len(des2) < 2:
        return 0
    return len(MATCHERS["manual"](des1, des2, BASELINE_RATIO))


@dataclass
class Vocabulary:
    centers_by_k: dict[int, np.ndarray]
    k_values: list[int]
    descriptor: str
    nfeatures: int
    sample_cap: int
    seed: int
    build_folder: str
    build_images: list[str]
    kmeans_seconds: dict[int, float] = field(default_factory=dict)
    extract_seconds: float = 0.0
    total_seconds: float = 0.0
    output_path: str = ""
    total_descriptors: int = 0
    sampled_descriptors: int = 0
    skipped: list[list] = field(default_factory=list)
    empty_images: int = 0
    save_error: str = ""


def save_vocabulary(vocabulary, path):
    metadata = {
        "k_values": vocabulary.k_values,
        "descriptor": vocabulary.descriptor,
        "nfeatures": vocabulary.nfeatures,
        "sample_cap": vocabulary.sample_cap,
        "seed": vocabulary.seed,
        "build_folder": vocabulary.build_folder,
        "build_images": vocabulary.build_images,
        "kmeans_seconds": {
            str(k): float(value)
            for k, value in vocabulary.kmeans_seconds.items()
        },
        "extract_seconds": vocabulary.extract_seconds,
        "total_seconds": vocabulary.total_seconds,
        "total_descriptors": vocabulary.total_descriptors,
        "sampled_descriptors": vocabulary.sampled_descriptors,
        "skipped": vocabulary.skipped,
        "empty_images": vocabulary.empty_images,
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    temporary = f"{path}.tmp.npz"
    arrays = {
        f"centers_{k}": np.asarray(center, dtype=np.float32)
        for k, center in vocabulary.centers_by_k.items()
    }
    with open(temporary, "wb") as handle:
        np.savez_compressed(
            handle, metadata=np.asarray(json.dumps(metadata)), **arrays)
    os.replace(temporary, path)


def load_vocabulary(path):
    with np.load(path, allow_pickle=False) as data:
        metadata = json.loads(str(data["metadata"].item()))
        k_values = [int(k) for k in metadata["k_values"]]
        descriptor = str(metadata["descriptor"])
        if descriptor not in ("sift", "orb"):
            raise ValueError(
                f"vocabulary has unknown descriptor {descriptor!r}")
        expected = descriptor_dim(descriptor)
        centers = {}
        for k in k_values:
            if f"centers_{k}" not in data:
                raise ValueError(f"vocabulary file has no centres for K={k}")
            center = np.asarray(data[f"centers_{k}"], dtype=np.float32)
            if center.shape != (k, expected):
                raise ValueError(
                    f"centres for K={k} have shape {center.shape}; "
                    f"expected {(k, expected)} for {descriptor.upper()}")
            if not np.all(np.isfinite(center)):
                raise ValueError(f"centres for K={k} contain NaN or infinities")
            centers[k] = center
    return Vocabulary(
        centers_by_k=centers,
        k_values=k_values,
        descriptor=descriptor,
        nfeatures=int(metadata.get("nfeatures", 0)),
        sample_cap=int(metadata.get("sample_cap", 0)),
        seed=int(metadata.get("seed", 0)),
        build_folder=str(metadata.get("build_folder", "")),
        build_images=[str(path) for path in metadata.get("build_images", [])],
        kmeans_seconds={
            int(k): float(value)
            for k, value in metadata.get("kmeans_seconds", {}).items()
        },
        extract_seconds=float(metadata.get("extract_seconds", 0.0)),
        total_seconds=float(metadata.get("total_seconds", 0.0)),
        output_path=path,
        total_descriptors=int(metadata.get("total_descriptors", 0)),
        sampled_descriptors=int(metadata.get("sampled_descriptors", 0)),
        empty_images=int(metadata.get("empty_images", 0)),
        skipped=[
            list(item) for item in metadata.get("skipped", [])
        ],
    )


class BowBuildWorker(QtCore.QThread):
    progress = QtCore.pyqtSignal(int, int, str)
    done = QtCore.pyqtSignal(object)
    failed = QtCore.pyqtSignal(str)
    cancelled = QtCore.pyqtSignal()

    def __init__(self, build_folder, recursive, descriptor, nfeatures,
                 k_values, sample_cap, seed, output_path, parent=None):
        super().__init__(parent)
        self.build_folder = build_folder
        self.recursive = recursive
        self.descriptor = descriptor
        self.nfeatures = int(nfeatures)
        self.k_values = list(k_values)
        self.sample_cap = int(sample_cap)
        self.seed = int(seed)
        self.output_path = output_path
        self._stop = False

    def request_stop(self):
        self._stop = True

    def run(self):
        try:
            paths = list_image_files(self.build_folder, recursive=self.recursive)
            if not paths:
                raise RuntimeError(
                    "the Build folder has no image files; choose another "
                    "folder or enable subfolders")
            total_units = len(paths) + len(self.k_values)
            rng = np.random.default_rng(self.seed)
            per_image_cap = max(1, self.sample_cap // max(1, len(paths)))
            pieces = []
            total_descriptors = 0
            empty_images = 0

            started = time.perf_counter()
            for index, path in enumerate(paths):
                if self._stop:
                    self.cancelled.emit()
                    return
                self.progress.emit(
                    index, total_units,
                    f"Extracting descriptors: {os.path.basename(path)}")
                gray = read_gray(path)
                if gray is None:
                    empty_images += 1
                    continue
                descriptors = extract_descriptors_parallel(
                    gray, self.nfeatures, self.descriptor)[self.descriptor]
                total_descriptors += len(descriptors)
                if len(descriptors) > per_image_cap:
                    choice = rng.choice(
                        len(descriptors), size=per_image_cap, replace=False)
                    descriptors = descriptors[choice]
                if len(descriptors):
                    pieces.append(descriptors)
            extract_seconds = time.perf_counter() - started

            if not pieces:
                raise RuntimeError(
                    "no descriptors were found in the Build folder; try "
                    "another folder or a different descriptor")

            sample = np.vstack(pieces).astype(np.float32, copy=False)
            if len(sample) > self.sample_cap:
                choice = rng.choice(
                    len(sample), size=self.sample_cap, replace=False)
                sample = sample[choice]
            sample = np.ascontiguousarray(sample, dtype=np.float32)

            centers_by_k = {}
            kmeans_seconds = {}
            skipped = []
            valid_k = []
            for k in self.k_values:
                if k > len(sample):
                    skipped.append([
                        int(k),
                        f"only {len(sample)} sampled descriptors",
                    ])
                else:
                    valid_k.append(k)

            for index, k in enumerate(valid_k):
                if self._stop:
                    self.cancelled.emit()
                    return
                self.progress.emit(
                    len(paths) + index, total_units,
                    f"k-means clustering: K={k}")
                k_started = time.perf_counter()
                centers = algorithms.kmeans(sample, k, seed=self.seed)
                kmeans_seconds[k] = time.perf_counter() - k_started
                centers = np.asarray(centers, dtype=np.float32)
                if centers.shape != (k, sample.shape[1]):
                    raise ValueError(
                        "kmeans() returned shape "
                        f"{centers.shape}; expected {(k, sample.shape[1])}")
                if not np.all(np.isfinite(centers)):
                    raise ValueError(
                        "kmeans() returned NaN or infinite centres")
                centers_by_k[k] = np.ascontiguousarray(centers)

            if not centers_by_k:
                raise RuntimeError(
                    "no vocabulary size fits the available descriptors; "
                    "lower the sizes or add images")

            vocabulary = Vocabulary(
                centers_by_k=centers_by_k,
                k_values=sorted(centers_by_k),
                descriptor=self.descriptor,
                nfeatures=self.nfeatures,
                sample_cap=self.sample_cap,
                seed=self.seed,
                build_folder=self.build_folder,
                build_images=paths,
                kmeans_seconds=kmeans_seconds,
                extract_seconds=extract_seconds,
                total_seconds=time.perf_counter() - started,
                total_descriptors=total_descriptors,
                sampled_descriptors=len(sample),
                skipped=skipped,
                empty_images=empty_images,
            )

            if self.output_path:
                try:
                    save_vocabulary(vocabulary, self.output_path)
                    vocabulary.output_path = self.output_path
                except OSError as exc:
                    vocabulary.save_error = f"could not save vocabulary: {exc}"

            self.progress.emit(total_units, total_units, "Vocabulary ready")
            self.done.emit(vocabulary)
        except NotImplementedError as exc:
            self.failed.emit(str(exc))
        except Exception as exc:
            self.failed.emit(f"{exc}\n{traceback.format_exc(limit=3)}")


class BowRunWorker(QtCore.QThread):
    progress = QtCore.pyqtSignal(int, int, str)
    done = QtCore.pyqtSignal(object)
    failed = QtCore.pyqtSignal(str)
    cancelled = QtCore.pyqtSignal()

    def __init__(self, match_folder, recursive, vocabulary, baseline_enabled,
                 baseline_images, workers, parent=None):
        super().__init__(parent)
        self.match_folder = match_folder
        self.recursive = recursive
        self.vocabulary = vocabulary
        self.baseline_enabled = bool(baseline_enabled)
        self.baseline_images = int(baseline_images)
        self.workers = max(1, int(workers))
        self._stop = False

    def request_stop(self):
        self._stop = True

    def run(self):
        try:
            paths = list_image_files(
                self.match_folder, recursive=self.recursive)
            if len(paths) < 2:
                raise RuntimeError(
                    f"the Match folder has {len(paths)} image(s); at least "
                    "two are needed")
            groups = [
                group_key(path, self.match_folder) for path in paths
            ]
            warnings = []
            if len(set(groups)) < 2:
                warnings.append(
                    "the Match folder has no subfolders: interactive ranking "
                    "works, but retrieval accuracy has no ground truth")
            build_images = {
                os.path.abspath(path)
                for path in self.vocabulary.build_images
            }
            overlap = sum(
                1 for path in paths
                if os.path.abspath(path) in build_images)
            if overlap:
                warnings.append(
                    f"{overlap} Match image(s) are also in the Build folder; "
                    "the vocabulary has already seen them")

            k_values = list(self.vocabulary.k_values)
            descriptor = self.vocabulary.descriptor
            expected_dim = descriptor_dim(descriptor)
            for k, centers in self.vocabulary.centers_by_k.items():
                if centers.shape[1] != expected_dim:
                    raise ValueError(
                        f"vocabulary K={k} has {centers.shape[1]}-D centres, "
                        f"but {descriptor.upper()} descriptors are "
                        f"{expected_dim}-D")

            subset = []
            if self.baseline_enabled:
                size = (len(paths) if self.baseline_images <= 0
                        else min(len(paths), self.baseline_images))
                subset = list(range(size))
                if len(subset) < 2:
                    warnings.append(
                        "the Part 2 baseline needs at least two images; "
                        "it was skipped")
                    subset = []

            pair_count = len(subset) * (len(subset) - 1) // 2
            total_units = len(paths) + 2 * len(k_values)
            if subset:
                total_units += len(subset) + pair_count

            assignments_by_k = {k: [] for k in k_values}
            quantize_seconds = {k: 0.0 for k in k_values}
            descriptor_counts = []
            empty_images = 0
            extract_seconds = 0.0
            progress_value = 0
            started = time.perf_counter()

            for index, path in enumerate(paths):
                if self._stop:
                    self.cancelled.emit()
                    return
                self.progress.emit(
                    progress_value, total_units,
                    f"Extracting descriptors: {os.path.basename(path)}")
                extract_started = time.perf_counter()
                gray = read_gray(path)
                descriptors = (
                    np.empty((0, expected_dim), dtype=np.float32)
                    if gray is None
                    else extract_descriptors_parallel(
                        gray, self.vocabulary.nfeatures, descriptor)[descriptor]
                )
                extract_seconds += time.perf_counter() - extract_started
                descriptor_counts.append(len(descriptors))
                if len(descriptors) == 0:
                    empty_images += 1
                for k in k_values:
                    if len(descriptors) == 0:
                        assignments_by_k[k].append(
                            np.empty(0, dtype=np.int32))
                        continue
                    quantize_started = time.perf_counter()
                    words = algorithms.quantize(
                        descriptors, self.vocabulary.centers_by_k[k])
                    quantize_seconds[k] += time.perf_counter() - quantize_started
                    assignments_by_k[k].append(
                        validate_assignments(words, len(descriptors), k))
                progress_value += 1

            describe_seconds = extract_seconds
            if not any(descriptor_counts):
                raise RuntimeError(
                    "no descriptors were found in the Match folder; try "
                    "another folder or a different descriptor")

            histograms_by_k = {}
            idf_by_k = {}
            orders_by_k = {}
            scores_by_k = {}
            metrics_by_k = {}

            for k in k_values:
                if self._stop:
                    self.cancelled.emit()
                    return
                self.progress.emit(
                    progress_value, total_units,
                    f"Building tf-idf histograms: K={k}")
                encode_started = time.perf_counter()
                histograms, idf = algorithms.tf_idf_histograms(
                    assignments_by_k[k], k)
                histograms, idf = validate_histograms(
                    histograms, idf, len(paths), k)
                tfidf_seconds = time.perf_counter() - encode_started
                encode_seconds = quantize_seconds[k] + tfidf_seconds
                progress_value += 1

                self.progress.emit(
                    progress_value, total_units,
                    f"Ranking queries: K={k}")
                rank_started = time.perf_counter()
                orders = {}
                scores = {}
                for query in range(len(paths)):
                    if not np.any(histograms[query]):
                        continue
                    order, query_scores = algorithms.rank_histograms(
                        histograms, query)
                    order, query_scores = validate_ranking(
                        order, query_scores, len(paths), query)
                    orders[query] = order
                    scores[query] = query_scores
                rank_seconds = time.perf_counter() - rank_started
                progress_value += 1

                metrics = evaluate_orders(orders, groups)
                if len(set(groups)) < 2:
                    metrics["judged"] = 0
                    metrics["accuracy"] = None
                    metrics["mAP"] = None
                metrics["encode_seconds"] = encode_seconds
                metrics["tfidf_seconds"] = tfidf_seconds
                metrics["quantize_seconds"] = quantize_seconds[k]
                metrics["rank_seconds"] = rank_seconds
                metrics["queries"] = len(orders)
                if len(orders) == 0:
                    warnings.append(
                        f"K={k}: every tf-idf histogram is zero, so no query "
                        "could be ranked (check the tf-idf formula)")
                histograms_by_k[k] = histograms
                idf_by_k[k] = idf
                orders_by_k[k] = orders
                scores_by_k[k] = scores
                metrics_by_k[k] = metrics

            if not metrics_by_k:
                raise RuntimeError("no vocabulary size produced histograms")

            baseline = None
            if subset and not self._stop:
                baseline, progress_value = self._run_baseline(
                    paths, groups, subset, total_units, progress_value,
                    histograms_by_k, metrics_by_k)
            elif subset and self._stop:
                self.cancelled.emit()
                return

            if self._stop:
                self.cancelled.emit()
                return

            result = {
                "paths": paths,
                "groups": groups,
                "descriptor": descriptor,
                "k_values": k_values,
                "histograms_by_k": histograms_by_k,
                "idf_by_k": idf_by_k,
                "orders_by_k": orders_by_k,
                "scores_by_k": scores_by_k,
                "metrics_by_k": metrics_by_k,
                "descriptor_counts": descriptor_counts,
                "describe_seconds": describe_seconds,
                "total_seconds": time.perf_counter() - started,
                "baseline": baseline,
                "warnings": warnings,
                "baseline_enabled": self.baseline_enabled,
                "baseline_images": self.baseline_images,
                "empty_images": empty_images,
                "settings": {
                    "match_folder": self.match_folder,
                    "recursive": self.recursive,
                    "baseline_workers": self.workers,
                },
            }
            self.progress.emit(total_units, total_units, "Retrieval ready")
            self.done.emit(result)
        except NotImplementedError as exc:
            self.failed.emit(str(exc))
        except Exception as exc:
            self.failed.emit(f"{exc}\n{traceback.format_exc(limit=3)}")

    def _run_baseline(self, paths, groups, subset, total_units,
                      progress_value, histograms_by_k, metrics_by_k):
        subset_paths = [paths[index] for index in subset]
        subset_groups = [groups[index] for index in subset]
        orb = OrbPipeline(
            nfeatures=BASELINE_NFEATURES,
            scale_factor=BASELINE_SCALE,
            nlevels=BASELINE_LEVELS,
        )
        descriptors = []
        started = time.perf_counter()
        for local, path in enumerate(subset_paths):
            if self._stop:
                return None, progress_value
            self.progress.emit(
                progress_value, total_units,
                f"Part 2 ORB descriptors: "
                f"{os.path.basename(path)}")
            gray = read_gray(path)
            if gray is None:
                descriptors.append(None)
            else:
                descriptors.append(orb.run(gray).descriptors)
            progress_value += 1
        describe_seconds = time.perf_counter() - started

        pair_counts = {}
        started = time.perf_counter()
        pairs = [
            (first, second)
            for first in range(len(subset_paths) - 1)
            for second in range(first + 1, len(subset_paths))
        ]
        if self.workers <= 1:
            for finished, (first, second) in enumerate(pairs, start=1):
                if self._stop:
                    return None, progress_value
                pair_counts[(first, second)] = count_pair_matches(
                    descriptors[first], descriptors[second])
                if finished % 16 == 0 or finished == len(pairs):
                    progress_value += 16 if finished % 16 == 0 else finished % 16
                    self.progress.emit(
                        min(progress_value, total_units - 1), total_units,
                        "Part 2 matching pairs")
        else:
            with ThreadPoolExecutor(max_workers=self.workers) as pool:
                futures = {
                    pool.submit(
                        count_pair_matches,
                        descriptors[first], descriptors[second]
                    ): (first, second)
                    for first, second in pairs
                }
                finished = 0
                for future in as_completed(futures):
                    if self._stop:
                        pool.shutdown(wait=False, cancel_futures=True)
                        return None, progress_value
                    first, second = futures[future]
                    pair_counts[(first, second)] = future.result()
                    finished += 1
                    if finished % 16 == 0 or finished == len(pairs):
                        progress_value += (
                            16 if finished % 16 == 0 else finished % 16)
                        self.progress.emit(
                            min(progress_value, total_units - 1),
                            total_units, "Part 2 matching pairs")
        match_seconds = time.perf_counter() - started

        local_orders = {}
        for local, path in enumerate(subset_paths):
            rows = []
            for other in range(len(subset_paths)):
                if other == local:
                    continue
                key = (min(local, other), max(local, other))
                rows.append((other, pair_counts.get(key, 0)))
            rows.sort(key=lambda row: (
                -row[1],
                display_name(subset_paths[row[0]], self.match_folder).lower()))
            local_orders[local] = np.array(
                [row[0] for row in rows], dtype=np.int64)

        baseline_metrics = evaluate_orders(local_orders, subset_groups)
        if len(set(subset_groups)) < 2:
            baseline_metrics["judged"] = 0
            baseline_metrics["accuracy"] = None
            baseline_metrics["mAP"] = None
        best_k = max(
            metrics_by_k,
            key=lambda k: (
                -1.0 if metrics_by_k[k]["mAP"] is None
                else metrics_by_k[k]["mAP"],
                -1.0 if metrics_by_k[k]["accuracy"] is None
                else metrics_by_k[k]["accuracy"],
            ),
        )

        subset_metrics = None
        subset_rank_ms = None
        subset_k = None
        if best_k is not None:
            subset_k = best_k
            histograms = histograms_by_k[best_k][subset]
            subset_orders = {}
            rank_started = time.perf_counter()
            try:
                for local in range(len(subset)):
                    if not np.any(histograms[local]):
                        continue
                    order, query_scores = algorithms.rank_histograms(
                        histograms, local)
                    order, _scores = validate_ranking(
                        order, query_scores, len(subset), local)
                    subset_orders[local] = order
                subset_rank_seconds = time.perf_counter() - rank_started
                subset_metrics = evaluate_orders(
                    subset_orders, subset_groups)
                if len(set(subset_groups)) < 2:
                    subset_metrics["judged"] = 0
                    subset_metrics["accuracy"] = None
                    subset_metrics["mAP"] = None
                subset_metrics["queries"] = len(subset_orders)
                subset_rank_ms = (
                    1000.0 * subset_rank_seconds / len(subset_orders)
                    if subset_orders else None)
            except Exception as exc:
                subset_metrics = {"error": str(exc)}
                subset_rank_ms = None

        pair_counts_global = {
            (subset[first], subset[second]): count
            for (first, second), count in pair_counts.items()
        }
        return {
            "subset": subset,
            "paths": subset_paths,
            "groups": subset_groups,
            "pair_counts": pair_counts,
            "pair_counts_global": pair_counts_global,
            "orders": local_orders,
            "metrics": baseline_metrics,
            "describe_seconds": describe_seconds,
            "match_seconds": match_seconds,
            "total_seconds": describe_seconds + match_seconds,
            "nfeatures": BASELINE_NFEATURES,
            "ratio": BASELINE_RATIO,
            "subset_metrics": subset_metrics,
            "subset_rank_ms": subset_rank_ms,
            "subset_k": subset_k,
            "workers": self.workers,
        }, progress_value


class MetricChart(QWidget):
    ACCURACY_COLOR = "#1f77b4"
    MAP_COLOR = "#d62728"
    BASELINE_COLOR = "#2ca02c"

    def __init__(self, parent=None):
        super().__init__(parent)
        self._k_values = []
        self._accuracy = []
        self._mAP = []
        self._baseline = None
        self._baseline_label = ""
        self.setMinimumHeight(260)
        self.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Expanding,
            QtWidgets.QSizePolicy.Policy.Expanding)

    def set_data(self, k_values, accuracy, mAP, baseline=None,
                 baseline_label=""):
        self._k_values = list(k_values)
        self._accuracy = list(accuracy)
        self._mAP = list(mAP)
        self._baseline = baseline
        self._baseline_label = baseline_label
        self.update()

    def _y(self, plot, value):
        return plot.bottom() - float(value) * plot.height()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(self.rect(), self.palette().base())
        text_color = self.palette().text().color()

        if not self._k_values:
            painter.setPen(QPen(self.palette().mid().color(), 1))
            painter.drawText(
                self.rect(), Qt.AlignmentFlag.AlignCenter,
                "Run retrieval to see performance vs vocabulary size")
            return

        left, top, right, bottom = 58, 30, 22, 46
        plot = QRectF(
            left, top,
            max(1, self.width() - left - right),
            max(1, self.height() - top - bottom))

        painter.setPen(QPen(self.palette().mid().color(), 1))
        for step in (0.0, 0.25, 0.5, 0.75, 1.0):
            y = self._y(plot, step)
            painter.drawLine(
                QPointF(plot.left(), y), QPointF(plot.right(), y))
            painter.setPen(QPen(text_color, 1))
            painter.drawText(
                QRectF(0, y - 9, left - 10, 18),
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                f"{step:.2f}")
            painter.setPen(QPen(self.palette().mid().color(), 1))

        count = len(self._k_values)
        if count == 1:
            xs = [plot.center().x()]
        else:
            xs = [
                plot.left() + plot.width() * index / (count - 1)
                for index in range(count)
            ]
        painter.setPen(QPen(text_color, 1))
        for x, k in zip(xs, self._k_values):
            painter.drawText(
                QRectF(x - 28, plot.bottom() + 8, 56, 18),
                Qt.AlignmentFlag.AlignCenter, str(k))
        painter.drawText(
            QRectF(plot.left(), self.height() - 20, plot.width(), 18),
            Qt.AlignmentFlag.AlignCenter, "Vocabulary size K")

        def draw_series(values, color, label):
            pen = QPen(QColor(color), 2)
            painter.setPen(pen)
            painter.setBrush(QBrush(QColor(color)))
            points = []
            for x, value in zip(xs, values):
                if value is None:
                    points.append(None)
                else:
                    points.append(QPointF(x, self._y(plot, value)))
            for first, second in zip(points, points[1:]):
                if first is not None and second is not None:
                    painter.drawLine(first, second)
            for point in points:
                if point is not None:
                    painter.drawEllipse(point, 3.2, 3.2)
            return label

        painter.setBrush(Qt.BrushStyle.NoBrush)
        draw_series(self._accuracy, self.ACCURACY_COLOR, "top-N")
        draw_series(self._mAP, self.MAP_COLOR, "mAP")

        if self._baseline is not None:
            pen = QPen(QColor(self.BASELINE_COLOR), 1.6)
            pen.setStyle(Qt.PenStyle.DashLine)
            painter.setPen(pen)
            y = self._y(plot, float(self._baseline))
            painter.drawLine(
                QPointF(plot.left(), y), QPointF(plot.right(), y))

        painter.setPen(QPen(text_color, 1))
        legend_x = plot.left()
        legend_y = 8
        for color, label in (
                (self.ACCURACY_COLOR, "top-N accuracy"),
                (self.MAP_COLOR, "mAP")):
            painter.setBrush(QBrush(QColor(color)))
            painter.setPen(QPen(QColor(color), 1))
            painter.drawRect(QRectF(legend_x, legend_y + 4, 10, 10))
            painter.setPen(QPen(text_color, 1))
            painter.drawText(
                QRectF(legend_x + 14, legend_y, 105, 18),
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                label)
            legend_x += 125
        if self._baseline is not None:
            painter.setPen(QPen(QColor(self.BASELINE_COLOR), 1.6,
                                Qt.PenStyle.DashLine))
            painter.drawLine(
                QPointF(legend_x, legend_y + 9),
                QPointF(legend_x + 18, legend_y + 9))
            painter.setPen(QPen(text_color, 1))
            painter.drawText(
                QRectF(legend_x + 24, legend_y, 180, 18),
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                self._baseline_label or "Part 2 baseline")


class Part3Page(QWidget):
    COLUMNS = [
        "Method", "K", "Build (s)", "Encode (s)", "Query (ms)",
        "top-N", "mAP",
    ]

    def __init__(self, parent=None):
        super().__init__(parent)
        self.label_width = 115
        self.thumb_size = QSize(160, 120)
        self.build_worker = None
        self.run_worker = None
        self.vocabulary = None
        self.result = None
        self.thumbs = {}
        self.query_index = None
        self.last_error = ""
        self.selected_k = None
        self._optional_message = ""
        self.setMinimumWidth(1000)

        self.create_widgets()
        self.configure_widgets()
        self.layout_widgets()
        self.connect_signals()
        self.on_startup()

        app = QtWidgets.QApplication.instance()
        if app is not None:
            app.aboutToQuit.connect(self._stop_workers)

    def create_widgets(self):
        self.build_group = QGroupBox("1. Build vocabulary", self)
        self.build_folder_label = QLabel("Build folder", self)
        self.build_folder_edit = QLineEdit(self)
        self.build_browse_btn = QToolButton(self)
        self.build_subfolders_check = QCheckBox("Include subfolders", self)
        self.descriptor_label = QLabel("Descriptor", self)
        self.descriptor_combo = QComboBox(self)
        self.max_features_label = QLabel("Max features/image", self)
        self.max_features_spin = QSpinBox(self)
        self.k_values_label = QLabel("Vocabulary size", self)
        self.k_spin = QSpinBox(self)
        self.sample_cap_label = QLabel("k-means sample cap", self)
        self.sample_cap_spin = QSpinBox(self)
        self.seed_label = QLabel("Seed", self)
        self.seed_spin = QSpinBox(self)
        self.vocab_path_label = QLabel("Vocabulary file", self)
        self.vocab_path_edit = QLineEdit(self)
        self.vocab_browse_btn = QToolButton(self)
        self.build_btn = QPushButton("Build", self)

        self.run_group = QGroupBox("2. Run retrieval", self)
        self.match_folder_label = QLabel("Match folder", self)
        self.match_folder_edit = QLineEdit(self)
        self.match_browse_btn = QToolButton(self)
        self.match_subfolders_check = QCheckBox("Include subfolders", self)
        self.k_label = QLabel("Vocabulary size", self)
        self.k_combo = QComboBox(self)
        self.baseline_check = QCheckBox(
            "Compare with Part 2 (ORB + ratio)", self)
        self.baseline_images_label = QLabel("Baseline images", self)
        self.baseline_images_spin = QSpinBox(self)
        self.workers_label = QLabel("Workers", self)
        self.workers_spin = QSpinBox(self)
        self.run_btn = QPushButton("Run", self)
        self.stop_btn = QPushButton("Stop", self)

        self.progress = QtWidgets.QProgressBar(self)
        self.status_label = QLabel(
            "Choose a Build folder and press Build, then a Match folder and "
            "press Run. The algorithms are yours: open part3_algorithms.py.",
            self)
        self.status_label.setWordWrap(True)
        self.status_label.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse)

        self.ranking_page = QWidget(self)
        self.images_list = QListWidget(self.ranking_page)
        self.images_caption = QLabel(
            "Match folder images", self.ranking_page)
        self.query_label = ScaledPixmapLabel(self.ranking_page)
        self.query_caption = QLabel("No query selected", self.ranking_page)
        self.ranked_list = QListWidget(self.ranking_page)
        self.ranking_status = QLabel(
            "Run retrieval, then click an image on the left.",
            self.ranking_page)
        self.ranking_status.setWordWrap(True)
        self.inverted_check = QCheckBox("Use inverted file (optional)", self)
        self.rerank_check = QCheckBox("Re-rank top results by matches", self)
        self.rerank_label = QLabel("top", self)
        self.rerank_spin = QSpinBox(self)

        self.performance_page = QWidget(self)
        self.table = QTableWidget(self.performance_page)
        self.chart = MetricChart(self.performance_page)
        self.performance_summary = QLabel(
            "Run retrieval to fill the performance table.",
            self.performance_page)
        self.performance_summary.setWordWrap(True)
        self.export_btn = QPushButton("Export CSV", self.performance_page)

        self.info_page = QWidget(self)
        self.info_label = QLabel("No results yet.", self.info_page)
        self.info_label.setWordWrap(True)
        self.info_label.setTextFormat(Qt.TextFormat.RichText)
        self.info_label.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse)
        self.open_algorithms_btn = QPushButton(
            "Open part3_algorithms.py", self.info_page)

        self.tabs = QtWidgets.QTabWidget(self)
        self.tabs.addTab(self.ranking_page, "Ranking")
        self.tabs.addTab(self.performance_page, "Performance")
        self.tabs.addTab(self.info_page, "Info")
        self.map_page = DescriptorMapWidget(self._map_source, self)
        self.tabs.addTab(self.map_page, "Descriptor map")

    def configure_widgets(self):
        for button in (self.build_browse_btn, self.match_browse_btn,
                       self.vocab_browse_btn):
            button.setIcon(self.style().standardIcon(
                QtWidgets.QStyle.StandardPixmap.SP_DirOpenIcon))
        self.build_browse_btn.setToolTip("Browse for the Build folder")
        self.match_browse_btn.setToolTip("Browse for the Match folder")
        self.vocab_browse_btn.setToolTip("Choose where to save the vocabulary")
        self.build_folder_edit.setPlaceholderText(
            "Folder used to train the visual vocabulary")
        self.match_folder_edit.setPlaceholderText(
            "Folder whose images are indexed and ranked")

        self.build_subfolders_check.setChecked(True)
        self.match_subfolders_check.setChecked(True)
        self.build_subfolders_check.setToolTip(
            "Include images in nested folders, e.g. one folder per HPatches "
            "scene.")
        self.match_subfolders_check.setToolTip(
            "Include images in nested folders; each subfolder is treated as "
            "one scene for the accuracy.")

        if sift_available():
            self.descriptor_combo.addItem("SIFT (128-D)", "sift")
        self.descriptor_combo.addItem("ORB (32-D, float k-means)", "orb")
        self.descriptor_combo.setToolTip(
            "SIFT is the textbook choice for a visual vocabulary. ORB "
            "matches Part 2, but its binary descriptors are clustered as "
            "float32 Euclidean vectors.")

        self.max_features_spin.setRange(10, 20000)
        self.max_features_spin.setSingleStep(50)
        self.max_features_spin.setValue(DEFAULT_MAX_FEATURES)
        self.max_features_spin.setToolTip(
            "OpenCV keeps the strongest features when there are more than "
            "this many.")

        self.k_spin.setRange(1, MAX_VOCAB_SIZE)
        self.k_spin.setValue(DEFAULT_VOCAB_SIZE)
        self.k_spin.setToolTip(
            "Number of visual words (k-means clusters). One value per build; "
            "change it and press Build again to compare sizes.")

        self.sample_cap_spin.setRange(1000, 1_000_000)
        self.sample_cap_spin.setSingleStep(10_000)
        self.sample_cap_spin.setValue(DEFAULT_SAMPLE_CAP)
        self.sample_cap_spin.setToolTip(
            "Maximum number of descriptors passed to k-means. More is slower "
            "but usually a little more stable.")

        self.seed_spin.setRange(0, 2_000_000_000)
        self.seed_spin.setValue(0)
        self.seed_spin.setToolTip("Seed for reproducible k-means runs.")

        self.vocab_path_edit.setText(DEFAULT_VOCAB_PATH)
        self.vocab_path_edit.setToolTip(
            "Build writes the vocabulary here; Run reuses it after a restart.")

        self.k_combo.setMinimumWidth(90)
        self.k_combo.setToolTip(
            "Vocabulary size used for the interactive ranking.")
        self.k_combo.setEnabled(False)

        self.baseline_check.setChecked(True)
        self.baseline_check.setToolTip(
            "Run Part 2's ORB + manual ratio matcher on the same Match "
            "folder and compare accuracy and time.")
        self.baseline_images_spin.setRange(0, 10000)
        self.baseline_images_spin.setValue(DEFAULT_BASELINE_IMAGES)
        self.baseline_images_spin.setSpecialValueText("all")
        self.baseline_images_spin.setToolTip(
            "Part 2 is O(N^2) with a Python matcher; cap the subset used for "
            "the comparison. 0 means all images. The BoVW row for the "
            "comparison uses the same subset.")
        self.workers_spin.setRange(1, 32)
        self.workers_spin.setValue(DEFAULT_BASELINE_WORKERS)
        self.workers_spin.setToolTip(
            "Threads used only for Part 2's pairwise matching. 1 keeps the "
            "comparison single-threaded and fair.")
        self.baseline_check.toggled.connect(self._update_baseline_controls)
        self._update_baseline_controls()

        self.build_btn.setToolTip("Train the vocabulary and save it")
        self.run_btn.setToolTip("Index the Match folder and rank queries")
        self.stop_btn.setToolTip("Stop the running worker")
        self.stop_btn.setEnabled(False)
        self.progress.setVisible(False)
        self.progress.setTextVisible(True)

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
            "Click an image to rank every other Match image against it.")

        self.query_label.setFixedSize(180, 135)
        self.query_label.setStyleSheet(
            "color: gray; border: 1px solid palette(mid);")
        self.query_label.setText("Query")
        self.query_caption.setWordWrap(True)
        self.ranked_list.setIconSize(QtCore.QSize(96, 72))
        self.ranked_list.setUniformItemSizes(True)
        self.ranked_list.setSpacing(2)
        self.ranked_list.setToolTip(
            "Ranked images; green is the same scene folder as the query.")
        self.ranking_status.setTextFormat(Qt.TextFormat.RichText)

        self.inverted_check.setToolTip(
            "Use your optional inverted_file_search() instead of the full "
            "scan on the Ranking tab.")
        self.rerank_check.setToolTip(
            "Use your optional rerank_by_matches() on the top BoVW results. "
            "Requires the Part 2 baseline subset.")
        self.rerank_spin.setRange(1, 100)
        self.rerank_spin.setValue(10)
        self.rerank_spin.setToolTip("How many BoVW candidates to re-rank.")

        self.table.setColumnCount(len(self.COLUMNS))
        self.table.setHorizontalHeaderLabels(self.COLUMNS)
        self.table.horizontalHeader().setSectionResizeMode(
            QtWidgets.QHeaderView.ResizeMode.Stretch)
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(
            QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(
            QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setAlternatingRowColors(True)

        self.export_btn.setToolTip(
            "Write the visible performance table to a CSV file.")
        self.export_btn.setEnabled(False)

        self.info_label.setAlignment(
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        self.info_label.setMargin(8)
        self.open_algorithms_btn.setToolTip(
            "Open the file where the Part 3 algorithms are implemented.")

    def _row(self, label, widget):
        label.setMinimumWidth(self.label_width)
        label.setAlignment(
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        row = QHBoxLayout()
        row.addWidget(label)
        row.addWidget(widget, 1)
        return row

    def _folder_row(self, label, edit, button):
        label.setMinimumWidth(self.label_width)
        label.setAlignment(
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        row = QHBoxLayout()
        row.addWidget(label)
        row.addWidget(edit, 1)
        row.addWidget(button)
        return row

    def layout_widgets(self):
        outer = QVBoxLayout(self)
        outer.setContentsMargins(12, 12, 12, 12)

        build_layout = QVBoxLayout()
        build_layout.addLayout(self._folder_row(
            self.build_folder_label, self.build_folder_edit,
            self.build_browse_btn))
        build_layout.addWidget(self.build_subfolders_check)
        build_layout.addLayout(self._row(
            self.descriptor_label, self.descriptor_combo))
        build_layout.addLayout(self._row(
            self.max_features_label, self.max_features_spin))
        build_layout.addLayout(self._row(
            self.k_values_label, self.k_spin))
        build_layout.addLayout(self._row(
            self.sample_cap_label, self.sample_cap_spin))
        build_layout.addLayout(self._row(self.seed_label, self.seed_spin))
        build_layout.addLayout(self._folder_row(
            self.vocab_path_label, self.vocab_path_edit,
            self.vocab_browse_btn))
        build_row = QHBoxLayout()
        build_row.addStretch(1)
        build_row.addWidget(self.build_btn)
        build_layout.addLayout(build_row)
        self.build_group.setLayout(build_layout)

        run_layout = QVBoxLayout()
        run_layout.addLayout(self._folder_row(
            self.match_folder_label, self.match_folder_edit,
            self.match_browse_btn))
        run_layout.addWidget(self.match_subfolders_check)
        run_layout.addLayout(self._row(self.k_label, self.k_combo))
        run_layout.addWidget(self.baseline_check)
        baseline_row = QHBoxLayout()
        self.baseline_images_label.setMinimumWidth(0)
        baseline_row.addWidget(self.baseline_images_label)
        baseline_row.addWidget(self.baseline_images_spin, 1)
        baseline_row.addSpacing(10)
        baseline_row.addWidget(self.workers_label)
        baseline_row.addWidget(self.workers_spin)
        run_layout.addLayout(baseline_row)
        run_row = QHBoxLayout()
        run_row.addStretch(1)
        run_row.addWidget(self.stop_btn)
        run_row.addWidget(self.run_btn)
        run_layout.addLayout(run_row)
        run_layout.addStretch(1)
        self.run_group.setLayout(run_layout)

        settings = QGridLayout()
        settings.setColumnStretch(0, 1)
        settings.setColumnStretch(1, 1)
        settings.addWidget(self.build_group, 0, 0)
        settings.addWidget(self.run_group, 0, 1)
        outer.addLayout(settings)
        outer.addWidget(self.progress)
        outer.addWidget(self.status_label)

        ranking_layout = QVBoxLayout(self.ranking_page)
        ranking_layout.setContentsMargins(0, 8, 0, 0)
        options_row = QHBoxLayout()
        options_row.addWidget(self.inverted_check)
        options_row.addSpacing(16)
        options_row.addWidget(self.rerank_check)
        options_row.addWidget(self.rerank_label)
        options_row.addWidget(self.rerank_spin)
        options_row.addStretch(1)
        ranking_layout.addLayout(options_row)

        left = QWidget(self.ranking_page)
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.addWidget(self.images_caption)
        left_layout.addWidget(self.images_list, 1)

        right = QWidget(self.ranking_page)
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(8, 0, 0, 0)
        query_row = QHBoxLayout()
        query_row.addWidget(self.query_label)
        query_row.addWidget(self.query_caption, 1)
        right_layout.addLayout(query_row)
        right_layout.addWidget(self.ranking_status)
        right_layout.addWidget(self.ranked_list, 1)

        splitter = QSplitter(Qt.Orientation.Horizontal, self.ranking_page)
        splitter.addWidget(left)
        splitter.addWidget(right)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 1)
        ranking_layout.addWidget(splitter, 1)

        performance_layout = QVBoxLayout(self.performance_page)
        performance_layout.setContentsMargins(0, 8, 0, 0)
        performance_layout.addWidget(self.table, 2)
        performance_layout.addWidget(self.chart, 1)
        bottom_row = QHBoxLayout()
        bottom_row.addWidget(self.performance_summary, 1)
        bottom_row.addWidget(self.export_btn)
        performance_layout.addLayout(bottom_row)

        info_layout = QVBoxLayout(self.info_page)
        info_layout.setContentsMargins(8, 8, 8, 8)
        info_layout.addWidget(self.info_label, 1)
        button_row = QHBoxLayout()
        button_row.addWidget(self.open_algorithms_btn)
        button_row.addStretch(1)
        info_layout.addLayout(button_row)

        outer.addWidget(self.tabs, 1)

    def connect_signals(self):
        self.build_browse_btn.clicked.connect(self.on_browse_build_folder)
        self.match_browse_btn.clicked.connect(self.on_browse_match_folder)
        self.vocab_browse_btn.clicked.connect(self.on_browse_vocabulary)
        self.build_btn.clicked.connect(self.start_build)
        self.run_btn.clicked.connect(self.start_run)
        self.stop_btn.clicked.connect(self.stop_worker)
        self.k_combo.currentIndexChanged.connect(self.on_k_changed)
        self.images_list.itemClicked.connect(self.on_image_clicked)
        self.export_btn.clicked.connect(self.export_performance)
        self.open_algorithms_btn.clicked.connect(self.open_algorithms)
        self.tabs.currentChanged.connect(self.on_result_tab_changed)
        self.build_folder_edit.editingFinished.connect(self.update_buttons)
        self.build_folder_edit.editingFinished.connect(
            lambda: self.map_page.refresh_source())
        self.match_folder_edit.editingFinished.connect(self.update_buttons)
        self.vocab_path_edit.editingFinished.connect(self.update_buttons)

    def on_startup(self):
        self.vocab_path_edit.setText(DEFAULT_VOCAB_PATH)
        if os.path.isfile(DEFAULT_VOCAB_PATH):
            self.try_load_vocabulary(DEFAULT_VOCAB_PATH, quiet=True)
        self.update_buttons()
        self.update_info()

    def on_browse_build_folder(self):
        folder = QtWidgets.QFileDialog.getExistingDirectory(
            self, "Choose the Build folder",
            self.build_folder_edit.text().strip() or os.getcwd())
        if folder:
            self.build_folder_edit.setText(folder)

    def on_browse_match_folder(self):
        folder = QtWidgets.QFileDialog.getExistingDirectory(
            self, "Choose the Match folder",
            self.match_folder_edit.text().strip() or os.getcwd())
        if folder:
            self.match_folder_edit.setText(folder)

    def on_browse_vocabulary(self):
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Save vocabulary",
            self.vocab_path_edit.text().strip() or DEFAULT_VOCAB_PATH,
            "NumPy archive (*.npz);;All files (*)")
        if path:
            self.vocab_path_edit.setText(path)
            self.update_buttons()

    def try_load_vocabulary(self, path, quiet=False):
        try:
            vocabulary = load_vocabulary(path)
        except Exception as exc:
            if not quiet:
                self.set_error(f"Cannot load vocabulary {path}: {exc}")
            return False
        self.vocabulary = vocabulary
        combo_index = self.descriptor_combo.findData(vocabulary.descriptor)
        if combo_index >= 0:
            self.descriptor_combo.setCurrentIndex(combo_index)
        self.selected_k = vocabulary.k_values[-1] if vocabulary.k_values else None
        self.populate_k_combo(vocabulary)
        self.status_label.setText(
            f"Loaded vocabulary: {len(vocabulary.k_values)} sizes from "
            f"{path}.")
        if hasattr(self, "map_page"):
            self.map_page.refresh_source()
        self.last_error = ""
        self.update_buttons()
        self.update_info()
        return True

    def populate_k_combo(self, vocabulary):
        self.k_combo.blockSignals(True)
        self.k_combo.clear()
        for k in vocabulary.k_values:
            self.k_combo.addItem(str(k), k)
        if vocabulary.k_values:
            self.k_combo.setCurrentIndex(len(vocabulary.k_values) - 1)
            self.selected_k = vocabulary.k_values[-1]
        self.k_combo.setEnabled(bool(vocabulary.k_values))
        self.k_combo.blockSignals(False)

    def start_build(self):
        if self._busy():
            return
        folder = self.build_folder_edit.text().strip()
        if not os.path.isdir(folder):
            self.set_error("Choose an existing Build folder first.")
            return
        output_path = self.vocab_path_edit.text().strip() or DEFAULT_VOCAB_PATH
        k_values = [self.k_spin.value()]

        self.clear_results()
        self.last_error = ""
        self.build_worker = BowBuildWorker(
            build_folder=folder,
            recursive=self.build_subfolders_check.isChecked(),
            descriptor=self.descriptor_combo.currentData(),
            nfeatures=self.max_features_spin.value(),
            k_values=k_values,
            sample_cap=self.sample_cap_spin.value(),
            seed=self.seed_spin.value(),
            output_path=output_path,
            parent=self,
        )
        worker = self.build_worker
        worker.progress.connect(self.on_progress)
        worker.done.connect(self.on_build_done)
        worker.failed.connect(self.on_worker_failed)
        worker.cancelled.connect(self.on_worker_cancelled)
        worker.finished.connect(worker.deleteLater)
        self.progress.setVisible(True)
        self.progress.setRange(0, 0)
        self.progress.setFormat("Building vocabulary …")
        self.status_label.setStyleSheet("")
        self.status_label.setText(f"Building vocabulary from {folder} …")
        self.update_buttons()
        worker.start()

    def on_build_done(self, vocabulary):
        self.build_worker = None
        self.vocabulary = vocabulary
        self.populate_k_combo(vocabulary)
        self.progress.setVisible(False)
        self.status_label.setStyleSheet("")
        self.status_label.setText(
            f"Vocabulary ready: {len(vocabulary.k_values)} sizes, "
            f"{vocabulary.sampled_descriptors:,} sampled descriptors, "
            f"{vocabulary.total_seconds:.1f} s.")
        self.last_error = ""
        if vocabulary.save_error:
            self.set_error(vocabulary.save_error)
        self.map_page.refresh_source()
        self.clear_results()
        self.update_buttons()
        self.update_info()

    def start_run(self):
        if self._busy():
            return
        folder = self.match_folder_edit.text().strip()
        if not os.path.isdir(folder):
            self.set_error("Choose an existing Match folder first.")
            return
        if self.vocabulary is None:
            path = self.vocab_path_edit.text().strip() or DEFAULT_VOCAB_PATH
            if not self.try_load_vocabulary(path):
                self.set_error(
                    "No vocabulary is loaded. Press Build first, or choose "
                    "an existing vocabulary file.")
                return
        current_descriptor = self.descriptor_combo.currentData()
        if self.vocabulary.descriptor != current_descriptor:
            self.set_error(
                f"The vocabulary was built with "
                f"{self.vocabulary.descriptor.upper()}, but the descriptor "
                f"combo is {current_descriptor.upper()}. Switch it back or "
                "rebuild the vocabulary.")
            return
        try:
            paths = list_image_files(
                folder, recursive=self.match_subfolders_check.isChecked())
        except Exception as exc:
            self.set_error(str(exc))
            return
        if len(paths) < 2:
            self.set_error(
                f"The Match folder has {len(paths)} image(s); at least two "
                "are needed.")
            return

        self.clear_results()
        self.last_error = ""
        self.run_worker = BowRunWorker(
            match_folder=folder,
            recursive=self.match_subfolders_check.isChecked(),
            vocabulary=self.vocabulary,
            baseline_enabled=self.baseline_check.isChecked(),
            baseline_images=self.baseline_images_spin.value(),
            workers=self.workers_spin.value(),
            parent=self,
        )
        worker = self.run_worker
        worker.progress.connect(self.on_progress)
        worker.done.connect(self.on_run_done)
        worker.failed.connect(self.on_worker_failed)
        worker.cancelled.connect(self.on_worker_cancelled)
        worker.finished.connect(worker.deleteLater)
        self.progress.setVisible(True)
        self.progress.setRange(0, 0)
        self.progress.setFormat("Running retrieval …")
        self.status_label.setStyleSheet("")
        self.status_label.setText(f"Indexing {len(paths)} images in {folder} …")
        self.update_buttons()
        worker.start()

    def on_run_done(self, result):
        self.run_worker = None
        self.result = result
        self.selected_k = self.k_combo.currentData()
        if self.selected_k not in result["metrics_by_k"]:
            self.selected_k = result["k_values"][-1]
        self.progress.setVisible(False)
        metrics = result["metrics_by_k"][self.selected_k]
        accuracy = metrics["accuracy"]
        accuracy_text = (
            "n/a" if accuracy is None else f"{100.0 * accuracy:.1f}%")
        self.status_label.setStyleSheet("")
        self.status_label.setText(
            f"Retrieval ready: {len(result['paths'])} images, "
            f"{len(result['k_values'])} vocabulary sizes, "
            f"top-N {accuracy_text} at K={self.selected_k}.")
        self.last_error = ""
        self.populate_ranking()
        self.populate_performance()
        self.update_buttons()
        self.update_info()
        self.tabs.setCurrentWidget(self.ranking_page)

    def stop_worker(self):
        for worker in (self.build_worker, self.run_worker):
            if worker is not None and worker.isRunning():
                worker.request_stop()
                self.stop_btn.setEnabled(False)
                self.status_label.setText("Stopping after the current step …")

    def on_worker_failed(self, message):
        self.build_worker = None
        self.run_worker = None
        self.progress.setVisible(False)
        self.last_error = message
        self.status_label.setText(message.splitlines()[0])
        self.status_label.setStyleSheet("color: #c62828;")
        self.update_buttons()
        self.update_info()

    def on_worker_cancelled(self):
        self.build_worker = None
        self.run_worker = None
        self.progress.setVisible(False)
        self.status_label.setStyleSheet("")
        self.status_label.setText("Stopped.")
        self.update_buttons()

    def on_progress(self, value, total, text):
        if total <= 0:
            self.progress.setRange(0, 0)
            self.progress.setFormat(text)
            return
        self.progress.setRange(0, total)
        self.progress.setValue(min(value, total))
        self.progress.setFormat(f"{text} (%v/%m)")

    def _busy(self):
        for worker in (self.build_worker, self.run_worker):
            if worker is not None and worker.isRunning():
                return True
        return False

    def _stop_workers(self):
        for worker in (self.build_worker, self.run_worker):
            if worker is not None and worker.isRunning():
                worker.request_stop()
                worker.wait(3000)
        if hasattr(self, "map_page"):
            self.map_page.stop()

    def _map_source(self):
        return (
            self.build_folder_edit.text().strip(),
            self.vocabulary,
            self.max_features_spin.value(),
        )

    def on_result_tab_changed(self, index):
        if hasattr(self, "map_page") and self.tabs.widget(index) is self.map_page:
            self.map_page.refresh_source()

    def update_buttons(self):
        busy = self._busy()
        has_vocabulary = (
            self.vocabulary is not None
            or os.path.isfile(
                self.vocab_path_edit.text().strip() or DEFAULT_VOCAB_PATH))
        self.build_btn.setEnabled(not busy)
        self.run_btn.setEnabled(not busy and has_vocabulary)
        self.stop_btn.setEnabled(busy)
        self.k_combo.setEnabled(
            not busy and bool(self.vocabulary and self.vocabulary.k_values))

    def _update_baseline_controls(self, *_):
        enabled = self.baseline_check.isChecked()
        self.baseline_images_label.setEnabled(enabled)
        self.baseline_images_spin.setEnabled(enabled)
        self.workers_label.setEnabled(enabled)
        self.workers_spin.setEnabled(enabled)

    def clear_results(self):
        self.result = None
        self.query_index = None
        self.thumbs = {}
        self.images_list.clear()
        self.ranked_list.clear()
        self.query_label.clear()
        self.query_label.setText("Query")
        self.query_caption.setText("No query selected")
        self.ranking_status.setText(
            "Run retrieval, then click an image on the left.")
        self.ranking_status.setStyleSheet("")
        self.table.setRowCount(0)
        self.chart.set_data([], [], [])
        self.performance_summary.setText(
            "Run retrieval to fill the performance table.")
        self.export_btn.setEnabled(False)
        self._optional_message = ""
        self.update_info()

    def _result_root(self):
        if self.result:
            return self.result["settings"]["match_folder"]
        return self.match_folder_edit.text().strip()

    def populate_ranking(self):
        result = self.result
        if not result:
            return
        self.images_list.clear()
        self.thumbs = {}
        root = self._result_root()
        for index, path in enumerate(result["paths"]):
            thumb = make_thumbnail(path, self.thumb_size)
            self.thumbs[path] = thumb
            item = QListWidgetItem(
                QIcon(thumb), display_name(path, root))
            item.setData(Qt.ItemDataRole.UserRole, index)
            item.setToolTip(path)
            self.images_list.addItem(item)
        self.images_caption.setText(
            f"Match folder images ({len(result['paths'])}); click one to "
            f"query with K={self.selected_k}")

    def on_image_clicked(self, item):
        self.show_ranking(item.data(Qt.ItemDataRole.UserRole))

    def show_ranking(self, index):
        result = self.result
        if not result:
            return
        if not 0 <= index < len(result["paths"]):
            return
        self.query_index = index
        k = self.selected_k
        histograms = result["histograms_by_k"].get(k)
        if histograms is None:
            return
        if not np.any(histograms[index]):
            self.ranked_list.clear()
            self.query_caption.setText(
                f"{display_name(result['paths'][index], self._result_root())}"
                f" — no descriptors")
            self.ranking_status.setText(
                "This image has no descriptors, so it has no visual-word "
                "histogram.")
            self.ranking_status.setStyleSheet("color: #555555;")
            self._set_query_pixmap(index)
            return

        self._optional_message = ""
        order = scores = None
        if self.inverted_check.isChecked():
            try:
                order, scores = algorithms.inverted_file_search(histograms, index)
                order, scores = validate_ranking(
                    order, scores, len(result["paths"]), index)
            except NotImplementedError as exc:
                self._optional_message = str(exc)
            except Exception as exc:
                self._optional_message = (
                    f"inverted_file_search() failed: {exc}")

        if order is None:
            order = result["orders_by_k"][k].get(index)
            scores = result["scores_by_k"][k].get(index)
        if order is None:
            try:
                order, scores = algorithms.rank_histograms(histograms, index)
                order, scores = validate_ranking(
                    order, scores, len(result["paths"]), index)
            except NotImplementedError as exc:
                self.ranking_status.setText(str(exc))
                self.ranking_status.setStyleSheet("color: #c62828;")
                return

        reranked = {}
        baseline = result.get("baseline")
        if self.rerank_check.isChecked():
            if not baseline:
                self._optional_message = (
                    "Re-ranking needs the Part 2 baseline. Enable "
                    "'Compare with Part 2' and run again.")
            elif index not in baseline["subset"]:
                self._optional_message = (
                    "The query is outside the Part 2 baseline subset, so "
                    "re-ranking is unavailable.")
            else:
                count = min(self.rerank_spin.value(), len(order))
                candidates = np.asarray(order[:count], dtype=np.int64)
                try:
                    reordered = np.asarray(
                        algorithms.rerank_by_matches(
                            index, candidates,
                            baseline["pair_counts_global"]),
                        dtype=np.int64).reshape(-1)
                    if (reordered.shape == candidates.shape
                            and np.array_equal(
                                np.sort(reordered), np.sort(candidates))):
                        order = np.concatenate([reordered, order[count:]])
                        for candidate in reordered:
                            key = (min(index, int(candidate)),
                                   max(index, int(candidate)))
                            reranked[int(candidate)] = baseline[
                                "pair_counts_global"].get(key, 0)
                    else:
                        self._optional_message = (
                            "rerank_by_matches() must return the same "
                            "candidates exactly once; keeping the BoVW order.")
                except NotImplementedError as exc:
                    self._optional_message = str(exc)
                except Exception as exc:
                    self._optional_message = (
                        f"rerank_by_matches() failed: {exc}")

        self._populate_ranked_list(index, order, scores, reranked)
        self._set_query_pixmap(index)
        query_name = display_name(
            result["paths"][index], self._result_root())
        self.query_caption.setText(f"{query_name}\nK={k}")
        self._set_ranking_status(index, order)

    def _set_query_pixmap(self, index):
        path = self.result["paths"][index]
        thumb = self.thumbs.get(path)
        if thumb is not None:
            self.query_label.setPixmap(thumb)

    def _populate_ranked_list(self, query, order, scores, reranked):
        result = self.result
        groups = result["groups"]
        root = self._result_root()
        self.ranked_list.clear()
        group = groups[query]
        needed = group_size(groups, query) - 1
        for position, other in enumerate(order):
            other = int(other)
            same = groups[other] == group
            if other in reranked:
                detail = f"{reranked[other]} matches (re-ranked)"
            elif scores is not None and position < len(scores):
                detail = f"{float(scores[position]):.3f}"
            else:
                detail = ""
            label = (
                f"{display_name(result['paths'][other], root)} — {detail}"
                if detail else display_name(result["paths"][other], root))
            item = QListWidgetItem(
                QIcon(self.thumbs.get(result["paths"][other], QPixmap())),
                label)
            item.setData(Qt.ItemDataRole.UserRole, other)
            if same:
                item.setForeground(QBrush(QColor("#1a7f37")))
                item.setToolTip("Same scene folder")
            elif position < needed:
                item.setForeground(QBrush(QColor("#c62828")))
                item.setToolTip("Different scene, but inside the top results")
            self.ranked_list.addItem(item)

    def _set_ranking_status(self, query, order):
        result = self.result
        groups = result["groups"]
        group = groups[query]
        needed = group_size(groups, query) - 1
        if len(set(groups)) < 2:
            text = ("No scene subfolders in the Match folder, so accuracy "
                    "has no ground truth; the ranking is still shown.")
            colour = "#555555"
        elif needed <= 0:
            text = "No other image in this folder to retrieve."
            colour = "#555555"
        else:
            found = sum(
                1 for other in order[:needed]
                if groups[int(other)] == group)
            if found == needed:
                text = (f"✓ All {needed} other image(s) of this folder are "
                        f"in the top {needed}.")
                colour = "#1a7f37"
            else:
                text = (f"✗ Only {found} of {needed} other image(s) of this "
                        f"folder are in the top {needed}.")
                colour = "#c62828"
        if self._optional_message:
            text += (f"<br><span style='color:#a05a00;'>Optional step: "
                     f"{html.escape(self._optional_message)}</span>")
        self.ranking_status.setText(text)
        self.ranking_status.setStyleSheet(
            f"color: {colour}; font-weight: bold;")

    def on_k_changed(self, *_):
        if self.k_combo.currentData() is None:
            return
        self.selected_k = self.k_combo.currentData()
        if self.result:
            self.populate_ranking()
            if self.query_index is not None:
                self.show_ranking(self.query_index)
            self.update_performance_summary()
            self.update_info()

    def populate_performance(self):
        result = self.result
        if not result:
            return
        metrics_by_k = result["metrics_by_k"]
        baseline = result.get("baseline")
        rows = []
        for k in result["k_values"]:
            metrics = metrics_by_k[k]
            rows.append([
                "BoVW",
                str(k),
                self._format_seconds(
                    self.vocabulary.kmeans_seconds.get(k)
                    if self.vocabulary else None),
                self._format_seconds(metrics["encode_seconds"]),
                self._format_query_ms(metrics),
                self._format_ratio(metrics["accuracy"]),
                self._format_ratio(metrics["mAP"]),
            ])
        if baseline:
            subset_metrics = baseline.get("subset_metrics") or {}
            rows.append([
                f"BoVW (same subset, K={baseline['subset_k']})",
                str(baseline["subset_k"]),
                "—",
                "—",
                self._format_value_ms(baseline.get("subset_rank_ms")),
                self._format_ratio(subset_metrics.get("accuracy")),
                self._format_ratio(subset_metrics.get("mAP")),
            ])
            baseline_metrics = baseline["metrics"]
            rows.append([
                f"Part 2 ORB + ratio ({len(baseline['subset'])} images)",
                "—",
                "—",
                self._format_seconds(baseline["describe_seconds"]),
                self._format_matches_ms(baseline),
                self._format_ratio(baseline_metrics["accuracy"]),
                self._format_ratio(baseline_metrics["mAP"]),
            ])
        self._fill_table(rows)

        accuracy = [metrics_by_k[k]["accuracy"] for k in result["k_values"]]
        mAP = [metrics_by_k[k]["mAP"] for k in result["k_values"]]
        self.chart.set_data(
            result["k_values"], accuracy, mAP,
            baseline=(baseline["metrics"]["accuracy"] if baseline else None),
            baseline_label=(
                f"Part 2 ({len(baseline['subset'])} images)"
                if baseline else ""))
        self.export_btn.setEnabled(bool(rows))
        self.update_performance_summary()

    def _fill_table(self, rows):
        self.table.setRowCount(len(rows))
        for row_index, row in enumerate(rows):
            for column, text in enumerate(row):
                item = QTableWidgetItem(text)
                if column >= 2:
                    item.setTextAlignment(
                        Qt.AlignmentFlag.AlignRight
                        | Qt.AlignmentFlag.AlignVCenter)
                self.table.setItem(row_index, column, item)

    @staticmethod
    def _format_seconds(value):
        return "—" if value is None else f"{float(value):.2f}"

    @staticmethod
    def _format_query_ms(metrics):
        queries = metrics.get("queries", 0)
        if not queries:
            return "—"
        return f"{1000.0 * metrics['rank_seconds'] / queries:.2f}"

    @staticmethod
    def _format_value_ms(value):
        return "—" if value is None else f"{float(value):.2f}"

    @staticmethod
    def _format_matches_ms(baseline):
        images = len(baseline["subset"])
        if images < 2:
            return "—"
        return f"{2000.0 * baseline['match_seconds'] / images:.2f}"

    @staticmethod
    def _format_ratio(value):
        return "n/a" if value is None else f"{100.0 * float(value):.1f}%"

    def update_performance_summary(self):
        result = self.result
        if not result:
            return
        k = self.selected_k
        metrics = result["metrics_by_k"].get(k)
        if metrics is None:
            return
        baseline = result.get("baseline")
        parts = [
            f"<b>K={k}:</b> top-N {self._format_ratio(metrics['accuracy'])}, "
            f"mAP {self._format_ratio(metrics['mAP'])}, "
            f"{self._format_query_ms(metrics)} ms/query."
        ]
        if baseline:
            speedup = None
            part2_query = 2.0 * baseline["match_seconds"] / max(
                1, len(baseline["subset"]))
            bovw_query = metrics["rank_seconds"] / max(
                1, metrics.get("queries", 0))
            if bovw_query > 0 and part2_query > 0:
                speedup = part2_query / bovw_query
            parts.append(
                f"Part 2 on {len(baseline['subset'])} images: top-N "
                f"{self._format_ratio(baseline['metrics']['accuracy'])}, "
                f"mAP {self._format_ratio(baseline['metrics']['mAP'])}, "
                f"{1000.0 * part2_query:.2f} ms/query"
                + (f" (Part 2 is {speedup:.1f}× slower per query)."
                   if speedup else "."))
        self.performance_summary.setText(" ".join(parts))

    def export_performance(self):
        if self.table.rowCount() == 0:
            return
        default = os.path.join(
            os.path.dirname(
                self.vocab_path_edit.text().strip() or DEFAULT_VOCAB_PATH),
            "part3_performance.csv")
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Export performance", default,
            "CSV (*.csv);;All files (*)")
        if not path:
            return
        try:
            with open(path, "w", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle)
                writer.writerow(self.COLUMNS)
                for row in range(self.table.rowCount()):
                    writer.writerow([
                        self.table.item(row, column).text()
                        if self.table.item(row, column) else ""
                        for column in range(self.table.columnCount())
                    ])
        except OSError as exc:
            self.set_error(f"Cannot write {path}: {exc}")
            return
        self.status_label.setStyleSheet("")
        self.status_label.setText(f"Wrote performance table to {path}.")

    def update_info(self):
        parts = ["<h3>Part 3: visual-word retrieval</h3>"]
        if self.vocabulary is None:
            parts.append(
                "<p>No vocabulary is loaded. Choose a <b>Build folder</b> and "
                "press <b>Build</b>, or load an existing "
                "<code>.npz</code> with the vocabulary path.</p>")
        else:
            vocabulary = self.vocabulary
            parts += [
                "<p><b>Vocabulary</b><br>",
                f"Descriptor: {html.escape(vocabulary.descriptor.upper())} "
                f"({descriptor_dim(vocabulary.descriptor)}-D), "
                f"max features {vocabulary.nfeatures}<br>",
                f"Sizes: {', '.join(str(k) for k in vocabulary.k_values)}<br>",
                f"Build images: {len(vocabulary.build_images)}, "
                f"descriptors: {vocabulary.total_descriptors:,}, "
                f"sampled: {vocabulary.sampled_descriptors:,}<br>",
                f"Build time: {vocabulary.total_seconds:.2f} s "
                f"(descriptors {vocabulary.extract_seconds:.2f} s)<br>",
                (f"Images without descriptors: {vocabulary.empty_images}<br>"
                 if vocabulary.empty_images else ""),
                f"File: {html.escape(vocabulary.output_path or '(not saved)')}",
                "</p>",
            ]
            if vocabulary.skipped:
                parts.append(
                    "<p><b>Skipped:</b> "
                    + "; ".join(
                        f"K={item[0]} ({html.escape(str(item[1]))})"
                        if isinstance(item, (list, tuple)) and len(item) > 1
                        else html.escape(str(item))
                        for item in vocabulary.skipped)
                    + "</p>")

        if self.result:
            result = self.result
            metrics = result["metrics_by_k"].get(self.selected_k, {})
            parts += [
                "<p><b>Retrieval</b><br>",
                f"Match folder: "
                f"{html.escape(result['settings']['match_folder'])}<br>",
                f"Images: {len(result['paths'])}, "
                f"scenes: {len(set(result['groups']))}<br>",
                f"Descriptor extraction: {result['describe_seconds']:.2f} s; "
                f"total run: {result['total_seconds']:.2f} s<br>",
                f"Selected K: {self.selected_k}, top-N "
                f"{self._format_ratio(metrics.get('accuracy'))}, mAP "
                f"{self._format_ratio(metrics.get('mAP'))}",
                "</p>",
            ]
            if result.get("baseline"):
                baseline = result["baseline"]
                parts.append(
                    "<p><b>Part 2 baseline</b><br>"
                    f"Subset: {len(baseline['subset'])} images, "
                    f"ORB {baseline['nfeatures']} features, ratio "
                    f"{baseline['ratio']:.2f}, {baseline['workers']} worker(s)<br>"
                    f"Describe: {baseline['describe_seconds']:.2f} s, "
                    f"match: {baseline['match_seconds']:.2f} s, "
                    f"top-N {self._format_ratio(baseline['metrics']['accuracy'])}, "
                    f"mAP {self._format_ratio(baseline['metrics']['mAP'])}"
                    "</p>")
            for warning in result.get("warnings", []):
                parts.append(
                    f"<p style='color:#a05a00;'><b>Warning:</b> "
                    f"{html.escape(warning)}</p>")
            if result.get("empty_images"):
                parts.append(
                    f"<p>{result['empty_images']} image(s) had no "
                    "descriptors.</p>")

        parts += [
            "<p><b>Algorithms to implement</b><br>"
            "The four core functions are in "
            f"<code>{html.escape(ALGORITHMS_PATH)}</code>:<br>"
            "<code>kmeans</code>, <code>quantize</code>, "
            "<code>tf_idf_histograms</code>, <code>rank_histograms</code>. "
            "Optional: <code>inverted_file_search</code>, "
            "<code>rerank_by_matches</code>.</p>",
        ]
        if self.last_error:
            parts.append(
                "<p style='color:#c62828;'><b>Last error</b><br>"
                f"<pre>{html.escape(self.last_error)}</pre></p>")
        else:
            parts.append(
                "<p style='color:#1a7f37;'>No errors in the last action.</p>")
        self.info_label.setText("".join(parts))

    def open_algorithms(self):
        QDesktopServices.openUrl(QUrl.fromLocalFile(ALGORITHMS_PATH))

    def set_error(self, message):
        self.last_error = str(message)
        self.status_label.setText(str(message).splitlines()[0])
        self.status_label.setStyleSheet("color: #c62828;")
        self.update_info()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if hasattr(self, "chart"):
            self.chart.update()
