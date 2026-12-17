from __future__ import annotations

import cv2
import numpy as np


def match_manual(des1, des2, ratio=0.75):
    """Brute-force Hamming matcher with mutual nearest neighbours and Lowe ratio test.

    Ties break to the lowest descriptor index."""
    if des1 is None or des2 is None:
        return []

    des1 = np.asarray(des1)
    des2 = np.asarray(des2)
    if len(des1) == 0 or len(des2) < 2:
        return []

    n1, n2 = len(des1), len(des2)
    distances = np.empty((n1, n2), dtype=np.int32)
    for i in range(n1):
        distances[i] = np.bitwise_count(
            np.bitwise_xor(des2, des1[i])
        ).sum(axis=1)

    order = np.argsort(distances, axis=1, kind="stable")
    best = order[:, 0]
    second = order[:, 1]
    rows = np.arange(n1)
    best_dist = distances[rows, best]
    second_dist = distances[rows, second]

    reverse_best = np.argmin(distances, axis=0)
    mutual = reverse_best[best] == rows
    keep = mutual & (best_dist < ratio * second_dist)

    return [
        cv2.DMatch(int(i), int(best[i]), float(best_dist[i]))
        for i in np.nonzero(keep)[0]
    ]


MATCHERS = {
    "manual": match_manual,
}
