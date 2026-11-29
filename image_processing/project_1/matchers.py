from __future__ import annotations

import cv2
import numpy as np


def match_manual(des1, des2, ratio=0.75):
    ret = []
    for query_idx, d in enumerate( des1 ):
        ham_dists = np.bitwise_count(
            np.bitwise_xor(des2, d)
        ).sum(axis=1)
        indices = np.argsort( ham_dists )
        best = indices[0]
        second = indices[1]
        best_dist = float(ham_dists[best])
        second_dist = float(ham_dists[second])

        if best_dist < ratio*second_dist:
            ret.append( cv2.DMatch( query_idx, int(best), float(best_dist) ) )


    return ret


MATCHERS = {
    "manual": match_manual,
}
