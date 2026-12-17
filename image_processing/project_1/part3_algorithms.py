from __future__ import annotations

import numpy as np
import sklearn.cluster as cl
from sklearn.neighbors import NearestNeighbors
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.pipeline import Pipeline
from sklearn.metrics.pairwise import cosine_similarity


def kmeans(descriptors: np.ndarray, k: int, seed: int = 0) -> np.ndarray:
    """Cluster ``(N, D)`` descriptors into ``k`` centres; return ``(k, D)`` float32."""
    centers, labels, inertia = cl.k_means(
        descriptors, n_clusters=k, random_state=seed
    )

    return np.asarray(centers, dtype=np.float32)


def quantize(descriptors: np.ndarray, centers: np.ndarray) -> np.ndarray:
    """Assign each descriptor to its nearest centre; empty input returns an empty array."""
    if len(descriptors) == 0:
        return np.empty(0, dtype=np.int32)

    knn = NearestNeighbors( n_neighbors = 1, n_jobs= -1 )
    knn.fit( centers )

    words = knn.kneighbors( descriptors, return_distance=False )
    return words.ravel().astype( np.int32 )


def tf_idf_histograms(
    assignments: list[np.ndarray], k: int
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(M, k)`` tf-idf histograms and the ``(k,)`` idf vector."""
    vocabulary = np.arange( k, dtype = np.int64 )
    corpus = [ np.asarray( words, dtype = np.int64) for words in assignments ]
    pipe = Pipeline([
        ("count", CountVectorizer(
            vocabulary=vocabulary,
            analyzer=lambda document: document,  # integer tokens as-is
            lowercase=False,
        )),
        ("tfidf", TfidfTransformer()),
        ])

    histograms = pipe.fit_transform(corpus).toarray().astype(np.float32)
    idf = pipe.named_steps["tfidf"].idf_.astype(np.float32)

    return histograms, idf


def rank_histograms(
    histograms: np.ndarray, query_index: int
) -> tuple[np.ndarray, np.ndarray]:
    """Rank all other images by cosine similarity to the query; exclude the query."""
    query_vector = histograms[query_index].reshape(1, -1)
    scores = cosine_similarity(query_vector, histograms).ravel().astype(np.float32)

    ranked_indices = np.argsort(-scores, kind="stable")
    ranked_indices = ranked_indices[ranked_indices != query_index]

    return ranked_indices, scores[ranked_indices]
