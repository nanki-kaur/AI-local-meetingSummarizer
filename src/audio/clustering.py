import numpy as np

from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_score


class SpeakerClusterer:
    """Estimate speaker counts using acoustic embeddings."""

    def __init__(
        self,
        max_speakers: int = 8,
        min_score: float = 0.25,
        distance_threshold: float = 0.15
    ):
        if max_speakers < 1:
            raise ValueError("max_speakers must be positive")

        self.max_speakers = max_speakers
        self.min_score = min_score
        self.distance_threshold = distance_threshold

    def cluster(self, embeddings, num_speakers=None):
        """Cluster speaker embeddings automatically or manually."""

        X = np.asarray(embeddings, dtype=np.float64)

        if X.ndim != 2 or len(X) == 0:
            raise ValueError("Invalid embedding dimensions")

        if not np.isfinite(X).all():
            raise ValueError("Embeddings contain invalid values")

        norms = np.linalg.norm(X, axis=1, keepdims=True)

        if np.any(norms == 0):
            raise ValueError("Zero-length embedding detected")

        X = X / norms
        n_samples = len(X)

        # Manual speaker count
        if num_speakers is not None:
            if not isinstance(num_speakers, int) or isinstance(
                num_speakers, bool
            ):
                raise ValueError("Speaker count must be an integer")

            if not 1 <= num_speakers <= n_samples:
                raise ValueError("Invalid speaker count")

            if num_speakers == 1:
                return np.zeros(n_samples, dtype=int)

            return self._fit(X, num_speakers)

        # Single embedding or configured single speaker
        if n_samples == 1 or self.max_speakers == 1:
            return np.zeros(n_samples, dtype=int)

        # Detect highly similar speaker embeddings
        centroid = X.mean(axis=0)
        dispersion = 1.0 - np.linalg.norm(centroid) ** 2

        if dispersion < self.distance_threshold:
            return np.zeros(n_samples, dtype=int)

        # Silhouette scoring requires at least three samples
        if n_samples == 2:
            return np.array([0, 1])

        best_score = -1.0
        best_labels = np.zeros(n_samples, dtype=int)

        upper_limit = min(self.max_speakers, n_samples - 1)

        for k in range(2, upper_limit + 1):
            labels = self._fit(X, k)

            score = silhouette_score(
                X,
                labels,
                metric="cosine"
            )

            if score > best_score:
                best_score = score
                best_labels = labels

        # Fall back to one speaker when separation is weak
        if best_score < self.min_score:
            return np.zeros(n_samples, dtype=int)

        return best_labels

    @staticmethod
    def _fit(X, num_speakers):
        """Perform hierarchical clustering using cosine distance."""

        model = AgglomerativeClustering(
            n_clusters=num_speakers,
            metric="cosine",
            linkage="average"
        )

        return model.fit_predict(X)