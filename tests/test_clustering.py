import numpy as np
import pytest
from sklearn.metrics import adjusted_rand_score
from src.audio.clustering import SpeakerClusterer


@pytest.mark.parametrize("count", [1, 2, 3, 4])
def test_speaker_detection(count):
    rng = np.random.default_rng(42)
    centers = np.eye(192)[:count]

    embeddings = np.vstack([
        center + rng.normal(0, 0.01, (10, 192))
        for center in centers
    ])

    expected = np.repeat(np.arange(count), 10)
    labels = SpeakerClusterer().cluster(embeddings)

    assert len(np.unique(labels)) == count
    assert adjusted_rand_score(expected, labels) == 1.0


def test_single_embedding():
    labels = SpeakerClusterer().cluster([[1, 2, 3]])
    assert labels.tolist() == [0]


def test_invalid_embedding():
    with pytest.raises(ValueError):
        SpeakerClusterer().cluster([[0, 0, 0]])


def test_manual_speaker_count():
    labels = SpeakerClusterer().cluster(
        np.eye(6), num_speakers=3
    )
    assert len(np.unique(labels)) == 3
