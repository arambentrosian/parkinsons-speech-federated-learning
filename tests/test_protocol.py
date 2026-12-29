"""Run without any voice recordings, model downloads or GPU."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "parkinson"))
from parkinson.metrics import confusion_counts, metrics_from_counts, speaker_level
from parkinson.splits import deal_speakers, get_speaker_partitions, make_splits


class Rows(dict):
    def select(self, indices):
        return Rows({k: [values[i] for i in indices] for k, values in self.items()})


class ProtocolTests(unittest.TestCase):
    def setUp(self):
        self.data = Rows(speaker_id=np.repeat(np.arange(100), 3), label=np.repeat(np.arange(100) % 2, 3))

    def test_clients(self):
        for count in (2, 4, 6):
            for partition in (deal_speakers, get_speaker_partitions):
                groups = partition(self.data, count)
                self.assertEqual(groups, partition(self.data, count))
                self.assertEqual(len(groups), count)
                self.assertEqual(sorted(sum(groups, [])), list(range(300)))
                speakers = [set(self.data.select(g)["speaker_id"]) for g in groups]
                self.assertEqual(sum(map(len, speakers)), 100)

    def test_disjoint_splits(self):
        parts = make_splits(self.data, val_size=0.125)
        ids = [set(parts[key]["speaker_id"]) for key in ("train", "val", "test")]
        self.assertEqual(list(map(len, ids)), [70, 10, 20])
        self.assertEqual(len(set.union(*ids)), 100)
        self.assertIsNone(make_splits(self.data)["val"])

    def test_metrics(self):
        counts = confusion_counts([1, 0, 0, 1, 1], [1, 1, 0, 0, 1])
        scores = metrics_from_counts(**counts)
        self.assertEqual(scores["confusion_matrix"], [[1, 1], [1, 2]])
        self.assertAlmostEqual(scores["balanced_accuracy"], 7 / 12)
        self.assertAlmostEqual(scores["f1"], 2 / 3)
        self.assertEqual(metrics_from_counts(0, 0, 0, 0)["accuracy"], 0)

    def test_speaker_pooling(self):
        labels, probs, speakers = speaker_level([0, 1, 0], [.2, .8, .4], ["b", "a", "b"])
        self.assertEqual(speakers, ["b", "a"])
        np.testing.assert_array_equal(labels, [0, 1])
        np.testing.assert_allclose(probs, [.3, .8])

    def test_conflicting_labels(self):
        with self.assertRaises(ValueError):
            speaker_level([1, 0], [.8, .7], ["a", "a"])
