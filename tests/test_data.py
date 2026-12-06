import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from tiny_data import NAME, write_tiny_dataset

from wire_tpp.data import EventDataModule, RealReader


class PreparedSyntheticData(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory()
        root = Path(cls.directory.name)
        write_tiny_dataset(root)
        cls.raw = pd.read_parquet(root / NAME / "events.parquet").set_index("source_id")
        cls.data = EventDataModule(root).prepare(NAME)

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def test_split_is_80_10_10_and_disjoint(self):
        split = self.data.split
        parts = [split.train, split.validation, split.test]
        self.assertEqual([len(part.sequences) for part in parts], [128, 16, 16])
        ids = np.concatenate([part.source_ids for part in parts])
        self.assertEqual(len(np.unique(ids)), 160)

    def test_labels_and_marks_are_read(self):
        self.assertEqual((self.data.n_classes, self.data.n_marks), (4, 5))
        train = self.data.split.train
        expected = self.raw.loc[train.source_ids, "label"].to_numpy()
        np.testing.assert_array_equal(train.labels, expected)

    def test_every_sequence_starts_at_its_first_event(self):
        for part in (self.data.split.train, self.data.split.test):
            for item in part.sequences:
                self.assertEqual(item.times[0], 0.0)
                self.assertGreaterEqual(item.horizon, item.times[-1])

    def test_one_time_scale_for_all_sequences(self):
        scales = []
        for part in (self.data.split.train, self.data.split.validation, self.data.split.test):
            for source_id, item in zip(part.source_ids, part.sequences):
                raw = np.asarray(self.raw.loc[source_id, "times"])
                if raw[-1] > raw[0]:
                    scales.append(item.times[-1] / (raw[-1] - raw[0]))
        np.testing.assert_allclose(scales, scales[0], rtol=1e-9)


class DuplicatedHoldout(unittest.TestCase):
    def test_validation_and_test_are_disjoint_halves(self):
        rng = np.random.default_rng(0)
        held = [(np.sort(rng.random(4)), rng.integers(0, 3, 4)) for _ in range(10)]
        rows = [
            dict(
                split="train",
                source_id=i,
                times=np.sort(rng.random(5)),
                marks=rng.integers(0, 3, 5),
            )
            for i in range(6)
        ]
        for split in ("val", "test"):
            rows += [
                dict(split=split, source_id=i, times=t, marks=m) for i, (t, m) in enumerate(held)
            ]
        with tempfile.TemporaryDirectory() as directory:
            pd.DataFrame(rows).to_parquet(Path(directory) / "events.parquet", index=False)
            source = RealReader(duplicated_holdout=True, split_seed=42).read(Path(directory), 3)
        train, validation, test = source.fixed_split
        self.assertEqual(len(source.sequences), 16)
        np.testing.assert_array_equal(train, np.arange(6))
        self.assertEqual((len(validation), len(test)), (5, 5))
        np.testing.assert_array_equal(np.sort(np.concatenate([validation, test])), np.arange(6, 16))


if __name__ == "__main__":
    unittest.main()
