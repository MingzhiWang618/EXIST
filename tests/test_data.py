"""Exercise both on-disk formats with synthetic trials, without dataset downloads."""

import csv
import pickle
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from exist.data import CLASS_NAMES, EAV_FILES, make_loaders, prepare_eeg, subject_split


def write_eav(root, subject, eeg, audio, mismatch=False):
    video = [np.repeat(seq[:, :1], 161, axis=1) for seq in audio]
    for key, values in (("eeg", eeg), ("audio", audio), ("video", video)):
        path = root / EAV_FILES[key].format(subject)
        path.parent.mkdir(exist_ok=True)
        labels = list(range(len(eeg)))
        if mismatch and key == "video":
            labels.reverse()
        with path.open("wb") as stream:
            pickle.dump((values[:1], labels[:1], values[1:], labels[1:]), stream)


def write_pme4(root, subject, eeg, audio):
    sid = f"s{subject:02d}"
    for trial, (signal, frames) in enumerate(zip(eeg, audio), 1):
        tid = f"t{trial:03d}"
        folder = root / "extracted" / sid / tid
        folder.mkdir(parents=True)
        np.save(folder / f"{sid}_{tid}_processed_eeg_1kHz.npy", signal)
        np.save(folder / f"{sid}_{tid}_processed_eeg_1kHz_0.5_45.npy", signal)
        np.save(folder / f"{sid}_{tid}_opensmile_egemaps_1s_4s.npy", frames)


def make_fixture(root, dataset):
    rng = np.random.default_rng(42)
    train, val, test = subject_split(dataset)
    shape = (30, 500) if dataset == "eav" else (8, 5000)
    trials = len(CLASS_NAMES[dataset])
    write = write_eav if dataset == "eav" else write_pme4
    for subject in train + val + test:
        # A large shift makes leakage of held-out statistics easy to detect.
        eeg = rng.standard_normal((trials, *shape), dtype=np.float32)
        audio = rng.standard_normal((trials, 6, 25), dtype=np.float32)
        if subject not in train:
            eeg *= 10
            audio += 10
        write(root, subject, eeg, audio)
        if subject == test[0]:
            first_test = eeg[:2]
    if dataset == "pme4":
        with (root / "PME4_dataset_configs.csv").open("w", newline="") as stream:
            rows = csv.writer(stream)
            rows.writerow(["subject_id", "trial_id", "emotion"])
            for subject in train + val + test:
                for trial, emotion in enumerate(CLASS_NAMES[dataset], 1):
                    rows.writerow([subject, trial, emotion])
    return first_test


class DataTest(unittest.TestCase):
    def test_subject_partitions(self):
        self.assertEqual(subject_split("eav")[2], [1, 17, 21, 23, 26, 27, 30, 38, 41])
        self.assertEqual(subject_split("pme4")[2], [5, 8])
        for dataset, sizes in (("eav", (25, 8, 9)), ("pme4", (7, 2, 2))):
            for split in ("original", 0, 1, 2):
                with self.subTest(dataset=dataset, split=split):
                    groups = subject_split(dataset, split)
                    self.assertEqual(tuple(map(len, groups)), sizes)
                    ids = [subject for group in groups for subject in group]
                    self.assertEqual(sorted(ids), list(range(1, sum(sizes) + 1)))
                    self.assertEqual(groups, subject_split(dataset, str(split)))

    def test_training_statistics_and_eeg_only_inference(self):
        cases = (("eav", 30, 5, False), ("pme4", 8, 4, False), ("pme4", 8, 5, True))
        for dataset, nodes, bands, original in cases:
            with self.subTest(dataset=dataset, bands=bands), tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                raw = make_fixture(root, dataset)
                train, _, test = make_loaders(dataset, root, original=original)
                batches = list(train)
                held_out = next(iter(test))
                modalities = ("eeg", "audio", "video") if dataset == "eav" else ("eeg", "audio")
                for key in modalities:
                    values = torch.cat([batch[key] for batch in batches])
                    self.assertAlmostEqual(values.mean().item(), 0, places=4)
                    self.assertAlmostEqual(values.std(unbiased=False).item(), 1, places=4)
                    self.assertGreater(held_out[key].mean().item(), 1)
                self.assertEqual(held_out["y"][:2].tolist(), [0, 1])
                eeg, pcc = prepare_eeg(dataset, raw, train.dataset.eeg_stats, original=original)
                self.assertEqual(eeg.shape, (2, 5, nodes, bands))
                self.assertEqual(pcc.shape, (2, 5, nodes, nodes))
                torch.testing.assert_close(eeg, held_out["eeg"][:2])
                torch.testing.assert_close(pcc, held_out["pcc"][:2])
                torch.testing.assert_close(pcc, pcc.transpose(-1, -2))
                _, _, test_only = make_loaders(dataset, root, eeg_only=True, original=original)
                inputs = next(iter(test_only))
                self.assertEqual(set(inputs), {"eeg", "pcc", "y"})
                for key in inputs:
                    torch.testing.assert_close(inputs[key], held_out[key])

    def test_missing_audio_skips_only_the_corresponding_pme4_trial(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            make_fixture(root, "pme4")
            with (root / "PME4_dataset_configs.csv").open("a", newline="") as stream:
                csv.writer(stream).writerow([5, 5, "fear"])
            trial = root / "extracted" / "s05" / "t005"
            trial.mkdir()
            np.save(trial / "s05_t005_processed_eeg_1kHz_0.5_45.npy", np.zeros((8, 5000)))
            with self.assertWarnsRegex(UserWarning, "Skipped 1"):
                _, _, test = make_loaders("pme4", root)
            self.assertEqual(next(iter(test))["y"].tolist(), [0, 1, 2, 3] * 2)

    def test_mismatched_eav_labels(self):
        with tempfile.TemporaryDirectory() as folder:
            first = subject_split("eav")[0][0]
            write_eav(Path(folder), first, np.zeros((2, 30, 500)), np.zeros((2, 6, 25)),
                      mismatch=True)
            with self.assertRaisesRegex(ValueError, "labels"):
                make_loaders("eav", folder)

    def test_duplicate_pme4_trial(self):
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / "PME4_dataset_configs.csv").write_text(
                "subject_id,trial_id,emotion\n1,1,happy\n1,1,sad\n"
            )
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                make_loaders("pme4", folder)
