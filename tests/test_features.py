"""Offline checks for raw PME4 preprocessing and feature export."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

import numpy as np

from exist.data import make_loaders
from exist.export_features import export
from exist.preprocess import _pme4
from tests.test_data import make_fixture


class FeatureTest(unittest.TestCase):
    def test_pme4_both_profiles_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "PME4_dataset_configs.csv").write_text(
                "subject,trial,emotion\n1,1,fear\n1,2,neutral\n"
            )
            source = root / "s01/s01/t001"
            source.mkdir(parents=True)
            wav = source / "s01_t001.wav"
            wav.touch()
            np.save(source / "s01_t001_processed_eeg_1kHz.npy", np.zeros((8, 5000)))
            _pme4(root, None, False, check=True)
            with self.assertRaisesRegex(FileNotFoundError, "raw_eeg_5kHz"):
                _pme4(root, None, True, check=True)
            self.assertFalse((root / "extracted").exists())
            smile = Mock()
            smile.process_file.return_value.values = np.ones((296, 25))
            _pme4(root, smile, False)
            cache = root / "extracted/s01/t001"
            audio = np.load(cache / "s01_t001_opensmile_egemaps_1s_4s.npy")
            self.assertEqual(audio.shape, (296, 25))
            self.assertEqual(audio.dtype, np.float32)
            np.save(source / "s01_t001_raw_eeg_5kHz.npy", np.zeros((8, 25000)))
            _pme4(root, smile, True)
            eeg = np.load(cache / "s01_t001_processed_eeg_1kHz_0.5_45.npy")
            self.assertEqual(eeg.shape, (8, 5000))
            smile.process_file.assert_called_once_with(str(wav), start=1.0, end=4.0)

    def test_export_matches_training_inputs(self):
        for dataset in ("eav", "pme4"):
            with self.subTest(dataset=dataset), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                make_fixture(root, dataset)
                folder = export(dataset, root, root / "features", profile="paper")
                loaders = make_loaders(dataset, root, original=False)
                for split, loader in zip(("train", "val", "test"), loaders):
                    with np.load(folder / f"{split}.npz", allow_pickle=False) as saved:
                        for key, tensor in loader.dataset.tensors.items():
                            np.testing.assert_array_equal(saved[key], tensor.numpy())
                        for key, tensor in loaders[0].dataset.eeg_stats.items():
                            np.testing.assert_array_equal(saved[f"eeg_{key}"], tensor.numpy())
                        if dataset == "pme4":
                            np.testing.assert_array_equal(saved["trial_ids"], loader.dataset.trial_ids)
