"""Raw EAV alignment checks using synthetic metadata and no external binaries."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.io import savemat

from exist.data import CLASS_NAMES
from exist.prepare_eav import _pack, trial_index


class PrepareEAVTest(unittest.TestCase):
    def test_speaking_trial_alignment(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            subject = root / "subject1"
            for name in ("EEG", "Audio", "Video"):
                (subject / name).mkdir(parents=True)
            labels = np.tile(np.eye(10, dtype=np.int32), (1, 20))
            savemat(subject / "EEG/subject1_eeg_label.mat", {"label": labels})
            (subject / "EEG/subject1_eeg.mat").touch()
            (subject / "Video/001_Trial_01_Listening_Neutral.mp4").touch()
            # The second trial number is intentionally different in the WAVs.
            for trial in range(200, 0, -2):
                emotion = CLASS_NAMES["eav"][(trial // 2 - 1) % 5].title()
                audio = subject / "Audio" / f"{trial:03d}_Trial_02_Speaking_{emotion}_Aud.wav"
                video = subject / "Video" / f"{trial:03d}_Trial_{trial:02d}_Speaking_{emotion}.mp4"
                audio.touch()
                video.touch()
            _, trials = trial_index(root, 1)
            self.assertEqual([trial[0] for trial in trials], list(range(2, 201, 2)))
            self.assertEqual(trials[1][2].name, "004_Trial_02_Speaking_Sadness_Aud.wav")
            self.assertEqual(trials[1][3].name, "004_Trial_04_Speaking_Sadness.mp4")
            wrong = audio.with_name("002_Trial_02_Speaking_Anger_Aud.wav")
            audio.rename(wrong)
            with self.assertRaisesRegex(ValueError, "Emotion mismatch"):
                trial_index(root, 1)
            wrong.unlink()
            with self.assertRaisesRegex(ValueError, "Missing speaking"):
                trial_index(root, 1)

    def test_per_class_storage_preserves_order(self):
        labels = np.repeat(np.tile(np.arange(5), 20), 4)
        features = np.arange(400)
        first, y1, last, y2 = _pack(features, labels)
        np.testing.assert_array_equal(y1, np.repeat(np.arange(5), 56))
        np.testing.assert_array_equal(y2, np.repeat(np.arange(5), 24))
        for label in range(5):
            recovered = np.concatenate([first[y1 == label], last[y2 == label]])
            np.testing.assert_array_equal(recovered, features[labels == label])


if __name__ == "__main__":
    unittest.main()
