"""Build aligned EXIST caches directly from the EAV raw release.

The source folder contains subject1 through subject42. Each subject has
EEG/*.mat, Audio/*.wav and Video/*.mp4. Match recordings by their leading
trial ID, because the secondary trial number can differ between modalities.
"""

import argparse
import re
from pathlib import Path

import numpy as np
from scipy import signal
from scipy.io import loadmat, wavfile

from .data import CLASS_NAMES, EAV_FILES
from .preprocess import _audio, _save, _video


def _recordings(folder, extension):
    paths = {}
    for path in folder.iterdir():
        if path.suffix.lower() != extension or "_speaking_" not in path.name.lower():
            continue
        match = re.match(r"(\d+)_.*_speaking_([a-z]+)", path.name, re.I)
        if not match:
            raise ValueError(f"Unexpected EAV filename {path}")
        trial = int(match[1])
        if trial in paths:
            raise ValueError(f"Duplicate speaking trial {trial} in {folder}")
        paths[trial] = (path, match[2].lower())
    return paths


def trial_index(source, subject):
    """Check speaking IDs and annotations against the 10-way EEG labels."""
    folder = source / f"subject{subject}"
    if not folder.is_dir():
        folder = source / f"subject{subject:02d}"
    eeg_dir = folder / "EEG"
    labels = loadmat(eeg_dir / f"{folder.name}_eeg_label.mat")["label"]
    if labels.shape == (200, 10):
        labels = labels.T
    if labels.shape != (10, 200) or not np.all((labels == 1).sum(axis=0) == 1):
        raise ValueError(f"Expected 200 one-hot annotations in {eeg_dir}")
    audio = _recordings(folder / "Audio", ".wav")
    video = _recordings(folder / "Video", ".mp4")
    trials = []
    for trial, code in enumerate(labels.argmax(axis=0), 1):
        if code % 2 == 0:
            continue  # listening
        label = int(code // 2)
        name = CLASS_NAMES["eav"][label]
        if trial not in audio or trial not in video:
            raise ValueError(f"Missing speaking recording for {folder.name} trial {trial}")
        if audio[trial][1] != name or video[trial][1] != name:
            raise ValueError(f"Emotion mismatch for {folder.name} trial {trial}")
        trials.append((trial, label, audio[trial][0], video[trial][0]))
    counts = np.bincount([item[1] for item in trials], minlength=5)
    if len(audio) != 100 or len(video) != 100 or not np.all(counts == 20):
        raise ValueError(f"Expected 20 speaking trials per emotion in {folder}")
    eeg_path = eeg_dir / f"{folder.name}_eeg.mat"
    if not eeg_path.is_file():
        raise FileNotFoundError(eeg_path)
    return eeg_path, trials


def _eeg(path, trials):
    mat = loadmat(path, variable_names=["seg", "seg1"])
    raw = mat.get("seg1", mat.get("seg"))
    if raw is None or raw.shape != (10000, 30, 200):
        raise ValueError(f"Expected seg or seg1 [10000, 30, 200] in {path}")
    # Match the EAV loader's continuous, channel-wise filter across trials.
    sos = signal.butter(5, (0.5, 45), btype="bandpass", fs=100, output="sos")
    ids = [trial - 1 for trial, *_ in trials]
    windows = np.empty((4 * len(ids), 30, 500), dtype=np.float64)
    for channel in range(30):
        continuous = raw[:, channel, :].T.reshape(-1)
        resampled = signal.resample_poly(continuous, 1, 5)
        filtered = signal.sosfilt(sos, resampled).reshape(200, 2000)
        windows[:, channel] = filtered[ids].reshape(-1, 500)
    return windows


def _waveforms(path):
    import torch
    from torchaudio.functional import resample

    rate, wave = wavfile.read(path)
    if wave.dtype.kind in "iu":
        scale = 2 ** (wave.dtype.itemsize * 8 - 1)
        wave = (wave.astype(np.float32) - (scale if wave.dtype.kind == "u" else 0)) / scale
    if wave.ndim == 2:
        wave = wave.mean(axis=1)
    samples = resample(torch.as_tensor(wave, dtype=torch.float32), rate, 16000).numpy()
    if len(samples) < 320000:
        raise ValueError(f"Expected at least 20 seconds in {path}")
    return samples[:320000].reshape(4, 80000)


def _clips(path, detector):
    import cv2

    video = cv2.VideoCapture(str(path))
    try:
        if not video.isOpened() or not np.isclose(video.get(cv2.CAP_PROP_FPS), 30, atol=0.1):
            raise ValueError(f"Expected an EAV video at 30 fps in {path}")
        selected = set(np.linspace(0, 149, 32, dtype=int))
        for _ in range(4):
            frames = []
            for index in range(150):
                if not video.grab():
                    raise ValueError(f"Video shorter than 20 seconds in {path}")
                if index in selected:
                    ok, frame = video.retrieve()
                    if not ok:
                        raise ValueError(f"Could not decode {path}")
                    frames.append(frame)
            # Original caches pass OpenCV BGR frames to MTCNN and OpenFace.
            faces, scores = detector(np.stack(frames), return_prob=True)
            for i, (face, score) in enumerate(zip(faces, scores)):
                if face is None or score is None or score <= 0.3:
                    frames[i] = cv2.resize(frames[i], (224, 224))
                else:
                    pixels = (face + 1) * 127.5
                    frames[i] = pixels.permute(1, 2, 0).cpu().numpy().astype(np.uint8)
            yield frames
    finally:
        video.release()


def _pack(features, labels):
    """Preserve the EAV 56/24 per-class file convention. Loaders join both halves."""
    by_class = [np.flatnonzero(labels == label) for label in range(5)]
    first = np.concatenate([ids[:56] for ids in by_class])
    last = np.concatenate([ids[56:] for ids in by_class])
    if len(features) != len(labels):
        raise ValueError("Feature and label counts differ")
    return features[first], labels[first], features[last], labels[last]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Extracted raw EAV directory")
    parser.add_argument("--root", type=Path, help="New output directory for aligned caches")
    parser.add_argument("--openface", type=Path, help="Path to OpenFace FeatureExtraction")
    parser.add_argument("--subjects", type=int, nargs="+", choices=range(1, 43), default=range(1, 43))
    parser.add_argument("--device", help="MTCNN device, e.g. cpu or cuda:0")
    parser.add_argument("--check", action="store_true", help="Check file names and labels without writing")
    args = parser.parse_args()
    if not args.check and (not args.root or not args.openface or not args.openface.is_file()):
        parser.error("Provide --root and a valid --openface executable, or use --check")

    index = {sid: trial_index(args.source, sid) for sid in args.subjects}
    print(f"Validated {len(index)} subjects with 100 aligned speaking trials each.", flush=True)
    if args.check:
        return

    import opensmile
    import torch
    from facenet_pytorch import MTCNN

    detector = MTCNN(image_size=224, device=args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    smile = opensmile.Smile(feature_set=opensmile.FeatureSet.eGeMAPSv02,
                            feature_level=opensmile.FeatureLevel.LowLevelDescriptors)
    for subject, (eeg_path, trials) in index.items():
        print(f"Preparing subject {subject}", flush=True)
        paths = {key: args.root / pattern.format(subject) for key, pattern in EAV_FILES.items()}
        labels = np.repeat([trial[1] for trial in trials], 4)
        if not paths["eeg"].exists():
            _save(paths["eeg"], _pack(_eeg(eeg_path, trials), labels))
        if not paths["audio"].exists():
            audio = [_audio(wave, smile) for _, _, path, _ in trials for wave in _waveforms(path)]
            _save(paths["audio"], _pack(np.stack(audio), labels))
        if not paths["video"].exists():
            features = []
            for i, (_, _, _, path) in enumerate(trials, 1):
                features.extend(_video(clip, args.openface.resolve()) for clip in _clips(path, detector))
                if i % 10 == 0:
                    print(f"Subject {subject} video {i}/{len(trials)}", flush=True)
            _save(paths["video"], _pack(np.stack(features), labels))


if __name__ == "__main__":
    main()
