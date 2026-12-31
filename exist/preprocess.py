"""Extract PME4 features or convert prepared EAV pickles. For raw EAV use exist.prepare_eav."""

import argparse
import csv
import pickle
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from scipy import signal

from .data import EAV_FILES, pme4_folder, pme4_trials


def _save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        if path.suffix == ".npy":
            np.save(stream, data, allow_pickle=False)
        else:
            pickle.dump(data, stream, protocol=pickle.HIGHEST_PROTOCOL)
    Path(stream.name).replace(path)


def _pme4(root, smile, original, *, check=False, selected=None):
    subjects = pme4_trials(root)
    if selected:
        missing = set(selected) - subjects.keys()
        if missing:
            raise ValueError(f"No target trials in the PME4 CSV for subjects {sorted(missing)}")
        subjects = {subject: subjects[subject] for subject in selected}
    if not subjects:
        raise ValueError("PME4_dataset_configs.csv has no trials for the four target emotions")
    for subject, trials in subjects.items():
        sid = f"s{subject:02d}"
        print(f"{'Checking' if check else 'Preparing'} {sid} ({len(trials)} trials)", flush=True)
        for trial in trials:
            tid = f"t{trial:03d}"
            source = pme4_folder(root, sid, tid)
            prefix = f"{sid}_{tid}"
            wav = source / f"{prefix}.wav"
            suffix = "raw_eeg_5kHz" if original else "processed_eeg_1kHz"
            eeg = source / f"{prefix}_{suffix}.npy"
            if check:
                for path in (wav, eeg):
                    if not path.is_file():
                        raise FileNotFoundError(f"Missing {path}. Check the extracted subject archives.")
                continue
            out = root / "extracted" / sid / tid
            audio_path = out / f"{prefix}_opensmile_egemaps_1s_4s.npy"
            if not audio_path.exists():
                frame = smile.process_file(str(wav), start=1.0, end=4.0)
                if frame.values.ndim != 2 or not len(frame.values) or frame.values.shape[1] != 25:
                    raise ValueError(f"Expected 25 eGeMAPSv02 descriptors per frame for {wav}")
                _save(audio_path, np.nan_to_num(frame.values).astype(np.float32))

            if original:
                eeg_path = out / f"{prefix}_processed_eeg_1kHz_0.5_45.npy"
                if not eeg_path.exists():
                    raw = np.load(eeg, allow_pickle=False)
                    sos = signal.butter(4, [0.5, 45], fs=5000, btype="bandpass", output="sos")
                    filtered = signal.sosfiltfilt(sos, raw, axis=-1)
                    downsampled = signal.decimate(filtered, 5, ftype="iir", axis=-1, zero_phase=True)
                    _save(eeg_path, downsampled.astype(np.float32))
            elif not eeg.is_file():
                raise FileNotFoundError(f"Missing distributed 1 kHz EEG for {prefix} in {source}")
    print(f"{len(subjects)} subjects, {sum(map(len, subjects.values()))} PME4 trials")


def _audio(waveform, smile):
    values = smile.process_signal(np.asarray(waveform).reshape(1, -1), 16000).values
    if len(values) < 2:
        raise ValueError("Too few openSMILE frames in audio trial")
    return signal.resample(np.nan_to_num(values), 32, axis=0).astype(np.float32)


def _openface_csv(path):
    # Preserve OpenFace column order, with one row for every sampled frame.
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream, skipinitialspace=True)
        names = [
            name for name in reader.fieldnames
            if name.startswith(("gaze_", "x_", "y_")) or
            (name.startswith("AU") and name.endswith("_r"))
        ]
        if len(names) != 161:
            raise ValueError(f"Expected 161 OpenFace features, got {len(names)}")
        features = np.zeros((32, 161), dtype=np.float32)
        for row in reader:
            i = int(row["frame"]) - 1
            if 0 <= i < len(features) and int(row["success"]):
                features[i] = [float(row[name]) for name in names]
    for j, name in enumerate(names):
        if name.startswith("gaze_"):
            features[:, j] = features[:, j].clip(-1, 1)
        else:
            scale = 5 if name.startswith("AU") else 224
            features[:, j] = features[:, j].clip(0, scale) / scale
    return features


def _video(frames, executable):
    import cv2

    if not len(frames):
        raise ValueError("Empty EAV video trial")
    with tempfile.TemporaryDirectory() as tmp:
        images, output = Path(tmp) / "frames", Path(tmp) / "out"
        images.mkdir()
        output.mkdir()
        indices = np.linspace(0, len(frames) - 1, 32).round().astype(int)
        for i, index in enumerate(indices):
            image = np.asarray(frames[index])
            if image.dtype.kind == "f" and image.max() <= 1:
                image = image * 255
            image = cv2.resize(image.astype(np.uint8), (224, 224))
            if not cv2.imwrite(str(images / f"{i:06d}.jpg"), image):
                raise OSError("Failed to write a temporary video frame")
        subprocess.run(
            [str(executable), "-fdir", str(images), "-out_dir", str(output),
             "-aus", "-2Dfp", "-gaze", "-noimgout", "-nomask"],
            check=True, timeout=600, stdout=subprocess.DEVNULL,
        )
        return _openface_csv(output / "frames.csv")


def _eav(root, smile, openface):
    vision = "Vision32Frame" if (root / "Vision32Frame").is_dir() else "Vision"
    for subject in range(1, 43):
        print(f"Preparing EAV subject {subject:02d}", flush=True)
        for key, folder, suffix in (("audio", "Audio", "aud"), ("video", vision, "vis")):
            path = root / EAV_FILES[key].format(subject)
            if path.exists():
                continue
            if key == "video" and openface is None:
                raise ValueError("Provide --openface /path/to/FeatureExtraction for EAV video")
            source = root / folder / f"subject_{subject:02d}_{suffix}.pkl"
            with source.open("rb") as stream:
                x1, y1, x2, y2 = pickle.load(stream)
            if key == "audio":
                a = np.stack([_audio(wave, smile) for wave in x1])
                b = np.stack([_audio(wave, smile) for wave in x2])
            else:
                a = [_video(frames, openface) for frames in x1]
                b = [_video(frames, openface) for frames in x2]
            _save(path, (a, y1, b, y2))
            del x1, x2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["eav", "pme4"], required=True)
    parser.add_argument("--root", type=Path, required=True, help="Dataset root for source and cached features")
    parser.add_argument("--openface", type=Path, help="OpenFace FeatureExtraction executable for EAV")
    parser.add_argument("--check", action="store_true", help="Check PME4 source files without writing")
    parser.add_argument("--subjects", type=int, nargs="+", choices=range(1, 12),
                        help="Prepare a subset of PME4 subjects")
    parser.add_argument("--profile", choices=["original", "paper"], default="original",
                        help="Use the same profile as training for PME4 EEG preprocessing")
    args = parser.parse_args()
    if args.subjects and args.dataset != "pme4":
        parser.error("For raw EAV use python -m exist.prepare_eav --subjects ...")
    if args.check:
        if args.dataset != "pme4":
            parser.error("Use python -m exist.prepare_eav --source PATH --check for raw EAV")
        _pme4(args.root, None, args.profile == "original", check=True, selected=args.subjects)
        return

    import opensmile

    smile = opensmile.Smile(
        feature_set=opensmile.FeatureSet.eGeMAPSv02,
        feature_level=opensmile.FeatureLevel.LowLevelDescriptors,
    )
    if args.dataset == "eav":
        _eav(args.root, smile, args.openface)
    else:
        _pme4(args.root, smile, args.profile == "original", selected=args.subjects)


if __name__ == "__main__":
    main()
