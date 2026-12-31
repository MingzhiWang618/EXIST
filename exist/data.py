"""Subject-independent EXIST data loading and EEG-only input preparation.

EAV uses trusted subject pickle files. PME4 uses the released trial CSV and
NumPy arrays. Run `python -m exist.preprocess --help` to prepare AV features.
"""

import csv
import pickle
import warnings
from pathlib import Path

import numpy as np
import torch
from scipy.integrate import simpson
from scipy.signal import welch
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler


CLASS_NAMES = {
    "eav": ("neutral", "sadness", "anger", "happiness", "calmness"),
    "pme4": ("happy", "anger", "fear", "sad"),
}
PME4_LABELS = {name: i for i, name in enumerate(CLASS_NAMES["pme4"])}
BANDS = ((1, 4), (4, 8), (8, 14), (14, 30), (30, 45))
EAV_FILES = {
    "eeg": "EEG/subject_{:02d}_eeg.pkl",
    "audio": "Audio_OpenSmile_32frame_raw/subject_{:02d}_aud_egemaps_32f_raw.pkl",
    "video": "Vision_OpenFace/subject_{:02d}_vis_openface.pkl",
}


def subject_split(dataset, split="original"):
    """Return train, validation and test subject IDs, independently of training RNG."""
    if dataset == "eav":
        count, n_train, n_val = 42, 25, 8
        if split == "original":
            return (
                [2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 18, 19, 24, 25, 28, 29,
                 33, 34, 35, 36, 37, 39, 40, 42],
                [10, 14, 15, 16, 20, 22, 31, 32],
                [1, 17, 21, 23, 26, 27, 30, 38, 41],
            )
    elif dataset == "pme4":
        count, n_train, n_val = 11, 7, 2
        if split == "original":
            return [9, 10, 3, 4, 6, 7, 11], [1, 2], [5, 8]
    else:
        raise ValueError("dataset must be 'eav' or 'pme4'")
    if not str(split).isdecimal():
        raise ValueError("split must be 'original' or a non-negative integer")
    subjects = list(range(1, count + 1))
    np.random.RandomState(100 + int(split)).shuffle(subjects)
    boundary = n_train + n_val
    return sorted(subjects[:n_train]), sorted(subjects[n_train:boundary]), sorted(subjects[boundary:])


def _de(dataset, raw, original=True):
    """Differential entropy on five non-overlapping one-second windows."""
    channels, fs, n_bands = {"eav": (30, 100, 5), "pme4": (8, 1000, 5 if original else 4)}[dataset]
    raw = np.asarray(raw, dtype=np.float32 if dataset == "pme4" else None)
    if raw.ndim != 3 or raw.shape[1:] != (channels, 5 * fs) or not len(raw):
        raise ValueError(f"Expected raw {dataset} EEG [N, {channels}, {5 * fs}], got {raw.shape}")
    if not np.isfinite(raw).all():
        raise ValueError("Non-finite EEG values")
    windows = raw.reshape(len(raw), channels, 5, fs).transpose(0, 2, 1, 3)
    freq, psd = welch(windows, fs=fs, nperseg=fs, noverlap=fs // 2, axis=-1)
    features = np.empty((*windows.shape[:-1], n_bands), dtype=np.float32)
    for i, (low, high) in enumerate(BANDS[:n_bands]):
        mask = (freq >= low) & (freq <= high)
        power = simpson(psd[..., mask], x=freq[mask], axis=-1)
        features[..., i] = 0.5 * np.log(2 * np.pi * np.e * (power + 1e-8))
    return features


def _eeg_inputs(dataset, de, eeg_stats):
    mean, std = (torch.as_tensor(eeg_stats[key]).cpu().numpy() for key in ("mean", "std"))
    normalized = (de - mean) / std
    # The original EAV loader constructs its graph before z-scoring, PME4 after.
    values = de if dataset == "eav" else normalized
    centered = values - values.mean(axis=-1, keepdims=True)
    norms = np.linalg.norm(centered, axis=-1, keepdims=True)
    unit = np.divide(centered, norms, out=np.zeros_like(centered), where=norms > 0)
    pcc = (unit @ unit.swapaxes(-1, -2)).clip(-1, 1)
    return torch.from_numpy(normalized), torch.from_numpy(pcc)


def prepare_eeg(dataset, raw, eeg_stats, *, original=True):
    """Convert a batch of five-second EEG trials to student inputs (EEG, PCC).

    Pass a NumPy array or CPU tensor [N, 30, 500] for EAV or [N, 8, 5000]
    for PME4 and the training dataset's eeg_stats from the checkpoint.
    """
    return _eeg_inputs(dataset, _de(dataset, raw, original), eeg_stats)


def _eav(root, subjects, eeg_only):
    rows = {"eeg": [], "y": []}
    if not eeg_only:
        rows.update(audio=[], video=[])
    for subject in subjects:
        for key in ("eeg",) if eeg_only else EAV_FILES:
            path = root / EAV_FILES[key].format(subject)
            with path.open("rb") as stream:
                x1, y1, x2, y2 = pickle.load(stream)
            # Both within-subject partitions belong to the same subject split.
            labels = np.concatenate((y1, y2)).reshape(-1)
            if len(x1) != len(y1) or len(x2) != len(y2):
                raise ValueError(f"Sample and label counts differ in {path}")
            if key == "eeg":
                rows["y"].append(labels)
                rows["eeg"].append(_de("eav", np.concatenate((x1, x2))))
            elif not np.array_equal(labels, rows["y"][-1]):
                raise ValueError(f"Trial labels do not match EEG in {path}")
            elif key == "audio":
                rows["audio"].extend((*x1, *x2))
            else:
                for frames in (*x1, *x2):
                    rows["video"].append(np.where(np.abs(frames) > 1000, 0, frames))
    rows["y"] = np.concatenate(rows["y"])
    rows["eeg"] = np.concatenate(rows["eeg"])
    return rows


def pme4_trials(root):
    """Index the four target emotions from original or re-exported CSVs."""
    trials = {}
    with (root / "PME4_dataset_configs.csv").open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            row = {k.strip(): v for k, v in row.items()}
            emotion = row["emotion"].strip().lower()
            if emotion not in PME4_LABELS:
                continue
            subject = int(row.get("subject_id") or row["subject"])
            trial = int(row.get("trial_id") or row["trial"])
            group = trials.setdefault(subject, {})
            if trial in group:
                raise ValueError(f"Duplicate PME4 trial {subject}/{trial}")
            group[trial] = PME4_LABELS[emotion]
    return trials


def pme4_folder(root, sid, tid):
    """Handle both nested subject archives and the flat extracted release."""
    for folder in (root / sid / sid / tid, root / sid / tid, root / "extracted" / sid / tid):
        if folder.is_dir():
            return folder
    return root / sid / tid


def _pme4(root, subjects, eeg_only, trials, original, *, paired=True, trial_ids=None):
    features, audio, labels, ids = [], [], [], []
    requested = set(trial_ids) if trial_ids is not None else None
    skipped = 0
    for subject in subjects:
        sid = f"s{subject:02d}"
        raw = []
        for trial, label in trials.get(subject, {}).items():
            tid = f"t{trial:03d}"
            prefix = f"{sid}_{tid}"
            if requested is not None and prefix not in requested:
                continue
            cache = root / "extracted" / sid / tid
            if original:
                eeg_path = cache / f"{prefix}_processed_eeg_1kHz_0.5_45.npy"
            else:
                eeg_path = pme4_folder(root, sid, tid) / f"{prefix}_processed_eeg_1kHz.npy"
            audio_path = cache / f"{prefix}_opensmile_egemaps_1s_4s.npy"
            # Keep the evaluation cohort identical without reading audio at inference.
            if not eeg_path.is_file() or (paired and not audio_path.is_file()):
                skipped += 1
                continue
            raw.append(np.load(eeg_path, allow_pickle=False)[:, :5000].astype(np.float32))
            if not eeg_only:
                audio.append(np.load(audio_path, allow_pickle=False))
            labels.append(label)
            ids.append(prefix)
        if not raw:
            raise ValueError(f"No usable trials for {sid}. Check the data root and preprocessing mode.")
        features.append(_de("pme4", np.stack(raw), original))
    if requested is not None and (set(ids) != requested or len(ids) != len(trial_ids)):
        raise ValueError("PME4 test trials differ from the checkpoint cohort")
    if skipped:
        warnings.warn(f"Skipped {skipped} incomplete PME4 trials", stacklevel=2)
    rows = {"eeg": np.concatenate(features), "y": np.asarray(labels), "trial_ids": ids}
    if not eeg_only:
        rows["audio"] = audio
    return rows


def _stats(x, axis):
    mean, std = x.mean(axis=axis, keepdims=True), x.std(axis=axis, keepdims=True)
    std[std < 1e-8] = 1
    return mean, std


def _normalize_sequences(parts, key, width):
    sequences = parts[0][key]
    length = (min if key == "audio" else max)(map(len, sequences))
    if key == "video":
        mean, std = _stats(np.concatenate(sequences), 0)
    for index, part in enumerate(parts):
        values = np.zeros((len(part["y"]), length, width), dtype=np.float32)
        for i, seq in enumerate(part.pop(key)):
            if seq.ndim != 2 or seq.shape[1] != width or not len(seq) or not np.isfinite(seq).all():
                raise ValueError(f"Invalid {key} feature sequence at index {i}, expected [T, {width}]")
            seq = seq[:length]
            values[i, :len(seq)] = (seq - mean) / std if key == "video" else seq
        if key == "audio":
            if index == 0:
                mean, std = _stats(values, (0, 1))
            values -= mean
            values /= std
        part[key] = torch.from_numpy(values)


class _Trials(Dataset):
    def __init__(self, tensors, eeg_stats):
        self.trial_ids = tensors.pop("trial_ids", None)
        self.tensors = tensors
        self.eeg_stats = eeg_stats

    def __len__(self):
        return len(self.tensors["y"])

    def __getitem__(self, index):
        return {key: tensor[index] for key, tensor in self.tensors.items()}


def make_loaders(dataset, root, split="original", batch_size=64, seed=2024, workers=0,
                 *, eeg_only=False, original=True):
    """Build aligned train/validation/test batches with training-only statistics."""
    root = Path(root)
    groups = subject_split(dataset, split)
    if batch_size < 2:
        raise ValueError("Training with batch normalization requires batch_size >= 2")
    if dataset == "eav":
        parts = [_eav(root, subjects, eeg_only) for subjects in groups]
    else:
        trials = pme4_trials(root)
        parts = [_pme4(root, subjects, eeg_only, trials, original) for subjects in groups]
    mean, std = _stats(parts[0]["eeg"], 0 if dataset == "eav" else (0, 1))
    stats = {"mean": torch.from_numpy(mean), "std": torch.from_numpy(std)}
    if not eeg_only:
        _normalize_sequences(parts, "audio", 25)
        if dataset == "eav":
            _normalize_sequences(parts, "video", 161)

    loaders = []
    for i, part in enumerate(parts):
        part["eeg"], part["pcc"] = _eeg_inputs(dataset, part["eeg"], stats)
        part["y"] = torch.as_tensor(part["y"], dtype=torch.long)
        if part["y"].min() < 0 or part["y"].max() >= len(CLASS_NAMES[dataset]):
            raise ValueError("Out-of-range class labels")
        data = _Trials(part, stats)
        loaders.append(DataLoader(
            data, batch_size=batch_size, shuffle=i == 0, num_workers=workers,
            generator=torch.Generator().manual_seed(seed + i),
            drop_last=i == 0 and (len(data) % batch_size == 1 or
                                  (original and dataset == "pme4" and len(data) > batch_size)),
        ))
    return tuple(loaders)


def make_test_loader(dataset, root, split, eeg_stats, batch_size=64, workers=0,
                     *, original=True, trial_ids=None):
    """Evaluate held-out EEG with checkpoint statistics and no AV file access.

    Supply saved PME4 trial_ids to recover the exact paired cohort. Otherwise
    all available EEG trials for the held-out subjects are used.
    """
    root = Path(root)
    subjects = subject_split(dataset, split)[2]
    if dataset == "eav":
        part = _eav(root, subjects, eeg_only=True)
    else:
        part = _pme4(root, subjects, True, pme4_trials(root), original,
                     paired=False, trial_ids=trial_ids)
    part["eeg"], part["pcc"] = _eeg_inputs(dataset, part["eeg"], eeg_stats)
    part["y"] = torch.as_tensor(part["y"], dtype=torch.long)
    return DataLoader(_Trials(part, eeg_stats), batch_size=batch_size, num_workers=workers)


def teacher_loader(train_loader, seed):
    """Use the original PME4 teacher's inverse-frequency, replacement sampler."""
    labels = train_loader.dataset.tensors["y"]
    counts = torch.bincount(labels)
    generator = torch.Generator().manual_seed(seed)
    sampler = WeightedRandomSampler(
        1.0 / counts[labels].double(), len(labels), replacement=True, generator=generator,
    )
    return DataLoader(
        train_loader.dataset, batch_size=train_loader.batch_size, sampler=sampler,
        num_workers=train_loader.num_workers, drop_last=train_loader.drop_last,
        generator=generator,
    )
