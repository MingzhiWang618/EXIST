"""Export the exact input tensors used by EXIST for each subject partition."""

import argparse
import tempfile
from pathlib import Path

import numpy as np

from .data import CLASS_NAMES, make_loaders, subject_split


def export(dataset, root, output, *, profile="original", split="original"):
    """Write unshuffled examples, labels and the training EEG normalization statistics."""
    groups = subject_split(dataset, split)
    folder = Path(output) / dataset / profile / f"split-{split}"
    loaders = make_loaders(dataset, root, split, original=profile == "original")
    folder.mkdir(parents=True, exist_ok=True)
    for name, loader, subjects in zip(("train", "val", "test"), loaders, groups):
        data = loader.dataset
        tensors = {key: t.numpy() for key, t in data.tensors.items()}
        metadata = {
            "subjects": np.asarray(subjects),
            "classes": np.asarray(CLASS_NAMES[dataset]),
            "eeg_mean": data.eeg_stats["mean"].numpy(),
            "eeg_std": data.eeg_stats["std"].numpy(),
        }
        if data.trial_ids is not None:
            metadata["trial_ids"] = np.asarray(data.trial_ids)
        if not all(np.isfinite(t).all() for t in tensors.values()):
            raise ValueError(f"Non-finite features in {name}")
        path = folder / f"{name}.npz"
        with tempfile.NamedTemporaryFile(dir=folder, delete=False) as stream:
            np.savez(stream, **tensors, **metadata)
        Path(stream.name).replace(path)
        print(path, {key: t.shape for key, t in tensors.items()}, flush=True)
    return folder


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=CLASS_NAMES, required=True)
    parser.add_argument("--root", type=Path, required=True, help="Prepared dataset directory")
    parser.add_argument("--profile", choices=["original", "paper"], default="original")
    parser.add_argument("--split", default="original", help="Match the training partition")
    parser.add_argument("--output", type=Path, default=Path("features"))
    args = parser.parse_args()
    export(args.dataset, args.root, args.output, profile=args.profile, split=args.split)


if __name__ == "__main__":
    main()
