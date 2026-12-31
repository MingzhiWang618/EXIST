"""Evaluate held-out subjects or classify five-second EEG trials from a NumPy file."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .data import CLASS_NAMES, make_test_loader, prepare_eeg
from .model import Student
from .train import evaluate


def load_student(path, device="cpu"):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint["stage"] != "student":
        raise ValueError("EEG-only inference requires a student checkpoint")
    cfg = checkpoint["settings"]
    model = Student(cfg["dataset"], original=cfg["original"], temperature=cfg["temperature"])
    model.load_state_dict(checkpoint["model"])
    return model.to(device).eval(), checkpoint


@torch.inference_mode()
def predict(model, checkpoint, trials, batch_size=64):
    """Return per-class probabilities in CLASS_NAMES order without loading AV data."""
    cfg = checkpoint["settings"]
    device = next(model.parameters()).device
    if trials.ndim == 2:
        trials = trials[None]
    if trials.ndim != 3 or not len(trials):
        raise ValueError("Expected EEG [trials, channels, samples] or [channels, samples]")
    batches = []
    for start in range(0, len(trials), batch_size):
        eeg, pcc = prepare_eeg(cfg["dataset"], trials[start:start + batch_size],
                               checkpoint["eeg_stats"], original=cfg["original"])
        output = model(eeg.to(device), pcc.to(device))
        batches.append(output["logits"].softmax(-1).cpu())
    return torch.cat(batches)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--root", type=Path, help="Held-out EEG and labels from the dataset")
    inputs.add_argument("--eeg", type=Path, help="Five-second EEG trials in .npy format")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args(argv)
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    model, checkpoint = load_student(args.checkpoint, args.device)
    cfg = checkpoint["settings"]
    if args.root:
        loader = make_test_loader(
            cfg["dataset"], args.root, cfg["split"], checkpoint["eeg_stats"],
            batch_size=args.batch_size, original=cfg["original"], trial_ids=checkpoint["trial_ids"],
        )
        print(json.dumps(evaluate(model, loader, args.device), indent=2))
    else:
        trials = np.load(args.eeg, allow_pickle=False, mmap_mode="r")
        names = CLASS_NAMES[cfg["dataset"]]
        for i, probs in enumerate(predict(model, checkpoint, trials, args.batch_size)):
            print(json.dumps({"trial": i, "prediction": names[probs.argmax().item()],
                              "probabilities": dict(zip(names, probs.tolist()))}))


if __name__ == "__main__":
    main()
