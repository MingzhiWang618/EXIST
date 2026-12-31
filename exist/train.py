"""Train the guided teacher, then distill its attention into an EEG-only student."""

import argparse
import json
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from torch import nn

from .data import CLASS_NAMES, make_loaders, subject_split, teacher_loader
from .losses import student_loss, teacher_loss
from .model import Student, Teacher


@dataclass(frozen=True)
class Settings:
    """One training run. Subject selection and optimization use independent seeds."""

    dataset: str
    split: str
    seed: int
    original: bool
    cdd: float
    edd: float
    temperature: float
    epochs: int
    patience: int
    batch_size: int
    teacher_lr: float
    student_lr: float
    weight_decay: float

    @property
    def metric(self):
        return "balanced_accuracy" if self.original and self.dataset == "pme4" else "accuracy"

    @classmethod
    def from_args(cls, args, split, seed):
        original = args.profile == "original"
        legacy_pme4 = original and args.dataset == "pme4"
        cdd, edd = (0.85, 4.15) if original else (2.0, 0.1)
        return cls(
            dataset=args.dataset, split=split, seed=seed, original=original,
            cdd=cdd if args.cdd is None else args.cdd,
            edd=edd if args.edd is None else args.edd,
            temperature=args.temperature, epochs=args.epochs,
            patience=args.patience or (30 if legacy_pme4 else 20),
            batch_size=args.batch_size,
            teacher_lr=args.teacher_lr or (1e-4 if legacy_pme4 else 5e-4),
            student_lr=args.student_lr,
            weight_decay=1e-2 if legacy_pme4 else 1e-3,
        )


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def guided_forward(teacher, batch, device):
    video = batch["video"].to(device) if "video" in batch else None
    return teacher(batch["eeg"], batch["pcc"], batch["audio"].to(device), video)


def train_epoch(model, loader, optimizer, device, cfg, teacher=None):
    model.train()
    total, count = 0.0, 0
    for batch in loader:
        for key in ("eeg", "pcc", "y"):
            batch[key] = batch[key].to(device)
        optimizer.zero_grad(set_to_none=True)
        if teacher is None:
            output = guided_forward(model, batch, device)
            av, eeg = (0.3, 0.7) if cfg.original and cfg.dataset == "eav" else (1.0, 1.0)
            loss = teacher_loss(output, batch["y"], av=av, eeg=eeg)
        else:
            with torch.no_grad():
                target = guided_forward(teacher, batch, device)
            output = model(batch["eeg"], batch["pcc"])
            loss = student_loss(output, target, batch["y"], cdd=cfg.cdd,
                                edd=cfg.edd, original=cfg.original)
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite training loss. Check input features and parameters.")
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        total += loss.item() * len(batch["y"])
        count += len(batch["y"])
    if not count:
        raise ValueError("No training batches. Check dataset size and batch size.")
    return total / count


@torch.inference_mode()
def evaluate(model, loader, device):
    """Student predictions use only EEG and its PCC, even if AV is available."""
    model.eval()
    truth, predicted = [], []
    for batch in loader:
        batch["eeg"] = batch["eeg"].to(device)
        batch["pcc"] = batch["pcc"].to(device)
        if isinstance(model, Teacher):
            output = guided_forward(model, batch, device)
        else:
            output = model(batch["eeg"], batch["pcc"])
        truth.extend(batch["y"].tolist())
        predicted.extend(output["logits"].argmax(-1).tolist())
    if not truth:
        raise ValueError("No examples in evaluation split")
    return {
        "samples": len(truth),
        "accuracy": float(accuracy_score(truth, predicted)),
        "balanced_accuracy": float(balanced_accuracy_score(truth, predicted)),
        "weighted_f1": float(f1_score(truth, predicted, average="weighted", zero_division=0)),
    }


def fit(model, train, val, cfg, device, path, teacher=None, trial_ids=None):
    """Save the best validation checkpoint. The test set is never used for selection."""
    stage = "teacher" if teacher is None else "student"
    rate = cfg.teacher_lr if teacher is None else cfg.student_lr
    opt = torch.optim.AdamW if cfg.original and teacher is None else torch.optim.Adam
    optimizer = opt(model.parameters(), lr=rate, weight_decay=cfg.weight_decay)
    if teacher is None:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=cfg.epochs, eta_min=rate * 0.01
        )
    else:
        teacher.eval().requires_grad_(False)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="max", factor=0.5, patience=7
        )
    best_score, best_epoch = -1.0, 0
    for epoch in range(1, cfg.epochs + 1):
        loss = train_epoch(model, train, optimizer, device, cfg, teacher)
        score = evaluate(model, val, device)[cfg.metric]
        if teacher is None:
            scheduler.step()
        else:
            scheduler.step(score)
        print(f"{stage} {epoch:03d}  loss={loss:.5f}  val_{cfg.metric}={score:.4f}", flush=True)
        if score > best_score:
            best_score, best_epoch = score, epoch
            checkpoint = {
                "stage": stage, "settings": asdict(cfg), "epoch": epoch,
                "validation": score, "model": model.state_dict(),
                "eeg_stats": train.dataset.eeg_stats, "trial_ids": trial_ids,
            }
            temporary = path.with_suffix(".pt.tmp")
            torch.save(checkpoint, temporary)
            temporary.replace(path)
        if epoch - best_epoch >= cfg.patience:
            break
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["model"])
    return {"epoch": best_epoch, cfg.metric: best_score}


def run(cfg, root, output, device, workers=0, stage="both"):
    profile = "original" if cfg.original else "paper"
    folder = output / cfg.dataset / profile / f"split-{cfg.split}" / f"seed-{cfg.seed}"
    print(f"Run directory: {folder}", flush=True)
    teacher_path = folder / "teacher.pt"
    if stage == "student" and not teacher_path.is_file():
        raise FileNotFoundError(f"Train the teacher first. Missing {teacher_path}")
    train, val, test = make_loaders(
        cfg.dataset, root, cfg.split, cfg.batch_size, cfg.seed, workers, original=cfg.original
    )
    folder.mkdir(parents=True, exist_ok=True)
    set_seed(cfg.seed)
    teacher = Teacher(cfg.dataset, original=cfg.original, temperature=cfg.temperature).to(device)
    if stage == "student":
        saved = torch.load(teacher_path, map_location="cpu", weights_only=True)
        for key in ("dataset", "split", "seed", "original", "temperature"):
            if saved["settings"][key] != getattr(cfg, key):
                raise ValueError(f"Teacher checkpoint has a different {key}")
        for key, tensor in train.dataset.eeg_stats.items():
            if not torch.allclose(saved["eeg_stats"][key], tensor):
                raise ValueError("Training EEG statistics differ from the teacher checkpoint")
        teacher.load_state_dict(saved["model"])
    else:
        batches = teacher_loader(train, cfg.seed) if cfg.original and cfg.dataset == "pme4" else train
        fit(teacher, batches, val, cfg, device, teacher_path)
        if stage == "teacher":
            return

    # Keep student initialization and batch order independent of teacher stopping time.
    set_seed(cfg.seed)
    train.generator.manual_seed(cfg.seed)
    student = Student(cfg.dataset, original=cfg.original, temperature=cfg.temperature).to(device)
    best = fit(student, train, val, cfg, device, folder / "student.pt", teacher=teacher,
               trial_ids=test.dataset.trial_ids)
    result = evaluate(student, test, device)
    groups = subject_split(cfg.dataset, cfg.split)
    report = {
        "settings": asdict(cfg), "subjects": dict(zip(("train", "validation", "test"), groups)),
        "validation": best, "test": result,
    }
    (folder / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print("Student test", json.dumps(result), flush=True)
    return result


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=CLASS_NAMES, required=True)
    parser.add_argument("--root", type=Path, required=True, help="Prepared dataset directory")
    parser.add_argument("--profile", choices=["original", "paper"], default="original")
    parser.add_argument("--split", nargs="+", default=["original"],
                        help="Fixed 'original' partition or one or more random split indices")
    parser.add_argument("--seed", nargs="+", type=int, default=[2024])
    parser.add_argument("--stage", choices=["both", "teacher", "student"], default="both")
    parser.add_argument("--output", type=Path, default=Path("runs"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=150, help="Maximum epochs per stage")
    parser.add_argument("--patience", type=int)
    parser.add_argument("--teacher-lr", type=float)
    parser.add_argument("--student-lr", type=float, default=5e-4)
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--cdd", type=float, help="Spatial KL coefficient")
    parser.add_argument("--edd", type=float, help="Temporal KL coefficient")
    args = parser.parse_args(argv)
    if args.batch_size < 2 or args.workers < 0:
        parser.error("Use --batch-size >= 2 and --workers >= 0")
    for key in ("epochs", "patience", "teacher_lr", "student_lr", "temperature", "cdd", "edd"):
        value = getattr(args, key)
        if value is not None and (not math.isfinite(value) or value <= 0):
            parser.error(f"--{key.replace('_', '-')} must be positive and finite")
    for split in args.split:
        try:
            subject_split(args.dataset, split)
        except ValueError as error:
            parser.error(str(error))
    if any(seed < 0 or seed >= 2**32 for seed in args.seed):
        parser.error("Each seed must be an unsigned 32-bit integer")
    if len(set(args.split)) != len(args.split) or len(set(args.seed)) != len(args.seed):
        parser.error("Supply distinct splits and seeds")
    return args


def main(argv=None):
    args = parse_args(argv)
    results = []
    for split in args.split:
        for seed in args.seed:
            cfg = Settings.from_args(args, split, seed)
            result = run(cfg, args.root, args.output, args.device, args.workers, args.stage)
            if result is not None:
                results.append(result)
    if len(results) > 1:
        for key in ("accuracy", "balanced_accuracy", "weighted_f1"):
            scores = np.array([row[key] for row in results]) * 100
            print(f"{key} ({len(scores)} runs): {scores.mean():.2f} ± {scores.std():.2f}%")


if __name__ == "__main__":
    main()
