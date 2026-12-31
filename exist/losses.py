"""Joint teacher supervision and EEG-to-EEG distillation (Eqs. 5, 8–10)."""

from torch import Tensor
from torch.nn import functional as F


def teacher_loss(output: dict[str, Tensor], labels: Tensor, *, av=1.0, eeg=1.0) -> Tensor:
    """Supervise both the explicit modality classifier and the guided EEG classifier."""
    return av * F.cross_entropy(output["av_logits"], labels) + eeg * F.cross_entropy(
        output["logits"], labels
    )


def attention_kl(student: dict, teacher: dict, name: str, *, original=True) -> Tensor:
    """Average KL(teacher || student) across all distributions along the last axis."""
    target = teacher[name].detach()
    if original:
        # Preserve the numerical floor used by the original training scripts.
        log_prob = student[name].clamp_min(1e-8).log()
        target = target.clamp_min(1e-8)
    else:
        log_prob = F.log_softmax(student[f"{name}_logits"], dim=-1)
    if log_prob.shape != target.shape:
        raise ValueError(f"Incompatible {name} distributions: {log_prob.shape} vs {target.shape}")
    return F.kl_div(log_prob, target, reduction="none").sum(dim=-1).mean()


def student_loss(student: dict, teacher: dict, labels: Tensor, *,
                 cdd: float, edd: float, original=True) -> Tensor:
    """CDD averages B × K × N rows. EDD averages B temporal distributions."""
    spatial = attention_kl(student, teacher, "spatial", original=original)
    temporal = attention_kl(student, teacher, "temporal", original=original)
    return F.cross_entropy(student["logits"], labels) + cdd * spatial + edd * temporal
