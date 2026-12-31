"""EXIST teacher and EEG-only student (Section 3 and Table A.1).

The original configuration uses a 32-wide teacher spatial projection, linear
temporal scoring and five PME4 bands. Pass original=False for the paper profile.
"""

import math

import torch
from torch import Tensor, nn


def _linear(inputs: int, outputs: int, *, bias: bool = True) -> nn.Linear:
    layer = nn.Linear(inputs, outputs, bias=bias)
    nn.init.xavier_uniform_(layer.weight)
    if bias:
        nn.init.zeros_(layer.bias)
    return layer


def _classifier(inputs: int, hidden: tuple[int, ...], classes: int, dropout: float):
    layers = []
    for width in hidden:
        layers.extend([
            _linear(inputs, width), nn.BatchNorm1d(width), nn.ReLU(), nn.Dropout(dropout)
        ])
        inputs = width
    return nn.Sequential(*layers, _linear(inputs, classes))


def _init_pme4_teacher(layer: nn.Module):
    """Initialization from the original audio-guided experiment."""
    if isinstance(layer, nn.Linear):
        nn.init.xavier_uniform_(layer.weight)
        if layer.bias is not None:
            nn.init.zeros_(layer.bias)
    elif isinstance(layer, nn.LSTM):
        for name, param in layer.named_parameters():
            if "weight_ih" in name:
                nn.init.xavier_uniform_(param)
            elif "weight_hh" in name:
                nn.init.orthogonal_(param)
            else:
                nn.init.zeros_(param)


class ModalityEncoder(nn.Module):
    """Encode a sequence of OpenSMILE or OpenFace vectors into one trial context."""

    def __init__(self, features: int, hidden: int, layers: int, dropout: float):
        super().__init__()
        self.lstm = nn.LSTM(
            features, hidden, num_layers=layers, batch_first=True,
            bidirectional=True, dropout=dropout if layers > 1 else 0.0,
        )
        self.score = nn.Linear(2 * hidden, 1, bias=False)
        self.output = nn.Sequential(nn.LayerNorm(2 * hidden), nn.Dropout(dropout))

    def forward(self, frames: Tensor) -> Tensor:
        states, _ = self.lstm(frames)
        weights = self.score(states).softmax(dim=1)
        return self.output((weights * states).sum(dim=1))


class Resonance(nn.Module):
    """Query electrodes (Eq. 2) or temporal states (Eq. 7) with the trial context."""

    def __init__(self, features: int, context_dim: int, width: int = 32):
        super().__init__()
        self.query = _linear(context_dim, width, bias=False)
        self.key = _linear(features, width, bias=False)

    def forward(self, context: Tensor, features: Tensor) -> Tensor:
        return torch.einsum("bd,b...d->b...", self.query(context), self.key(features))


class GraphConv(nn.Module):
    def __init__(self, inputs: int, outputs: int, dropout: float):
        super().__init__()
        self.transform = nn.Sequential(
            _linear(inputs, outputs), nn.LayerNorm(outputs), nn.ReLU(), nn.Dropout(dropout)
        )

    def forward(self, nodes: Tensor, adjacency: Tensor) -> Tensor:
        return self.transform(adjacency @ nodes)


class EEGBackbone(nn.Module):
    """Process DE [B, K, N, F] and per-window PCC [B, K, N, N]."""

    def __init__(
        self, dataset: str, guided: bool, dropout: float, temperature: float, original: bool
    ):
        super().__init__()
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("Spatial attention temperature must be positive and finite")
        if dataset == "eav":
            nodes, bands, classes, hidden = 30, 5, 5, 64
        elif dataset == "pme4":
            nodes, bands, classes, hidden = 8, 5 if original else 4, 4, 128
        else:
            raise ValueError("Expected dataset 'eav' or 'pme4'")
        self.temperature = temperature
        self.nodes = nodes
        self.bands = bands
        width = 32 if guided and original else bands
        projection = nn.Linear if original and dataset == "pme4" and not guided else _linear
        self.query = projection(bands, width, bias=False)
        self.key = projection(bands, width, bias=False)
        if guided:
            # Both encodings yield a 256-dimensional context (EAV 128 + 128, PME4 256).
            self.spatial_guidance = Resonance(bands, 256)
            self.temporal_guidance = Resonance(2 * hidden, 256)

        self.gcn1 = GraphConv(bands, 64, dropout)
        self.gcn2 = GraphConv(64, 64, dropout)
        self.lstm = nn.LSTM(nodes * 64, hidden, batch_first=True, bidirectional=True)
        for name, param in self.lstm.named_parameters():
            if "weight" in name:
                nn.init.orthogonal_(param)
            else:
                nn.init.zeros_(param)
                nn.init.ones_(param[hidden:2 * hidden])  # Forget gate
        self.temporal_score = nn.Sequential(
            nn.Linear(2 * hidden, 2 * hidden),
            nn.Identity() if original else nn.Tanh(),
            nn.Linear(2 * hidden, 1, bias=False),
        )
        self.dropout = nn.Dropout(dropout)
        self.classifier = _classifier(2 * hidden, (hidden if guided else 64,), classes, dropout)

    def forward(
        self, eeg: Tensor, pcc: Tensor, context: Tensor | None
    ) -> tuple[Tensor, dict[str, Tensor]]:
        if eeg.ndim != 4 or eeg.shape[-2:] != (self.nodes, self.bands):
            raise ValueError(f"Expected EEG [batch, windows, {self.nodes}, {self.bands}]")
        if pcc.shape != (*eeg.shape[:2], self.nodes, self.nodes):
            raise ValueError("Expected one square PCC matrix per EEG window")

        # Eqs. 1–3. Each key electrode gets its own offset, shared across queries.
        scores = self.query(eeg) @ self.key(eeg).transpose(-2, -1)
        if context is not None:
            alpha = self.spatial_guidance(context, eeg)
            scores = scores + alpha.unsqueeze(-2)
        spatial_logits = scores / self.temperature
        spatial = spatial_logits.softmax(dim=-1)

        # Eq. 4. Only graph convolution sees the PCC prior and self-loops.
        adjacency = spatial * pcc.relu() + torch.eye(self.nodes, device=eeg.device, dtype=eeg.dtype)
        scale = adjacency.sum(dim=-1, keepdim=True).rsqrt()
        normalized = scale * adjacency * scale.transpose(-2, -1)
        nodes = self.gcn2(self.gcn1(eeg, normalized), normalized)

        # Eqs. 6–7. Preserve the window axis and flatten electrodes and channels.
        states, _ = self.lstm(nodes.flatten(start_dim=2))
        states = self.dropout(states)
        temporal_logits = self.temporal_score(states).squeeze(-1)
        if context is not None:
            temporal_logits = temporal_logits + self.temporal_guidance(context, states)
        temporal = temporal_logits.softmax(dim=-1)
        trial = (temporal.unsqueeze(-1) * states).sum(dim=1)
        return trial, {
            "spatial": spatial,
            "temporal": temporal,
            "spatial_logits": spatial_logits,
            "temporal_logits": temporal_logits,
        }


class Teacher(nn.Module):
    """Guide EEG with audio and video on EAV, or audio alone on PME4."""

    def __init__(
        self, dataset: str, *, dropout: float = 0.5, temperature: float = 0.1,
        original: bool = True,
    ):
        super().__init__()
        dataset = dataset.lower()
        self.eeg = EEGBackbone(dataset, True, dropout, temperature, original)
        if dataset == "eav":
            self.audio = ModalityEncoder(25, 64, 1, dropout)
            self.video = ModalityEncoder(161, 64, 1, dropout)
            self.fusion = nn.Identity() if original else nn.Sequential(_linear(256, 256), nn.ReLU())
            self.av_classifier = _classifier(256, (64,), 5, dropout)
        else:
            self.audio = ModalityEncoder(25, 128, 2, dropout)
            self.video = None
            self.av_classifier = _classifier(256, (128, 64), 4, dropout)
            if original:
                self.apply(_init_pme4_teacher)

    def forward(
        self, eeg: Tensor, pcc: Tensor, audio: Tensor, video: Tensor | None = None
    ) -> dict[str, Tensor]:
        if audio.ndim != 3 or audio.size(0) != eeg.size(0) or audio.size(-1) != 25:
            raise ValueError("Expected audio [batch, audio_frames, 25] aligned with EEG")
        context = self.audio(audio)
        if self.video is not None:
            if (video is None or video.ndim != 3 or video.size(0) != eeg.size(0)
                    or video.size(-1) != 161):
                raise ValueError("EAV requires video [batch, video_frames, 161] aligned with EEG")
            context = self.fusion(torch.cat((context, self.video(video)), dim=-1))
        elif video is not None:
            raise ValueError("PME4 uses audio-only guidance")
        trial, output = self.eeg(eeg, pcc, context)
        output["av_logits"] = self.av_classifier(context)
        output["logits"] = self.eeg.classifier(trial)
        return output


class Student(nn.Module):
    """The deployed model takes only EEG features and their PCC matrices."""

    def __init__(
        self, dataset: str, *, dropout: float | None = None, temperature: float = 0.1,
        original: bool = True,
    ):
        super().__init__()
        dataset = dataset.lower()
        if dropout is None:
            dropout = 0.6 if dataset == "pme4" else 0.5
        self.eeg = EEGBackbone(dataset, False, dropout, temperature, original)

    def forward(self, eeg: Tensor, pcc: Tensor) -> dict[str, Tensor]:
        trial, output = self.eeg(eeg, pcc, None)
        output["logits"] = self.eeg.classifier(trial)
        return output
