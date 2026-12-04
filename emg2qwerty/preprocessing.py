"""Raw-signal augmentation and deterministic preprocessing for emg2qwerty.

All transforms take a tensor of shape (T, ...), e.g. (T, bands=2, C=16) as
produced by ``emg2qwerty.transforms.ToTensor``, and return a tensor with the
SAME shape (and in particular the same length T). Length must be preserved
because labels are cut from the original window timestamps in
``WindowedEMGDataset`` independently of the transform.

Every transform is a no-op with its default arguments, so a pipeline built
from them reproduces the baseline until a parameter is switched on.

Random ops (``GaussianNoise``, ``RandomChannelGain``,
``LengthPreservingTimeWarp``) must only appear in the *train* pipeline.
Deterministic ops (``BandpassNotch``, ``WindowZScore``) must appear in the
train, val and test pipelines alike.
"""

import math
from dataclasses import dataclass

import torch
import torchaudio.functional as taF
from scipy import signal


# ---------------------------------------------------------------------------
# Raw-signal augmentation (train only)
# ---------------------------------------------------------------------------


@dataclass
class GaussianNoise:
    """Adds white Gaussian noise at a target signal-to-noise ratio.

    The noise power is set per electrode channel from that channel's own
    signal power over the window, so quiet and loud channels get the same SNR.

    Args:
        snr_db (float | None): Target SNR in dB (lower = noisier).
            ``None`` disables the transform. (default: ``None``)
    """

    snr_db: float | None = None

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        if self.snr_db is None:
            return tensor
        power = tensor.pow(2).mean(dim=0, keepdim=True)  # (1, ...)
        noise_std = (power / (10 ** (self.snr_db / 10))).sqrt()
        return tensor + torch.randn_like(tensor) * noise_std


@dataclass
class RandomChannelGain:
    """Multiplies every (band, channel) by an independent random gain drawn
    from ``1 + N(0, std)``. Simulates amplitude drift from skin impedance and
    band tightness between sessions.

    Args:
        std (float): Standard deviation of the gain. ``0`` disables the
            transform. (default: 0.0)
    """

    std: float = 0.0

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        if self.std <= 0:
            return tensor
        # One gain per non-time element, shared across time.
        gain = tensor.new_empty(tensor.shape[1:]).normal_(1.0, self.std)
        return tensor * gain


@dataclass
class LengthPreservingTimeWarp:
    """Varies typing speed within a window while preserving its endpoints.

    The source positions follow a piecewise-linear mapping. One half of the
    window is sped up and the other is slowed down by the same amount, so
    both ends stay fixed and no region is cropped or padded.

    Args:
        max_rate (float): Maximum relative change in sampling rate.
            ``0`` disables the transform. (default: 0.0)
    """

    max_rate: float = 0.0

    def __post_init__(self) -> None:
        if not 0.0 <= self.max_rate < 1.0:
            raise ValueError("max_rate must be at least 0 and below 1")

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        length = tensor.shape[0]
        if self.max_rate == 0 or length <= 2:
            return tensor

        rate = (torch.rand((), device=tensor.device) * 2 - 1) * self.max_rate
        positions = torch.arange(length, dtype=torch.float32, device=tensor.device)
        distance_to_edge = torch.minimum(positions, length - 1 - positions)
        source = positions + rate * distance_to_edge
        left = source.long()
        right = (left + 1).clamp(max=length - 1)
        weight = (source - left).to(dtype=tensor.dtype)
        weight = weight.reshape((length,) + (1,) * (tensor.ndim - 1))
        return torch.lerp(tensor[left], tensor[right], weight)


# ---------------------------------------------------------------------------
# Deterministic preprocessing (train, val and test)
# ---------------------------------------------------------------------------


@dataclass
class BandpassNotch:
    """Optional high-pass / low-pass (bandpass) and notch filtering of the raw
    signal along time, using second-order biquad filters.

    Each stage is skipped when its parameter is ``None``, so the default is
    the identity.

    Args:
        low_hz (float | None): High-pass cutoff (removes motion artefacts).
        high_hz (float | None): Low-pass cutoff. Must be below fs / 2.
        notch_hz (float | None): Mains-interference notch centre (e.g. 60).
        notch_q (float): Quality factor of the notch. (default: 30.0)
        fs (float): Sampling rate in Hz. (default: 2000.0)
    """

    low_hz: float | None = None
    high_hz: float | None = None
    notch_hz: float | None = None
    notch_q: float = 30.0
    fs: float = 2000.0

    def __post_init__(self) -> None:
        if not math.isfinite(self.fs) or self.fs <= 0:
            raise ValueError("fs must be finite and positive")
        for name in ("low_hz", "high_hz", "notch_hz"):
            cutoff = getattr(self, name)
            if cutoff is not None and not 0 < cutoff < self.fs / 2:
                raise ValueError(f"{name} must be positive and below Nyquist")
        if self.low_hz is not None and self.high_hz is not None:
            if self.low_hz >= self.high_hz:
                raise ValueError("low_hz must be below high_hz")
        if self.notch_hz is not None and (
            not math.isfinite(self.notch_q) or self.notch_q <= 0
        ):
            raise ValueError("notch_q must be finite and positive")

        stages = []
        if self.low_hz is not None:
            stages.append(signal.butter(2, self.low_hz, btype="highpass", fs=self.fs))
        if self.high_hz is not None:
            stages.append(signal.butter(2, self.high_hz, btype="lowpass", fs=self.fs))
        if self.notch_hz is not None:
            stages.append(signal.iirnotch(self.notch_hz, self.notch_q, fs=self.fs))
        self._coefficients = [
            (torch.from_numpy(a), torch.from_numpy(b)) for b, a in stages
        ]

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        if not self._coefficients:
            return tensor
        x = tensor.movedim(0, -1)  # (..., T)
        for a, b in self._coefficients:
            # Raw EMG can exceed the normalized audio range [-1, 1].
            x = taF.lfilter(x, a.to(x), b.to(x), clamp=False)
        return x.movedim(-1, 0)


@dataclass
class WindowZScore:
    """Standardizes each (band, channel) to zero mean and unit variance over
    time within the window. Gives invariance to per-session amplitude scale.

    Args:
        enabled (bool): If False the transform is the identity.
            (default: False)
        eps (float): Added to the std for numerical stability. (default: 1e-6)
    """

    enabled: bool = False
    eps: float = 1e-6

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        if not self.enabled:
            return tensor
        mean = tensor.mean(dim=0, keepdim=True)
        std = tensor.std(dim=0, keepdim=True, correction=0)
        return (tensor - mean) / (std + self.eps)
