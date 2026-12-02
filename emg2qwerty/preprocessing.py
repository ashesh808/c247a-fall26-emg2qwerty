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

from dataclasses import dataclass

import torch
import torch.nn.functional as F
import torchaudio.functional as taF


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
        gain = 1.0 + torch.randn(tensor.shape[1:], dtype=tensor.dtype) * self.std
        return tensor * gain.unsqueeze(0)


@dataclass
class LengthPreservingTimeWarp:
    """Stretches or compresses the signal in time by a random factor in
    ``[1 - max_rate, 1 + max_rate]`` (linear interpolation), then crops or
    zero-pads at the end so the output length equals the input length.
    Simulates variation in typing speed.

    Args:
        max_rate (float): Maximum relative stretch, e.g. 0.1 for +-10%.
            ``0`` disables the transform. (default: 0.0)
    """

    max_rate: float = 0.0

    def __post_init__(self) -> None:
        assert 0.0 <= self.max_rate < 1.0

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        if self.max_rate <= 0:
            return tensor
        T = tensor.shape[0]
        factor = 1.0 + (torch.rand(1).item() * 2 - 1) * self.max_rate
        new_T = max(int(round(T * factor)), 2)

        x = tensor.reshape(T, -1).T.unsqueeze(0)  # (1, features, T)
        x = F.interpolate(x, size=new_T, mode="linear", align_corners=False)
        x = x.squeeze(0).T  # (new_T, features)

        if new_T >= T:
            x = x[:T]
        else:
            x = F.pad(x, (0, 0, 0, T - new_T))
        return x.reshape(tensor.shape)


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
        if self.high_hz is not None:
            assert self.high_hz < self.fs / 2, "high_hz must be below Nyquist"
        if self.low_hz is not None and self.high_hz is not None:
            assert self.low_hz < self.high_hz

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        if self.low_hz is None and self.high_hz is None and self.notch_hz is None:
            return tensor
        x = tensor.movedim(0, -1)  # (..., T)
        sr = int(self.fs)
        if self.low_hz is not None:
            x = taF.highpass_biquad(x, sr, self.low_hz)
        if self.high_hz is not None:
            x = taF.lowpass_biquad(x, sr, self.high_hz)
        if self.notch_hz is not None:
            x = taF.bandreject_biquad(x, sr, self.notch_hz, Q=self.notch_q)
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
        std = tensor.std(dim=0, keepdim=True)
        return (tensor - mean) / (std + self.eps)
