"""Sanity checks for emg2qwerty.preprocessing (no training involved).

Run from the repo root:
    python scripts/check_preprocessing.py                 # synthetic data
    python scripts/check_preprocessing.py --hdf5 data/<session>.hdf5
"""

import argparse
import math
from pathlib import Path
from unittest.mock import patch

import torch

from emg2qwerty.preprocessing import (
    BandpassNotch,
    GaussianNoise,
    LengthPreservingTimeWarp,
    RandomChannelGain,
    WindowZScore,
)
from emg2qwerty.transforms import ToTensor, Transform

FS = 2000


def load_window(hdf5: str | None, length: int = 8000) -> torch.Tensor:
    """Returns a (T, 2, 16) tensor from a real session, or synthetic noise."""
    if hdf5 is None:
        g = torch.Generator().manual_seed(0)
        return torch.randn(length, 2, 16, generator=g) * 50 + 5
    from emg2qwerty.data import EMGSessionData

    with EMGSessionData(Path(hdf5)) as session:
        return ToTensor()(session[:length]).float()


def check(name: str, ok: bool, detail: str = "") -> bool:
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}")
    return ok


def tone(freq: float, shape=(8000, 2, 16)) -> torch.Tensor:
    t = torch.arange(shape[0]) / FS
    return torch.sin(2 * math.pi * freq * t).reshape(-1, 1, 1).expand(shape).clone()


def rms(x: torch.Tensor) -> float:
    # Skip the filter's start-up transient.
    return float(x[2000:].pow(2).mean().sqrt().item())


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--hdf5", default=None)
    args = parser.parse_args()

    torch.manual_seed(0)
    x = load_window(args.hdf5)
    results = []

    # 1. Shape/length preserved, and defaults are the identity.
    transforms: dict[str, Transform[torch.Tensor, torch.Tensor]] = {
        "GaussianNoise": GaussianNoise(snr_db=20),
        "RandomChannelGain": RandomChannelGain(std=0.1),
        "LengthPreservingTimeWarp": LengthPreservingTimeWarp(max_rate=0.1),
        "BandpassNotch": BandpassNotch(low_hz=20, high_hz=450, notch_hz=60),
        "WindowZScore": WindowZScore(enabled=True),
    }
    for name, tf in transforms.items():
        out = tf(x)
        results.append(check(f"{name}: shape preserved", out.shape == x.shape))
        results.append(check(f"{name}: finite output", bool(torch.isfinite(out).all())))
    defaults: dict[str, Transform[torch.Tensor, torch.Tensor]] = {
        "GaussianNoise": GaussianNoise(),
        "RandomChannelGain": RandomChannelGain(),
        "LengthPreservingTimeWarp": LengthPreservingTimeWarp(),
        "BandpassNotch": BandpassNotch(),
        "WindowZScore": WindowZScore(),
    }
    for name, tf in defaults.items():
        results.append(check(f"{name}: default is identity", torch.equal(tf(x), x)))

    # 2. Noise reaches the requested SNR (per channel, so check the mean).
    snr = 10.0
    noisy = GaussianNoise(snr_db=snr)(x)
    measured = 10 * math.log10(
        x.pow(2).mean().item() / (noisy - x).pow(2).mean().item()
    )
    results.append(
        check(
            "GaussianNoise: SNR",
            abs(measured - snr) < 1.0,
            f"(measured {measured:.2f} dB)",
        )
    )

    # 3. Gain is constant over time for each channel.
    g = RandomChannelGain(std=0.2)(torch.ones(100, 2, 16))
    results.append(
        check("RandomChannelGain: constant over time", bool((g == g[0]).all()))
    )

    # 4. Warp a padded training window and keep a marker near the last label.
    window = torch.zeros(10_000, 2)
    window[:, 0] = torch.arange(len(window))
    marker = 9799
    window[marker, 1] = 1
    warp = LengthPreservingTimeWarp(max_rate=0.1)
    for draw in (0.0, 0.999):
        with patch("torch.rand", return_value=torch.tensor(draw)):
            warped = warp(window)
        results.append(
            check(
                "Time warp: fixed endpoints",
                torch.equal(warped[[0, -1]], window[[0, -1]]),
            )
        )
        results.append(
            check(
                "Time warp: ordered samples", bool((torch.diff(warped[:, 0]) > 0).all())
            )
        )
        peak = int(warped[:, 1].argmax().item())
        results.append(
            check(
                "Time warp: late marker moves and survives",
                bool(warped[peak, 1] > 0) and peak != marker,
            )
        )

    # 5. Z-score statistics.
    z = WindowZScore(enabled=True)(x)
    results.append(
        check("WindowZScore: mean ~ 0", z.mean(dim=0).abs().max().item() < 1e-4)
    )
    results.append(
        check(
            "WindowZScore: std ~ 1",
            (z.std(dim=0, correction=0) - 1).abs().max().item() < 1e-3,
        )
    )
    singleton = WindowZScore(enabled=True)(x[:1])
    results.append(
        check(
            "WindowZScore: one sample centers to zero",
            torch.equal(singleton, torch.zeros_like(singleton)),
        )
    )

    # 6. Filters attenuate what they should and pass what they should.
    bp = BandpassNotch(low_hz=20, high_hz=450, notch_hz=60)
    results.append(
        check(
            "BandpassNotch: 60 Hz attenuated", rms(bp(tone(60))) < 0.1 * rms(tone(60))
        )
    )
    results.append(
        check("BandpassNotch: 5 Hz attenuated", rms(bp(tone(5))) < 0.3 * rms(tone(5)))
    )
    results.append(
        check("BandpassNotch: 150 Hz passed", rms(bp(tone(150))) > 0.8 * rms(tone(150)))
    )
    raw_tone = tone(150)
    scaled_rms = rms(bp(50 * raw_tone))
    expected_rms = 50 * rms(bp(raw_tone))
    results.append(
        check(
            "BandpassNotch: raw amplitudes remain linear",
            math.isclose(scaled_rms, expected_rms, rel_tol=1e-3),
        )
    )

    # 7. Hydra config: instantiates, and val/test pipelines are deterministic.
    try:
        from hydra import compose, initialize_config_dir
        from hydra.utils import instantiate

        config_dir = str(Path(__file__).resolve().parents[1] / "config")
        with initialize_config_dir(version_base=None, config_dir=config_dir):
            cfg = compose(config_name="base", overrides=["transforms=augmented"])
        random_ops = {"GaussianNoise", "RandomChannelGain", "LengthPreservingTimeWarp"}
        for split in ("val", "test"):
            targets = {c._target_.split(".")[-1] for c in cfg.transforms[split]}
            results.append(
                check(
                    f"config {split}: no random preprocessing ops",
                    not (targets & random_ops),
                )
            )
            pipeline = [instantiate(c) for c in cfg.transforms[split]]
            results.append(check(f"config {split}: instantiates", len(pipeline) > 0))
        pipeline = [instantiate(c) for c in cfg.transforms.train]
        results.append(check("config train: instantiates", len(pipeline) > 0))
    except ImportError as e:
        print(f"[SKIP] hydra config checks ({e})")

    print(f"\n{sum(results)}/{len(results)} checks passed")
    return 0 if all(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
