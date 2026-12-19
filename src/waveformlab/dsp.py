"""Discrete complex envelopes. Frequencies in Hz, time in seconds, phase in radians."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy import signal
from scipy.special import erfc


@dataclass(frozen=True)
class IQSignal:
    samples: np.ndarray
    fs: float
    start: float = 0.0
    center_hz: float = 0.0
    # Physical latency, already compensated in the aligned samples.
    latency: float = 0.0

    def __post_init__(self):
        if not np.isfinite(self.fs) or self.fs <= 0 or self.samples.ndim != 1:
            raise ValueError("Expected a 1-D signal with a positive finite sample rate.")

    @property
    def time(self):
        return self.start + np.arange(self.samples.size) / self.fs

    @property
    def power(self):
        return float(np.mean(np.abs(self.samples) ** 2))


def oscillator(hz, fs, count, phase=0.0, bits=None):
    """Emit phase before each increment; return the next phase for block processing."""
    if fs <= 0 or count < 1:
        raise ValueError("Sample rate and sample count must be positive.")
    step = np.asarray(hz, dtype=float) / fs
    if bits is not None:
        if not 2 <= bits <= 32:
            raise ValueError("Accumulator width must be in [2, 32].")
        step = np.rint(step * 2**bits) / 2**bits
    if step.ndim == 0:
        turns = step * np.arange(count + 1)
    else:
        if step.shape != (count,):
            raise ValueError("Supply one frequency per sample.")
        turns = np.concatenate(([0.0], np.cumsum(step)))
    angles = (turns * (2 * np.pi) + phase) % (2 * np.pi)
    return np.exp(1j * angles[:-1]), angles[-1]


def map_bits(bits, order):
    """Sign bits on I then Q, 0 positive. Unit symbol energy."""
    if order not in (2, 4):
        raise ValueError("Choose BPSK or QPSK.")
    signs = 1.0 - 2.0 * np.asarray(bits)
    if order == 2:
        return signs.astype(complex)
    i, q = signs.reshape(-1, 2).T
    return (i + 1j * q) / np.sqrt(2)


def demap(symbols, order):
    axes = symbols.real if order == 2 else np.column_stack((symbols.real, symbols.imag))
    return (axes.ravel() < 0).astype(np.uint8)


@lru_cache(maxsize=64)
def rrc(sps, alpha, span=10):
    """Symmetric unit-energy root raised cosine, including the removable singularities."""
    if not 0 <= alpha <= 1 or sps < 2 or span < 2 or span % 2:
        raise ValueError("Require α in [0,1], ≥2 samples/symbol and even span ≥2.")
    t = np.arange(-span * sps // 2, span * sps // 2 + 1) / sps
    if alpha == 0:
        pulse = np.sinc(t)
    else:
        a = np.pi * (1 - alpha)
        b = np.pi * (1 + alpha)
        with np.errstate(divide="ignore", invalid="ignore"):
            pulse = (np.sin(a * t) + 4 * alpha * t * np.cos(b * t)) / (
                np.pi * t * (1 - (4 * alpha * t) ** 2)
            )
        pulse[t == 0] = 1 + alpha * (4 / np.pi - 1)
        u = np.pi / (4 * alpha)
        pulse[np.isclose(abs(4 * alpha * t), 1, rtol=1e-13, atol=0)] = (
            alpha / np.sqrt(2) * ((1 + 2 / np.pi) * np.sin(u) + (1 - 2 / np.pi) * np.cos(u))
        )
    pulse /= np.linalg.norm(pulse)
    pulse.flags.writeable = False
    return pulse


def add_noise(x, eb_db, bits_per_symbol, rng):
    """For unit discrete pulse energy and Es=1, complex noise variance equals N0."""
    if eb_db is None:
        return x
    sigma = np.sqrt(10 ** (-eb_db / 10) / (2 * bits_per_symbol))
    return x + sigma * (rng.normal(size=x.size) + 1j * rng.normal(size=x.size))


def theoretical_ber(eb_db):
    return 0.5 * erfc(np.sqrt(10 ** (np.asarray(eb_db) / 10)))


def spectrum(x, fs):
    """Two-sided Hann periodogram, linear power per Hz."""
    f, p = signal.periodogram(x, fs, window="hann", detrend=False, return_onesided=False)
    return np.fft.fftshift(f), np.fft.fftshift(p)


def spectrogram(x, fs, window, max_columns=700):
    """Bound the display matrix without modifying the waveform."""
    if window > len(x):
        raise ValueError("Analysis window exceeds the record.")
    stride = min(window, max(window // 4, int(np.ceil(len(x) / max_columns))))
    f, t, p = signal.spectrogram(
        x,
        fs,
        window="hann",
        nperseg=window,
        noverlap=window - stride,
        detrend=False,
        return_onesided=False,
    )
    return np.fft.fftshift(f), t, np.fft.fftshift(p, axes=0)
