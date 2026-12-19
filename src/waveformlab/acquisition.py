"""One synthetic QPSK burst, rectangular pulses and a known training word."""

from dataclasses import dataclass

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

SPS = 4
MAX_DELAY = 16  # samples
TRAINING = 64
PAYLOAD = 128
FREQUENCIES = np.linspace(-0.04, 0.04, 41)  # cycles/symbol


@dataclass
class Estimate:
    delay: int
    offset: float
    phase_deg: float  # at the first burst sample
    correlation: np.ndarray  # coarse magnitude, indexed by frequency then delay


@dataclass
class Measurement:
    symbols: np.ndarray
    bit_errors: int
    evm: float  # RMS fraction of the unit reference amplitude

    @property
    def ber(self) -> float:
        return self.bit_errors / (2 * self.symbols.size)


@dataclass
class Burst:
    estimate: Estimate
    raw: Measurement
    corrected: Measurement


def _qpsk(rng, count):
    i, q = 1 - 2 * rng.integers(0, 2, (2, count))
    return (i + 1j * q) / np.sqrt(2)


def _adc(samples, bits):
    """Uniform midrise ADC with fixed ±2 full scale on each axis."""
    step = 4 / (2**bits)

    def quantize(x):
        return np.clip((np.floor(x / step) + 0.5) * step, -2 + step / 2, 2 - step / 2)

    return quantize(samples.real) + 1j * quantize(samples.imag)


def acquire(samples: np.ndarray, preamble: np.ndarray) -> Estimate:
    """Search the allowed starts and carrier offsets using only the known symbols."""
    reference = np.repeat(preamble, SPS)
    t = np.arange(reference.size) / SPS
    windows = sliding_window_view(samples, reference.size)[: MAX_DELAY + 1]

    def correlate(freqs, segments):
        templates = np.exp(-2j * np.pi * freqs[:, None] * t) * reference.conj()
        return np.einsum("fn,dn->fd", templates, segments) / reference.size

    surface = np.abs(correlate(FREQUENCIES, windows))
    row, delay = np.unravel_index(surface.argmax(), surface.shape)
    # A small frequency error accumulates phase across the whole payload.
    neighbors = FREQUENCIES[max(0, row - 1) : row + 2]
    fine = np.linspace(neighbors[0], neighbors[-1], 201)
    peak = correlate(fine, windows[delay : delay + 1])[:, 0]
    best = np.abs(peak).argmax()
    return Estimate(int(delay), float(fine[best]), float(np.angle(peak[best], deg=True)), surface)


def simulate_burst(
    *,
    seed: int = 0,
    snr_db: float = 16,
    offset: float = 0.013,
    delay: int = 3,
    phase_deg: float = 30,
    adc_bits: int = 0,
) -> Burst:
    """SNR is Es/N0 before ADC; offset is cycles/symbol. Zero bits bypasses the ADC."""
    if not isinstance(delay, (int, np.integer)) or not 0 <= delay <= MAX_DELAY:
        raise ValueError(f"delay must be an integer from 0 to {MAX_DELAY}")
    if not isinstance(adc_bits, (int, np.integer)) or adc_bits not in (0, *range(2, 13)):
        raise ValueError("adc_bits must be 0 (bypass) or an integer from 2 to 12")

    rng = np.random.default_rng(seed)
    preamble = _qpsk(np.random.default_rng(9), TRAINING)
    payload = _qpsk(rng, PAYLOAD)
    burst = np.repeat(np.concatenate((preamble, payload)), SPS)
    t = np.arange(burst.size) / SPS
    burst *= np.exp(1j * (np.deg2rad(phase_deg) + 2 * np.pi * offset * t))
    samples = np.pad(burst, (delay, MAX_DELAY - delay))
    # Averaging SPS independent noise samples reduces their variance by SPS.
    sigma = np.sqrt(SPS / 2) * 10 ** (-snr_db / 20)
    i, q = rng.normal(size=(2, samples.size))
    samples += sigma * (i + 1j * q)
    if adc_bits:
        samples = _adc(samples, adc_bits)

    def measure(start=0, freq=0, phase=0):
        aligned = samples[start : start + burst.size] * np.exp(-1j * (phase + 2 * np.pi * freq * t))
        symbols = aligned.reshape(-1, SPS).mean(axis=1)[TRAINING:]
        errors = np.count_nonzero(np.signbit(symbols.real) != np.signbit(payload.real))
        errors += np.count_nonzero(np.signbit(symbols.imag) != np.signbit(payload.imag))
        evm = np.sqrt(np.mean(np.abs(symbols - payload) ** 2))
        return Measurement(symbols, errors, float(evm))

    est = acquire(samples, preamble)
    corrected = measure(est.delay, est.offset, np.deg2rad(est.phase_deg))
    return Burst(est, measure(), corrected)
