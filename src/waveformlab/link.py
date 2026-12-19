"""Synthetic wideband link. The receiver is coherent and knows the schedule."""

from dataclasses import dataclass
from functools import lru_cache
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator
from scipy import signal

from .dsp import IQSignal, add_noise, demap, map_bits, oscillator, rrc

DECIMATION = 5
EDGE = 6  # symbols of zero input per burst edge, or excluded at record edges


class LinkConfig(BaseModel):
    model_config = ConfigDict(frozen=True, allow_inf_nan=False, extra="forbid")
    fs: int = Field(20_000_000, ge=1_000_000, le=40_000_000)
    rate: int = Field(800_000, ge=100_000, le=2_000_000)
    order: Literal[2, 4] = 4
    alpha: float = Field(0.25, ge=0.1, le=0.5)
    span: int = Field(10_000_000, gt=0)
    dwell_us: int = Field(100, gt=0)
    hops: int = Field(20, ge=1, le=100)
    seed: int = Field(42, ge=0)
    reset_phase: bool = False
    burst: bool = False
    hopping: bool = True

    @property
    def sps(self):
        return self.fs // self.rate

    @property
    def dwell(self):
        return self.fs * self.dwell_us // 1_000_000

    @property
    def bandwidth(self):
        return self.rate * (1 + self.alpha)

    @property
    def centers(self):
        # At most eight channels with a small nominal guard on either side.
        n = min(8, int(self.span / (1.1 * self.bandwidth)))
        return ((np.arange(n) + 0.5) / n - 0.5) * self.span

    @model_validator(mode="after")
    def constraints(self):
        if self.fs % (DECIMATION * self.rate) or self.sps < 15:
            raise ValueError("Require ≥15 samples/symbol and a multiple of five.")
        if self.rate * self.dwell_us % 1_000_000 or self.dwell // self.sps < 20:
            raise ValueError("Use an integer number of symbols per dwell, at least 20.")
        if self.span > self.fs or self.span < 2.2 * self.bandwidth:
            raise ValueError("Span must fit the sampled band and at least two channels.")
        if self.hops * self.dwell > 400_000:
            raise ValueError("Reduce duration to stay below the interactive sample limit.")
        return self


@dataclass(frozen=True)
class Transmission:
    cfg: LinkConfig
    bits: np.ndarray
    symbols: np.ndarray
    valid: np.ndarray
    frequencies: np.ndarray
    baseband: IQSignal
    carrier: np.ndarray
    wideband: IQSignal


def transmit(cfg: LinkConfig):
    data, schedule = [np.random.default_rng(s) for s in np.random.SeedSequence(cfg.seed).spawn(2)]
    per_hop = cfg.dwell // cfg.sps
    count = per_hop * cfg.hops
    bits = data.integers(2, size=(count, cfg.order.bit_length() - 1), dtype=np.uint8)
    symbols = map_bits(bits.ravel(), cfg.order)
    valid = np.ones(count, dtype=bool)
    edges = valid.reshape(-1, per_hop if cfg.burst else count)
    edges[:, :EDGE] = edges[:, -EDGE:] = False
    if cfg.burst:
        symbols[~valid] = 0

    h = rrc(cfg.sps, cfg.alpha)
    delay = len(h) // 2
    size = count * cfg.sps
    x = signal.upfirdn(h, symbols, up=cfg.sps)[delay : delay + size]
    freqs = np.zeros(cfg.hops)
    if cfg.hopping:
        # Sampling without replacement per cycle; no repeated adjacent centers.
        centers = cfg.centers
        for i in range(0, cfg.hops, len(centers)):
            block = schedule.permutation(centers)
            if i and block[0] == freqs[i - 1]:
                block = np.roll(block, 1)
            freqs[i : i + len(block)] = block[: cfg.hops - i]
    if cfg.reset_phase:
        turns = freqs[:, None] * np.arange(cfg.dwell) / cfg.fs
        carrier = np.exp(2j * np.pi * turns.ravel())
    else:
        carrier, _ = oscillator(np.repeat(freqs, cfg.dwell), cfg.fs, size)
    return Transmission(
        cfg,
        bits,
        symbols,
        valid,
        freqs,
        IQSignal(x, cfg.fs, latency=delay / cfg.fs),
        carrier,
        IQSignal(x * carrier, cfg.fs, latency=delay / cfg.fs),
    )


@lru_cache(maxsize=32)
def channel_filter(fs, bandwidth):
    """Mid-transition cutoff between desired half-width and new Nyquist."""
    cutoff = (bandwidth / 2 + fs / (2 * DECIMATION)) / 2
    taps = signal.firwin(201, cutoff, window=("kaiser", 8), fs=fs)
    taps.flags.writeable = False
    return taps


@dataclass(frozen=True)
class Reception:
    stages: dict[str, IQSignal]
    decisions: np.ndarray
    recovered: np.ndarray
    errors: int
    evm: float

    @property
    def ber(self):
        return self.errors / self.recovered.size


def receive(tx: Transmission, *, eb_db=None, cfo=0.0, arrival=0, schedule_lag=0):
    """Positive arrival delays the signal; positive schedule_lag delays the RX oscillator."""
    c = tx.cfg
    x = tx.wideband.samples
    n = np.arange(len(x))
    # The observation window is fixed: samples outside it do not wrap around.
    if arrival:
        delayed = np.zeros_like(x)
        if abs(arrival) < len(x):
            start = max(0, arrival)
            end = min(len(x), len(x) + arrival)
            delayed[start:end] = x[start - arrival : end - arrival]
        x = delayed
    if cfo:
        x = x * oscillator(cfo, c.fs, len(x))[0]
    rng = np.random.default_rng(np.random.SeedSequence(c.seed, spawn_key=(2,)))
    x = add_noise(x, eb_db, tx.bits.shape[1], rng)
    replica = tx.carrier
    if schedule_lag:
        idx = n - schedule_lag
        replica = np.zeros_like(x)
        inside = (idx >= 0) & (idx < len(x))
        replica[inside] = tx.carrier[idx[inside]]
    mixed = x * replica.conj()
    taps = channel_filter(c.fs, c.bandwidth)
    filtered = signal.fftconvolve(mixed, taps, mode="same")
    rate = c.fs / DECIMATION
    low = filtered[::DECIMATION]
    sps = c.sps // DECIMATION
    h = rrc(sps, c.alpha)
    # The lower-rate, unit-energy matched filter observes 1/D of the input energy.
    matched = signal.fftconvolve(low, h, mode="same") * np.sqrt(DECIMATION)
    decisions = matched[::sps][tx.valid]
    recovered = demap(decisions, c.order)
    latency = (len(taps) // 2) / c.fs
    stages = {
        "Wideband": IQSignal(x, c.fs),
        "Dehopped": IQSignal(mixed, c.fs),
        "Filtered": IQSignal(filtered, c.fs, latency=latency),
        "Decimated": IQSignal(low, rate, latency=latency),
        "Matched": IQSignal(matched, rate, latency=latency + (len(h) // 2) / rate),
    }
    return Reception(
        stages,
        decisions,
        recovered,
        int(np.count_nonzero(recovered != tx.bits[tx.valid].ravel())),
        float(np.sqrt(np.mean(np.abs(decisions - tx.symbols[tx.valid]) ** 2))),
    )
