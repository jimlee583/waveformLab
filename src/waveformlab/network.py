"""Discrete resource grants and burst events. All event times use the satellite epoch."""

from dataclasses import dataclass

import numpy as np

C = 299_792_458.0  # m/s
MODES = ("Free clock", "Marker only", "Ideal", "Estimate once", "Periodic")
LEAD_S = 0.6  # time between a frame's reference marker and its first target arrival


@dataclass(frozen=True)
class Allocation:
    logical: np.ndarray
    physical: np.ndarray
    order: np.ndarray

    def restore(self, received: np.ndarray) -> np.ndarray:
        """Undo the mapping of a frequency × time grid, including any idle cells."""
        if received.shape != self.logical.shape:
            raise ValueError("Grid shape does not match the allocation")
        return received.ravel()[np.argsort(self.order)].reshape(received.shape)


def allocate(
    carriers: int, slots: int, users: int, grants: int, *, permute: bool, seed: int
) -> Allocation:
    """Split grants as evenly as possible; zero means idle, users start at one."""
    size = carriers * slots
    if min(carriers, slots, users) < 1 or not 0 <= grants <= size:
        raise ValueError("Invalid grid dimensions, user count or grant count")
    counts = np.full(users, grants // users)
    counts[: grants % users] += 1
    logical = np.zeros((carriers, slots), dtype=int)
    logical.flat[:grants] = np.repeat(np.arange(1, users + 1), counts)
    order = np.random.default_rng(seed).permutation(size) if permute else np.arange(size)
    return Allocation(logical, logical.ravel()[order].reshape(logical.shape), order)


@dataclass(frozen=True)
class Terminal:
    range_km: float
    rate_km_s: float  # positive = receding
    offset_us: float
    drift_ppm: float

    def delay_s(self, t):
        """One-way light time using linear slant range at leg departure."""
        return (self.range_km + self.rate_km_s * np.asarray(t)) * 1e3 / C

    def clock_s(self, t):
        return np.asarray(t) * (1 + self.drift_ppm * 1e-6) + self.offset_us * 1e-6

    def transmit_s(self, local_s):
        """Satellite time when the local clock reaches the scheduled instant."""
        return (np.asarray(local_s) - self.offset_us * 1e-6) / (1 + self.drift_ppm * 1e-6)

    def arrival_s(self, tx_s):
        return tx_s + self.delay_s(tx_s)

    def marker_us(self, t):
        """Local receive timestamp minus satellite transmit timestamp."""
        return (self.clock_s(t + self.delay_s(t)) - t) * 1e6

    def round_trip_s(self, t):
        """Satellite-clock measurement of a marker and immediate echo."""
        out = self.delay_s(t)
        return out + self.delay_s(t + out)

    def doppler_hz(self, carrier_ghz: float) -> float:
        return -carrier_ghz * 1e9 * self.rate_km_s * 1e3 / C


def constellation(orbit: str, count: int, seed: int) -> list[Terminal]:
    """Synthetic links for a 60 s experiment, not orbital predictions."""
    if orbit not in ("GEO", "LEO") or not 3 <= count <= 6:
        raise ValueError("Choose GEO or LEO and 3–6 terminals")
    rng = np.random.default_rng(seed)
    ranges = (36_000, 41_000) if orbit == "GEO" else (900, 2_200)
    speed = 0.005 if orbit == "GEO" else 5.5
    return [
        Terminal(r, v, rng.uniform(-100, 100), rng.uniform(-2, 2))
        for r, v in zip(np.linspace(*ranges, count), np.linspace(speed, -speed, count))
    ]


def collisions(arrival_us: np.ndarray, duration_us: float) -> np.ndarray:
    """Mark each overlapping burst on one carrier, even if arrivals reorder."""
    if duration_us <= 0:
        raise ValueError("Burst duration must be positive")
    starts = np.asarray(arrival_us)
    separation = np.abs(starts[..., :, None] - starts[..., None, :])
    pairs = (separation < duration_us) & ~np.eye(starts.shape[-1], dtype=bool)
    return pairs.any(axis=-1)


@dataclass(frozen=True)
class Schedule:
    """Frame × terminal arrays, one equal-duration burst per terminal per frame."""

    target_s: np.ndarray
    transmit_s: np.ndarray
    arrival_s: np.ndarray
    residual_us: np.ndarray
    outside_guard: np.ndarray
    overlapping: np.ndarray


def synchronize(
    terminals: list[Terminal],
    *,
    mode: str,
    burst_us: float = 500,
    guard_us: float = 80,
    update_s: int = 5,
    range_rms_m: float = 100,
    seed: int = 0,
) -> Schedule:
    """Simulate 60 one-second frames. Correction snapshots are held between updates."""
    if mode not in MODES or not terminals or burst_us <= 0 or guard_us < 0:
        raise ValueError("Invalid mode, terminals or slot timing")
    if update_s < 1 or range_rms_m < 0:
        raise ValueError("Invalid update interval or ranging uncertainty")

    frames = np.arange(60)
    slots_us = np.arange(len(terminals)) * (burst_us + guard_us)
    target = frames[:, None] + LEAD_S + slots_us * 1e-6
    tx = np.empty_like(target)
    arrival = np.empty_like(target)
    # Draw once per potential update so changing cadence reuses common observations.
    noise_s = np.random.default_rng(seed).normal(0, range_rms_m / C, target.shape)
    ref = frames - frames % update_s if mode == "Periodic" else frames
    if mode == "Estimate once":
        ref = np.zeros_like(frames)

    for i, link in enumerate(terminals):
        goal = target[:, i]
        if mode == "Ideal":
            # Solve x + delay(x) = goal in satellite time.
            tx[:, i] = (goal - link.delay_s(0)) / (1 + link.rate_km_s * 1e3 / C)
        else:
            local = goal.copy()
            if mode != "Free clock":
                local += link.marker_us(ref) * 1e-6
            if mode in ("Estimate once", "Periodic"):
                # Marker includes downlink delay; also advance by uplink delay.
                local -= link.round_trip_s(ref) + 2 * noise_s[ref, i]
            tx[:, i] = link.transmit_s(local)
        arrival[:, i] = link.arrival_s(tx[:, i])

    # Round to picoseconds so touching intervals do not collide from float noise.
    residual = np.round((arrival - target) * 1e6, 6)
    return Schedule(
        target,
        tx,
        arrival,
        residual,
        np.abs(residual) > guard_us / 2,
        collisions(slots_us + residual, burst_us),
    )
