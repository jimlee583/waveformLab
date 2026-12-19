"""Reproducible, bounded-memory sweeps of the complete link."""

from dataclasses import dataclass

from scipy.stats import binomtest

from .link import LinkConfig, receive, transmit


@dataclass(frozen=True)
class BitCount:
    errors: int
    bits: int

    @property
    def ber(self):
        return self.errors / self.bits

    def interval(self, confidence=0.95):
        return binomtest(self.errors, self.bits).proportion_ci(confidence)


def sweep(cfg: LinkConfig, levels, blocks=8):
    """Reuse identical data and normalized noise across levels within each block."""
    if blocks < 1:
        raise ValueError("A sweep requires at least one block.")
    errors = dict.fromkeys(levels, 0)
    bits = 0
    for i in range(blocks):
        tx = transmit(cfg.model_copy(update={"seed": cfg.seed + i}))
        bits += int(tx.valid.sum()) * tx.bits.shape[1]
        for level in errors:
            errors[level] += receive(tx, eb_db=level).errors
    return {level: BitCount(count, bits) for level, count in errors.items()}
