"""Performance checks are for the synthetic single-burst model, not lock guarantees."""

import numpy as np
import pytest
from scipy.special import ndtr

from waveformlab.acquisition import FREQUENCIES, MAX_DELAY, PAYLOAD, simulate_burst


@pytest.mark.parametrize(
    "delay, offset, phase",
    [(0, -0.04, 123), (MAX_DELAY, 0.04, -121), (5, 0.01326, 32), (9, -0.00654, -98)],
)
def test_noiseless_recovery_at_fine_grid_frequencies(delay, offset, phase):
    run = simulate_burst(delay=delay, offset=offset, phase_deg=phase, snr_db=np.inf)
    assert run.estimate.delay == delay
    assert run.estimate.offset == pytest.approx(offset)
    assert run.estimate.phase_deg == pytest.approx(phase)
    assert run.corrected.symbols.size == PAYLOAD
    assert run.corrected.ber == 0
    assert run.corrected.evm < 1e-12


def test_quarter_turn_flips_one_bit_per_symbol_before_correction():
    run = simulate_burst(delay=0, offset=0, phase_deg=90, snr_db=np.inf)
    assert run.raw.ber == 0.5
    assert run.raw.evm == pytest.approx(np.sqrt(2))
    assert run.corrected.bit_errors == 0


def test_seeded_burst_repeats_and_correction_improves_both_metrics():
    run = simulate_burst(seed=42, snr_db=16)
    repeat = simulate_burst(seed=42, snr_db=16)
    np.testing.assert_array_equal(run.corrected.symbols, repeat.corrected.symbols)
    np.testing.assert_array_equal(run.estimate.correlation, repeat.estimate.correlation)
    assert run.corrected.ber < 0.01 < run.raw.ber
    assert run.corrected.evm < 0.25 < run.raw.evm


def test_awgn_matches_coherent_qpsk_when_already_aligned():
    # No estimation noise in the raw path. At Es/N0=0 dB, EVM²=1 and BER=Q(1).
    raw = [simulate_burst(seed=s, delay=0, offset=0, phase_deg=0, snr_db=0).raw for s in range(20)]
    assert np.mean([r.evm**2 for r in raw]) == pytest.approx(1, abs=0.08)
    assert np.mean([r.ber for r in raw]) == pytest.approx(ndtr(-1), abs=0.02)


def test_low_resolution_adc_distorts_even_without_noise():
    coarse = simulate_burst(snr_db=np.inf, adc_bits=2)
    fine = simulate_burst(snr_db=np.inf, adc_bits=8)
    assert fine.corrected.evm < 0.01 < coarse.corrected.evm


def test_estimator_cannot_use_true_offset_outside_search():
    run = simulate_burst(offset=0.055, snr_db=np.inf)
    assert FREQUENCIES[0] <= run.estimate.offset <= FREQUENCIES[-1]
    assert run.corrected.ber > 0.25


@pytest.mark.parametrize("options", [{"delay": 0.5}, {"delay": MAX_DELAY + 1}, {"adc_bits": 1}])
def test_invalid_discrete_settings(options):
    with pytest.raises(ValueError):
        simulate_burst(**options)
