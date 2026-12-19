import json

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from scipy import signal
from scipy.stats import binom

from waveformlab.dsp import (
    add_noise,
    demap,
    map_bits,
    oscillator,
    rrc,
    spectrogram,
    spectrum,
    theoretical_ber,
)
from waveformlab.link import LinkConfig, channel_filter, receive, transmit
from waveformlab.recordings import decode, encode, metadata


@pytest.mark.parametrize("freq", [-64, -8, 0, 48])
def test_signed_tones_and_energy(freq):
    x, _ = oscillator(freq, 128, 1024)
    f, power = spectrum(x, 128)
    assert f[np.argmax(power)] == freq
    assert sum(power) * (f[1] - f[0]) == pytest.approx(1)
    bins, _, psd = spectrogram(x, 128, 128)
    np.testing.assert_equal(bins[psd.argmax(axis=0)], freq)


@given(st.integers(-499, 499), st.integers(3, 32))
def test_tuning_quantization_and_chunk_state(freq, bits):
    x, phase = oscillator(freq, 1000, 31, 0.4, bits)
    y, _ = oscillator(freq, 1000, 11, phase, bits)
    whole, _ = oscillator(freq, 1000, 42, 0.4, bits)
    np.testing.assert_allclose(np.r_[x, y], whole, atol=1e-12)
    actual = np.angle(x[1] * x[0].conj()) / (2 * np.pi)
    wrapped_error = (actual - freq / 1000 + 0.5) % 1 - 0.5
    assert abs(wrapped_error) <= 0.5 / 2**bits + 1e-14


def test_gray_mapping_reference():
    bits = np.array([0, 0, 0, 1, 1, 1, 1, 0], dtype=np.uint8)
    expected = np.array([1 + 1j, 1 - 1j, -1 - 1j, -1 + 1j]) / np.sqrt(2)
    np.testing.assert_allclose(map_bits(bits, 4), expected)
    np.testing.assert_array_equal(demap(expected, 4), bits)


@pytest.mark.parametrize("sps", [4, 5, 20, 25])
def test_filter_energy_and_nyquist_response(sps):
    h = rrc(sps, 0.25)
    np.testing.assert_allclose(h, h[::-1])
    assert np.dot(h, h) == pytest.approx(1)
    pair = np.convolve(h, h)[::sps]
    assert np.max(abs(np.delete(pair, len(pair) // 2))) < 0.012


def test_channel_filter_response():
    f, response = signal.freqz(channel_filter(20e6, 1e6), fs=20e6, worN=8192)
    assert np.max(abs(abs(response[f < 0.5e6]) - 1)) < 0.001
    assert np.max(abs(response[f >= 2e6])) < 1e-4


def test_schedule_and_aligned_reception():
    c = LinkConfig()
    tx = transmit(c)
    assert c.dwell == 2000
    assert len(tx.wideband.samples) == 40_000
    np.testing.assert_array_equal(np.sort(tx.frequencies[:8]), c.centers)
    np.testing.assert_array_equal(tx.carrier, transmit(c).carrier)
    measured = np.angle(tx.carrier[1:] * tx.carrier[:-1].conj()) * c.fs / (2 * np.pi)
    np.testing.assert_allclose(measured, np.repeat(tx.frequencies, c.dwell)[:-1], atol=1e-4)
    rx = receive(tx)
    np.testing.assert_allclose(rx.stages["Dehopped"].samples, tx.baseband.samples, atol=1e-12)
    assert rx.recovered.size == 3176
    assert rx.evm < 0.012
    assert rx.stages["Matched"].latency == pytest.approx(11.25e-6)
    assert receive(tx, schedule_lag=1).evm > 0.5
    assert receive(tx, cfo=500).ber > 0.4
    assert not receive(tx, arrival=-40000).stages["Wideband"].samples.any()


@pytest.mark.parametrize("order", [2, 4])
@pytest.mark.parametrize("burst", [False, True])
@pytest.mark.parametrize("reset", [False, True])
def test_large_noiseless_loopback(order, burst, reset):
    total = 0
    for seed in range(8):
        cfg = LinkConfig(
            seed=seed, order=order, hops=100, dwell_us=200, reset_phase=reset, burst=burst
        )
        result = receive(transmit(cfg))
        assert result.errors == 0
        total += result.recovered.size
    assert total > 100_000


@pytest.mark.parametrize("order", [2, 4])
@pytest.mark.parametrize("eb_db", [0, 4, 7])
def test_sample_chain_against_coherent_awgn(order, eb_db):
    # Test the actual oversampled chain; independent closed-form reference values.
    expected = {0: 0.0786496, 4: 0.0125008, 7: 0.000772675}[eb_db]
    assert theoretical_ber(eb_db) == pytest.approx(expected, rel=1e-5)
    errors = total = 0
    for seed in range(6):
        cfg = LinkConfig(order=order, seed=seed, hops=100, dwell_us=200)
        rx = receive(transmit(cfg), eb_db=eb_db)
        errors += rx.errors
        total += rx.recovered.size
    low, high = binom.interval(0.9999, total, expected)
    assert low <= errors <= high


def test_noise_variance_and_independent_streams():
    x = add_noise(np.zeros(100_000), 0, 2, np.random.default_rng(42))
    assert np.var(x.real) == pytest.approx(0.25, rel=0.02)
    assert np.var(x.imag) == pytest.approx(0.25, rel=0.02)
    tx = transmit(LinkConfig())
    np.testing.assert_array_equal(receive(tx, eb_db=4).decisions, receive(tx, eb_db=4).decisions)


@pytest.mark.parametrize(
    "invalid",
    [
        {"rate": 750_000},
        {"hops": 0},
        {"span": 25_000_000},
        {"dwell_us": 101},
        {"fs": 40_000_000, "hops": 100, "dwell_us": 200},
    ],
)
def test_reject_unsupported_sampling(invalid):
    with pytest.raises(ValueError):
        LinkConfig(**invalid)


def test_interchange_known_bytes():
    raw, clipped = encode(np.array([-1 + 0.5j, 2 - 0.5j]), 1)
    assert raw == bytes([128, 64, 127, 192])
    assert clipped == 0.25
    np.testing.assert_array_equal(decode(raw, 20e6).samples, [-1 + 0.5j, 127 / 128 - 0.5j])
    assert json.loads(metadata(20e6, 1, LinkConfig()))["global"]["core:datatype"] == "ci8"
    with pytest.raises(ValueError):
        decode(raw[:3], 20e6)
