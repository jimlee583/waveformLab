import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from waveformlab.network import C, Terminal, allocate, collisions, constellation, synchronize


@pytest.mark.parametrize("grants", [0, 2, 19, 32])
@pytest.mark.parametrize("permute", [False, True])
def test_balanced_one_to_one_grants(grants, permute):
    grid = allocate(4, 8, 3, grants, permute=permute, seed=42)
    assert grid.physical.shape == (4, 8)
    idle, *counts = np.bincount(grid.physical.ravel(), minlength=4)
    assert idle == 32 - grants
    assert max(counts) - min(counts) <= 1
    np.testing.assert_array_equal(np.sort(grid.order), np.arange(32))
    np.testing.assert_array_equal(grid.restore(grid.physical), grid.logical)
    if not permute:
        np.testing.assert_array_equal(grid.physical, grid.logical)


def test_permutation_is_repeatable_and_reverses_unique_payloads():
    grid = allocate(3, 6, 4, 18, permute=True, seed=12)
    same = allocate(3, 6, 4, 18, permute=True, seed=12)
    other = allocate(3, 6, 4, 18, permute=True, seed=13)
    payload = grid.order.reshape(3, 6)
    np.testing.assert_array_equal(same.restore(payload).ravel(), np.arange(18))
    assert not np.array_equal(other.restore(payload).ravel(), np.arange(18))
    with pytest.raises(ValueError):
        grid.restore(payload.T)
    with pytest.raises(ValueError):
        allocate(3, 6, 4, 19, permute=True, seed=12)


def test_one_carrier_outage_loses_exactly_its_grants():
    grid = allocate(4, 10, 4, 32, permute=True, seed=12)
    received = grid.physical.copy()
    received[1] = 0
    erased = grid.logical[grid.restore(received) != grid.logical]
    expected = grid.physical[1]
    np.testing.assert_array_equal(np.sort(erased), np.sort(expected[expected > 0]))


def test_marker_cannot_separate_clock_and_distance_but_echo_can():
    short = Terminal(1000, 0, 100, 0)
    long = Terminal(1000 + C * 100e-9, 0, 0, 0)
    assert short.marker_us(0) == pytest.approx(long.marker_us(0))
    assert short.round_trip_s(0) * C / 2 == pytest.approx(1e6)
    assert long.round_trip_s(0) - short.round_trip_s(0) == pytest.approx(200e-6)


def test_moving_link_uses_each_legs_departure_and_local_clock():
    link = Terminal(1500, -5, 75, 2)
    delay = 1450e3 / C
    assert link.delay_s(10) == pytest.approx(delay)
    assert link.marker_us(10) == pytest.approx(delay * 1e6 + 75 + 2 * (10 + delay))
    assert link.round_trip_s(10) == pytest.approx(delay * (2 - 5000 / C), abs=1e-14)
    assert link.doppler_hz(2) == pytest.approx(2e9 * 5000 / C)


@pytest.mark.parametrize("orbit", ["LEO", "GEO"])
def test_ideal_hits_satellite_epochs_despite_clock_and_motion(orbit):
    links = constellation(orbit, 6, 0)
    result = synchronize(links, mode="Ideal", guard_us=0)
    assert result.target_s.shape == (60, 6)
    assert np.all(result.transmit_s < result.arrival_s)
    np.testing.assert_allclose(result.arrival_s, result.target_s, rtol=0, atol=1e-12)
    assert not result.outside_guard.any()
    assert not result.overlapping.any()


def test_static_marker_alone_costs_two_legs_and_common_error_need_not_collide():
    links = [Terminal(36_000, 0, offset, 0) for offset in (-150, 0, 80)]
    delay_us = 36_000e3 / C * 1e6
    free = synchronize(links, mode="Free clock")
    marker = synchronize(links, mode="Marker only")
    once = synchronize(links, mode="Estimate once", range_rms_m=0)
    np.testing.assert_allclose(free.residual_us[0], delay_us - np.array([-150, 0, 80]))
    np.testing.assert_allclose(marker.residual_us, 2 * delay_us)
    assert marker.outside_guard.all()
    assert not marker.overlapping.any()
    assert not once.residual_us.any()


def test_clock_drift_residual_has_correct_sign_and_size():
    link = Terminal(1000, 0, 60, 2)
    once = synchronize([link], mode="Estimate once", range_rms_m=0)
    age = once.target_s - link.round_trip_s(0)
    np.testing.assert_allclose(once.residual_us, -2 * age / 1.000002, atol=1e-6)


def test_periodic_update_reuses_measurement_until_refresh():
    links = [Terminal(1000, 0, 20, 0)]
    once = synchronize(links, mode="Estimate once", range_rms_m=1000, seed=3)
    periodic = synchronize(links, mode="Periodic", update_s=5, range_rms_m=1000, seed=3)
    error_m = np.random.default_rng(3).normal(0, 1000)
    np.testing.assert_allclose(once.residual_us, -2 * error_m / C * 1e6, atol=1e-6)
    np.testing.assert_array_equal(once.residual_us[:5], periodic.residual_us[:5])
    assert periodic.residual_us[5, 0] != once.residual_us[5, 0]


def test_frequent_updates_prevent_leo_guard_errors_and_overlap():
    links = constellation("LEO", 3, 9)
    stale = synchronize(links, mode="Estimate once", range_rms_m=0)
    fresh = synchronize(links, mode="Periodic", update_s=1, range_rms_m=0)
    assert stale.outside_guard.any()
    assert stale.overlapping.any()
    assert not fresh.outside_guard.any()
    assert not fresh.overlapping.any()


def test_collisions_include_reordered_bursts_but_not_touching_edges():
    starts = np.array([[500, 0, 1000], [500, 1200, 499], [0, 0, 0]])
    np.testing.assert_array_equal(
        collisions(starts, 500), [[False] * 3, [True, False, True], [True] * 3]
    )


def test_guard_edges_are_inclusive_and_not_a_collision():
    links = [Terminal(C * 1e-6, 0, offset, 0) for offset in (960, 1040)]
    result = synchronize(links, mode="Free clock", guard_us=80)
    np.testing.assert_array_equal(result.residual_us[0], [40, -40])
    assert not result.outside_guard.any()
    assert not result.overlapping.any()


def test_selected_burst_passes_signed_microseconds_to_receiver():
    app = AppTest.from_string(
        "from satellite import synchronization\nsynchronization(True, 42)"
    ).run(timeout=15)
    assert not app.exception
    app.slider(key="sync_frame").set_value(19)
    app.selectbox(key="sync_terminal").select(2)
    app.run()
    assert not app.exception
    expected = synchronize(constellation("LEO", 3, 42), mode="Periodic", guard_us=60, seed=42)
    value = app.session_state["arrival_us"]
    assert type(value) is float
    assert value == expected.residual_us[19, 2] < 0
