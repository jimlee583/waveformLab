"""Known-preamble burst acquisition lesson."""

import numpy as np
import plotly.graph_objects as go
import streamlit as st
from charts import BLUE, ORANGE, TEAL, show

from waveformlab.acquisition import FREQUENCIES, MAX_DELAY, PAYLOAD, SPS, TRAINING, simulate_burst


def _search_plot(est):
    fig = go.Figure(
        go.Heatmap(
            x=np.arange(MAX_DELAY + 1),
            y=FREQUENCIES,
            z=est.correlation,
            colorscale=[[0, "#f4f7fd"], [1, BLUE]],
            zmin=0,
            showscale=False,
            hovertemplate="Start %{x} · CFO %{y:.3f}<br>|C| = %{z:.3f}<extra></extra>",
        )
    )
    fig.add_scatter(
        x=[est.delay],
        y=[est.offset],
        mode="markers",
        marker={"symbol": "x", "color": ORANGE, "size": 11},
        showlegend=False,
        hovertemplate="Estimate: %{x} · %{y:.5f}<extra></extra>",
    )
    fig.update_xaxes(title="Start (samples)", dtick=4)
    fig.update_yaxes(title="CFO (cycles/symbol)")
    show(fig, "Preamble correlation |C|")


def _constellation(symbols, title, color, limit):
    fig = go.Figure()
    fig.add_scatter(
        x=symbols.real,
        y=symbols.imag,
        mode="markers",
        marker={"color": color, "opacity": 0.65},
        name="Payload",
    )
    ideal = np.array([-1, 1]) / np.sqrt(2)
    fig.add_scatter(
        x=np.repeat(ideal, 2),
        y=np.tile(ideal, 2),
        mode="markers",
        marker={"symbol": "cross", "size": 11, "color": "#172033"},
        name="Ideal",
    )
    fig.update_layout(showlegend=False)
    fig.update_xaxes(title="In-phase", range=[-limit, limit], constrain="domain")
    fig.update_yaxes(title="Quadrature", range=[-limit, limit], scaleanchor="x", constrain="domain")
    show(fig, title)


def impairments(lab: bool, seed: int):
    noise, carrier, timing = st.columns(3)
    snr = noise.slider("Es/N₀ (dB)", -6, 36, 16, key="acq_snr")
    offset = carrier.slider(
        "Carrier offset (cycles/symbol)", -0.06, 0.06, 0.013, 0.001, format="%.3f", key="acq_cfo"
    )
    delay = timing.slider("Start delay (samples)", 0, MAX_DELAY, 3, key="acq_delay")
    phase, bits = 30, 0
    if lab:
        angle, adc = st.columns(2)
        phase = angle.slider("Initial phase (°)", -180, 180, phase, key="acq_phase")
        bits = adc.select_slider(
            "ADC bits per I/Q channel",
            [0, 2, 3, 4, 6, 8, 12],
            format_func=lambda n: str(n) if n else "Bypass",
            key="acq_adc",
        )
    else:
        st.caption("Initial phase: 30° · ADC bypassed. Lab mode unlocks both controls.")

    result = simulate_burst(
        seed=seed, snr_db=snr, offset=offset, delay=delay, phase_deg=phase, adc_bits=bits
    )
    est, raw, corrected = result.estimate, result.raw, result.corrected
    a, b, c, d = st.columns(4)
    a.metric("Raw BER", f"{raw.ber:.2%}")
    b.metric("Corrected BER", f"{corrected.ber:.2%}")
    c.metric("Raw RMS EVM", f"{raw.evm:.1%}")
    d.metric("Corrected RMS EVM", f"{corrected.evm:.1%}")
    st.write(
        f"**Estimated start:** {est.delay} samples · **Carrier offset:** {est.offset:+.5f} "
        f"cycles/symbol · **Phase:** {est.phase_deg:+.1f}°"
    )
    if abs(offset) > FREQUENCIES[-1]:
        st.warning("The true carrier offset is outside the ±0.04 search. A peak can be misleading.")
    elif est.delay != delay:
        st.warning(
            "The strongest peak missed the true start. The receiver still decodes the burst."
        )

    limit = max(1.5, 1.1 * np.max(np.abs(np.concatenate((raw.symbols, corrected.symbols)))))
    search, before, after = st.columns([1.3, 1, 1])
    with search:
        _search_plot(est)
    with before:
        _constellation(raw.symbols, "Raw payload", ORANGE, limit)
    with after:
        _constellation(corrected.symbols, "Corrected payload", TEAL, limit)
    st.caption(
        f"Orange × = refined estimate. Dark crosses = ideal QPSK. Bit errors: "
        f"{raw.bit_errors} → {corrected.bit_errors} out of {2 * PAYLOAD} in one burst. "
        "Zero observed errors does not imply zero error probability."
    )
    st.markdown(
        "**Try it:** Set the delay to zero and sweep the carrier offset. A rotating cloud "
        "can still be decoded inside the search range. Then reduce Es/N₀: a small frequency "
        "error accumulates into a larger phase error late in the payload."
    )
    with st.expander("How acquisition works · equations and limits"):
        st.write(
            f"One burst is guaranteed: {TRAINING} known symbols then {PAYLOAD} random QPSK "
            f"symbols, each held for {SPS} samples. Raw decoding assumes start and carrier "
            "errors are zero. The receiver slides the repeated training samples p over "
            "the capture r, trying a grid of frequency offsets f."
        )
        st.latex(r"C(d,f)=\frac{1}{L}\sum_{n=0}^{L-1} r[d+n]\,p^*[n]\,e^{-j2\pi fn/4}")
        st.write(
            "The largest magnitude gives the integer start and coarse frequency. A finer "
            "frequency search at this start reduces drift at extra cost. The peak angle "
            "estimates initial phase. We undo the rotation, average each symbol and slice "
            "the signs of I and Q. Only grading uses the true payload."
        )
        st.latex(r"\mathrm{EVM}_{\rm RMS}=\sqrt{\sum_k |z_k-s_k|^2 / \sum_k |s_k|^2}")
        st.write(
            "Unit-energy symbols, complex white Gaussian noise and a fixed ±2 ADC range "
            "per axis. Es/N₀ refers to ideal symbol averaging before quantization. "
            "Correction cannot undo clipping or noise. No fractional timing, clock drift, "
            "multipath, detection threshold or tracking loop."
        )
