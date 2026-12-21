"""First three experiments: representations, symbol recovery and digital tuning."""

import numpy as np
import plotly.graph_objects as go
import streamlit as st
from charts import BLUE, ORANGE, TEAL, iq, psd, scatter, show, traces
from scipy import signal

from waveformlab.dsp import oscillator, rrc, spectrum, theoretical_ber
from waveformlab.link import LinkConfig, receive, transmit
from waveformlab.performance import sweep


def iq_lesson(lab, seed):
    a, b, c = st.columns(3)
    mhz = a.slider("Tone frequency (MHz)", -15.0, 15.0, 1.25, 0.125)
    fs = b.select_slider("Sample rate (MSPS)", [5, 10, 20, 40], 20) * 1e6
    cursor = c.slider("Inspect sample n", 0, 63, 5)
    amp, phase, count = 1.0, 0, 1024
    if lab:
        a, b, c = st.columns(3)
        amp = a.slider("Amplitude", 0.1, 2.0, 1.0)
        phase = b.slider("Initial phase (°)", -180, 180, 0)
        count = c.select_slider("Record length", [256, 1024, 4096], 1024)
    x = amp * oscillator(mhz * 1e6, fs, count, np.deg2rad(phase))[0]
    z = x[cursor]
    alias = (mhz * 1e6 + fs / 2) % fs - fs / 2
    if abs(alias - mhz * 1e6) > 1e-6:
        st.warning(
            f"Sampling folds the tone to {alias / 1e6:+g} MHz. The original frequency is ambiguous."
        )
    left, right = st.columns([1.6, 1])
    with left:
        t = np.arange(64) / fs * 1e6
        fig = go.Figure()
        for name, y, color in (("I", x.real, BLUE), ("Q", x.imag, TEAL)):
            fig.add_scatter(
                x=t, y=y[:64], name=name, mode="lines+markers", marker_size=4, line_color=color
            )
        fig.add_vline(x=t[cursor], line_dash="dot", line_color=ORANGE)
        fig.update_layout(xaxis_title="Time (µs)", yaxis_title="Amplitude")
        show(fig, "Quadrature samples", 330)
    with right:
        fig = go.Figure()
        circle = amp * np.exp(1j * np.linspace(0, 2 * np.pi, 129))
        fig.add_scatter(x=circle.real, y=circle.imag, mode="lines", line_color="#C3D5EF")
        trail = x[max(0, cursor - 7) : cursor + 1]
        fig.add_scatter(
            x=trail.real,
            y=trail.imag,
            mode="markers",
            marker={"size": np.linspace(4, 10, len(trail)), "color": TEAL},
        )
        fig.add_scatter(
            x=[0, z.real], y=[0, z.imag], mode="lines+markers", line={"width": 3, "color": ORANGE}
        )
        fig.update_layout(xaxis_title="I", yaxis_title="Q", yaxis_scaleanchor="x", showlegend=False)
        show(fig, f"x[{cursor}] = {z.real:.3f} {z.imag:+.3f}j", 330)
    st.info(
        "**Try it**　Step n forward, then reverse the tone frequency. The phasor reverses "
        "direction. With zero initial phase, I alone cannot tell the two directions apart."
    )
    real = np.sqrt(2) * x.real
    f, p = spectrum(x, fs)
    _, r = spectrum(real, fs)
    traces(
        f / 1e6,
        {"Complex IQ": 10 * np.log10(p.clip(1e-16)), "√2 · I": 10 * np.log10(r.clip(1e-16))},
        "Signed spectrum · Hann window",
        "Frequency (MHz)",
        "PSD (dB/Hz)",
    )
    st.caption(
        f"Sample interval {1e9 / fs:g} ns · FFT spacing {fs / count / 1e3:.3f} kHz · "
        f"wrapped phase {np.angle(z, deg=True):.1f}° · |x|² = {abs(z) ** 2:.3f}"
    )
    with st.expander("From complex envelope to real RF"):
        st.latex(r"x[n]=I[n]+jQ[n]=A e^{j(2\pi f n/F_s+\phi_0)}")
        st.latex(r"s(t)=\sqrt{2}\,[I(t)\cos(2\pi f_ct)-Q(t)\sin(2\pi f_ct)]")
        st.write(
            "A and φ₀ set amplitude and phase; f is the offset from the RF center fᶜ. "
            "The √2 convention preserves mean passband power for separated sidebands. "
            "The real trace above is a projection at zero LO frequency. Below, a separate "
            "illustrative RF clock samples a 50 MHz carrier at 200 MSPS."
        )
        rf, _ = oscillator(50e6 + mhz * 1e6, 200e6, 120, np.deg2rad(phase))
        traces(
            np.arange(120) * 5,
            {"RF": np.sqrt(2) * amp * rf.real},
            "Real passband",
            "Time (ns)",
            "Amplitude",
        )


def modulation(lab, seed):
    a, b, c = st.columns(3)
    scheme = a.radio("Modulation", ["BPSK", "QPSK"], index=1, horizontal=True)
    alpha = b.select_slider("RRC roll-off α", [0.1, 0.2, 0.25, 0.35, 0.5], 0.25)
    noise = c.select_slider("Eᵦ/N₀ (dB)", [*range(-3, 13), "Ideal"], "Ideal")
    rate = 800_000
    if lab:
        rate = st.select_slider("Symbol rate (ksym/s)", [400, 800, 1000], 800) * 1000
    cfg = LinkConfig(
        order=2 if scheme == "BPSK" else 4,
        rate=rate,
        alpha=alpha,
        seed=seed,
        hopping=False,
        hops=40,
    )
    tx = transmit(cfg)
    rx = receive(tx, eb_db=None if noise == "Ideal" else noise)
    x = tx.baseband.samples
    cols = st.columns(4)
    cols[0].metric("Uncoded bit rate", f"{rate * tx.bits.shape[1] / 1e6:g} Mb/s")
    cols[1].metric("Nominal width", f"{cfg.bandwidth / 1e6:g} MHz")
    cols[2].metric("Bit errors", f"{rx.errors} / {rx.recovered.size:,}")
    cols[3].metric("RMS EVM", f"{rx.evm:.2%}")
    left, right = st.columns([1.5, 1])
    start_symbol = 8
    symbols_shown = 14
    with left:
        start = start_symbol * cfg.sps
        segment = x[start : start + symbols_shown * cfg.sps]
        sample_index = np.arange(0, segment.size, cfg.sps)
        iq(
            segment,
            cfg.fs,
            "Transmit pulse train",
            start / cfg.fs * 1e6,
            sample_index=sample_index,
            quadrature=scheme == "QPSK",
        )
        st.caption(
            f"Red dots: one sample per symbol, every {cfg.sps} samples "
            f"({1e6 / rate:g} µs). After the matched filter, these instants recover the symbols."
        )
    with right:
        scatter(rx.decisions, "Decisions · orange targets", tx.symbols)
    stream = " ".join(
        "".join(str(bit) for bit in group)
        for group in tx.bits[start_symbol : start_symbol + symbols_shown]
    )
    st.caption(f"Bits at the red dots, left to right: `{stream}`")
    st.info(
        "**Try it**　Switch QPSK to BPSK. The bit rate halves at fixed symbol rate, "
        "but the nominal spectral width stays the same. Reduce Eᵦ/N₀ until the clouds cross an axis."
    )
    eye, spectrum_col = st.columns(2)
    with eye:
        matched = rx.stages["Matched"]
        sp = int(matched.fs / rate)
        segments = matched.samples.real[8 * sp : 88 * sp].reshape(-1, 2 * sp)
        fig = go.Figure()
        for row in segments:
            fig.add_scatter(
                x=np.arange(-sp, sp) / sp,
                y=row,
                line_color=BLUE,
                mode="lines",
                opacity=0.24,
                showlegend=False,
            )
        fig.update_layout(xaxis_title="Symbol periods from decision", yaxis_title="I")
        show(fig, "Matched-filter eye")
    with spectrum_col:
        psd(x, cfg.fs, "Transmitted spectrum")
    if lab and st.button("Run eight-block BER sweep"):
        with st.spinner("Simulating matched filtering and decisions…"):
            st.session_state.sweep = cfg, sweep(cfg, range(0, 9, 2))
    eb = np.arange(-3, 12.1, 0.1)
    fig = go.Figure()
    fig.add_scatter(x=eb, y=theoretical_ber(eb), mode="lines", name="Coherent AWGN")
    if noise != "Ideal" and rx.errors:
        fig.add_scatter(x=[noise], y=[rx.ber], mode="markers", marker_size=12, name="Observed")
    if lab and "sweep" in st.session_state and st.session_state.sweep[0] == cfg:
        points = st.session_state.sweep[1]
        measured = {db: p for db, p in points.items() if p.errors}
        fig.add_scatter(
            x=list(measured),
            y=[p.ber for p in measured.values()],
            mode="markers",
            name="Sweep · 95% interval",
            marker_color=ORANGE,
            error_y={
                "type": "data",
                "symmetric": False,
                "array": [p.interval().high - p.ber for p in measured.values()],
                "arrayminus": [p.ber - p.interval().low for p in measured.values()],
            },
        )
        st.caption(
            f"{points[0].bits:,} valid bits per point · same data and scaled noise across levels. "
            "Binomial intervals assume independent errors; finite pulse tails can correlate them."
        )
        for db, point in points.items():
            if not point.errors:
                st.caption(f"{db} dB: zero errors; 95% interval [0, {point.interval().high:.2g}].")
    fig.update_layout(xaxis_title="Eᵦ/N₀ (dB)", yaxis_title="BER", yaxis_type="log")
    show(fig, "Bit error probability")
    if not rx.errors:
        st.caption(
            "Zero observed errors cannot be plotted on a log axis. This finite run does not prove zero BER."
        )
    with st.expander("Mapping, matched filtering and the error bound"):
        st.latex(r"x[n]=\sum_k a_k p[n-kL],\quad L=F_s/R_s,\quad B=(1+\alpha)R_s")
        st.write(
            f"0 maps to +1, 1 to −1. QPSK uses I then Q, scaled by 1/√2. "
            f"First three bit groups: {tx.bits[:3].tolist()}. "
            f"Each symbol aₖ excites a unit-energy pulse p at {cfg.sps} samples/symbol. "
            "Transmit and receive root raised cosines approximate a Nyquist pulse together. "
            "The 10-symbol truncation leaves residual ISI, most visible at low roll-off."
        )
        h = rrc(cfg.sps, alpha)
        pair = signal.convolve(h, h, mode="same")
        traces(
            (np.arange(h.size) - h.size // 2) / cfg.sps,
            {"RRC": h, "Matched pair": pair},
            "Impulse responses",
            "Symbol periods",
            "Amplitude",
        )
        st.latex(r"P_b=\tfrac12\mathrm{erfc}\sqrt{E_b/N_0},\quad E_s=E_b\log_2 M=1")
        st.write(
            "Theory assumes ideal coherent AWGN. Complex sample noise variance is N₀, "
            "split equally between axes. Only valid symbol centers enter the error count."
        )


def nco(lab, seed):
    st.write(
        "Digital tuning shifts a sampled complex spectrum to a new center frequency "
        "after the ADC, while the analog local oscillator and RF filter stay fixed. "
        "A receiver needs that shift when a residual carrier offset remains after "
        "downconversion, when a hopping schedule visits several channels inside one "
        "sampled span, or when another signal already inside the digitized band must "
        "move to baseband for filtering and demodulation. The analog front end still "
        "sets which RF window the ADC sees. Digital tuning then repositions tones "
        "that already lie inside that sampled band, one sample at a time."
    )
    st.write(
        "A numerically controlled oscillator generates the complex local oscillator. "
        "Each sample, a P-bit phase accumulator adds a tuning word K and wraps modulo "
        "2ᴾ. The wrapped phase produces cosine and sine, the I and Q of the rotating "
        "exponential. Multiplying the input IQ by this oscillator rotates every sample "
        "and translates the spectrum by K·Fₛ/2ᴾ. Finite word length places the requested "
        "offset on a grid of Fₛ/2ᴾ. Multiplying later by the conjugate oscillator "
        "reverses the same rotation."
    )
    st.write(
        "The signed tuning word is the integer K that the accumulator adds on every "
        "sample: K = round(2ᴾ f / Fₛ). With the default 3.2 MHz request, 20 MSPS, and "
        "12 bits, K = round(4096 × 3.2 / 20) = 655. The realized NCO frequency is "
        "K·Fₛ/2ᴾ ≈ 3.198242 MHz; the leftover −1758 Hz is the tuning error. A negative "
        "word decrements the accumulator, so the NCO rotates the other way and the "
        "spectrum shifts downward. K = 0 holds the phase still. Because P bits can "
        "step only by Fₛ/2ᴾ, about 4883 Hz at these defaults, the requested offset "
        "lands on that grid."
    )
    a, b, c = st.columns(3)
    tune = a.slider("Requested offset (MHz)", -9.0, 9.0, 3.2, 0.05)
    width = b.select_slider("Accumulator bits", [4, 6, 8, 12, 16, 24, 32], 12)
    source = c.slider("Input tone (MHz)", -4.0, 4.0, 0.75, 0.05)
    fs = 20e6
    n = 4096
    word = round(tune * 1e6 / fs * 2**width)
    actual = word * fs / 2**width
    lo = oscillator(tune * 1e6, fs, n, bits=width)[0]
    x = oscillator(source * 1e6, fs, n)[0]
    y = x * lo
    a, b, c = st.columns(3)
    a.metric("Signed tuning word", f"{word:,}")
    b.metric("NCO", f"{actual / 1e6:.7g} MHz")
    c.metric("Tuning error", f"{actual - tune * 1e6:+.4g} Hz")
    if not -fs / 2 <= actual + source * 1e6 < fs / 2:
        st.warning("The translated tone crosses Nyquist and wraps into the sampled band.")
    psd(y, fs, "Input tone vs. post-NCO", x, names=("Post-NCO", "Input tone"))
    left, right = st.columns(2)
    with left:
        iq(lo[:48], fs, "Complex local oscillator")
    with right:
        phase = np.angle(lo[:48])
        traces(
            np.arange(48),
            {"Wrapped": phase, "Unwrapped": np.unwrap(phase)},
            "Phase accumulator",
            "Sample n",
            "Phase (rad)",
        )
    st.info(
        "**Try it**　Reduce the word length to four bits. The LO snaps to a coarser grid. "
        "Mixing back with the same LO still cancels the rotation."
    )
    if lab:
        inverse = st.radio(
            "Inverse oscillator", ["Same word", "Ideal requested frequency"], horizontal=True
        )
        recovered = y * (lo if inverse == "Same word" else oscillator(tune * 1e6, fs, n)[0]).conj()
        st.metric("Peak reconstruction error", f"{np.max(abs(recovered - x)):.4g}")
        iq((recovered - x)[:128], fs, "Residual after downconversion")
    with st.expander("Tuning resolution and analog limits"):
        st.latex(
            r"K=\mathrm{round}(2^P f/F_s),\quad \Delta f=F_s/2^P,\quad y[n]=x[n]e^{j2\pi Kn/2^P}"
        )
        st.write(
            f"The P-bit frequency grid here is {fs / 2**width:.6g} Hz. The accumulator wraps "
            "modulo 2ᴾ; the sine and cosine lookup is ideal. Analog retuning changes the "
            "RF window seen by the ADC. Digital mixing only repositions frequencies "
            "already sampled. It cannot recover content rejected by the analog filter."
        )
