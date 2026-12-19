"""Shared transmitter settings persist when moving between the hop inspector and receiver."""

import json

import numpy as np
import streamlit as st
from charts import iq, psd, scatter, traces, waterfall
from scipy import signal

from waveformlab.link import LinkConfig, channel_filter, receive, transmit


def settings(lab, seed):
    old = st.session_state.get("link", LinkConfig())
    a, b, c, d = st.columns(4)
    order = a.radio(
        "Modulation",
        [2, 4],
        index=int(old.order == 4),
        format_func=lambda x: "BPSK" if x == 2 else "QPSK",
        horizontal=True,
        key="hop_mod",
    )
    dwell = b.select_slider("Dwell (µs)", [50, 100, 150, 200], old.dwell_us, key="hop_dwell")
    hops = c.slider("Hops", 4, 40, old.hops, key="hop_count")
    burst = d.radio(
        "Envelope",
        [False, True],
        index=int(old.burst),
        horizontal=True,
        format_func=lambda x: "Gated" if x else "Continuous",
        key="hop_burst",
    )
    fs, rate, span, alpha = old.fs, old.rate, old.span, old.alpha
    if lab:
        a, b, c, d = st.columns(4)
        fs = a.select_slider("MSPS", [20, 40], fs // 10**6, key="hop_fs") * 10**6
        rate = b.select_slider("ksym/s", [400, 800, 1000], rate // 1000, key="hop_rs") * 1000
        span = c.select_slider("Span (MHz)", [8, 10, 14, 16], span // 10**6, key="hop_span") * 10**6
        alpha = d.select_slider("Roll-off", [0.1, 0.25, 0.35, 0.5], alpha, key="hop_alpha")
    reset = st.checkbox("Restart NCO phase at each hop", old.reset_phase, key="hop_phase")
    cfg = LinkConfig(
        fs=fs,
        rate=rate,
        span=span,
        alpha=alpha,
        reset_phase=reset,
        order=order,
        dwell_us=dwell,
        hops=hops,
        burst=burst,
        seed=seed,
    )
    st.session_state.link = cfg
    st.caption(
        f"{fs / 1e6:g} MSPS · {rate / 1e3:g} ksym/s · α = {alpha} · "
        f"{cfg.bandwidth / 1e6:g} MHz nominal width · {len(cfg.centers)} channels "
        f"in {span / 1e6:g} MHz · {cfg.dwell:,} samples / {cfg.dwell // cfg.sps} symbols "
        f"per hop · {1e6 / dwell:,.1f} hops/s"
    )
    if burst:
        st.caption(
            "Gated: six empty symbol centers at each edge contain the pulse tails. "
            "This one-burst-per-dwell example trades payload time for isolation."
        )
    return transmit(cfg)


def hopping(lab, seed):
    tx = settings(lab, seed)
    cfg = tx.cfg
    a, b = st.columns([2, 1])
    hop = a.slider("Inspect hop", 1, cfg.hops, 2) - 1
    window = b.select_slider("Hann window (samples)", [128, 256, 512, 1024, 2048], 512)
    dwell = cfg.dwell_us
    x = tx.wideband.samples
    waterfall(x, cfg.fs, window, "Wideband spectrogram · relative to peak", dwell, hop)
    st.caption(
        f"Window {window / cfg.fs * 1e6:g} µs · nominal bin spacing {cfg.fs / window / 1000:.2f} kHz · "
        f"hop {hop + 1} at {tx.frequencies[hop] / 1e6:+g} MHz, {hop * dwell}–{(hop + 1) * dwell} µs"
    )
    if window >= cfg.dwell:
        st.warning("This window spans at least one dwell. A column can contain two or more hops.")
    i = hop * cfg.dwell
    a, b = st.columns(2)
    with a:
        psd(x[i : i + cfg.dwell], cfg.fs, f"Hop {hop + 1} · individual spectrum")
    with b:
        j = i or cfg.dwell
        local = slice(j - 24, j + 24)
        traces(
            np.arange(-24, 24),
            {"NCO": np.unwrap(np.angle(tx.carrier[local]))},
            f"Phase around hop {j // cfg.dwell + 1}",
            "Samples from boundary",
            "Phase (rad)",
        )
    st.info(
        "**Try it**　Change the window from 128 to 2,048 samples. Narrower frequency bins "
        "cost time localization. Now toggle phase reset and inspect the boundary slope and jump."
    )
    with st.expander("How the carrier moves · phase and spectrum"):
        st.latex(r"y[n]=x[n]e^{j\phi[n]},\quad \phi[n+1]=\phi[n]+2\pi f_{\lfloor n/N_h\rfloor}/F_s")
        st.write(
            "The seeded schedule visits every channel in a shuffled cycle. Nₕ is dwell in "
            "samples. Continuous phase changes the slope; a reset starts the new carrier at "
            "zero radians. Integer cycles per dwell can make both identical. The splatter "
            "from a transition is not captured by the nominal raised-cosine width. "
            "The displayed phase is locally unwrapped, up to a multiple of 2π."
        )
        psd(x, cfg.fs, "Aggregate wideband spectrum")
        st.write("Channel centers (MHz): " + ", ".join(f"{f / 1e6:+g}" for f in cfg.centers))
        st.write("Sequence (MHz): " + " → ".join(f"{f / 1e6:+g}" for f in tx.frequencies))


def compare(cfg, params, rx):
    snapshot = {
        "version": 1,
        "link": cfg.model_dump(),
        "receiver": params,
        "metrics": {"bits": rx.recovered.size, "errors": rx.errors, "ber": rx.ber, "evm": rx.evm},
    }
    with st.expander("Compare runs and export settings"):
        a, b = st.columns(2)
        if a.button("Pin current run as baseline"):
            st.session_state.baseline = snapshot
        b.download_button(
            "Download current run",
            json.dumps(snapshot, indent=2),
            "waveformlab-run.json",
            "application/json",
        )
        if "baseline" not in st.session_state:
            st.caption(
                "Pin a run, then change one control. The baseline stays fixed until reset or replaced."
            )
            return
        before = st.session_state.baseline
        delta = []
        for group in ("link", "receiver"):
            for name, value in snapshot[group].items():
                old = before[group][name]
                if value != old:
                    delta.append(f"{name}: {old} → {value}")
        st.write(" · ".join(delta) or "Settings match the pinned run.")
        for column, name, run in zip(st.columns(2), ["Pinned", "Current"], [before, snapshot]):
            m = run["metrics"]
            column.write(
                f"**{name}**  \n{m['errors']:,} errors / {m['bits']:,} bits  \n"
                f"BER {m['ber']:.4g} · EVM {m['evm']:.2%}"
            )


def receiver(lab, seed):
    tx = settings(lab, seed)
    cfg = tx.cfg
    a, b, c = st.columns(3)
    lag = a.slider("RX schedule lag (samples)", -50, 50, 0)
    cfo = b.slider("Carrier error (Hz)", -2000, 2000, 0, 25)
    noise = c.select_slider("Eᵦ/N₀ (dB)", [*range(-3, 13), "Ideal"], "Ideal")
    arrival = 0
    if "arrival_us" in st.session_state:
        us = st.session_state.arrival_us
        if st.checkbox(f"Apply lesson 08 arrival residual ({us:+,.3f} µs)"):
            arrival = round(us * cfg.fs / 1e6)
            st.caption(
                f"Shift this synthetic record by {arrival:,} samples (nearest sample). "
                "Only timing transfers; the satellite scenario does not generate IQ."
            )
            if abs(arrival) >= len(tx.wideband.samples):
                st.warning(
                    "The burst misses the entire capture. The slicer will see only silence or noise."
                )
    params = {
        "eb_db": None if noise == "Ideal" else noise,
        "cfo": cfo,
        "arrival": arrival,
        "schedule_lag": lag,
    }
    rx = receive(tx, **params)
    a, b, c, d = st.columns(4)
    a.metric("Errors / valid bits", f"{rx.errors:,} / {rx.recovered.size:,}")
    b.metric("BER", f"{rx.ber:.4g}")
    c.metric("RMS EVM", f"{rx.evm:.2%}")
    d.metric("After ÷5", f"{cfg.fs / 5e6:g} MSPS")
    name = st.radio("Inspect signal", list(rx.stages), index=1, horizontal=True)
    stage = rx.stages[name]
    a, b = st.columns([1.7, 1])
    with a:
        waterfall(stage.samples, stage.fs, 256, f"{name} · normalized STFT")
    with b:
        scatter(rx.decisions, "Final decisions", tx.symbols[tx.valid])
    st.caption(
        f"{name}: {stage.fs / 1e6:g} MSPS · {stage.samples.size:,} samples · "
        f"mean |x|² = {stage.power:.4g} · aligned RX delay {stage.latency * 1e6:g} µs"
    )
    st.info(
        "**Try it**　Compare Wideband and Dehopped, then delay the replica by one sample. "
        "Even inside a dwell, the same delay creates a different phase error at each frequency."
    )
    compare(cfg, params, rx)
    if lab:
        a, b = st.columns(2)
        with a:
            iq(stage.samples[:160], stage.fs, "Stage waveform")
        with b:
            f, h = signal.freqz(channel_filter(cfg.fs, cfg.bandwidth), fs=cfg.fs, worN=2048)
            traces(
                f / 1e6,
                {"FIR": 20 * np.log10(abs(h).clip(1e-7))},
                "Anti-alias response",
                "Frequency (MHz)",
                "Gain (dB)",
            )
        st.code(
            "Sent     "
            + "".join(map(str, tx.bits[tx.valid].ravel()[:48]))
            + "\nReceived "
            + "".join(map(str, rx.recovered[:48]))
        )
    with st.expander("Coherent receiver · filter delay and hardware"):
        st.latex(r"z[n]=y[n]e^{-j\hat\phi[n]},\quad \tau_g=(N-1)/(2F_s)")
        st.write(
            "A conjugate replica cancels the transmit phase when aligned. The 201-tap FIR "
            "limits aliases before retaining every fifth sample. A unit-energy RRC matches "
            "the transmit pulse at the new rate; √5 restores decision amplitude. Both FIR "
            "group delays are compensated offline. The detector knows the symbol epoch "
            "and excludes six edge symbols per record or gated burst. Residual EVM at "
            "zero noise reflects finite filters. BER counts hard decisions even if lost."
        )
        st.write(
            "An RF front end selects the analog window. An FPGA can mix, filter and "
            "decimate near the ADC, leaving a lower-rate stream for host demodulation. "
            "A filter bank is an alternative when many channels must be observed together."
        )
