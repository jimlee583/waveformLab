"""File-only SDR interchange. No hardware or RF control."""

import numpy as np
import streamlit as st
from charts import iq, psd

from waveformlab.link import LinkConfig, transmit
from waveformlab.recordings import decode, encode, metadata


def recording(lab, seed):
    source = st.radio("Recording", ["Synthetic loopback", "Import signed IQ"], horizontal=True)
    if source == "Synthetic loopback":
        cfg = st.session_state.get("link", LinkConfig()).model_copy(update={"seed": seed})
        if cfg.fs > 20e6:
            st.warning(
                "This simulation exceeds the nominal HackRF One sample rate. "
                "Use 20 MSPS in lesson 04 for a hardware-rate example."
            )
        x = transmit(cfg).wideband.samples
        gain = st.slider("Digital gain (dB)", -20, 30, 6)
        scale = 10 ** (gain / 20)
        raw, clip = encode(x, scale)
        capture = decode(raw, cfg.fs)
        error = capture.samples / scale - x
        snr = 10 * np.log10(np.mean(abs(x) ** 2) / np.mean(abs(error) ** 2))
        a, b, c = st.columns(3)
        a.metric("Recording", f"{len(raw):,} bytes")
        b.metric("Clipped components", f"{clip:.2%}")
        c.metric("Signal / conversion error", f"{snr:.2f} dB")
        a, b = st.columns(2)
        a.download_button(
            "Download IQ bytes", raw, "waveform.sigmf-data", "application/octet-stream"
        )
        b.download_button(
            "Download SigMF sidecar",
            metadata(cfg.fs, scale, cfg),
            "waveform.sigmf-meta",
            "application/json",
        )
        st.info(
            "**Try it**　Increase gain to use more codes, then watch clipping dominate. "
            "Download both files with the same basename. Import the data file at the rate below."
        )
    else:
        rate = st.number_input(
            "Complex sample rate (Hz) from recording metadata", 1, 40_000_000, 20_000_000
        )
        data = st.file_uploader(
            "Raw signed int8 I,Q pairs · first 400,000 samples",
            type=["sigmf-data", "iq", "bin", "raw"],
        )
        if not data:
            st.caption(
                "Use the synthetic loopback first, or provide an authorized local recording."
            )
            return
        if data.size < 16 or data.size % 2:
            st.error("Provide an even number of bytes and at least eight IQ pairs.")
            return
        capture = decode(data.read(800_000), rate)
    st.caption(
        f"{capture.fs / 1e6:g} MSPS · {capture.samples.size:,} complex samples · "
        f"{2 * capture.fs / 1e6:g} MB/s before metadata · raw ADC units divided by 128"
    )
    psd(capture.samples, capture.fs, "Recorded baseband")
    if lab:
        iq(capture.samples[:128], capture.fs, "First decoded samples")
    with st.expander("Byte order, analog limits and safe experiments"):
        st.latex(r"q(u)=\mathrm{clip}(\mathrm{round}(128Gu),-128,127)")
        st.write(
            "Apply gain G to each real component u, then interleave signed bytes I₀,Q₀,I₁,Q₁… "
            "Decode by dividing by 128. No unsigned offset, file header or endianness conversion. "
            "At 20 MSPS the data path must sustain 40 MB/s. Real analog filters, gain, IQ "
            "imbalance, DC offsets, dropped samples and oscillator errors are not modeled."
        )
        st.write(
            "HackRF One is half-duplex: a single unit cannot transmit and receive at once. "
            "This lesson has no radio controls. Future RF measurements require authorized "
            "frequencies, controlled connections, appropriate attenuation and verified input limits."
        )
