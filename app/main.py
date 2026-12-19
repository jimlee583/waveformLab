"""Local entry point: uv run streamlit run app/main.py"""

from pathlib import Path

import streamlit as st
from fundamentals import iq_lesson, modulation, nco
from hopping import hopping, receiver
from impairments import impairments
from recording import recording
from satellite import propagation, resources, synchronization

st.set_page_config(page_title="WaveformLab", page_icon="📡", layout="wide")
st.html(Path(__file__).with_name("style.css"))

LESSONS = [
    (
        "Complex IQ",
        "How does direction of rotation encode the sign of frequency?",
        "Oscillator / I + jQ / Sample clock / Spectrum",
        iq_lesson,
    ),
    (
        "Digital modulation",
        "How do bits turn into a band-limited waveform and back?",
        "Bits / Symbol map / RRC pulse / AWGN / Matched filter / Decisions",
        modulation,
    ),
    (
        "Digital tuning",
        "How can we move a spectrum without retuning the analog front end?",
        "Tuning word / Phase accumulator / Complex LO / Mixer / Inverse mixer",
        nco,
    ),
    (
        "Frequency hopping",
        "What changes at a hop boundary, and what stays continuous?",
        "Symbols / Pulse shaping / Hop schedule + NCO / Wideband IQ",
        hopping,
    ),
    (
        "Hopping receiver",
        "Can a known schedule collapse a wideband recording to one channel?",
        "Wideband IQ / Dehop / Low-pass / Decimate / Match / Decide",
        receiver,
    ),
    (
        "Resource allocation",
        "Who owns each time-frequency cell before and after permutation?",
        "Logical slots / Assignment / Permutation / Physical grid",
        resources,
    ),
    (
        "Propagation & clocks",
        "Why does a common transmit time produce different arrivals?",
        "Geometry / Range / Light time / Clock / Arrival",
        propagation,
    ),
    (
        "Synchronization",
        "How do terminals align their bursts to the satellite’s receive clock?",
        "Beacon / Range estimate / Advance / Receive slot / Correction",
        synchronization,
    ),
    (
        "Burst acquisition",
        "How can a receiver find a burst and estimate its carrier error?",
        "Training + data / Channel / Correlator / Estimates / Decisions",
        impairments,
    ),
    (
        "SDR recordings",
        "What survives the conversion to signed 8-bit IQ?",
        "Synthetic IQ / Gain / Quantize / File / Recover IQ",
        recording,
    ),
]
GROUPS = {
    0: "Signal fundamentals",
    3: "Spread spectrum",
    6: "Satellite systems",
    8: "Receiver & hardware",
}


def navigate(index):
    st.session_state.page = index


def reset():
    page = st.session_state.page
    st.session_state.clear()
    navigate(page)


st.session_state.setdefault("page", 0)
page = st.session_state.page
title, question, chain, render = LESSONS[page]
section = GROUPS[max(i for i in GROUPS if i <= page)]

with st.sidebar:
    st.html("""
    <div class="brand"><svg viewBox="0 0 38 38" width="37" height="37" aria-hidden="true">
    <rect width="38" height="38" rx="10" fill="#2164E5"/>
    <path d="M5 19h3l3-8 5 18 5-22 5 18 3-6h4" fill="none" stroke="white"
    stroke-linejoin="round" stroke-width="2.4"/></svg>Waveform<span>Lab</span></div>
    """)
    for i, lesson in enumerate(LESSONS):
        if i in GROUPS:
            st.html(f'<div class="group">{GROUPS[i]}</div>')
        st.button(
            f"{i + 1:02}　{lesson[0]}",
            key=f"lesson_{i}",
            width="stretch",
            type="primary" if i == page else "tertiary",
            on_click=navigate,
            args=(i,),
        )
    st.divider()
    mode = st.radio("Workspace", ["Guided", "Laboratory"], horizontal=True, key="mode")
    lab = mode == "Laboratory"
    seed = st.number_input("Random seed", 0, 2**31 - 1, 42, key="seed")
    st.button("Reset experiments", icon=":material/restart_alt:", on_click=reset, width="stretch")

steps = '<span class="arrow">→</span>'.join(f"<b>{step}</b>" for step in chain.split(" / "))
st.html(f"""
<div class="lesson">
  <div class="eyebrow">LESSON {page + 1:02} / 10　 ·　 {section.upper()}</div>
  <h1>{title}</h1><p>{question}</p>
  <div class="flow">{steps}</div>
</div>""")
render(lab, seed)
st.divider()
prev, next_col = st.columns(2)
if page:
    prev.button("←  " + LESSONS[page - 1][0], on_click=navigate, args=(page - 1,))
if page + 1 < len(LESSONS):
    next_col.button(
        "Next: " + LESSONS[page + 1][0] + "  →",
        type="primary",
        on_click=navigate,
        args=(page + 1,),
        width="stretch",
    )
