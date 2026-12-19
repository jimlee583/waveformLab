"""Display-only transformations; measurements always use the original arrays."""

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from waveformlab.dsp import spectrogram, spectrum

BLUE = "#195BDC"
TEAL = "#008F82"
ORANGE = "#DA6317"


def show(fig, title, height=310):
    fig.update_layout(
        title={"text": f"<b>{title}</b>", "x": 0.035, "y": 0.93, "font_size": 16},
        height=height,
        paper_bgcolor="white",
        plot_bgcolor="white",
        font={"family": "Arial, sans-serif", "color": "#233F5F", "size": 12},
        margin={"l": 18, "r": 20, "b": 15, "t": 62},
        colorway=[BLUE, TEAL, ORANGE, "#7744C3"],
        legend={"orientation": "h", "y": -0.22, "x": 0},
        hoverlabel={"bgcolor": "#10233D", "font_color": "white"},
    )
    for axis in (fig.update_xaxes, fig.update_yaxes):
        axis(gridcolor="#E5ECF4", zerolinecolor="#AEBED3", automargin=True, title_font_size=12)
    st.plotly_chart(fig, theme=None, config={"displaylogo": False, "scrollZoom": False})


def traces(x, series, title, xlabel, ylabel, height=310):
    fig = go.Figure()
    for name, y in series.items():
        fig.add_scatter(x=x, y=y, mode="lines", name=name, line_width=2)
    fig.update_layout(xaxis_title=xlabel, yaxis_title=ylabel, hovermode="x unified")
    show(fig, title, height)


def iq(x, fs, title, start_us=0, sample_index=None, quadrature=True):
    t = np.arange(x.size) / fs * 1e6 + start_us
    series = [("I", np.real(x), BLUE)]
    if quadrature:
        series.append(("Q", np.imag(x), TEAL))
    if sample_index is None:
        traces(t, {name: y for name, y, _ in series}, title, "Time (µs)", "Amplitude")
        return
    fig = go.Figure()
    for name, y, color in series:
        fig.add_scatter(x=t, y=y, mode="lines", name=name, line={"width": 2, "color": color})
        fig.add_scatter(
            x=t[sample_index],
            y=y[sample_index],
            mode="markers",
            name="Sample",
            marker={"color": "#D7263D", "size": 8},
            showlegend=False,
            hovertemplate="%{x:.3f} µs<br>%{y:.3f}<extra>" + name + " sample</extra>",
        )
    fig.update_layout(xaxis_title="Time (µs)", yaxis_title="Amplitude", hovermode="x unified")
    show(fig, title)


def psd(samples, fs, title="Power spectrum", other=None, names=("Signal", "Reference")):
    series = {}
    for name, x in zip(names, (samples, other)):
        if x is None:
            continue
        f, p = spectrum(x, fs)
        # Max pooling only for the browser. Retain the strongest bin per group.
        bins = int(np.ceil(len(f) / 4000))
        idx = np.arange(0, len(f), bins)
        series[name] = 10 * np.log10(np.maximum(np.maximum.reduceat(p, idx), 1e-18))
        freq = (f[idx] + f[np.minimum(idx + bins - 1, len(f) - 1)]) / 2e6
    traces(freq, series, title, "Baseband frequency (MHz)", "PSD (dB/Hz)")


def scatter(samples, title, reference=None):
    fig = go.Figure()
    x = samples[:3500]
    fig.add_scatter(
        x=x.real,
        y=x.imag,
        mode="markers",
        name="Observed",
        marker={"color": BLUE, "size": 5, "opacity": 0.6},
    )
    if reference is not None:
        points = np.unique(reference)
        fig.add_scatter(
            x=points.real,
            y=points.imag,
            mode="markers",
            name="Ideal",
            marker={"color": ORANGE, "size": 12, "symbol": "x"},
        )
    fig.update_layout(
        xaxis_title="In-phase", yaxis_title="Quadrature", yaxis_scaleanchor="x", showlegend=False
    )
    show(fig, title)


def waterfall(x, fs, window, title, dwell=None, selected=0):
    f, t, p = spectrogram(x, fs, window)
    db = 10 * np.log10(np.maximum(p, 1e-20))
    fig = go.Figure(
        go.Heatmap(
            x=t * 1e6,
            y=f / 1e6,
            z=db - db.max(),
            zmin=-60,
            zmax=0,
            colorscale=["#0C1E3F", "#123C74", "#126CBC", "#169DAA", "#60E2CB", "#FFDB72"],
            colorbar={"title": "dB", "thickness": 12},
            hovertemplate="%{x:.2f} µs · %{y:.3f} MHz<br>%{z:.1f} dB<extra></extra>",
        )
    )
    if dwell is not None:
        fig.add_vrect(
            x0=dwell * selected,
            x1=dwell * (selected + 1),
            line_color="white",
            line_width=1.5,
            fillcolor="rgba(255,255,255,.09)",
        )
    fig.update_layout(xaxis_title="Time (µs)", yaxis_title="Frequency (MHz)")
    show(fig, title, 360)
