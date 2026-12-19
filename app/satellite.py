"""Time–frequency grants, propagation and satellite-clock burst scheduling."""

from dataclasses import replace

import numpy as np
import plotly.graph_objects as go
import streamlit as st
from charts import BLUE, ORANGE, TEAL, show

from waveformlab.network import MODES, C, Terminal, allocate, constellation, synchronize

COLORS = [BLUE, TEAL, ORANGE, "#8456b3", "#bc436b", "#617791"]


def _grid(cells, users, title, blocked=None):
    labels = np.array(["·"] + [f"T{i + 1}" for i in range(users)])
    fig = go.Figure(
        go.Heatmap(
            z=cells,
            x=np.arange(1, cells.shape[1] + 1),
            y=np.arange(1, cells.shape[0] + 1),
            text=labels[cells],
            texttemplate="%{text}",
            colorscale=["#edf1f6", *COLORS[:users]],
            zmin=0,
            zmax=users,
            xgap=2,
            ygap=2,
            showscale=False,
            hovertemplate="Carrier %{y} · Slot %{x} · %{text}<extra></extra>",
        )
    )
    if blocked:
        fig.add_hrect(y0=blocked - 0.5, y1=blocked + 0.5, line_color="#bc2143", line_width=3)
    fig.update_xaxes(title="Time slot", dtick=1)
    fig.update_yaxes(title="Carrier", dtick=1)
    show(fig, title, 270)


def resources(lab: bool, seed: int):
    carriers, slots = 4, 10
    if lab:
        a, b = st.columns(2)
        carriers = a.slider("Carriers", 2, 8, carriers, key="grid_carriers")
        slots = b.slider("Slots per frame", 4, 16, slots, key="grid_slots")
    a, b, c, d = st.columns(4)
    users = a.slider("Terminals", 2, 6, 4, key="grid_users")
    load = b.slider("Load (%)", 0, 100, 80, 5, key="grid_load")
    blocked = c.selectbox(
        "Lost carrier",
        range(carriers + 1),
        index=1,
        format_func=lambda n: f"{n}" if n else "None",
        key="grid_lost",
    )
    permute = d.checkbox("Permute grants", True, key="grid_permute")
    size = carriers * slots
    grants = round(load * size / 100)
    grid = allocate(carriers, slots, users, grants, permute=permute, seed=seed)
    received = grid.physical.copy()
    if blocked:
        received[blocked - 1] = 0
    restored = grid.restore(received)
    lost = np.bincount(grid.logical[restored != grid.logical], minlength=users + 1)[1:]
    a, b, c = st.columns(3)
    a.metric("Granted cells", f"{grants} / {size}")
    b.metric("Delivered grants", f"{grants - lost.sum()} / {grants}" if grants else "—")
    c.metric("Most grants lost by one terminal", str(lost.max()))
    left, right = st.columns(2)
    with left:
        _grid(grid.logical, users, "Logical grants")
    with right:
        _grid(grid.physical, users, "Transmitted grid", blocked)
    st.caption("T = terminal · dot = idle · red outline = erased carrier.")
    st.write(
        "**Lost after inverse mapping:** "
        + " · ".join(f"T{i + 1}: {n}" for i, n in enumerate(lost))
    )
    st.markdown(
        "**Try it:** Set load to 100% and lose carrier 1. Toggle permutation. The same "
        "number of cells disappear, but who bears the loss?"
    )
    with st.expander("Allocation, permutation and tradeoffs"):
        st.write(
            "Each carrier × slot holds at most one grant. Split the requested cells evenly; "
            "the first terminals get any remainder. The shared seed shuffles all cells, "
            "including idle ones, without changing capacity."
        )
        st.latex(r"y_j=x_{\pi(j)},\qquad \hat x_i=\hat y_{\pi^{-1}(i)}")
        st.write(
            "Spreading a terminal across carriers can distribute a narrowband outage. "
            "It cannot recover erased data. Both ends need the same map and frame epoch. "
            "This grid assumes a terminal can use several carriers in one slot."
        )


def propagation(lab: bool, seed: int):
    a, b, c = st.columns(3)
    orbit = a.selectbox("Link", ["LEO", "GEO"], key="prop_orbit")
    leo = orbit == "LEO"
    distance = b.slider(
        "Initial range (km)",
        *((800, 2500, 1200) if leo else (35800, 41600, 38000)),
        step=100,
        key=f"prop_range_{orbit}",
    )
    vmax = 7000 if leo else 10
    rate = c.slider(
        "Range rate (m/s)",
        -vmax,
        vmax,
        4500 if leo else 5,
        100 if leo else 1,
        key=f"prop_rate_{orbit}",
    )
    a, b, c = st.columns(3)
    offset = a.slider("Clock offset (µs)", -200, 200, 60, key="prop_offset")
    drift = b.slider("Clock drift (ppm)", -5.0, 5.0, 1.0, 0.1, key="prop_drift")
    rms = c.slider("Ranging RMS (m)", 0, 1000, 100, 50, key="prop_noise")
    carrier = st.slider("Carrier (GHz)", 1, 30, 2, key="prop_rf") if lab else 2

    link = Terminal(distance, rate / 1000, offset, drift)
    t = np.arange(61)
    delay = link.delay_s(t)
    marker = link.marker_us(t)
    rtt = link.round_trip_s(t)
    estimate = rtt / 2 + np.random.default_rng(seed).normal(0, rms / C, t.size)
    a, b, c = st.columns(3)
    a.metric("Initial light time", f"{delay[0] * 1e3:.3f} ms")
    b.metric("Initial echo RTT", f"{rtt[0] * 1e3:.3f} ms")
    c.metric(f"Doppler at {carrier} GHz", f"{link.doppler_hz(carrier):+,.1f} Hz")
    links = constellation(orbit, 3, seed)
    links[1] = link
    left, right = st.columns(2)
    arrivals = go.Figure()
    for i, station in enumerate(links):
        elapsed = station.arrival_s(station.transmit_s(t)) - t
        arrivals.add_scatter(
            x=t,
            y=elapsed * 1e3,
            mode="lines",
            line_color=COLORS[i],
            name=f"T{i + 1} · {station.range_km:,.0f} km",
        )
    arrivals.update_xaxes(title="Local transmit clock (s)")
    arrivals.update_yaxes(title="Arrival − local timestamp (ms)")
    with left:
        show(arrivals, "Same clock reading, different arrivals")
        st.caption(
            "All three terminals send at the same local clock reading. Controls and metrics "
            "refer to T2. A fast clock sends early; a longer path adds delay."
        )
    fig = go.Figure()
    for label, y, color in (
        ("Subtract initial delay", marker - delay[0] * 1e6, ORANGE),
        ("True clock error", offset + drift * (t + delay), BLUE),
        ("Subtract half measured RTT", marker - estimate * 1e6, TEAL),
    ):
        fig.add_scatter(
            x=t,
            y=y,
            name=label,
            line_color=color,
            mode="lines",
            line_dash="dot" if color == TEAL else "solid",
        )
    fig.update_xaxes(title="Satellite marker time (s)")
    fig.update_yaxes(title="Clock error (µs)")
    with right:
        show(fig, "T2 · estimating clock error")
        st.caption(
            "Local marker receipt minus satellite send time contains both clock error and "
            "flight time. Subtracting a fresh delay estimate helps separate them."
        )
    st.caption(
        f"At 60 s: treating the marker as pure range gives {(marker[-1] * 1e-6 - delay[-1]) * C:+,.0f} m "
        f"error. The two-way estimate gives {(estimate[-1] - delay[-1]) * C:+,.0f} m."
    )
    st.markdown(
        "**Try it:** Set clock drift to zero, then reverse the range rate. A stale distance "
        "looks like clock drift. Positive range rate means receding and lowers received frequency."
    )
    with st.expander("Clock, ranging and Doppler equations"):
        st.latex(r"D(t)=\frac{R_0+vt}{c},\quad C_u(t)=(1+\epsilon)t+b,\quad f_D\simeq-f_c\,v/c")
        st.latex(r"M(t)=C_u(t+D(t))-t,\qquad \mathrm{RTT}(t)=D(t)+D(t+D(t))")
        st.write(
            "The satellite timestamps an immediate echo on its master clock, removing the "
            "terminal clock bias. Half the RTT approximates one-way delay; motion makes the "
            "legs slightly different. Independent Gaussian ranging errors are specified as "
            "one-way distance RMS. Linear range over 60 s, no atmosphere or turnaround delay."
        )


def _timeline(result, frame, burst_us):
    targets = (result.target_s[frame] - result.target_s[frame, 0]) * 1e6
    fig = go.Figure()
    for i, target in enumerate(targets):
        measured = target + result.residual_us[frame, i]
        color = ORANGE if result.overlapping[frame, i] else TEAL
        for start, y, ink in [(target, i + 0.13, BLUE), (measured, i - 0.13, color)]:
            fig.add_scatter(
                x=[start, start + burst_us],
                y=[y, y],
                mode="lines+markers",
                line={"color": ink, "width": 9},
                marker_size=6,
                showlegend=False,
                name=f"T{i + 1} " + ("target" if ink == BLUE else "arrival"),
                hovertemplate="%{x:,.2f} µs",
            )
    fig.update_yaxes(
        tickvals=np.arange(len(targets)), ticktext=[f"T{i + 1}" for i in range(len(targets))]
    )
    fig.update_xaxes(title="Time from first target (µs)")
    show(fig, "Satellite timeline · blue target / teal arrival / orange overlap", 245)


def synchronization(lab: bool, seed: int):
    a, b, c, d = st.columns(4)
    orbit = a.selectbox("Orbit", ["LEO", "GEO"], key="sync_orbit")
    mode = b.selectbox("Timing correction", MODES, index=4, key="sync_mode")
    update = c.slider("Update every (s)", 1, 30, 5, disabled=mode != "Periodic", key="sync_update")
    guard = d.slider("Guard (µs)", 0, 300, 60, 5, key="sync_guard")
    count, burst, rms, scale = 3, 500, 100, 1.0
    if lab:
        a, b, c, d = st.columns(4)
        count = a.slider("Terminals", 3, 6, count, key="sync_count")
        burst = b.slider("Burst (µs)", 100, 1000, burst, 50, key="sync_burst")
        rms = c.slider(
            "Ranging RMS (m)",
            0,
            3000,
            rms,
            50,
            key="sync_noise",
            disabled=mode not in ("Estimate once", "Periodic"),
        )
        scale = d.slider("Clock drift ×", 0.0, 5.0, scale, 0.1, key="sync_scale")
    links = [replace(x, drift_ppm=x.drift_ppm * scale) for x in constellation(orbit, count, seed)]
    result = synchronize(
        links,
        mode=mode,
        burst_us=burst,
        guard_us=guard,
        update_s=update,
        range_rms_m=rms,
        seed=seed,
    )
    errors = result.residual_us
    a, b, c, d = st.columns(4)
    a.metric("Peak |error|", f"{np.abs(errors).max():,.1f} µs")
    b.metric("Outside ±½ guard", f"{result.outside_guard.sum()} / {errors.size}")
    c.metric("Overlapping bursts", f"{result.overlapping.sum()} / {errors.size}")
    d.metric("Slot efficiency", f"{burst / (burst + guard):.1%}")
    st.caption(
        f"The regenerative satellite receives and decodes on its own clock. Each second, "
        f"{count} terminals share one carrier in consecutive {burst} µs bursts. "
        "Missing the assigned window need not mean hitting another burst."
    )
    a, b = st.columns([3, 1])
    frame = a.slider("Inspect frame (one per second)", 0, len(errors) - 1, 4, key="sync_frame")
    i = b.selectbox("Burst", range(count), format_func=lambda n: f"T{n + 1}", key="sync_terminal")
    fig = go.Figure()
    for n in range(count):
        fig.add_scatter(y=errors[:, n], name=f"T{n + 1}", mode="lines", line_color=COLORS[n])
    fig.add_scatter(
        x=[frame],
        y=[errors[frame, i]],
        mode="markers",
        name="Selected burst",
        marker={"size": 10, "color": COLORS[i], "line": {"color": "white", "width": 1}},
    )
    fig.add_hrect(y0=-guard / 2, y1=guard / 2, fillcolor=TEAL, opacity=0.13, line_width=0)
    fig.add_vline(x=frame, line_dash="dot", line_color="#63748a")
    fig.update_xaxes(title="Frame")
    fig.update_yaxes(title="Arrival − target (µs)")
    show(fig, "Arrival error · shaded region is the guard budget", 280)
    _timeline(result, frame, burst)

    link = links[i]
    residual = float(errors[frame, i])
    st.session_state["arrival_us"] = residual
    st.write(
        f"**T{i + 1} · frame {frame}** — transmit {result.transmit_s[frame, i]:.9f} s → "
        f"measured arrival {result.arrival_s[frame, i]:.9f} s · "
        f"target {result.target_s[frame, i]:.9f} s · **{residual:+,.3f} µs**"
    )
    st.caption(
        f"Satellite times. T{i + 1} starts at {link.range_km:,.0f} km, {link.rate_km_s * 1000:+,.0f} m/s, "
        f"clock {link.offset_us:+.1f} µs and {link.drift_ppm:+.2f} ppm. "
        "This residual is ready to import in the receiver. Positive means late."
    )
    st.markdown(
        "**Try it:** On LEO compare Estimate once with Periodic. Shorten the update interval "
        "until overlaps disappear. Widening the guard also helps, but costs payload time."
    )
    with st.expander("From a downlink marker to an uplink grant"):
        st.write(
            "Free clock sends at local time S, the satellite target. Marker only adds the "
            "latest local marker difference M. This removes a static clock bias but leaves "
            "both propagation legs. Ideal solves the exact launch time using true range."
        )
        st.latex(r"x+D(x)=S,\qquad C_u(x_{\rm est})=S+M-2\hat D")
        st.write(
            f"Estimate once uses the first marker and half-RTT estimate ({rms} m RMS); "
            "Periodic refreshes both. Hold the correction without predicting motion or "
            "drift. Markers occur on integer seconds, 0.6 s before the first target. "
            "Timing messages are assumed available in time. Arrivals are exact events, "
            "with fixed burst duration and no sampled waveform or decoding model."
        )
