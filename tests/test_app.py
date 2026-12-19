"""Exercise the real Streamlit script without needing a browser or a radio."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

SCRIPT = Path(__file__).parents[1] / "app" / "main.py"


def navigate(app, lesson):
    app.button(key=f"lesson_{lesson - 1}").click().run()
    assert not app.exception
    assert app.get("plotly_chart")


@pytest.mark.parametrize("mode", ["Guided", "Laboratory"])
def test_whole_course(mode):
    app = AppTest.from_file(str(SCRIPT), default_timeout=15).run()
    app.radio(key="mode").set_value(mode).run()
    for lesson in range(1, 11):
        navigate(app, lesson)


def test_synchronization_transfer_and_reset():
    app = AppTest.from_file(str(SCRIPT), default_timeout=15).run()
    navigate(app, 4)
    app.slider(key="hop_count").set_value(32).run()
    navigate(app, 8)
    assert app.session_state.arrival_us != 0
    navigate(app, 5)
    assert app.session_state.link.hops == 32
    assert app.metric[1].value == "0"
    next(b for b in app.button if b.label.startswith("Pin current")).click().run()
    next(c for c in app.checkbox if c.label.startswith("Apply lesson")).check().run()
    assert not app.exception
    assert float(app.metric[1].value) > 0
    assert app.session_state.baseline["metrics"]["ber"] == 0
    next(b for b in app.button if b.label == "Reset experiments").click().run()
    assert not app.exception
    assert app.session_state.link.hops == 20
    assert "arrival_us" not in app.session_state
    assert "baseline" not in app.session_state


def test_ber_sweep():
    app = AppTest.from_file(str(SCRIPT), default_timeout=15).run()
    app.radio(key="mode").set_value("Laboratory").run()
    navigate(app, 2)
    next(b for b in app.button if "BER sweep" in b.label).click().run()
    assert not app.exception
    _, points = app.session_state.sweep
    assert points[0].ber > points[4].ber > points[8].ber
    assert points[0].interval().low < points[0].ber < points[0].interval().high
