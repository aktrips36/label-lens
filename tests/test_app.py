"""Headless UI test with Streamlit's AppTest (no LLM call)."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app.py")


def test_example_label_renders_cards():
    at = AppTest.from_file(APP, default_timeout=180).run()
    at.toggle[0].set_value(False).run()  # evidence-only mode
    analyze = next(b for b in at.button if b.label == "Analyze example")
    analyze.click().run()
    assert not at.exception
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Ingredients"] == "12"
    assert int(metrics["Vague terms decoded"]) >= 5
