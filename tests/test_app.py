"""The Streamlit form must transmit and display exactly what the model predicts."""

from unittest.mock import patch

import pytest
from streamlit.testing.v1 import AppTest

from src import inference
from src.config import RATINGS, RAW_COLUMNS, ROOT

KEYS = {
    "Gender": "gender", "Customer Type": "customer", "Type of Travel": "travel", "Class": "class",
    "Age": "age", "Flight Distance": "distance",
    "Departure Delay in Minutes": "departure", "Arrival Delay in Minutes": "arrival",
    **{name: "rating_" + name for name in RATINGS},
}


@pytest.fixture(scope="module")
def app():
    return AppTest.from_file(str(ROOT / "app" / "streamlit_app.py"), default_timeout=60).run()


def submit(app, passenger):
    for field, value in passenger.items():
        kind = app.selectbox if isinstance(value, str) else app.number_input
        kind(key=KEYS[field]).set_value(value)
    app.button(key="predict_button").click().run()
    assert not app.exception and not app.error


def results(app):
    return [m.value for m in app.markdown if "Prediction:" in m.value]


def test_form_matches_direct_prediction(app, model, profile):
    with patch.object(inference, "to_frame", wraps=inference.to_frame) as spy:
        submit(app, profile)
    assert spy.call_args.args[0] == {name: profile[name] for name in RAW_COLUMNS}
    shown = inference.DISPLAY[inference.predict(model, profile)]
    assert len(results(app)) == 1 and f"Prediction: {shown}<" in results(app)[0]
    # Class only: no probability, percentage, progress bar, chart or expander.
    assert "%" not in results(app)[0]
    assert not app.metric and not app.expander and not app.get("progress")


def test_all_zero_ratings_show_a_warning(app):
    submit(app, dict.fromkeys(RATINGS, 0))
    assert len(app.warning) == 1 and not results(app)


def test_there_is_only_one_application():
    apps = [
        path
        for path in ROOT.rglob("*.py")
        if ".venv" not in path.parts and "st.set_page_config(" in path.read_text(encoding="utf-8")
        and path.parent.name != "tests"
    ]
    assert apps == [ROOT / "app" / "streamlit_app.py"]
    assert len(list(ROOT.rglob("*.joblib"))) == 1
