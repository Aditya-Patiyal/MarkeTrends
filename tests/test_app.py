# Dashboard checks from the fault report's appendix, using Streamlit's AppTest
# (headless: no browser or server needed). Run from the repo root: pytest
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parent.parent / "app.py")


def run_app():
    return AppTest.from_file(APP, default_timeout=120).run()


def postings(at):
    return next(m.value for m in at.sidebar.metric if m.label == "Postings analyzed")


def role_filter(at):
    return at.sidebar.multiselect[0]


def location_filter(at):
    return at.sidebar.multiselect[1]


def test_default_view_runs_without_errors():
    at = run_app()
    assert not at.exception
    assert postings(at) == "2,000"
    assert [t.label for t in at.tabs] == [
        "Overview", "Salary Insights", "Skill Relationships", "Emerging Skills", "Locations", "Raw Data",
    ]


def test_data_analyst_filter_shows_412_postings():
    at = run_app()
    role_filter(at).set_value(["Data Analyst"]).run()
    assert not at.exception
    assert postings(at) == "412"


def test_small_slice_shows_not_enough_data_notice():
    at = run_app()
    role_filter(at).set_value(["Data Analyst"])
    location_filter(at).set_value(["Atlanta, GA"]).run()
    assert not at.exception
    assert postings(at) == "13"
    assert any("Not enough postings per skill" in i.value for i in at.info)


def test_empty_role_filter_shows_zero_and_a_warning():
    at = run_app()
    role_filter(at).set_value([]).run()
    assert not at.exception
    assert postings(at) == "0"
    assert any("No data matches" in w.value for w in at.warning)


ROLES = ["Data Analyst", "Data Engineer", "Data Scientist", "ML Engineer", "Software Engineer"]


@pytest.mark.parametrize("role", ROLES)
def test_role_and_location_combinations_with_slider_extremes(role):
    at = run_app()
    all_locations = list(location_filter(at).options)
    for locations in (all_locations, [all_locations[0]], ["Remote"]):
        role_filter(at).set_value([role])
        location_filter(at).set_value(locations).run()
        assert not at.exception, (role, locations)
        for slider in at.slider:
            for value in (slider.min, slider.max):
                slider.set_value(value).run()
                assert not at.exception, (role, locations, slider.label, value)
