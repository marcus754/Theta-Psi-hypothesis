import json
from pathlib import Path

from theta_psi_multiroute_q0 import calculate_routes


def _candidates():
    path = (Path(__file__).parents[2] / "scripts" / "theta_psi_core" / "сопоставляемые_определения_q0.json")
    return json.loads(path.read_text(encoding="utf-8"))["candidates"]


def test_all_routes_agree_for_consistent_candidate():
    result = calculate_routes(_candidates()["consistent_candidate"])
    assert result["common_q0"] is True
    assert result["q0_value"] == 2.0


def test_inconsistent_route_is_detected():
    result = calculate_routes(_candidates()["inconsistent_candidate"])
    assert result["common_q0"] is False
    assert result["q0_value"] is None


def test_unknown_route_is_not_called_a_match():
    result = calculate_routes(_candidates()["incomplete_candidate"])
    assert result["all_routes_known"] is False
    assert result["common_q0"] is False


def test_route_statuses_are_separate():
    result = calculate_routes(_candidates()["consistent_candidate"])
    assert result["routes"]["symplectic"]["status"] == "derived_from_one_form"
    assert result["routes"]["phase"]["status"] == "derived_from_transition_phase"
    assert result["routes"]["oscillator"]["status"] == "derived_from_spectrum"
    assert result["routes"]["detector"]["status"] == "derived_from_event_map"
