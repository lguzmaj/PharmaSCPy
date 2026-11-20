import pytest

from pharmascpy.case import CaseStudy, CaseValidationError
from pharmascpy.io import load_case, save_case
from tests.conftest import make_tiny_case


def test_valid_case_passes(tiny_case):
    tiny_case.validate()


def test_missing_coordinate_is_reported(tiny_case):
    del tiny_case.network.coordinates["DC2"]
    with pytest.raises(CaseValidationError) as exc:
        tiny_case.validate()
    assert any("DC2" in p for p in exc.value.problems)


def test_unknown_edge_node_is_reported(tiny_case):
    tiny_case.network.edges.append(("S1", "ghost"))
    with pytest.raises(CaseValidationError) as exc:
        tiny_case.validate()
    assert any("ghost" in p for p in exc.value.problems)


def test_backward_edge_is_rejected(tiny_case):
    tiny_case.network.edges.append(("DC1", "S1"))
    with pytest.raises(CaseValidationError) as exc:
        tiny_case.validate()
    assert any("does not support" in p for p in exc.value.problems)


def test_seasonal_length_must_match_periods(tiny_case):
    tiny_case.demand.seasonal["DC1"] = [1.0, 1.0]
    with pytest.raises(CaseValidationError) as exc:
        tiny_case.validate()
    assert any("seasonal" in p for p in exc.value.problems)


def test_initial_location_must_be_candidate(tiny_case):
    tiny_case.network.initial_module_location["M1"] = "LOC9"
    with pytest.raises(CaseValidationError):
        tiny_case.validate()


def test_all_problems_collected_at_once(tiny_case):
    del tiny_case.network.coordinates["DC2"]
    tiny_case.demand.seasonal["DC1"] = [1.0]
    with pytest.raises(CaseValidationError) as exc:
        tiny_case.validate()
    assert len(exc.value.problems) >= 2


@pytest.mark.parametrize("suffix", [".yaml", ".json"])
def test_round_trip_through_file(tmp_path, tiny_case, suffix):
    path = save_case(tiny_case, tmp_path / f"tiny{suffix}")
    back = load_case(path)
    assert back.to_dict() == tiny_case.to_dict()
    assert isinstance(back, CaseStudy)
    assert back.network.coordinates["S1"] == tiny_case.network.coordinates["S1"]


def test_echelon_lookup(tiny_case):
    ech = tiny_case.network.echelon
    assert ech["S1"] == "supplier"
    assert ech["M2"] == "synthesis"
    assert ech["DC1"] == "distribution"


def test_make_tiny_case_overrides():
    case = make_tiny_case(periods=2)
    assert case.periods == 2
