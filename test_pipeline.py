"""Unit and invariant tests for AutoSnab solver, basket optimizer, and safe fast-path NLU."""
import json
from pathlib import Path

from src.models import ParsedQuery
from src.pipeline import ProcurementPipeline
from src.solver import DEFAULT_TARIFFS, index_catalog, load_catalog, solve_single_request


ROOT = Path(__file__).resolve().parent.parent


def test_open_dataset_fast_path_zero_false_positives():
    """Every request resolved by Fast-Path on the 24 open tests must be 100% exact."""
    pipe = ProcurementPipeline(
        ROOT / "catalog.json", ROOT / "synonyms.json", mode="fast_path_only"
    )
    examples = json.loads((ROOT / "examples.json").read_text(encoding="utf-8"))
    expected = {
        x["request_id"]: x
        for x in json.loads((ROOT / "example_answers.json").read_text(encoding="utf-8"))
    }

    fast_count = 0
    for req in examples:
        res = pipe.process_one(req["request_id"], req["text"])
        exp = expected[req["request_id"]]
        if res.nlu_source == "fast_path":
            fast_count += 1
            sub = res.to_submission_dict()
            assert sub["status"] == exp["status"], f"{req['request_id']}: {sub} != {exp}"
            assert sub["offer_id"] == exp["offer_id"], f"{req['request_id']}: {sub} != {exp}"
            assert sub["unit"] == exp["unit"], f"{req['request_id']}: {sub} != {exp}"
            if exp["status"] != "no_match":
                assert sub["packs"] == exp["packs"]
                assert abs(sub["quantity"] - exp["quantity"]) <= 1e-6
                assert abs(sub["total_rub"] - exp["total_rub"]) <= 1e-6

    # At least 75% of open requests should hit fast-path cleanly
    assert fast_count >= 18


def test_synthetic_136_fast_path_zero_false_positives():
    """Every request resolved by Fast-Path on the 136 synthetic tests must be 100% exact."""
    pipe = ProcurementPipeline(
        ROOT / "catalog.json", ROOT / "synonyms.json", mode="fast_path_only"
    )
    requests_list = json.loads(
        (ROOT / "tests" / "synthetic_requests.json").read_text(encoding="utf-8")
    )
    expected = {
        x["request_id"]: x
        for x in json.loads(
            (ROOT / "tests" / "synthetic_expected.json").read_text(encoding="utf-8")
        )
    }

    fast_count = 0
    errors = []
    for req in requests_list:
        res = pipe.process_one(req["request_id"], req["text"])
        exp = expected[req["request_id"]]
        if res.nlu_source == "fast_path":
            fast_count += 1
            sub = res.to_submission_dict()
            ok = (
                sub["status"] == exp["status"]
                and sub["offer_id"] == exp["offer_id"]
                and sub["unit"] == exp["unit"]
                and (
                    exp["status"] == "no_match"
                    or (
                        sub["packs"] == exp["packs"]
                        and abs(sub["quantity"] - exp["quantity"]) <= 1e-6
                        and abs(sub["total_rub"] - exp["total_rub"]) <= 1e-6
                    )
                )
            )
            if not ok:
                errors.append((req["request_id"], req["text"], sub, exp))

    assert not errors, f"Fast-path false positives: {errors[:5]}"
    assert fast_count >= 80, f"Expected >= 80 fast-path hits, got {fast_count}"


def test_solver_tie_break_by_offer_id():
    catalog_by_id = index_catalog(load_catalog(ROOT / "catalog.json"))
    # P041 (10 pcs @ 110) * 3 = 330 vs P042 (30 pcs @ 300) * 1 = 300 (different)
    # Create tie scenario: 2 kg of chilled chicken breast: P061 (2kg @ 760) vs P062 (5kg @ 1800)
    # Artificial tie via synthetic catalog copy:
    c1 = catalog_by_id["P011"].model_copy(update={"offer_id": "P999", "pack_price_rub": 100})
    c2 = catalog_by_id["P011"].model_copy(update={"offer_id": "P998", "pack_price_rub": 100})
    parsed = ParsedQuery(requested_quantity=1.0, unit="l", exact_offer_ids=["P999", "P998"])
    res = solve_single_request("T_TIE", "tie test", parsed, {"P999": c1, "P998": c2})
    assert res.status == "exact"
    assert res.offer_id == "P998"
    assert res.total_rub == 100


def test_solver_incompatible_unit_returns_no_match():
    catalog_by_id = index_catalog(load_catalog(ROOT / "catalog.json"))
    parsed = ParsedQuery(requested_quantity=5.0, unit="kg", exact_offer_ids=["P011", "P012"])
    res = solve_single_request("T_UNIT", "5 кг молока", parsed, catalog_by_id)
    assert res.status == "no_match"
    assert res.offer_id is None
    assert res.unit == "kg"
    assert "Несовместимые единицы" in res.explanation


def test_bonus_basket_control_example():
    """Verify exact official control example from TASK.md for Bonus Scenario 3."""
    pipe = ProcurementPipeline(
        ROOT / "catalog.json", ROOT / "synonyms.json", mode="fast_path_only"
    )
    basket = pipe.process_basket(
        "12 л пастеризованного молока 3,2% и 45 куриных яиц С1",
        tariffs=DEFAULT_TARIFFS,
    )
    assert basket.feasible is True
    assert basket.goods_total_rub == 1980
    assert basket.delivery_total_rub == 0
    assert basket.grand_total_rub == 1980
    assert len(basket.suppliers) == 1
    sup = basket.suppliers[0]
    assert sup.supplier_id == "S3"
    offers = {it.offer_id: (it.packs, it.total_rub) for it in sup.items}
    assert offers == {"P011": (12, 1140), "P043": (1, 840)}
