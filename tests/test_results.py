"""The published tests follow from the published values and counts."""

from __future__ import annotations

from collections import defaultdict

import pytest

from searchorder.analysis import RESULTS, analyse, outcomes_from_counts, published_families, published_tests, read_csv, recompute
from searchorder.stats import holm

TESTS = published_tests()
APPROXIMATE = [("symbolic.temperature_validity", "olmo-3.1-32b"), ("symbolic.temperature_validity", "gpt-oss-20b")]


@pytest.mark.parametrize("task", ["symbolic", "zebra", "calendar", "colouring", "trip", "stages"])
def test_published_tests_follow_from_the_values(task: str):
    recomputed = 0
    for row, result in recompute([row for row in TESTS if row["test"].startswith(task + ".")]):
        if result is None:
            continue
        recomputed += 1
        tolerance = 0.001 if (row["test"], row["model"]) in APPROXIMATE else 1e-9
        for value, name in ((result.mean, "estimate"), (result.low, "low"), (result.high, "high"), (result.p, "p")):
            if row[name]:
                assert value == pytest.approx(float(row[name]), abs=tolerance if name != "p" else 1e-9), (row["test"], row["model"], name)
    assert recomputed == sum(row["values"] == "per problem" for row in TESTS if row["test"].startswith(task + "."))


def test_decisions_follow_from_the_p_values():
    sizes = {row["family"]: int(row["family_size"]) for row in TESTS}
    adjusted = {family: holm(p_values, sizes[family]) for family, p_values in published_families().items()}
    validity: dict[tuple[str, str], bool] = defaultdict(lambda: True)
    for row in TESTS:
        if row["joint"] == "validity-condition" and row["component"] == "validity":
            validity[row["test"], row["model"]] = float(row["low"]) > -float(row["margin"])
    for row in TESTS:
        key = row["test"], row["model"]
        assert adjusted[row["family"]][key] == pytest.approx(float(row["holm_p"]), abs=1e-9), key
        assert (row["passes"] == "yes") == (float(row["holm_p"]) <= 0.05 and validity[key]), key


def test_runs_that_the_paper_does_not_report():
    """Their decisions follow from the p-values, too, and so do those of the first ZebraLogic runs with either reader."""
    families = published_families()
    sizes = {row["family"]: int(row["family_size"]) for row in TESTS}
    others = read_csv(RESULTS / "other_tests.csv")
    for row in others:
        corrected = holm(families[row["family"]], sizes[row["family"]])[row["test"], row["model"]]
        assert float(row["holm_p"]) == pytest.approx(corrected, abs=1e-9)
        assert (row["passes"] == "yes") == (corrected <= 0.05)
    runs = read_csv(RESULTS / "checks" / "zebra_original_runs.csv")
    first = {(row["test"], row["model"]): row for row in runs if row["reader"] == "first"}
    listed = {(row["test"], row["model"]): row for row in others if row["reason"].startswith("first ZebraLogic runs")}
    assert first.keys() == listed.keys() and len(first) == 21
    for key, row in listed.items():
        assert all(row[ours] == first[key][theirs] for ours, theirs in (("test_p", "p"), ("passes", "passes")))
        assert float(row["holm_p"]) == pytest.approx(float(first[key]["holm_p"]), abs=1e-9)
    for model in ("qwen3-1.7b", "olmo-3.1-32b", "gpt-oss-20b"):  # the family with five of the seven tests
        family = f"symbolic-completed-run/{model}"
        final = {row["test"]: row for row in runs if row["reader"] == "final" and row["model"] == model}
        corrected = holm({key: float(final[key[0]]["p"]) if key[0] in final else p for key, p in families[family].items()}, sizes[family])
        checked = [name for name, _ in corrected if name in final]
        assert len(checked) == 5
        assert all(float(final[name]["holm_p"]) == pytest.approx(corrected[name, model], abs=1e-9) for name in checked)


@pytest.mark.parametrize(("task", "model", "components"), [
    ("colouring", "gemma-4-26b-a4b", 5), ("trip", "qwen3-30b-a3b", 10), ("symbolic", "gemma-4-26b-a4b", 9),
    ("zebra", "qwen3-30b-a3b", 8),
])
def test_published_tests_follow_from_the_answer_counts(task: str, model: str, components: int):
    """Requests, predictions, tests and correction together, starting from how often each solution was given."""
    published = {(row["test"], row["component"]): row for row in TESTS if row["model"] == model}
    # Tests that the paper does not report for this model run as well.
    report = [row for row in analyse(outcomes_from_counts(task, model)) if (row["test"], row["component"]) in published]
    assert len(report) == components
    for row in report:
        paper = published[row["test"], row["component"]]
        for name in ("estimate", "low", "high", "holm_p"):
            assert row[name] == pytest.approx(float(paper[name]), abs=1e-9), (row["test"], name)
        assert row["passes"] == (paper["passes"] == "yes")


def test_answer_counts_add_up():
    for path in sorted((RESULTS / "counts").glob("*.csv")):
        for row in read_csv(path):
            assert sum(map(int, row["counts"].split())) == int(row["valid"])
            assert not row["requests"] or int(row["valid"]) <= int(row["requests"])
