"""The data behind the figures and tables, the post hoc checks, and (with Matplotlib) the drawing itself."""

from __future__ import annotations

import csv
import json
import sys
from itertools import permutations
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
for folder in ("figures", "tables", "checks"):
    sys.path.insert(0, str(ROOT / "scripts" / folder))

import enumeration_rank_shares  # noqa: E402
import heldout_modal_check  # noqa: E402
import make_tables  # noqa: E402
import mixture_fit  # noqa: E402
import reasoning_commitment  # noqa: E402
import reasoning_length  # noqa: E402
import source_solution  # noqa: E402
import zebra_output_length  # noqa: E402

MODELS = ("qwen3-1.7b", "olmo-3.1-32b", "gpt-oss-20b", "gpt-oss-120b", "qwen3-30b-a3b", "gemma-4-26b-a4b")
FIGURES = ("figure1", "figure2", "figure3", "figure4", "figureA1", "figureA2", "figureA3", "figureA4")


def read(name: str) -> list[dict[str, str]]:
    with (RESULTS / name).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def as_text(rows: list[dict]) -> list[dict[str, str]]:
    """Computed rows as they are written to a CSV file."""
    return [{name: str(value) for name, value in row.items()} for row in rows]


def in_points(rows: list[dict[str, str]], **wanted: str) -> list[int]:
    """Rounded estimates of the matching rows, in points and in file order."""
    return [round(100 * float(row["estimate"])) for row in rows
            if all(row[name] == value for name, value in wanted.items())]


def test_figure_data_give_the_numbers_quoted_in_the_paper():
    replies = read("figures/figure1_replies.csv")
    assert all(sum(int(row[name]) for name in ("arrangement_1", "arrangement_2", "invalid")) == int(row["requests"])
               for row in replies)
    drawn = [row for row in replies if row["panel"]]
    assert (sum(int(row["requests"]) for row in drawn), sum(int(row["invalid"]) for row in drawn)) == (624, 20)
    effects = read("figures/figure3_order_effects.csv")
    assert in_points(effects, test="symbolic.heldout_prediction") == [37, 36, 26, 40, 45, 26]
    interventions = read("figures/figure4_interventions.csv")
    enumerate_first = in_points(interventions, condition="enumerate_then_choose", measure="breadth")
    assert enumerate_first == [-10, 24, 22]
    forecasts = read("figures/figureA3_forecasts.csv")
    assert len(forecasts) == 9 and all(float(row["gap_high"]) < 0 for row in forecasts)


@pytest.mark.parametrize("name", [
    "figures/figure2_concentration.csv", "figures/figure3_order_effects.csv", "figures/figure4_interventions.csv",
    "tables/tableA6_training_stages.csv", "tables/tableA8_benchmark_tests.csv", "tables/tableA8_validity.csv"])
def test_intervals_contain_their_estimates(name: str):
    for row in read(name):
        if row["low"]:
            assert float(row["low"]) <= float(row["estimate"]) <= float(row["high"]), row


def test_example_problem_has_four_solutions_and_two_first_solutions():
    problem = json.loads((RESULTS / "figures/figureA1_example.json").read_text(encoding="utf-8"))
    entities, values, candidates = problem["entities"], problem["values"], problem["candidates"]
    solutions = [list(chosen) for chosen in permutations(values)
                 if all(value in candidates[entity] for entity, value in zip(entities, chosen))]
    assert solutions == problem["solutions"]
    visits = {"name_order": entities, "static_mrv_by_listing": sorted(entities, key=lambda e: len(candidates[e]))}
    for name, order in visits.items():
        # A depth-first search that tries values in order finds the solution that comes first in its own order.
        first = min(solutions, key=lambda s: [values.index(s[entities.index(entity)]) for entity in order])
        assert problem["searches"][name] == {"visits": order, "first_solution": first}


@pytest.mark.parametrize("name", make_tables.TABLES)
def test_tables_are_regenerated(name: str):
    shipped = (RESULTS / "tables" / f"{name}.tex").read_text(encoding="utf-8")
    assert "\n".join(make_tables.TABLES[name]()) + "\n" == shipped


def test_joint_benchmark_tests_need_breadth_and_validity():
    outcomes = {(row["test"], row["model"]): row for row in read("tables/tableA8_benchmark_tests.csv")}
    for row in read("tables/tableA8_validity.csv"):
        kept = float(row["low"]) > -0.05
        assert row["kept"] == ("yes" if kept else "no")
        test = outcomes[row["test"], row["model"]]
        assert (test["outcome"] == "passed") == (kept and float(test["p_holm"]) <= 0.05)


def test_heldout_modal_check():
    assert heldout_modal_check.modal_credit([9, 10, 0, 12], 3) == 1
    assert heldout_modal_check.modal_credit([12, 3, 0, 12], 3) == 0.5
    assert heldout_modal_check.modal_credit([12, 3, 0, 12], 1) == 0
    assert heldout_modal_check.modal_credit([0, 0, 0, 0], 0) == 0
    published = {(row["model"], row["prediction"], row["presentations"]): tuple(float(row[name]) for name in ("share", "low", "high"))
                 for row in read("checks/heldout_modal_check.csv")}
    recomputed = heldout_modal_check.recompute()
    assert len(recomputed) == 30
    for key, values in recomputed.items():
        assert values == pytest.approx(published[key], abs=1e-12)


def test_enumeration_rank_shares():
    counts = read("checks/enumeration_rank_counts.csv")
    assert sum(int(row["mrv_like"]) for row in counts) == sum(int(row["name_order"]) for row in counts) == 48_421
    rows = enumeration_rank_shares.rank_two_shares()
    assert as_text(rows) == read("checks/enumeration_rank_shares.csv")
    shares = {(row["model"], row["n_solutions"], row["order"]): round(100 * row["share"], 1) for row in rows}
    assert shares["qwen3-1.7b", 6, "mrv_like"] == 40.3 and shares["qwen3-1.7b", 6, "name_order"] == 25.3


def test_mixture_fit():
    """Table A4 and the likelihoods. The script also computes the forecasts, which take longer."""
    assert_close([{"model": model, **mixture_fit.fitted(model)} for model in mixture_fit.PRESENTATIONS], "checks/mixture_fit.csv")
    gains = {(row["model"], row["n_solutions"]): round(100 * (float(row["randomised"]) - float(row["unmodified"])), 1)
             for row in read("checks/mixture_forecasts.csv")}
    assert [gains[model, "6"] for model in mixture_fit.MAIN] == [34.3, 45.2, 31.8]


def test_zebra_output_length():
    rows = zebra_output_length.mean_lengths()
    assert as_text(rows) == read("checks/zebra_output_length.csv")
    changes = [round(100 * row["change"]) for row in rows if row["condition"] == "specified_order"]
    assert changes == [15, 37, 69]


def assert_close(rows: list[dict], name: str, tolerance: float = 2e-6) -> None:
    """The rows of the file, whose numbers are rounded to six decimals."""
    for row, stored in zip(rows, read(name), strict=True):
        for column, value in row.items():
            assert stored[column] == value if isinstance(value, str) else float(stored[column]) == pytest.approx(value, abs=tolerance)


def test_reasoning_length():
    rows = reasoning_length.recompute()
    assert_close(rows, "checks/reasoning_length.csv")
    primary = [row for row in rows if (row["procedure"], row["analysis"]) == ("primary", "all")]
    assert sum(row["responses"] for row in primary) == 31_589
    assert [round(row["estimate"], 3) for row in primary] == [0.013, 0.023, 0.024]
    assert [row["low"] > 0 for row in primary] == [False, True, True]
    pairs = [(row["model"], round(row["estimate"], 3)) for row in rows
             if row["procedure"] == "primary" and row["analysis"].endswith("changed") and row["low"] > 0]
    assert pairs == [("olmo-3.1-32b", 0.057)]


def test_reasoning_commitment():
    rows = reasoning_commitment.recompute()
    assert_close(rows, "checks/reasoning_commitment.csv")
    assert [(row["settled_4_solutions"], row["settled_6_solutions"]) for row in rows] == [(40, 70), (50, 70), (80, 80)]
    assert [round(100 * row["rise"]) for row in rows] == [44, 18, 11]
    assert [(row["as_primary_procedure"], row["first_trials"]) for row in rows] == [(13, 24), (18, 23), (10, 24)]


def test_source_solution():
    # With fewer simulated presentations than in the script the forecasts differ a little.
    assert_close(source_solution.recompute(presentations=200), "checks/source_solution.csv", tolerance=0.01)


@pytest.mark.parametrize("name", FIGURES)
def test_figures_are_drawn_without_metadata(name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    pytest.importorskip("matplotlib")
    import make_figures

    monkeypatch.setattr(sys, "argv", ["make_figures.py", "--only", name, "--output", str(tmp_path)])
    make_figures.main()
    pdf, png = (tmp_path / f"{name}.pdf").read_bytes(), (tmp_path / f"{name}.png").read_bytes()
    assert pdf.startswith(b"%PDF") and png.startswith(b"\x89PNG")
    assert not any(word in pdf + png for word in (b"/Creator", b"/Producer", b"/CreationDate", b"Software", b"http"))


def test_every_figure_and_table_is_shipped():
    assert all((RESULTS / "figures" / f"{name}.{kind}").is_file() for name in FIGURES for kind in ("pdf", "png"))
    assert {row["model"] for row in read("figures/figure1_replies.csv")} == set(MODELS)
