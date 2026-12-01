"""Run the tests of the paper on scored outcomes, or recompute the published ones.

``results/tests.csv`` has one row per test, component and model: how the test is
computed (alternative, margin, seed and so on) and what it gave. ``results/values``
holds the value of each problem behind a test, so every published number in that
table can be recomputed without a model.
"""

from __future__ import annotations

import csv
import importlib
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import replace
from functools import lru_cache
from pathlib import Path
from statistics import fmean
from types import ModuleType
from typing import Any

from . import followups
from .comparisons import FEWEST_VALID, PAPER, compare
from .metrics import Cell
from .stats import Estimate, cluster_bootstrap, holm, permuted_agreement, ratio_difference, uniform_null
from .symbolic.tests import REQUESTS

RESULTS = Path(__file__).resolve().parents[1] / "results"
SIGNIFICANCE = 0.05
FEW_CLUSTERS = 15  # one test of the paper has fewer


def task_module(name: str) -> ModuleType:
    """The package of one task, for example ``searchorder.symbolic``."""
    return importlib.import_module(f"searchorder.{name}")


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


@lru_cache(maxsize=None)
def published_tests() -> tuple[dict[str, str], ...]:
    """All rows of ``results/tests.csv``."""
    return tuple(read_csv(RESULTS / "tests.csv"))


@lru_cache(maxsize=None)
def published_values() -> dict[tuple[str, str, str], list[dict[str, str]]]:
    """Per-problem values of all tests, grouped by test, component and model."""
    groups = defaultdict(list)
    for path in sorted((RESULTS / "values").glob("*.csv")):
        for row in read_csv(path):
            groups[row["test"], row["component"], row["model"]].append(row)
    return dict(groups)


@lru_cache(maxsize=None)
def published_families() -> dict[str, dict[tuple[str, str], float]]:
    """P-value of every test in each Holm family, including the tests that the paper does not report."""
    families: dict[str, dict[tuple[str, str], float]] = defaultdict(dict)
    for row in (*published_tests(), *read_csv(RESULTS / "other_tests.csv")):
        families[row["family"]][row["test"], row["model"]] = float(row["test_p"])
    return dict(families)


def evaluate(settings: Mapping[str, str], rows: Sequence[Mapping[str, Any]]) -> Estimate:
    """Estimate, interval and p-value of one test component.

    ``settings`` is a row of ``tests.csv``. Each row of ``rows`` holds a ``value``
    and its ``cluster``, and optionally the number of ``records`` it averages. Two
    methods need what both models did, as ``new`` and ``old``, and not a value.
    """
    method = settings["method"]
    if method == "permutation":
        return permuted_agreement([row["new"] for row in rows], [row["old"] for row in rows], seed=int(settings["seed"]))
    if method == "ratio":
        columns = ([row[name] for row in rows] for name in ("new", "old", "cluster"))
        return ratio_difference(*columns, seed=int(settings["seed"]), level=float(settings["level"]))
    values = [float(row["value"]) for row in rows]
    result = cluster_bootstrap(
        values,
        [row["cluster"] for row in rows],
        records=[int(row.get("records") or 1) for row in rows],
        seed=int(settings["seed"]),
        alternative=settings["alternative"],
        margin=float(settings["margin"]) if settings["margin"] else None,
        level=float(settings["level"]),
        method="percentile" if method == "uniform" else method,
        generator=settings["generator"],
        as_given=settings["cluster_order"] != "name",
        strata=[int(row["solutions"]) for row in rows] if settings["cluster_order"] == "file, by solutions" else None,
    )
    if method == "uniform":
        p = uniform_null(
            result.mean, [int(row["valid"]) for row in rows], [int(row["solutions"]) for row in rows], seed=int(settings["null_seed"])
        )
        result = Estimate(result.mean, result.low, result.high, p, result.records, result.clusters)
    return result


def recompute(tests: Iterable[Mapping[str, str]] | None = None) -> Iterator[tuple[Mapping[str, str], Estimate | None]]:
    """Every published test component with its recomputed estimate.

    The second item is ``None`` for the few tests whose per-problem values are
    not available.
    """
    for row in published_tests() if tests is None else tests:
        if row["values"] == "none":
            yield row, None
        else:
            yield row, evaluate(row, published_values()[row["test"], row["component"], row["model"]])


def outcomes_from_counts(task: str, model: str) -> Iterator[dict[str, Any]]:
    """Rebuild scored outcomes from ``results/counts``, one row per request.

    The counts say how often each solution was given to a problem under a
    condition, but not in which order, so the draws are numbered arbitrarily.
    Requests without a valid answer are marked invalid, whatever the reason.
    """
    from .core import Reading
    from .scoring import outcome

    rows = [r for r in read_csv(RESULTS / "counts" / f"{task}.csv") if r["model"] == model and r["requests"]]
    conditions = dict.fromkeys(row["condition"] for row in rows)
    requests = {(r.condition, r.problem, r.unit): r for r in task_module(task).build_requests(model, conditions, draws=1)}
    for row in rows:
        request = requests[row["condition"], row["problem"], row["unit"]]
        answers = [solution for solution, count in enumerate(row["counts"].split()) for _ in range(int(count))]
        for draw in range(int(row["requests"])):
            reading = Reading("valid", answers[draw]) if draw < len(answers) else Reading("invalid")
            yield outcome(replace(request, draw=draw), reading)


def levels(task: str, model: str) -> list[dict[str, Any]]:
    """Mean modal share, breadth and validity by condition and number of solutions, from ``results/counts``.

    Every problem has the same weight. Problems without a valid answer count for the validity only.
    """
    groups: dict[tuple[str, int], list[Cell]] = defaultdict(list)
    for row in read_csv(RESULTS / "counts" / f"{task}.csv"):
        if row["model"] == model and row["requests"] and row["condition"] != "cued":
            cell = Cell(int(row["requests"]), tuple(map(int, row["counts"].split())))
            groups[row["condition"], cell.B].append(cell)
    table = []
    order = task_module(task).CONDITIONS
    for (condition, n_solutions), found in sorted(groups.items(), key=lambda item: (order.index(item[0][0]), item[0][1])):
        answered = [cell for cell in found if cell.valid]
        table.append({
            "condition": condition, "n_solutions": n_solutions, "problems": len(found),
            "modal_share": fmean(cell.modal_share for cell in answered),
            "excess": fmean(cell.excess for cell in answered),
            "breadth": fmean(cell.breadth for cell in answered),
            "validity": fmean(cell.validity for cell in found),
        })
    return table


def _settings(test: str, component: str, model: str) -> Mapping[str, str] | None:
    """Settings of a test for ``model``; those of another model if it is not in the paper."""
    rows = [row for row in published_tests() if row["test"] == test and row["component"] == component]
    return next((row for row in rows if row["model"] == model), rows[-1] if rows else None)


def _tests(task: str, by_model: Mapping[str, list[Mapping[str, Any]]]) -> Iterator[tuple[Mapping[str, str], str, list[dict[str, Any]]]]:
    """Settings, model and values of every test that the outcomes of one task allow."""
    for model, rows in by_model.items():
        modules = [task_module(task)]
        if any(row["condition"] in followups.CONDITIONS for row in rows):
            modules.append(followups)
        for module in modules:
            for name in module.TESTS[task] if module is followups else module.TESTS:
                for component, values in module.test_values(name, rows, model).items():
                    settings = _settings(f"{task}.{name}", component, model)
                    if settings is not None:
                        yield settings, model, [value._asdict() for value in values]
    for settings, values in compare(task, by_model, published_tests()):
        yield settings, settings["model"], values


def analyse(outcomes: Iterable[Mapping[str, Any]], *, tests: Sequence[str] | None = None) -> list[dict[str, Any]]:
    """Run every test that the scored outcomes allow, with Holm correction within families.

    The bootstrap resamples the clusters in the order of their names, which differ between
    the studies. For the models of the paper we take the names from ``results/values``.
    """
    groups: dict[str, dict[str, list[Mapping[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for row in outcomes:
        groups[row["task"]][row["model"]].append(row)
    report = []
    for task, by_model in groups.items():
        for settings, model, values in _tests(task, by_model):
            test, component = settings["test"], settings["component"]
            if not values or (tests is not None and test not in tests):
                continue
            names = {row["problem"]: row["cluster"] for row in published_values().get((test, component, model), ())}
            result = evaluate(settings, [{**row, "cluster": names.get(row["problem"], row["cluster"])} for row in values])
            family, _, part = settings["family"].partition("/")
            report.append({
                "test": test, "component": component, "model": model, "method": settings["method"],
                "alternative": settings["alternative"], "margin": settings["margin"],
                "problems": result.records, "clusters": result.clusters,
                "estimate": result.mean, "low": result.low, "high": result.high, "p": result.p,
                "family": f"{family}/{model}" if part == settings["model"] else settings["family"],
                "family_size": int(settings["family_size"]), "joint": settings["joint"],
            })
    return with_decisions(report)


def with_decisions(report: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Add the p-value of each test, its Holm-adjusted value and the decision.

    A test with several components passes only if all of them do. Its p-value is
    the largest of theirs ("largest-p"), except on calendar scheduling, graph
    colouring and trip planning, where the breadth alone enters the Holm
    correction and the validity must pass its own test as well
    ("validity-condition"). Without a value for one of the components, for
    example because no answer is valid, the test is undefined.

    For tests of a family that the report lacks, the published p-value is used if
    there is one. Otherwise, and if they are undefined, they only count towards
    the size of the family.
    """
    components: dict[str, set[str]] = defaultdict(set)
    for row in published_tests():
        components[row["test"]].add(row["component"])
    parts: dict[tuple[str, str], dict[str, float]] = defaultdict(dict)
    for row in report:
        parts[row["test"], row["model"]][row["component"]] = row["p"]
    families = {row["family"]: dict(published_families().get(row["family"], {})) for row in report}
    sizes = {row["family"]: row["family_size"] for row in report}
    for row in report:
        key = (row["test"], row["model"])
        if parts[key].keys() != components[row["test"]]:
            row["test_p"] = None
        else:
            row["test_p"] = parts[key]["breadth"] if row["joint"] == "validity-condition" else max(parts[key].values())
        families[row["family"]][key] = row["test_p"]
    adjusted = {name: holm(p_values, sizes[name]) for name, p_values in families.items()}
    for row in report:
        key = (row["test"], row["model"])
        row["holm_p"] = adjusted[row["family"]][key]
        preserved = row["joint"] != "validity-condition" or parts[key].get("validity", 1) <= SIGNIFICANCE
        row["passes"] = row["holm_p"] is not None and row["holm_p"] <= SIGNIFICANCE and preserved
    return report


def cautions(outcomes: Iterable[Mapping[str, Any]], report: Sequence[Mapping[str, Any]]) -> list[str]:
    """What to keep in mind when reading a report: few requests per problem, few problems, or no common defaults."""
    # Conditions that the paper itself ran with another number of requests. No test compares their breadth.
    other_number = {"cued", "temperature_plus_0.5"}.union(*(d.conditions for d in followups.DESIGNS.values() if d.continues))
    requests: dict[tuple[str, str], dict[str, Counter]] = defaultdict(lambda: defaultdict(Counter))
    for row in outcomes:
        if row["condition"] not in other_number:
            requests[row["model"], row["task"]][row["condition"]][row["problem"], row["unit"]] += 1
    notes = []
    for (model, task), by_condition in requests.items():
        few = defaultdict(list)
        for condition, found in by_condition.items():
            if max(found.values()) < REQUESTS:
                few[max(found.values())].append(condition)
        for number, conditions in few.items():
            where = "" if len(conditions) == len(by_condition) else f" under {', '.join(conditions)}"
            notes.append(f"{model} on {task} has {number} requests per problem{where}, and the paper has {REQUESTS}")
    if notes:
        notes.append("breadth and modal share depend on the number of requests, so compare conditions only if they have as many")
    if small := sum(row["clusters"] < FEW_CLUSTERS for row in report):
        notes.append(f"{small} of {len(report)} rows rest on fewer than {FEW_CLUSTERS} groups of problems, too few for reliable intervals")
    for task in ("symbolic", "zebra"):
        models = [model for model, name in requests if name == task and model in PAPER and "unmodified" in requests[model, name]]
        if len(models) > 1 and not any(row["test"] == f"{task}.shared_defaults" for row in report):
            notes.append(f"no shared defaults on {task}: no problem has {FEWEST_VALID} valid answers from both models")
    return notes
