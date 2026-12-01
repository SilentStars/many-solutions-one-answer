"""Metrics, bootstrap tests and the Holm correction on small examples."""

from __future__ import annotations

from itertools import product

import numpy as np
import pytest

from searchorder.core import Reading
from searchorder.metrics import Cell, breadth_of, cells, coverage, expected_modal_share
from searchorder.stats import cluster_bootstrap, holm, permuted_agreement, ratio_difference, uniform_null


def test_metrics_of_one_problem():
    # 32 requests, 30 of them valid: 20, 5, 5 and 0 answers for the four solutions.
    cell = Cell(requests=32, counts=(20, 5, 5, 0))
    assert cell.validity == 30 / 32
    assert cell.modal_share == 20 / 30
    assert cell.breadth == pytest.approx(1 / (4 * ((20 / 30) ** 2 + 2 * (5 / 30) ** 2)))
    assert cell.defaults == (0,)
    assert Cell(32, (8, 8, 8, 8)).breadth == 1.0  # every solution equally often
    assert Cell(32, (32, 0, 0, 0)).breadth == 0.25  # always the same solution
    assert Cell(32, (3, 3, 0, 0)).defaults == (0, 1)  # tied solutions are all defaults
    empty = Cell(32, (0, 0))
    assert empty.validity == 0 and empty.modal_share is None and empty.breadth is None and empty.defaults == ()


@pytest.mark.parametrize(("n", "b"), [(1, 3), (4, 2), (5, 3), (3, 4)])
def test_expected_modal_share_by_enumeration(n: int, b: int):
    shares = [max(map(draws.count, range(b))) / n for draws in product(range(b), repeat=n)]
    assert expected_modal_share(n, b) == pytest.approx(np.mean(shares), abs=1e-12)


def test_uniform_sampling_already_has_a_mode():
    # With 32 answers the most frequent of two solutions gets 57% on average.
    assert expected_modal_share(32, 2) == pytest.approx(0.56997, abs=1e-5)
    assert expected_modal_share(32, 6) == pytest.approx(0.26276, abs=1e-5)


def test_coverage():
    assert coverage((32, 0), k=8) == 0.5  # one of two solutions, however often we ask
    assert coverage((16, 16), k=1) == 0.5
    assert coverage((31, 1), k=32) == 1.0


def test_breadth_of_a_forecast():
    assert breadth_of([0.25] * 4, 4) == 1.0
    assert breadth_of([1.0, 0.0], 2) == 0.5


def test_cells_group_outcomes():
    rows = [
        {"problem": "p", "n_solutions": 2, "status": "valid", "solution": 1},
        {"problem": "p", "n_solutions": 2, "status": "valid", "solution": 1},
        {"problem": "p", "n_solutions": 2, "status": "unparsed", "solution": None},
    ]
    assert cells(rows) == {("p",): Cell(3, (0, 2))}


def test_readings_have_a_solution_only_if_valid():
    with pytest.raises(ValueError):
        Reading("valid")
    with pytest.raises(ValueError):
        Reading("invalid", 0)


def test_bootstrap_resamples_whole_clusters():
    values, clusters = [0.2, 0.4, 0.1, 0.3], ["a", "a", "b", "c"]
    result = cluster_bootstrap(values, clusters, seed=1)
    assert (result.mean, result.records, result.clusters) == (pytest.approx(0.25), 4, 3)
    assert result.low < 0.25 < result.high
    assert result.p == 1 / 2001  # no resampled mean is at or below zero
    merged = cluster_bootstrap([0.3, 0.1, 0.3], ["a", "b", "c"], records=[2, 1, 1], seed=1)
    assert (merged.mean, merged.low, merged.high) == pytest.approx((result.mean, result.low, result.high))


def test_bootstrap_within_strata():
    values, clusters, strata = [0.0, 0.0, 1.0, 1.0], ["a", "b", "c", "d"], [2, 2, 4, 4]
    within = cluster_bootstrap(values, clusters, seed=1, strata=strata)
    assert (within.low, within.mean, within.high) == (0.5, 0.5, 0.5)  # every resample has two clusters of each kind
    assert cluster_bootstrap(values, clusters, seed=1).low < 0.5


def test_alternatives():
    values, clusters = list(np.linspace(-0.05, 0.03, 40)), [str(i) for i in range(40)]

    def p(alternative: str, margin: float | None = None) -> float:
        return cluster_bootstrap(values, clusters, seed=3, alternative=alternative, margin=margin).p

    assert p("less") < 0.05 < p("greater")
    assert p("non-inferior", 0.03) < 0.05  # 1 point lower on average, but not 3 points
    assert p("non-inferior", 0.01) > 0.05
    assert p("equivalent", 0.03) >= p("non-inferior", 0.03)
    with pytest.raises(ValueError):
        p("non-inferior")


def test_uniform_null():
    # A mean excess of 30 points over uniform sampling never occurs by chance, one of 0 points often does.
    assert uniform_null(0.3, [32] * 20, [4] * 20, seed=1, resamples=200) == 1 / 201
    assert uniform_null(0.0, [32] * 20, [4] * 20, seed=1, resamples=200) > 0.2


def test_agreement_of_two_lists():
    names = [f"solution {i}" for i in range(12)]
    same = permuted_agreement(names, names, seed=1, resamples=200)
    assert (same.mean, same.low, same.high, same.p, same.records) == (1.0, None, None, 1 / 201, 12)
    # Everyone gives the same answer, so shuffling changes nothing.
    assert permuted_agreement(["a"] * 12, ["a"] * 12, seed=1, resamples=200).p == 1


def test_difference_of_two_ratios():
    # (1 + 2) / (2 + 4) - (1 + 0) / (4 + 4), which is a ratio of sums and not a mean of ratios
    new, old = [(1, 2), (2, 4)] * 20, [(1, 4), (0, 4)] * 20
    result = ratio_difference(new, old, [str(i) for i in range(40)], seed=1)
    assert result.mean == pytest.approx(3 / 6 - 1 / 8)
    assert result.low < result.mean < result.high and result.p < 0.01
    # The two halves of a pair in one cluster: every sample of clusters has the same ratios.
    paired = ratio_difference(new, old, [str(i // 2) for i in range(40)], seed=1)
    assert paired.low == pytest.approx(paired.high) and (paired.records, paired.clusters) == (40, 20)
    assert ratio_difference(new, new, [str(i) for i in range(40)], seed=1).p == 1


def test_holm():
    adjusted = holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert adjusted == pytest.approx({"a": 0.03, "b": 0.06, "c": 0.06})
    # A planned test that could not be run still counts towards the family.
    assert holm({"a": 0.01, "b": None}) == {"a": 0.02, "b": None}
    assert holm({"a": 0.01}, family_size=7) == {"a": pytest.approx(0.07)}
