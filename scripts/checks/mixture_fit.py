"""Fit the two models of the answers to the published answer counts: the mixture of procedures and the noisy search.

    python scripts/checks/mixture_fit.py                 (takes about a minute)

The mixture (searchorder/mixture.py) explains the valid answers to the 72 main problems in fixed presentations by
eight ordered searches and uniform choice. The noisy search (searchorder/noisy_search.py) explains them by the
primary search of the model, which sometimes takes a random branch. The three main models saw four presentations of
each problem, and the two later models two. Both of these list the facts in the order of the names, so searches that
differ only in how they break ties predict the same solution, and the mixture gives them equal weights. The script
writes two files to results/checks:

mixture_fit.csv         for each model the number of answers, the weights of the mixture (Table A4), and epsilon and
                        delta of the noisy search; then the mean log-probability of an answer if the parameters are
                        fitted without its structural class: for the mixture, for a mixture of name order and uniform
                        choice only, for uniform choice alone, and for the noisy search. The paper reports the last six
                        columns for the main models only.
mixture_forecasts.csv   the breadth of 32 valid answers that the mixture predicts for the unmodified prompt and for
                        randomised presentation, averaged over the 24 problems of each size

The counts are those of results/counts/symbolic.csv, except that the main models were fitted to an earlier sample of
the unmodified prompt, which is in mixture_unmodified_counts.csv. The paper also evaluates both models on the held-out
problems. This needs all answers to them, of which this package has only a part.
"""

from __future__ import annotations

import csv
import sys
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from statistics import fmean
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from searchorder import mixture, noisy_search  # noqa: E402
from searchorder.analysis import read_csv  # noqa: E402
from searchorder.models import model as settings  # noqa: E402
from searchorder.symbolic import load_problems  # noqa: E402
from searchorder.symbolic.procedures import predictions  # noqa: E402

CHECKS = ROOT / "results" / "checks"
MAIN = ("qwen3-1.7b", "olmo-3.1-32b", "gpt-oss-20b")
PRESENTATIONS = {
    **dict.fromkeys(MAIN, ("unmodified", "relabelled", "reversed_listing", "relabelled_reversed")),
    **dict.fromkeys(("qwen3-30b-a3b", "gemma-4-26b-a4b"), ("unmodified", "relabelled")),
}


def answers(model: str) -> Iterator[dict[str, Any]]:
    """The valid answers to which the models were fitted, with the predictions of the ordered searches."""
    problems = {problem.id: problem for problem in load_problems()}
    earlier = [{**row, "condition": "unmodified"} for row in read_csv(CHECKS / "mixture_unmodified_counts.csv")]
    published = [row for row in read_csv(ROOT / "results/counts/symbolic.csv")
                 if row["condition"] in PRESENTATIONS[model] and (model not in MAIN or row["condition"] != "unmodified")]
    for row in (*earlier, *published):
        if row["model"] != model:
            continue
        problem = problems[row["problem"]]
        answer = {
            "problem": problem.id, "condition": row["condition"], "unit": "", "n_solutions": problem.n_solutions,
            "structural_class": problem.structural_class, "status": "valid",
            "predictions": predictions(problem, problem.presentations[row["condition"]]),
        }
        for solution, count in enumerate(map(int, row["counts"].split())):
            yield from ({**answer, "solution": solution} for _ in range(count))


def fitted(model: str) -> dict[str, float]:
    """The weights of the mixture and, for the main models, everything else that the paper reports."""
    given = list(answers(model))
    weights = mixture.fit(mixture.valid_answers(given))
    found = {"answers": len(given), **dict(zip(mixture.COMPONENTS, weights))}
    if model not in MAIN:
        return found
    noisy = noisy_search.valid_answers(given, settings(model)["primary_procedure"])
    epsilon, delta = noisy_search.fit(noisy)
    without = {"mixture": mixture.PROCEDURES, "name_order_and_uniform": ("name_order",), "uniform_only": ()}
    return found | {"epsilon": epsilon, "delta": delta} | {
        f"held_out_{name}": mixture.leave_one_cluster_out(mixture.valid_answers(given, procedures))
        for name, procedures in without.items()
    } | {"held_out_noisy_search": noisy_search.leave_one_cluster_out(noisy)}


def forecasts(weights: Mapping[str, np.ndarray]) -> Iterator[dict[str, Any]]:
    """Expected breadth of 32 valid answers, by model and number of solutions."""
    problems = [(problem, mixture.randomised_shares(problem)) for problem in load_problems()]
    for model, fit in weights.items():
        for n_solutions in (2, 4, 6):
            chosen = [(problem, shares) for problem, shares in problems if problem.n_solutions == n_solutions]
            unmodified = [mixture.forecast_unmodified(fit, problem) for problem, _ in chosen]
            randomised = [mixture.forecast_randomised(fit, shares) for _, shares in chosen]
            yield {"model": model, "n_solutions": n_solutions, "unmodified": fmean(map(mixture.expected_breadth, unmodified)),
                   "randomised": fmean(map(mixture.expected_breadth, randomised))}


def write(name: str, rows: Sequence[Mapping[str, Any]]) -> None:
    def rounded(value: Any) -> Any:
        return round(value, 6) + 0.0 if isinstance(value, float) else value

    with (CHECKS / name).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows({key: rounded(value) for key, value in row.items()} for row in rows)


def main() -> None:
    fits = {model: fitted(model) for model in PRESENTATIONS}
    write("mixture_fit.csv", [{"model": model, **fit} for model, fit in fits.items()])
    weights = {model: np.array([fits[model][component] for component in mixture.COMPONENTS]) for model in MAIN}
    predicted = list(forecasts(weights))
    write("mixture_forecasts.csv", predicted)

    print(f"{'Weight':<26}" + "".join(f"{model:>17}" for model in fits))
    for component in mixture.COMPONENTS:
        print(f"{component:<26}" + "".join(f"{fit[component]:>17.2f}" for fit in fits.values()))
    print("\nMean log-probability of an answer without its structural class in the fit")
    for name in ("mixture", "name_order_and_uniform", "uniform_only", "noisy_search"):
        print(f"{name:<26}" + "".join(f"{fits[model][f'held_out_{name}']:>17.2f}" for model in MAIN))
    print("\nForecast gain in breadth under randomised presentation (points)")
    for model in MAIN:
        gains = [100 * (row["randomised"] - row["unmodified"]) for row in predicted if row["model"] == model]
        print(f"{model:<26}" + "".join(f"  B={b}: {gain:.1f}" for b, gain in zip((2, 4, 6), gains)) + f"  mean: {fmean(gains):.1f}")


if __name__ == "__main__":
    main()
