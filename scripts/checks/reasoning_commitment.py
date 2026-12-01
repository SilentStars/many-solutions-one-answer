"""After how much of its reasoning has a model settled on its answer? (exploratory)

    python scripts/checks/reasoning_commitment.py               the published numbers
    python scripts/checks/reasoning_commitment.py OUTCOMES      the commitment at each cut in the outcomes of a new run

``searchorder/followups/commitment.py`` describes the experiment. For each of 24 problems per model, a response is cut
after 10%, 20%, ..., 90% of its reasoning and continued 16 times from each cut. The commitment at a cut is the share
of the continuations that end with the solution of the complete response. The script reads two files in
results/checks and writes reasoning_commitment.csv beside them, with one row per model:

commitment_by_cut.csv   mean and median commitment at each cut over the 12 problems with four or with six solutions,
                        and the validity of the continuations. We report the first cut with a median of at least 90%.
first_trials.csv        the first place where each response tries an assignment and does not deduce it, for example
                        "Suppose E4 = V2". It was annotated with the help of a model, and an author checked 20% of the
                        annotations. The file gives the number of agreeing continuations, out of 16, at the last cut
                        before this place and at the first cut after it. Cut 0 stands for the first 16 responses to
                        the unmodified prompt. In one response of OLMo, no such place was found.

From the second file we take the mean rise of the commitment at the first trial, with a 95% interval that resamples
the problems, and count how often the first trial is the assignment that the primary procedure tries first.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from searchorder.analysis import read_csv  # noqa: E402
from searchorder.core import read_jsonl  # noqa: E402
from searchorder.followups.commitment import by_cut  # noqa: E402
from searchorder.models import model as settings  # noqa: E402
from searchorder.stats import cluster_bootstrap  # noqa: E402
from searchorder.symbolic.problems import AS_GENERATED, load_problems  # noqa: E402
from searchorder.symbolic.procedures import first_trial  # noqa: E402

CHECKS = ROOT / "results" / "checks"
SEED, CONTINUATIONS, SETTLED = 5_000_001, 16, 0.9


def first_settled_cut(medians: dict[int, float]) -> int | None:
    """The first cut, in percent of the reasoning, at which the median commitment is at least 90%."""
    return min((cut for cut, median in medians.items() if median >= SETTLED), default=None)


def recompute() -> list[dict[str, str | int | float]]:
    problems = {problem.id: problem for problem in load_problems()}
    cuts, trials = read_csv(CHECKS / "commitment_by_cut.csv"), read_csv(CHECKS / "first_trials.csv")
    results = []
    for model in dict.fromkeys(row["model"] for row in trials):
        settled = {
            f"settled_{size}_solutions": first_settled_cut({
                int(row["cut"]): float(row["median"]) for row in cuts if (row["model"], int(row["n_solutions"])) == (model, size)
            }) for size in (4, 6)
        }
        found = [row for row in trials if row["model"] == model and row["cut_after"]]
        rise = cluster_bootstrap(
            [(int(row["agree_after"]) - int(row["agree_before"])) / CONTINUATIONS for row in found],
            [row["problem"] for row in found], seed=SEED)
        expected = 0
        for row in found:
            entity, value = first_trial(problems[row["problem"]], settings(model)["primary_procedure"])
            expected += (row["entity"], row["value"]) == (AS_GENERATED.entity(entity), AS_GENERATED.value(value))
        results.append({"model": model, **settled, "rise": round(rise.mean, 6), "low": round(rise.low, 6),
                        "high": round(rise.high, 6), "first_trials": len(found), "as_primary_procedure": expected})
    return results


def main() -> None:
    if len(sys.argv) > 1:
        print("Median commitment (%) at each cut of the reasoning")
        for (model, size, cut), shares in sorted(by_cut(read_jsonl(Path(sys.argv[1]))).items()):
            print(f"{model:<14}B = {size}   cut at {cut}%   {100 * np.median(shares):5.1f}   ({len(shares)} problems)")
        return
    results = recompute()
    with (CHECKS / "reasoning_commitment.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, list(results[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
    for row in results:
        print(f"{row['model']}: the median commitment reaches 90% after {row['settled_4_solutions']}% (B = 4) and "
              f"{row['settled_6_solutions']}% (B = 6) of the reasoning.\n"
              f"  It rises by {100 * row['rise']:.1f} [{100 * row['low']:.1f}, {100 * row['high']:.1f}] points at the first "
              f"trial, which is that of the primary procedure in {row['as_primary_procedure']} of {row['first_trials']} responses.")


if __name__ == "__main__":
    main()
