"""Where do the answers fall that are not at the predicted first rank? (post hoc, descriptive)

    python scripts/checks/enumeration_rank_shares.py

A depth-first search that continues after its first solution lists all B solutions of a problem in a fixed
order. The rank of an answer is the position of its solution in that list, once for the MRV-like procedure of
the model and once for name order. Among the answers beyond rank 1, the script gives the share at rank 2,
which would be 1/(B - 1) if they were spread evenly. It reads the number of valid answers at each rank from
results/checks/enumeration_rank_counts.csv and writes enumeration_rank_shares.csv beside it.

The counts pool 48,421 valid answers of the three main models: free generation on the 72 main problems in
four presentations, the 48 held-out problems, and the experiment with other value labels: the words of the paper
("word_labels") and the letters P to T ("letter_labels"), a condition that the paper does not report. They leave
out about 14,000 further valid answers of the last two data sets, because a relabelling of the values was not
undone before the answers were matched to the enumerated solutions. Missing are the answers to words in the
reversed order and those to relabelled held-out problems, that is, to the presentations "mrv_changed" and
"name_order_changed" and to 11 of the 48 problems under "tie_rules_differ". The 363 answers counted for the
first two matched a different solution by coincidence; they are kept because the published shares include them.
"""

from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path

CHECKS = Path(__file__).resolve().parents[2] / "results" / "checks"


def rank_two_shares() -> list[dict[str, str | int | float]]:
    """Share at rank 2 among the answers beyond rank 1, by model, number of solutions and search order."""
    counts: Counter[tuple[str, int, str, int]] = Counter()
    with (CHECKS / "enumeration_rank_counts.csv").open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            for order in ("mrv_like", "name_order"):
                counts[row["model"], int(row["n_solutions"]), order, int(row["rank"])] += int(row[order])
    results = []
    for model, size, order in dict.fromkeys(key[:3] for key in counts):
        beyond = sum(counts[model, size, order, rank] for rank in range(2, size + 1))
        second = counts[model, size, order, 2]
        results.append({"model": model, "n_solutions": size, "order": order, "beyond_rank_1": beyond,
                        "at_rank_2": second, "share": second / beyond, "uniform": 1 / (size - 1)})
    return results


def main() -> None:
    results = rank_two_shares()
    with (CHECKS / "enumeration_rank_shares.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, list(results[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
    print("Share at rank 2 among answers beyond rank 1 (%)")
    print(f"{'model':<14}{'B':<4}{'order':<12}{'share':>6}{'uniform':>9}")
    for row in results:
        if row["n_solutions"] > 2:  # with two solutions, every answer beyond rank 1 is at rank 2
            print(f"{row['model']:<14}{row['n_solutions']:<4}{row['order']:<12}"
                  f"{100 * row['share']:>6.1f}{100 * row['uniform']:>9.1f}")


if __name__ == "__main__":
    main()
