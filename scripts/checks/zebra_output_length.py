"""How much longer are the outputs under each ZebraLogic intervention? (descriptive)

    python scripts/checks/zebra_output_length.py

Reads the number of requests and generated tokens (reasoning included) by model, condition and number of
solutions from results/checks/zebra_output_tokens.csv, and writes zebra_output_length.csv beside it: the mean
over all requests of a condition and its change relative to the unmodified prompt. gpt-oss-120b ran the
unmodified and the randomised prompts only, and the output lengths of Qwen3-30B-A3B and Gemma were not
recorded.
"""

from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path

CHECKS = Path(__file__).resolve().parents[2] / "results" / "checks"


def mean_lengths() -> list[dict[str, str | float]]:
    """Mean output tokens by model and condition, and the change relative to the unmodified prompt."""
    tokens: Counter[tuple[str, str]] = Counter()
    requests: Counter[tuple[str, str]] = Counter()
    with (CHECKS / "zebra_output_tokens.csv").open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            tokens[row["model"], row["condition"]] += int(row["tokens"])
            requests[row["model"], row["condition"]] += int(row["requests"])
    means = {key: tokens[key] / requests[key] for key in tokens}
    return [{"model": model, "condition": condition, "mean_tokens": mean,
             "change": mean / means[model, "unmodified"] - 1} for (model, condition), mean in means.items()]


def main() -> None:
    results = mean_lengths()
    with (CHECKS / "zebra_output_length.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, list(results[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
    print(f"{'model':<14}{'condition':<17}{'mean tokens':>11}{'change (%)':>12}")
    for row in results:
        print(f"{row['model']:<14}{row['condition']:<17}{row['mean_tokens']:>11.0f}{100 * row['change']:>12.1f}")


if __name__ == "__main__":
    main()
