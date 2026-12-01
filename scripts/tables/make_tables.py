r"""Write the LaTeX bodies of Tables A4 to A8 from the numbers in results.

    python scripts/tables/make_tables.py                    all five tables
    python scripts/tables/make_tables.py --only tableA8     one table

    tableA4.tex   weights of the mixture of procedures      results/checks/mixture_fit.csv
    tableA5.tex   shared defaults of all 15 model pairs     results/figures/figure2_shared_defaults.csv
    tableA6.tex   training stages of Olmo 3 7B Think        results/tables/tableA6_training_stages.csv
    tableA7.tex   breadth and validity by condition         results/tables/tableA7_absolute_levels.csv
    tableA8.tex   tests on the three public benchmarks      results/tables/tableA8_benchmark_tests.csv

The data files hold proportions; the tables print percent, and differences in points. For the joint tests of
breadth and validity, Table A8 prints the breadth gain only; results/tables/tableA8_validity.csv has the
validity changes. scripts/checks/mixture_fit.py fits the weights of Table A4. The remaining tables of the paper (A1
to A3 and A9) were typed by hand. The bodies need the packages booktabs and array, ``\rh`` for a rotated heading, and
the paper's three symbols: ``\yes`` (test passed), ``\no`` (not passed) and ``\nd`` (two-sided test that does not
reject).
"""

from __future__ import annotations

import argparse
import csv
from collections.abc import Callable, Iterable
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[2] / "results"
MODELS = {
    "qwen3-1.7b": "Qwen3-1.7B", "olmo-3.1-32b": "OLMo", "gpt-oss-20b": "gpt-oss-20b",
    "gpt-oss-120b": "gpt-oss-120b", "qwen3-30b-a3b": "Qwen3-30B-A3B", "gemma-4-26b-a4b": "Gemma",
}
Row = dict[str, str]


def read_rows(name: str) -> list[Row]:
    with (RESULTS / name).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def percent(value: str) -> str:
    return f"{100 * float(value):.1f}"


def with_interval(row: Row, estimate: str = "estimate") -> str:
    return f"{percent(row[estimate])} [{percent(row['low'])}, {percent(row['high'])}]"


def mixture_weights() -> list[str]:
    """Table A4: the weight of every search, and of uniform choice, in the mixture fitted to the Symbolic answers."""
    components = {
        "name_order": "Name order", "listing_order": "Listing order",
        "static_mrv_by_name": "Static MRV, ties by name", "static_mrv_by_listing": "Static MRV, ties by listing",
        "dynamic_mrv_by_name": "Dynamic MRV, ties by name", "dynamic_mrv_by_listing": "Dynamic MRV, ties by listing",
        "query_first": "Query first", "value_major": "Value-major", "uniform": "Uniform choice",
    }
    rows = read_rows("checks/mixture_fit.csv")

    def line(label: str, cells: Iterable[str]) -> str:
        return " & ".join([label, *cells]) + r" \\"

    return [
        rf"\begin{{tabular}}{{@{{}}l{'c' * len(rows)}@{{}}}}", r"\toprule",
        line("Component", (rf"\rh{{{MODELS[row['model']]}}}" for row in rows)), r"\midrule",
        *(line(label, (f"{float(row[name]):.2f}" for row in rows)) for name, label in components.items()), r"\midrule",
        line("Procedures in total", (f"{1 - float(row['uniform']):.2f}" for row in rows)), r"\bottomrule", r"\end{tabular}",
    ]


def shared_defaults() -> list[str]:
    """Table A5: problems on which two models have the same default, against the share expected by chance."""
    families: dict[str, dict[tuple[str, str], dict[str, Row]]] = {"pre-specified": {}, "post hoc": {}}
    for row in read_rows("figures/figure2_shared_defaults.csv"):
        families[row["family"]].setdefault((row["model_a"], row["model_b"]), {})[row["task"]] = row
    lines = [
        r"\begin{tabular}{@{}lrrlrrl@{}}", r"\toprule",
        r" & \multicolumn{3}{c}{Symbolic (72 problems)} & \multicolumn{3}{c}{ZebraLogic (48 puzzles)} \\",
        r"\cmidrule(lr){2-4}\cmidrule(l){5-7}",
        r"Pair & Same & Chance & Excess [95\% CI] & Same & Chance & Excess [95\% CI] \\", r"\midrule",
    ]
    titles = ("Pre-specified pairs (Holm family of nine)", "Post hoc pairs (Holm family of six)")
    for title, pairs in zip(titles, families.values()):
        lines.append(rf"\multicolumn{{7}}{{@{{}}l}}{{\textit{{{title}}}}} \\")
        for (first, second), tasks in pairs.items():
            cells = [rf"{MODELS[first]} $\times$ {MODELS[second]}"]
            for task in ("symbolic", "zebra"):
                row = tasks[task]
                cells += [percent(row["same"]), percent(row["chance"]), with_interval(row, "excess")]
            lines.append(" & ".join(cells) + r" \\")
    return [*lines, r"\bottomrule", r"\end{tabular}"]


def training_stages() -> list[str]:
    """Table A6: the SFT, DPO and RLVR checkpoints of Olmo 3 7B Think."""
    rows = {(row["model"], row["measure"]): row for row in read_rows("tables/tableA6_training_stages.csv")}
    lines = [r"\begin{tabular}{lccc}", r"\toprule",
             r"Stage & Modal share (\%) & Breadth (\%) & Cued success (\%) \\", r"\midrule"]
    for stage in ("sft", "dpo", "rlvr"):
        cells = [with_interval(rows[f"olmo-3-7b-think-{stage}", measure])
                 for measure in ("modal_share", "breadth", "cued_success")]
        lines.append(" & ".join([stage.upper(), *cells]) + r" \\")
    return [*lines, r"\bottomrule", r"\end{tabular}"]


def absolute_levels() -> list[str]:
    """Table A7: mean breadth and validity of the three main models for every number of solutions."""
    conditions = {  # two header lines and the width of each of the two columns, in em
        "unmodified": ("Unmodified", "prompt", 2.2),
        "randomised": ("Randomised", "presentation", 2.2),
        "random_order": ("Random", "search order", 2.2),
        "random_choice": ("Random-choice", "instruction", 2.85),
        "temperature_plus_0.25": ("Temperature", "$+0.25$", 2.2),
        "enumerate_then_choose": ("Enumerate,", "then choose", 2.2),
    }
    levels = {(row["task"], row["model"], row["n_solutions"], row["condition"]): row
              for row in read_rows("tables/tableA7_absolute_levels.csv")}

    def aligned(value: str) -> str:
        """Percent, padded with invisible zeros to three digits so that centred numbers stay aligned."""
        digits = f"{100 * float(value):.0f}"
        padding = "0" * (3 - len(digits))
        return rf"\phantom{{{padding}}}{digits}" if padding else digits

    columns = "".join(rf">{{\centering\arraybackslash}}p{{{width}em}}" * 2 for *_, width in conditions.values())
    lines = [r"\setlength{\tabcolsep}{3.2pt}", rf"\begin{{tabular}}{{@{{}}llr{columns}@{{}}}}", r"\toprule"]
    for part in range(2):
        heads = [rf"\multicolumn{{2}}{{c}}{{{header[part]}}}" for header in conditions.values()]
        lines.append(" & & & " + " & ".join(heads) + r" \\")
    lines.append("".join(rf"\cmidrule(lr){{{4 + 2 * i}-{5 + 2 * i}}}" for i in range(len(conditions))))
    lines += ["Testbed & Model & $B$ & " + " & ".join(["Br. & Val."] * len(conditions)) + r" \\", r"\midrule"]
    main_models = list(MODELS)[:3]
    for task, name, sizes in (("symbolic", "Symbolic", "246"), ("zebra", "ZebraLogic", "234")):
        if task == "zebra":
            lines.append(r"\midrule")
        for model in main_models:
            if model != main_models[0]:
                lines.append(r"\addlinespace[2pt]")
            for size in sizes:
                cells = [name if (model, size) == (main_models[0], sizes[0]) else "",
                         MODELS[model] if size == sizes[0] else "", size]
                for condition in conditions:
                    level = levels.get((task, model, size, condition))
                    cells += [aligned(level["breadth"]), aligned(level["validity"])] if level else [
                        r"\multicolumn{2}{c}{--}"]
                lines.append(" & ".join(cells) + r" \\")
    return [*lines, r"\bottomrule", r"\end{tabular}"]


CLAIMS = {  # Table A8: tests and row labels under each claim
    "Concentration on a default": {
        "calendar.concentration": "Calendar", "colouring.concentration": "Colouring", "trip.concentration": "Trip"},
    "The named order predicts the default": {
        "calendar.earliest_time": "Calendar: earliest time",
        "colouring.static_mrv_vs_degree": r"Colouring: fewest colours vs.\ degree",
        "trip.fewest_positions": "Trip: fewest positions first",
        "trip.pair_order": "Trip: benchmark's pair order"},
    "A stated order is followed": {
        "calendar.stated_order": "Calendar: order of times", "trip.stated_order": "Trip: order of cities"},
    "Cued non-default solutions within the recovery margin": {
        "calendar.cued_success": "Calendar", "colouring.cued_success": "Colouring", "trip.cued_success": "Trip"},
    "Shuffled presentation: breadth up, validity kept": {
        "calendar.randomised": "Calendar", "colouring.randomised": "Colouring", "trip.randomised": "Trip"},
    "Random order: breadth up, validity kept": {
        "calendar.random_order": "Calendar: candidate times", "trip.random_order": "Trip: cities"},
    "Random order beats the random-choice instruction": {
        "calendar.random_order_vs_random_choice": "Calendar", "trip.random_order_vs_random_choice": "Trip"},
}
SYMBOLS = {"passed": r"\yes", "not passed": r"\no", "not rejected": r"\nd"}


def note(row: Row) -> str:
    """Mark a result whose printed interval and outcome seem to disagree.

    The interval is not adjusted for multiple tests, and the outcome is. A double dagger marks a test that
    would pass without the Holm correction, a section sign a two-sided test at the 5% level whose 90%
    interval excludes zero, and a v a joint test in which breadth rose but validity was not kept.
    """
    if row["outcome"] == "passed":
        return ""
    if row["outcome"] == "not rejected":
        return r"$^{\S}$" if float(row["low"]) > 0 or float(row["high"]) < 0 else ""
    if row["test"].endswith((".randomised", ".random_order")) and float(row["p_holm"]) <= 0.05:
        return "$^{v}$"
    return r"$^{\ddagger}$" if float(row["p"]) <= 0.05 < float(row["p_holm"]) else ""


def benchmark_tests() -> list[str]:
    """Table A8: the pre-specified tests on the three public benchmarks, with intervals below the estimates."""
    rows = {(row["test"], row["model"]): row for row in read_rows("tables/tableA8_benchmark_tests.csv")}

    def points(value: str) -> str:
        return percent(value).replace("-", "$-$")

    lines = [r"\begin{tabular}{@{}l" + "r" * len(MODELS) + r"@{}}", r"\toprule",
             "Claim and task & " + " & ".join(MODELS.values()) + r" \\", r"\midrule"]
    for index, (claim, tests) in enumerate(CLAIMS.items()):
        if index:
            lines.append(r"\addlinespace[3pt]")
        lines.append(rf"\multicolumn{{{len(MODELS) + 1}}}{{@{{}}l}}{{\textit{{{claim}}}}} \\")
        for test, label in tests.items():
            estimates, intervals = [rf"\quad {label}"], [""]
            for model in MODELS:
                row = rows.get((test, model))  # missing if the model was not admitted to the benchmark
                estimates.append(rf"{points(row['estimate'])}\,{SYMBOLS[row['outcome']]}{note(row)}" if row else "--")
                intervals.append(rf"{{\tiny [{points(row['low'])}, {points(row['high'])}]}}" if row else "")
            lines += [" & ".join(estimates) + r" \\", " & ".join(intervals) + r" \\[1pt]"]
    return [*lines, r"\bottomrule", r"\end{tabular}"]


TABLES: dict[str, Callable[[], list[str]]] = {
    "tableA4": mixture_weights, "tableA5": shared_defaults, "tableA6": training_stages, "tableA7": absolute_levels,
    "tableA8": benchmark_tests,
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Write the LaTeX bodies of Tables A4 to A8.")
    parser.add_argument("--only", nargs="+", choices=TABLES, default=list(TABLES), metavar="TABLE")
    parser.add_argument("--output", type=Path, default=RESULTS / "tables", help="folder for the .tex files")
    arguments = parser.parse_args()
    arguments.output.mkdir(parents=True, exist_ok=True)
    for name in arguments.only:
        path = arguments.output / f"{name}.tex"
        path.write_text("\n".join(TABLES[name]()) + "\n", encoding="utf-8")
        print(path)


if __name__ == "__main__":
    main()
