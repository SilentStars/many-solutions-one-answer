"""Command line: ``python -m searchorder <command>``. See the README for examples."""

from __future__ import annotations

import argparse
import csv
import importlib
import sys
from collections import Counter
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from . import followups
from .analysis import RESULTS, analyse, cautions, levels, outcomes_from_counts, published_tests, recompute, task_module
from .core import TASKS, InputError, Request, read_jsonl, write_jsonl
from .models import load_models

EXACT = 1e-9


def fail(message: str) -> int:
    print(message, file=sys.stderr)
    return 1


def percent(value: float | str | None) -> str:
    return "-" if value in (None, "") else f"{100 * float(value):.1f}"


def criterion(test: Mapping[str, Any]) -> str:
    """What has to hold for the estimate, in percentage points."""
    if test["method"] == "permutation":
        return "> chance"
    margin = f"{100 * float(test['margin'] or 0):.0f}"
    return {
        "greater": "> 0", "less": "< 0", "two-sided": "!= 0", "non-inferior": f"> -{margin}", "equivalent": f"-{margin} to {margin}",
    }[test["alternative"]]


def print_table(header: Iterable[str], rows: Iterable[Iterable[Any]]) -> None:
    """Left-aligned names and right-aligned numbers."""
    table = [list(map(str, header)), *(list(map(str, row)) for row in rows)]
    widths = [max(len(row[i]) for row in table) for i in range(len(table[0]))]
    for row in table:
        print("  ".join(cell.ljust(w) if i < 3 else cell.rjust(w) for i, (cell, w) in enumerate(zip(row, widths))).rstrip())


def tests(args: argparse.Namespace) -> int:
    """Recompute the published tests from the value of each problem."""
    chosen = [
        row for row in published_tests()
        if (not args.task or row["test"].split(".")[0] == args.task)
        and (not args.model or args.model in row["model"].split("|")) and (not args.test or row["test"] == args.test)
    ]
    if not chosen:
        return fail("no published test matches")
    lines, verdicts = [], Counter()
    for row, result in recompute(chosen):
        if result is None:
            verdict = "not recomputed"
        else:
            pairs = ((result.mean, "estimate"), (result.low, "low"), (result.high, "high"), (result.p, "p"))
            same = all(abs(got - float(row[name])) <= EXACT for got, name in pairs if row[name])
            verdict = "same" if same else "close" if row["reproduced"] == "approximate" else "DIFFERENT"
        verdicts[verdict] += 1
        shown = row if result is None else {"estimate": result.mean, "low": result.low, "high": result.high, "p": result.p}
        lines.append((
            row["test"], row["component"], row["model"], criterion(row), percent(shown["estimate"]),
            f"[{percent(shown['low'])}, {percent(shown['high'])}]", f"{float(shown['p']):.4f}", f"{float(row['holm_p']):.4f}",
            row["passes"], verdict,
        ))
    print_table(("test", "component", "model", "criterion", "estimate", "interval", "p", "Holm p", "passes", "recomputed"), lines)
    print(f"\nEstimates and intervals in percentage points. Recomputed values: {dict(verdicts)}")
    return int("DIFFERENT" in verdicts)


def print_report(report: list[dict[str, Any]], names: Mapping[str, str] | None = None) -> None:
    published = {(row["test"], row["component"], row["model"]): row for row in published_tests()}
    lines = []
    for row in report:
        paper = published.get((row["test"], row["component"], row["model"]))
        lines.append((
            row["test"], row["component"], row["model"], criterion(row), row["problems"], percent(row["estimate"]),
            f"[{percent(row['low'])}, {percent(row['high'])}]", f"{row['p']:.4f}",
            "-" if row["holm_p"] is None else f"{row['holm_p']:.4f}",
            "yes" if row["passes"] else "no", f"{percent(paper['estimate'])} {paper['passes']}" if paper else "-",
        ))
    print_table(("test", "component", "model", "criterion", "values", "estimate", "interval", "p", "Holm p", "passes", "paper"), lines)
    print("\nEstimates and intervals in percentage points.")


def counted_models(task: str) -> list[str]:
    """The models with published answer counts on a task."""
    with (RESULTS / "counts" / f"{task}.csv").open(encoding="utf-8", newline="") as stream:
        return list(dict.fromkeys(row["model"] for row in csv.DictReader(stream)))


def counts(args: argparse.Namespace) -> int:
    """Run the tests on the published answer counts."""
    available = counted_models(args.task)
    if args.model and args.model not in available:
        return fail(f"on {args.task}, counts are available for {', '.join(available)}")
    models = [args.model] if args.model else available
    print_report(analyse(row for model in models for row in outcomes_from_counts(args.task, model)))
    return 0


def level_table(args: argparse.Namespace) -> int:
    """Modal share, breadth and validity by condition and number of solutions, from the published answer counts."""
    rows = levels(args.task, args.model)
    if not rows:
        with_free_answers = [name for name in counted_models(args.task) if levels(args.task, name)]
        return fail(f"on {args.task}, counts of answers without a cue are available for {', '.join(with_free_answers)}")
    print_table(("condition", "B", "problems", "modal share", "above uniform", "breadth", "validity"), (
        (row["condition"], row["n_solutions"], row["problems"], *(percent(row[name]) for name in ("modal_share", "excess", "breadth", "validity")))
        for row in rows
    ))
    return 0


def tested_models(task: str) -> set[str]:
    """The models that the paper tests on a task. The training stages of one model were run on Symbolic."""
    stages = {name for name, settings in load_models().items() if settings["group"] == "stages"} if task == "symbolic" else set()
    return stages | {row["model"] for row in published_tests() if row["test"].startswith(f"{task}.")}


def some_problems(task: str, requests: Iterable[Request], number: int) -> set[str]:
    """``number`` main problems, and as many of the others (held-out or pilot), spread over the numbers of solutions.

    A follow-up design gets the same main problems as the core conditions, unless it uses only some of them.
    """
    solutions = {request.problem: request.key["n_solutions"] for request in requests}
    main = {problem.id for problem in task_module(task).load_problems()}
    chosen: set[str] = set()
    for group in (solutions.keys() & main, solutions.keys() - main):
        names, few = sorted(group, key=lambda name: (solutions[name], name)), min(number, len(group))
        chosen.update(names[i * len(names) // few] for i in range(few))
    return chosen


def build(args: argparse.Namespace) -> int:
    """Write the requests of one model on one task: prompts, decoding settings, seeds and scoring keys."""
    if args.design:
        design = followups.DESIGNS[args.design]
        if args.task not in design.tasks or args.model not in design.models:
            return fail(f"{args.design} was run on {' and '.join(design.tasks)} with {', '.join(design.models)}")
        if args.earlier and not args.earlier.exists():
            print(f"{args.earlier} does not exist yet, so these are the first requests")
        found = read_jsonl(args.earlier, "request_id", "text", "truncated") if args.earlier and args.earlier.exists() else ()
        earlier = {row["request_id"]: None if row["truncated"] else row["text"] for row in found}
        requests = list(followups.build_requests(args.design, args.model, args.task, draws=args.draws, earlier=earlier))
        known = dict.fromkeys((*design.conditions, *(request.condition for request in requests)))
    else:
        known = task_module(args.task).CONDITIONS
    if unknown := set(args.conditions or ()).difference(known):
        return fail(f"unknown condition {', '.join(sorted(unknown))}; choose from {', '.join(known)}")
    if args.design:
        requests = [request for request in requests if not args.conditions or request.condition in args.conditions]
    else:
        requests = list(task_module(args.task).build_requests(args.model, conditions=args.conditions, draws=args.draws))
        if args.model not in tested_models(args.task):
            pilot = "; these requests are its pilot" if args.task == "trip" else ""
            print(f"note: the paper has no test of {args.model} on {args.task}{pilot}")
    if args.problems:
        chosen = some_problems(args.task, requests, args.problems)
        requests = [request for request in requests if request.problem in chosen]
    write_jsonl(args.output, (request.to_json() for request in requests))
    for condition, number in Counter(request.condition for request in requests).items():
        print(f"{condition:32} {number:6}")
    print(f"{len(requests)} requests -> {args.output}")
    return 0


def rebuild(args: argparse.Namespace) -> int:
    """Derive the problems of a task again: Symbolic from nothing, the others from the files of their benchmark."""
    if args.task == "symbolic":
        from .symbolic.generate import heldout_problems, main_problems
        from .symbolic.problems import save_problems

        problems = main_problems()
        save_problems([*problems, *heldout_problems(problems)], args.output)
    elif args.source is None:
        return fail("name the file or folder of the benchmark, see docs/data.md")
    else:
        module = importlib.import_module(f".{args.task}.{'build' if args.task == 'zebra' else 'problems'}", __package__)
        print(module.rebuild(args.source, args.output))
    shipped = RESULTS.parent / "data" / args.task / "problems.jsonl"
    same = args.output.read_bytes() == shipped.read_bytes()
    print(f"{args.output}: {'identical to' if same else 'DIFFERENT from'} data/{args.task}/problems.jsonl")
    return int(not same)


def load_requests(path: Path) -> list[Request]:
    return [Request.from_json(row) for row in read_jsonl(path, "request_id", "messages", "key")]


def generate(args: argparse.Namespace) -> int:
    """Sample one response per request with vLLM."""
    from .generation import generate as run

    number = run(load_requests(args.requests), args.output, batch_size=args.batch_size)
    print(f"{number} new responses -> {args.output}")
    return 0


def simulate(args: argparse.Namespace) -> int:
    """Write synthetic responses, to try the pipeline without a GPU. They are not outputs of a model."""
    from .simulate import simulate as run

    write_jsonl(args.output, run(load_requests(args.requests)))
    print(f"synthetic responses -> {args.output}")
    return 0


def score(args: argparse.Namespace) -> int:
    """Read the responses and write one scored outcome per request."""
    from .scoring import score_all

    requests, responses = load_requests(args.requests), {}
    for row in read_jsonl(args.responses, "request_id", "text", "truncated"):
        if responses.setdefault(row["request_id"], row) != row:
            return fail(f"{args.responses} has two different responses to {row['request_id']}")
    if missing := [request.request_id for request in requests if request.request_id not in responses]:
        return fail(f"{len(missing)} of {len(requests)} requests have no response in {args.responses}, the first is {missing[0]}")
    outcomes = list(score_all(requests, responses.values()))
    write_jsonl(args.output, outcomes)
    print(f"{len(outcomes)} outcomes {dict(Counter(row['status'] for row in outcomes))} -> {args.output}")
    return 0


def analyse_command(args: argparse.Namespace) -> int:
    """Run the tests of the paper on scored outcomes."""
    outcomes: dict[str, dict[str, Any]] = {}
    for path in args.outcomes:
        for row in read_jsonl(path, "request_id"):
            if "status" not in row:
                return fail(f"{path} has no scored outcomes; run `score` first")
            if outcomes.setdefault(row["request_id"], row) != row:
                return fail(f"{path} has a second, different outcome of {row['request_id']}; analyse one run at a time")
    report = analyse(outcomes.values())
    if not report:
        return fail("These outcomes allow no test. A test needs all conditions that it compares, see docs/tests.md.")
    print_report(report)
    for caution in cautions(outcomes.values(), report):
        print(f"note: {caution}")
    return 0


def positive(text: str) -> int:
    number = int(text)
    if number < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return number


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m searchorder", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    def command(name: str, run: Any) -> argparse.ArgumentParser:
        sub = commands.add_parser(name, help=run.__doc__, description=run.__doc__)
        sub.set_defaults(run=run)
        return sub

    models = list(load_models())
    sub = command("tests", tests)
    sub.add_argument("--task", choices=(*TASKS, "stages"))
    sub.add_argument("--model", choices=models)
    sub.add_argument("--test", help="for example symbolic.heldout_prediction")
    sub = command("counts", counts)
    sub.add_argument("task", choices=sorted(path.stem for path in (RESULTS / "counts").glob("*.csv")))
    sub.add_argument("--model", choices=models)
    sub = command("levels", level_table)
    sub.add_argument("task", choices=sorted(path.stem for path in (RESULTS / "counts").glob("*.csv")))
    sub.add_argument("model", choices=models)
    sub = command("build", build)
    sub.add_argument("task", choices=TASKS)
    sub.add_argument("model", choices=models)
    sub.add_argument("-o", "--output", type=Path, required=True, help="a .jsonl or .jsonl.gz file")
    sub.add_argument("--conditions", nargs="+", help="default: all conditions that the paper ran for this model")
    sub.add_argument("--problems", type=positive, help="only so many main problems, spread over the numbers of solutions, and as many held-out ones")
    sub.add_argument("--draws", type=positive, help="requests per problem and condition (default: as in the paper)")
    sub.add_argument("--design", choices=list(followups.DESIGNS), help="a follow-up experiment of the appendix, in place of the core conditions")
    sub.add_argument("--earlier", type=Path, help="responses so far, for the designs that continue them: another_solution, history, commitment")
    sub = command("rebuild", rebuild)
    sub.add_argument("task", choices=TASKS)
    sub.add_argument("source", type=Path, nargs="?", help="file or folder of the benchmark; not needed for symbolic")
    sub.add_argument("-o", "--output", type=Path, required=True, help="a new .jsonl file")
    sub = command("generate", generate)
    sub.add_argument("requests", type=Path)
    sub.add_argument("-o", "--output", type=Path, required=True, help="a .jsonl file; a second run adds what is missing")
    sub.add_argument("--batch-size", type=positive, default=1024)
    sub = command("simulate", simulate)
    sub.add_argument("requests", type=Path)
    sub.add_argument("-o", "--output", type=Path, required=True)
    sub = command("score", score)
    sub.add_argument("requests", type=Path)
    sub.add_argument("responses", type=Path)
    sub.add_argument("-o", "--output", type=Path, required=True, help="a .jsonl or .jsonl.gz file")
    sub = command("analyse", analyse_command)
    sub.add_argument("outcomes", type=Path, nargs="+")
    args = parser.parse_args(argv)
    try:
        return args.run(args)
    except FileNotFoundError as error:
        return fail(f"no such file: {error.filename}")
    except IsADirectoryError as error:
        return fail(f"{error.filename} is a folder")
    except InputError as error:
        return fail(str(error))


if __name__ == "__main__":
    try:
        sys.exit(main())
    except BrokenPipeError:  # the output goes to a program that has stopped reading, such as ``head``
        sys.stderr.close()
