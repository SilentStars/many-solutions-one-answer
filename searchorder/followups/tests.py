"""The tests on the follow-up designs, as one value per problem.

They have the form of the tests of the core packages. ``outcomes`` holds the scored outcomes of a design and, for a
comparison with a core condition, those of this condition too. The share of a solution again counts all requests, so
an invalid answer counts against every prediction.

``results/values`` has fewer problems than these functions return for ``labels_alone``, ``names_or_fact_order`` and
the two comparisons with ``randomised``. The published values pair the follow-ups with the first run of the core
conditions, which covered only 61 of the 72 problems for OLMo (60 of them with randomised presentation) and 45 for
gpt-oss-20b.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping
from statistics import fmean

from ..metrics import Cell, cells
from ..stats import cluster_bootstrap
from ..symbolic.tests import Key, Row, Value, first_requests, share
from .components import forecast_breadth
from .conversations import TURNS
from .variants import HIGHER_TEMPERATURES, TWO_PRESENTATIONS

# By the prefix of the test names in ``results/tests.csv``. The training stages were tested on Symbolic.
TESTS = {
    "symbolic": (
        "randomised_vs_verbalized", "randomised_vs_temperature", "labels_alone", "names_or_fact_order",
        "restated_facts", "disjunctive_fact", "another_solution", "history", "answer_only_validity",
        "answer_only_heldout", "reduced_reasoning_concentration", "reduced_reasoning_heldout",
        "recommended_decoding_concentration", "recommended_decoding_heldout", "recommended_decoding_randomised",
    ),
    "zebra": (
        "randomised_vs_verbalized", "randomised_vs_temperature", "another_solution", "recommended_decoding_randomised",
    ),
    "stages": ("modal_share_same_prompt", "ordered_search_same_prompt"),
}

SMALLEST_FORECAST = 0.02     # a smaller predicted difference between two components is not tested
VALIDITY_MARGIN = {"symbolic": 0.03, "zebra": 0.05}
TEMPERATURE_SEED = 10_000_001
FEWEST_VALID = 4             # valid answers without reasoning that a problem needs for a comparison of shares
MRV, NAMES, MENTIONS = "static_mrv_by_name", "name_order", "most_mentioned_first"
BY_UNIT = ("problem", "unit")
SFT, DPO = "olmo-3-7b-think-sft", "olmo-3-7b-think-dpo"


def minus(new: Mapping[Key, float], old: Mapping[Key, float]) -> dict[Key, float]:
    """The difference for every key that both have."""
    return {key: new[key] - old[key] for key in new.keys() & old.keys()}


def share_of_valid(cell: Cell, solution: int) -> float:
    return cell.counts[solution] / cell.valid


def lead(
    rows: Iterable[Row], condition: str, ahead: str, behind: str, by: tuple[str, ...] = BY_UNIT, fewest_valid: int = 0
) -> dict[Key, float]:
    """The share of the solution that ``ahead`` predicts minus that of ``behind``, where the two differ.

    With ``fewest_valid``, the shares are taken among the valid answers, for problems with at least so many.
    """
    rows = [row for row in rows if row["condition"] == condition]
    predictions = {tuple(row[name] for name in by): row["predictions"] for row in rows}
    measure = share_of_valid if fewest_valid else share
    return {
        key: measure(cell, predictions[key][ahead]) - measure(cell, predictions[key][behind])
        for key, cell in first_requests(rows, condition, by).items()
        if predictions[key][ahead] != predictions[key][behind] and cell.valid >= fewest_valid
    }


def two_presentations(rows: Iterable[Row]) -> list[Row]:
    """The unmodified and the relabelled prompts of the core as units of one condition, as in the follow-ups."""
    return [
        {**row, "condition": "core", "unit": row["condition"]} for row in rows if row["condition"] in TWO_PRESENTATIONS
    ]


def next_in_search(rows: Iterable[Row]) -> dict[Key, float]:
    """For each further ask with two or more solutions left: did the model give the one that its search lists next?

    We subtract the chance of this for a model that gives one of the remaining solutions at random, if it gives a new
    one at all. The turns that are missing because a conversation was cut off count as failures.
    """
    conversations: dict[Key, dict[str, Row]] = defaultdict(dict)
    for row in rows:
        if row["condition"] == "another_solution":
            conversations[row["problem"], row["draw"]][row["unit"]] = row
    found = {}
    for key, turns in conversations.items():
        left = set(range(turns["turn-1"]["n_solutions"]))
        for turn in range(1, min(len(left), TURNS) + 1):
            row = turns.get(f"turn-{turn}")
            answer = row["solution"] if row and row["status"] == "valid" else None
            if turn > 1 and len(left) > 1:
                hit = answer is not None and answer == row["predictions"]["next_in_search"]
                found[*key, turn] = hit - (answer in left) / len(left)
            left.discard(answer)
    return found


def after_history(rows: list[Row], condition: str) -> tuple[dict[Key, float], dict[Key, float]]:
    """How an earlier answer changes the share of its solution, and the cued success on the other solutions."""

    def free(name: str) -> dict[Key, Cell]:
        return first_requests([row for row in rows if not row["unit"]], name)

    def cued(name: str) -> dict[Key, Cell]:
        return cells((row for row in rows if row["condition"] == name and row["unit"]), ("problem", "target"))

    earlier = {
        (row["problem"],): row["predictions"]["earlier_answer"]
        for row in rows if row["condition"] == condition and row["predictions"]
    }
    new, old, new_cued, old_cued = free(condition), free("history_none"), cued(condition), cued("history_none")
    own = {key: share(new[key], i) - share(old[key], i) for key, i in earlier.items() if key in new and key in old}
    success = {}
    for (problem,), answer in earlier.items():
        targets = range(new[problem,].B) if (problem,) in new else ()
        if targets and all((problem, i) in new_cued and (problem, i) in old_cued for i in targets):
            success[problem,] = fmean(
                share(new_cued[problem, i], i) - share(old_cued[problem, i], i) for i in targets if i != answer
            )
    return own, success


def test_values(test: str, outcomes: Iterable[Row], model: str) -> dict[str, list[Value]]:
    """Values of one test, by component, from the scored outcomes of ``model``.

    The tests of the training stages compare two checkpoints. For them ``model`` is ``dpo-minus-sft``, and
    ``outcomes`` holds the outcomes of both.
    """
    rows = [row for row in outcomes if row["model"] == model or test in TESTS["stages"]]
    cluster = {row["problem"]: row["cluster"] for row in rows}

    def values(found: Mapping[Key, float]) -> list[Value]:
        return [Value(":".join(map(str, key)), cluster[key[0]], value) for key, value in sorted(found.items())]

    def measured(name: str, condition: str) -> dict[Key, float]:
        """Breadth, validity or the excess modal share of every problem under a condition, where it is defined."""
        found = {key: getattr(cell, name) for key, cell in first_requests(rows, condition).items()}
        return {key: value for key, value in found.items() if value is not None}

    def change(name: str, new: str, old: str) -> dict[Key, float]:
        return minus(measured(name, new), measured(name, old))

    def best_temperature() -> str | None:
        """The higher temperature with the largest gain in breadth, among those that preserve validity."""
        gains = {}
        for condition in HIGHER_TEMPERATURES:
            validity = change("validity", condition, "unmodified")
            if not validity:
                continue
            task = rows[0]["task"]
            # The main problems of Symbolic are clusters of their own, which this analysis numbered by problem.
            clusters = [key[0] if task == "symbolic" else cluster[key[0]] for key in validity]
            limits = cluster_bootstrap(list(validity.values()), clusters, seed=TEMPERATURE_SEED, level=0.9)
            if limits.low > -VALIDITY_MARGIN[task]:
                gains[condition] = fmean(change("breadth", condition, "unmodified").values())
        return max(gains, key=gains.__getitem__) if gains else None

    if test == "randomised_vs_verbalized":
        return {"value": values(change("breadth", "randomised", "verbalized_sampling"))}
    if test == "randomised_vs_temperature":
        chosen = best_temperature()
        return {"value": values(change("breadth", "randomised", chosen) if chosen else {})}
    if test == "labels_alone":
        breadth, validity = (change(name, "labels_only", "unmodified") for name in ("breadth", "validity"))
        return {"breadth": values(breadth), "validity": values({key: validity[key] for key in breadth})}
    if test == "names_or_fact_order":  # only where our forecast expects a difference
        defined = measured("breadth", "unmodified")
        found = {
            key: value for key, value in change("breadth", "fact_order_only", "names_only").items() if key in defined
        }
        facts, names = (forecast_breadth(model, part) if found else {} for part in ("fact_order_only", "names_only"))
        return {"value": values({
            key: value for key, value in found.items() if abs(facts[key[0]] - names[key[0]]) >= SMALLEST_FORECAST
        })}
    if test in ("restated_facts", "disjunctive_fact"):
        separating = [row for row in rows if row["unit"] == "separating"]
        return {"value": values(lead(separating, test, MRV, MENTIONS, by=("problem",)))}
    if test == "another_solution":
        return {"value": values(next_in_search(rows))}
    if test == "history":
        answered = {"default answered before": "history_default", "other solution answered before": "history_other"}
        found = {before: after_history(rows, condition) for before, condition in answered.items()}
        parts = {f"own share, {before}": own for before, (own, _) in found.items()} | {
            f"cued success, {before}": success for before, (_, success) in found.items()
        }
        n_solutions = {row["problem"]: row["n_solutions"] for row in rows}
        return {
            name: [value._replace(solutions=n_solutions[value.problem]) for value in values(part)]
            for name, part in parts.items()
        }
    if test == "answer_only_validity":
        reasoned = first_requests(two_presentations(rows), "core", BY_UNIT)
        at_once = first_requests(rows, "answer_only", BY_UNIT)
        return {"value": values({
            key: reasoned[key].validity - at_once[key].validity for key in reasoned.keys() & at_once.keys()
        })}
    if test == "answer_only_heldout":
        reasoned = lead(two_presentations(rows), "core", MRV, NAMES, fewest_valid=1)
        return {"value": values(minus(reasoned, lead(rows, "answer_only", MRV, NAMES, fewest_valid=FEWEST_VALID)))}
    if test in ("reduced_reasoning_concentration", "recommended_decoding_concentration"):
        return {"value": values(measured("excess", test.removesuffix("_concentration")))}
    if test in ("reduced_reasoning_heldout", "recommended_decoding_heldout"):
        return {"value": values(lead(rows, test, MRV, NAMES))}
    if test == "recommended_decoding_randomised":
        return {name: values(change(name, test, "recommended_decoding")) for name in ("breadth", "validity")}
    if test in TESTS["stages"]:
        # DPO minus SFT once with the prompt of SFT and once with that of DPO. The value is the mean of the two.
        def of(checkpoint: str, prompt: str) -> dict[Key, float]:
            of_model = [row for row in rows if row["model"] == checkpoint]
            chosen = two_presentations(of_model) if prompt == checkpoint else of_model
            condition = "core" if prompt == checkpoint else "same_prompt"
            if test == "ordered_search_same_prompt":
                return lead(chosen, condition, MRV, NAMES)
            found = first_requests([row for row in chosen if row["unit"] == "unmodified"], condition)
            return {key: cell.modal_share for key, cell in found.items() if cell.valid}

        with_sft, with_dpo = (minus(of(DPO, prompt), of(SFT, prompt)) for prompt in (SFT, DPO))
        both = with_sft.keys() & with_dpo.keys()
        return {"value": values({key: (with_sft[key] + with_dpo[key]) / 2 for key in both})}
    raise ValueError(f"unknown test: {test}")
