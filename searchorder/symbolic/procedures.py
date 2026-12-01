"""Ordered searches, and the solution that each of them reaches first.

A depth-first search fixes the entities one by one and tries the values of each
entity in a given order. It backtracks out of dead ends, so the first complete
solution that it reaches is the one found by keeping, at every step, the first
value that can still be completed. ``first_solution`` follows a search in this
way through the list of solutions.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from functools import cache

from ..hashing import stable_digest
from .problems import AS_GENERATED, IDENTITY, N, PERMUTATIONS, Presentation, Problem

PROCEDURES = (
    "name_order",               # E1 to E5
    "listing_order",            # the order in which the entities' facts are listed
    "static_mrv_by_name",       # fewest candidates at the start, ties by name
    "static_mrv_by_listing",    # the same, ties by listing order
    "dynamic_mrv_by_name",      # fewest candidates left at each step, ties by name
    "dynamic_mrv_by_listing",   # the same, ties by listing order
    "query_first",              # the entity that the question asks for, then E1 to E5
    "value_major",              # give each value in turn to the first entity by name that can take it
)

Order = tuple[int, ...]                          # a permutation of the entities or of the values
NextEntity = Callable[[Mapping[int, int]], int]  # from the values assigned so far to the entity to fill next


def first_solution(problem: Problem, next_entity: NextEntity, values: Sequence[int] = IDENTITY) -> int:
    """Index of the first solution of a search that tries ``values`` in this order."""
    left = list(range(problem.n_solutions))
    assigned: dict[int, int] = {}
    while len(left) > 1:
        entity = next_entity(assigned)
        completable = {problem.solutions[i][entity] for i in left}
        assigned[entity] = next(value for value in values if value in completable)
        left = [i for i in left if problem.solutions[i][entity] == assigned[entity]]
    return left[0]


def in_order(entities: Sequence[int]) -> NextEntity:
    """Fill the entities in a fixed order."""
    return lambda assigned: next(entity for entity in entities if entity not in assigned)


def fewest_candidates(problem: Problem, ties: Sequence[int]) -> Order:
    """The order of static MRV: fewest candidates first, equal numbers in the order of ``ties``."""
    return tuple(sorted(ties, key=lambda entity: len(problem.candidates(entity))))


def next_entity(problem: Problem, procedure: str, shown: Presentation = AS_GENERATED) -> NextEntity:
    """How a procedure chooses the entity to fill next. ``value_major`` does not choose entities."""
    names = sorted(range(N), key=shown.entity_names.__getitem__)
    ties = shown.listing if procedure in ("listing_order", "static_mrv_by_listing", "dynamic_mrv_by_listing") else names
    if procedure in ("name_order", "listing_order"):
        return in_order(ties)
    if procedure == "query_first":
        return in_order([problem.question, *names])
    if procedure.startswith("static_mrv"):
        return in_order(fewest_candidates(problem, ties))
    if not procedure.startswith("dynamic_mrv"):
        raise ValueError(f"unknown procedure: {procedure}")

    def fewest_left(assigned: Mapping[int, int]) -> int:
        used = set(assigned.values())
        open_entities = (entity for entity in ties if entity not in assigned)
        return min(open_entities, key=lambda entity: len(set(problem.candidates(entity)) - used))

    return fewest_left


def predict(problem: Problem, procedure: str, shown: Presentation = AS_GENERATED) -> int:
    """Index of the solution that a procedure reaches first when the problem is shown in this way."""
    values = sorted(range(N), key=shown.value_names.__getitem__)  # the declared order
    if procedure != "value_major":
        return first_solution(problem, next_entity(problem, procedure, shown), values)
    names = sorted(range(N), key=shown.entity_names.__getitem__)
    left = list(range(problem.n_solutions))
    for value in values:
        takers = {problem.solutions[i].index(value) for i in left}
        entity = next(entity for entity in names if entity in takers)
        left = [i for i in left if problem.solutions[i][entity] == value]
    return left[0]


def predictions(problem: Problem, shown: Presentation = AS_GENERATED) -> dict[str, int]:
    """The first solution of each of the eight procedures."""
    return {procedure: predict(problem, procedure, shown) for procedure in PROCEDURES}


def first_trial(problem: Problem, procedure: str, shown: Presentation = AS_GENERATED) -> tuple[int, int]:
    """The first entity that has more than one value left when its turn comes, and the value that is tried first."""
    choose = next_entity(problem, procedure, shown)
    assigned: dict[int, int] = {}
    while True:
        entity = choose(assigned)
        left = [value for value in problem.candidates(entity) if value not in assigned.values()]
        assigned[entity] = min(left, key=shown.value_names.__getitem__)
        if len(left) > 1:
            return entity, assigned[entity]


def dead_ends(problem: Problem, procedure: str, shown: Presentation = AS_GENERATED) -> int:
    """How many partial assignments a search has to give up before it reaches its first solution."""
    choose = next_entity(problem, procedure, shown)

    def search(assigned: dict[int, int]) -> tuple[bool, int]:
        if len(assigned) == N:
            return True, 0
        entity, given_up = choose(assigned), 0
        for value in sorted(problem.candidates(entity), key=shown.value_names.__getitem__):
            if value not in assigned.values():
                found, below = search(assigned | {entity: value})
                given_up += below + (not found)
                if found:
                    return True, given_up
        return False, given_up

    return search({})[1]


# Instructed search orders. The strings below are hashed to choose them.
ORDER_NAMESPACE = "v060"
FIXED_ORDER = "v060-SO"
RANDOM_ENTITY_ORDER, RANDOM_VALUE_ORDER = "v060-SO-R", "v060-SO-R-value"


def follow(problem: Problem, entities: Order, values: Order = IDENTITY) -> int:
    """The solution reached first by a search with instructed orders."""
    return first_solution(problem, in_order(entities), values)


def specified_orders(problem: Problem) -> dict[str, tuple[Order | None, Order | None, int]]:
    """The fixed orders of the three specified-order conditions, and the solution that each reaches first.

    We go through all permutations in a fixed hash order and take the first one
    whose first solution differs from the predictions of both static MRV and
    name order. Under a value order alone, the entities are filled by static
    MRV. One problem has no value order that works together with its entity
    order, and it has no ``specified_order``.
    """
    familiar = {predict(problem, "static_mrv_by_name"), predict(problem, "name_order")}
    by_size = fewest_candidates(problem, IDENTITY)
    orders = sorted(
        PERMUTATIONS, key=lambda order: stable_digest((problem.hashed_name, FIXED_ORDER, order), ORDER_NAMESPACE)
    )
    entities = next(order for order in orders if follow(problem, order) not in familiar)
    alone = [order for order in orders if follow(problem, by_size, order) not in familiar]
    joint = [order for order in alone if follow(problem, entities, order) not in familiar]
    chosen: dict[str, tuple[Order | None, Order | None, int]] = {
        "specified_entity_order": (entities, None, follow(problem, entities)),
        "specified_value_order": (None, alone[0], follow(problem, by_size, alone[0])),
    }
    if joint:
        chosen["specified_order"] = (entities, joint[0], follow(problem, entities, joint[0]))
    return chosen


@cache
def random_orders(name: str, draw: int) -> tuple[Order, Order]:
    """The entity order and the value order that one request of ``random_order`` instructs.

    ``name`` is the hashed name of the problem. All models get the same orders.
    """

    def pick(kind: str) -> Order:
        orders = sorted(PERMUTATIONS, key=lambda order: stable_digest((name, kind, draw, order), ORDER_NAMESPACE))
        return orders[int(stable_digest((name, f"{kind}-index", draw), ORDER_NAMESPACE), 16) % len(orders)]

    return pick(RANDOM_ENTITY_ORDER), pick(RANDOM_VALUE_ORDER)
