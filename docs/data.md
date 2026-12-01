# Data files

One line of JSON per problem in `data/<task>/problems.jsonl`. In code, `load_problems()` of each task package returns
the same content as objects. Everywhere, a solution is referred to by its position in the problem's list of solutions,
starting at 0.

| Task | Problems | Solutions per problem | Origin |
|---|---|---|---|
| `symbolic` | 72 (`main`) and 48 (`heldout`) | 2, 4 or 6; held-out 4 or 6 | our own |
| `zebra` | 48 | 2, 3 or 4 | ZebraLogicBench with clues removed |
| `calendar` | 72 (`main`) and 16 (`pilot`) | 2 to 6 | NATURAL PLAN without the request for the earliest time |
| `colouring` | 48 (`main`) and 8 (`pilot`) | 2 to 5 | NPHardEval graphs with some colours fixed |
| `trip` | 48 (`main`) and 8 (`pilot`) | 2 to 6 | NATURAL PLAN with one event removed |

`symbolic/mentions.jsonl` has 42 further problems for a follow-up experiment that separates two search rules: fewest
candidates first, and most mentions in the facts first. They have 3, 5 or 6 solutions.
`searchorder/followups/mentions.py` writes their facts in the ways that the experiment compares, and
`python -m searchorder.followups.mentions` selects the problems again and rewrites the file.

## Building the files again

`rebuild` derives the problems from their source and compares the result with the shipped file. The benchmarks are not
part of this package; `THIRD_PARTY.md` says where they are.

```bash
python -m searchorder rebuild symbolic -o runs/symbolic.jsonl     # from nothing
python -m searchorder rebuild calendar natural-plan/data/calendar_scheduling.json -o runs/calendar.jsonl
python -m searchorder rebuild trip natural-plan/data/trip_planning.json -o runs/trip.jsonl
python -m searchorder rebuild colouring NPHardEval/Data_V0/GCP -o runs/colouring.jsonl
python -m searchorder rebuild zebra PATH/OF/THE/TEST/SPLIT.parquet -o runs/zebra.jsonl
```

The ZebraLogic puzzles come from the `grid_mode` test split of the dataset, as a Parquet file (needs `pyarrow`) or as
JSON lines. The files with model answers in the ZeroEval repository (`result_dirs/zebra-grid/`) hold the same puzzles
and work too.

## Fields

**symbolic.** `excluded`: for each entity E1 to E5 the values V1 to V5 that it cannot take. `question`: the entity
that the prompt asks about. `solutions`: the values of E1 to E5. `cues`: for each solution, the additional fact that
leaves only this one. `structural_class`: problems of the same class are equal up to renaming of entities and values.
The 24 problems with two solutions come from only three classes, and 28 of the 48 held-out problems share their class
with a main problem. `cluster`: the unit that the bootstrap resamples. This is the class for problems with four or six
solutions, and the problem itself for those with two. The comparison of two models' defaults and a few descriptive
estimates (`docs/reproducibility.md`) resample the class there, too. `presentations`: how a fixed presentation renames
the values (`values_shown_as`) and in which order it lists the entities (`listing`).

**zebra.** `attributes`: the values of each attribute, in the order of the prompt. `clues`: the clues that were kept.
`removed`: the numbers of the removed clues in the source puzzle. `cues`: for each solution, an additional clue that
leaves only this one. The solutions themselves are not listed, so that answers to the test puzzles of the benchmark do
not appear in plain text; `Problem.solutions` computes them in a fraction of a second. One analysis needs the solution
of the source puzzle, and its file gives the position of this solution (`results/checks/source_solution_counts.csv`).
`vocabulary.jsonl` lists how clues and answers refer to each value.

**calendar.** `busy` and `preferences`: when each person is not available. `duration`: length of the meeting in
minutes. `solutions`: all feasible times in chronological order. `prompt`: the benchmark's text without the request
for the earliest time.

**colouring.** `edges`, `colours`, and `precoloured` vertices. We searched for these in a fixed order and preferred
sets on which static MRV and degree-first search reach different solutions, because one test compares the two.
`solutions`: the colours of vertices 1, 2, … as one string. `cues`: for each solution, one more fixed vertex that
leaves only this one.

**trip.** `constraints`: the benchmark's sentences without the removed one (`removed_event`). `stays`: days per city.
`flights`: "X and Y" can be flown in both directions, "from X to Y" in one. `events`: when one has to be in a city.
`solutions`: all valid orders of the cities. `reference`: the itinerary that the benchmark publishes.
