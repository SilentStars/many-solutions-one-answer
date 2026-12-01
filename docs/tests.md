# The tests of the paper

The paper reports 282 tests. 270 of them were planned before the answers were generated, and 17 of these use a
criterion for the validity that we relaxed afterwards (see *Validity* below). The other 12 are post hoc: they compare
the defaults of the six pairs among the four earlier models, on Symbolic and on ZebraLogic.

Every test turns the outcomes of a run into values, in most cases one per problem, and asks whether their mean meets a
criterion (`searchorder/stats.py`). `results/tests.csv` has the settings and the result of every test,
`results/values/` the values. The code that computes the values is in

* `searchorder/<task>/tests.py` for the core conditions,
* `searchorder/followups/tests.py` for the follow-up experiments of the appendix,
* `searchorder/comparisons.py` for all tests that compare two models.

## Reading the tables below

*Value.* "Prediction" means the solution that an ordered search reaches first. On Symbolic, this is the primary search
of the model, which is static MRV (minimum remaining values) for all of them: it fills the entity with the fewest
candidates first. If several have equally few, it takes the one whose facts are listed first for Qwen3-1.7B, and the
first name for the other models (`primary_procedure` in `configs/models.yaml`). On ZebraLogic, the prediction comes
from the search that fills one house after the other. "Share" means share of all requests; "breadth" and "modal share"
refer to the valid answers.

A few tests have several values per problem. Those on held-out problems have one for each presentation in which the
two predictions differ, 149 or 154 for the 48 problems. `another_solution` has one for each further answer, about
1,000 on Symbolic and 400 on ZebraLogic. The bootstrap resamples whole problems, or groups of related problems (the
column `cluster`), and so keeps such values together.

*Criterion.* What has to hold for the mean, in percentage points. The tests for "≠ 0" are two-sided. A bound such as
"> -10" is a margin of non-inferiority, and "within ±5" asks for equivalence.

*Components.* Most tests have the single component `value`. *Joint* tests have two, `breadth` and `validity`.
`cued_success_by_rank` has one for each number of solutions B, and `history` has four: the effect of an earlier answer
with the default, and with another solution, on two outcomes. A test passes only if all its components do.

*Validity.* A joint test asks that validity does not fall by more than a margin. For the four earlier models, the
analysis plans had asked for equivalence in 17 of these tests: `randomised`, `randomised_renamed` and `random_order`
on Symbolic and ZebraLogic. Such a test also fails if validity rises by more than the margin. We dropped this upper
bound after the results were known. Because of this, three tests pass that would otherwise not:
`symbolic.random_order` and `symbolic.randomised_renamed` of OLMo, and `zebra.random_order` of Qwen3-1.7B. The other
14 decide in the same way with both criteria.

## Holm's correction

It runs within a family: all tests of one study for one model, including those that the paper does not report
(`results/other_tests.csv`, see "Tests that were run more than once" in `docs/reproducibility.md`). There are 67
families with 1 to 12 tests. Only `shared_defaults` and the training stages have families without a model of their
own: the nine planned or the six post hoc pairs of models on each task, and the eight and two tests on the stages.

`family_size` counts three planned tests that have no result. One is `zebra.randomised_vs_temperature` of gpt-oss-20b,
because no higher temperature keeps its validity on ZebraLogic. The other two compare gpt-oss-120b with both baselines
on Symbolic: the plan took the unmodified prompt and randomised presentation from an earlier study in which this model
did not take part. Its requests for the baselines were run, and `build --design baselines` writes them.

## New outcomes

`python -m searchorder analyse` runs every test that the given outcomes allow: at least one problem needs all the
conditions that a test compares. The baselines, `components`, `answer_only` and `same_prompt` are compared with the
core conditions of the same model, so pass both files of outcomes, and for a comparison of two models those of both.

On Symbolic, the tests use the first 32 requests for each problem and condition, and the first 8 for each cued
solution. They leave out problems with fewer, unless the whole condition has fewer. There are two exceptions:
`temperature_validity` compares 24 requests for OLMo and gpt-oss-20b, because the paper has no more at the higher
temperature, and `cued_success_by_rank` uses all cued requests. The core tests of the other tasks use all requests.
The defaults of two models are compared on the problems for which both have at least 8 valid answers.

Breadth and modal share depend on the number of requests. `analyse` prints a note if a condition has fewer than 32 per
problem, or if a test rests on fewer than 15 clusters. A small run shows that the code works and what the answers look
like, but its numbers cannot be compared with those of the paper.

Tests of a family that the outcomes do not allow enter Holm's correction with their published p-values. If the paper
does not report a test for a model, the settings are those of another model, and missing tests only count towards the
size of the family.

## Symbolic (Tables A2 and A3)

| Test | Row of the table | Value of one problem | Criterion |
|---|---|---|---|
| `concentration` | Concentration | modal share minus its expectation under uniform sampling | > 0 |
| `shared_defaults` | Shared defaults | agreement of two models' defaults minus agreement after uniform relabelling | > 0 |
| `shared_defaults_at_scale` | Shared defaults at scale | agreement of gpt-oss-120b with gpt-oss-20b | > agreement with its defaults on other problems |
| `cued_success_by_rank` | Cued success by rank | slope of cued success over the name-order rank of the target | within ±5 for each B |
| `cued_success` | Cued success | cued success of the other solutions minus that of the default | > -10 |
| `history` | History | effect of an earlier answer on its own free share, and on cued success of the others | > 0; within ±5 |
| `heldout_prediction` | Held-out prediction | share of the prediction minus share of the name-order prediction (where they differ) | > 0 |
| `own_procedure_at_scale` | Own procedure at scale | share of gpt-oss-120b on its prediction minus that of gpt-oss-20b on its own | > 0 |
| `restated_facts`, `disjunctive_fact` | Candidates or mentions | share of the candidate-count prediction minus share of the mention-count prediction | ≠ 0 |
| `reversed_orders` | Reversed orders | movement to the new prediction when both orders are reversed | > 0 |
| `declaration_order`, `listing_order` | Order factorial | effect of either order on the share of the prediction | > 0; ≠ 0 |
| `specified_order` | Specified order | share of the instructed solution minus its share without the instruction | > 0 |
| `specified_entity_order`, `specified_value_order` | Specified order (each order alone) | the same | > 0 |
| `randomised`, `randomised_renamed`, `random_order` | Randomised presentation; with renamed entities; Random search order | joint, change against the unmodified prompt | breadth > 0, validity > -3 |
| `renaming_gain` | Renaming adds breadth | breadth with renamed entities minus without | > 0 |
| `randomised_vs_random_choice` | Against random choice | breadth under randomised presentation minus under the random-choice instruction | > 0 |
| `randomised_vs_verbalized` | Against Verbalized Sampling | breadth under randomised presentation minus under the baseline | ≠ 0 |
| `randomised_vs_temperature` | Against the validity-preserving temperature | the same. The baseline is the one of the four settings in `baselines` that adds most breadth, among those that keep the validity | > 0 |
| `labels_alone` | Value labels alone | joint, change against the unmodified prompt | breadth > 0, validity > -3 |
| `names_or_fact_order` | Entity names or fact order | breadth with another order of the facts minus breadth with other entity names, where our forecasts for the two differ by at least 2 points | > 0 for Qwen3-1.7B, < 0 for OLMo and gpt-oss-20b, as their tie rules predict |
| `temperature_validity` | Temperature +0.5 | change of validity | < 0 |
| `answer_only_validity`, `answer_only_heldout` | Answer-only | validity with reasoning minus validity without; the same difference for the lead of the prediction over the name-order prediction among the valid answers. Both use the main problems, unmodified and relabelled | > 0 |
| `reduced_reasoning_concentration`, `reduced_reasoning_heldout` | Reduced reasoning | as `concentration` and `heldout_prediction`, with the prediction of static MRV with ties by name for all models | > 0 |
| `recommended_decoding_*` | Recommended decoding (OLMo) | as `concentration`, `heldout_prediction` and `randomised` | the same |
| `another_solution` | Another solution | share of further answers that are the next solution of the search minus a uniform choice | > 0 |

## ZebraLogic (Tables A2 and A3)

`concentration`, `shared_defaults`, `cued_success`, `specified_order`, `randomised`, `random_order`,
`randomised_vs_random_choice`, `randomised_vs_verbalized`, `randomised_vs_temperature`,
`recommended_decoding_randomised` and `another_solution` are defined as above. The margin for the validity is 5 points
here. `reversed_value_order` is the movement to the new prediction when the values of every attribute are listed in
reverse (> 0).

## Public benchmarks (Table A8)

`concentration`, `cued_success`, `randomised` and `random_order` are defined as above, again with a margin of 5 points
for the validity. In the joint tests on these tasks, only the p-value of the breadth enters Holm's correction, and the
validity has to pass its own test as well.

On trip planning, a pilot with 128 requests decided which models were tested. Two readers had to agree on at least 99%
of the responses that either of them read, at least 30% had to be valid, and at most 10% could be truncated after the
second attempt. Qwen3-1.7B (0.8% valid) and OLMo (3.9% valid) did not pass, nor did Gemma (12.5% truncated).

| Test | Value of one problem | Criterion |
|---|---|---|
| `calendar.earliest_time` | share of the earliest feasible time minus 1/B | > 0 |
| `calendar.random_order_vs_random_choice`, `trip.random_order_vs_random_choice` | breadth under random search order minus under the random-choice instruction | > 0 |
| `calendar.stated_order` | share of the first feasible time in the stated order minus its share without the instruction | > 0 |
| `colouring.static_mrv_vs_degree` | share of the static-MRV prediction minus share of the degree-first prediction | ≠ 0 |
| `trip.fewest_positions` | share of the prediction of "fewest positions first", a rule in the style of MRV, minus 1/B | > 0 |
| `trip.pair_order` | share of the published itinerary with the benchmark's order of each flight pair minus with a random order | > 0 |
| `trip.stated_order` | share of the itinerary that the stated order of cities reaches first minus its share without the instruction | > 0 |

## Training stages of Olmo 3 7B Think (Appendix E.3)

`stages.modal_share`, `stages.cued_validity`, `stages.ordered_search` and `stages.label_following` compare two
consecutive stages (DPO minus SFT, RLVR minus DPO); the names ending in `_same_prompt` do so with the same system
message for both. The criterion is always "≠ 0".

| Test | Value of one problem |
|---|---|
| `modal_share` | modal share on the unmodified prompt |
| `ordered_search` | share of the static-MRV prediction minus share of the name-order prediction (where they differ) |
| `cued_validity` | cued success among the answers that state a complete assignment |
| `label_following` | how far the answers move with the names of the values: the gain of the new name-order prediction after relabelling, divided by the share that the old one could lose. Both are summed over the problems first |
