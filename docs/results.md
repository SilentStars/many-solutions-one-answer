# Published results

All numbers are proportions unless a file says otherwise; the paper prints percent and percentage points. Models and
conditions have the names of `configs/models.yaml` and `prompts/README.md`.

## `tests.csv`: every test

One row per test, component and model. `docs/tests.md` explains the tests.

| Columns | Meaning |
|---|---|
| `test`, `component`, `model` | `value`, or `breadth` and `validity` for joint tests; pairs of models are written `a\|b` |
| `alternative`, `margin`, `level` | what the test asks, its margin, and the level of the interval |
| `method`, `generator`, `cluster_order`, `seed`, `null_seed` | details of the resampling, which differ between the studies (see `searchorder/stats.py`) |
| `estimate`, `low`, `high`, `p` | published estimate, interval and p-value of the component. Agreement tested by permutation has no interval. The validity in the joint tests on trip planning has no p-value: it passes if `low` is above minus the margin |
| `family`, `family_size`, `test_p`, `holm_p`, `passes` | correction for multiple tests and decision |
| `joint` | how a test with several components is decided: by the largest of their p-values (`largest-p`), or by the breadth alone if the validity passes its own test (`validity-condition`) |
| `values` | `per problem` if `values/` has the data behind the row, otherwise `none` |
| `reproduced` | `exact` if they give the published numbers to at least nine decimals, otherwise `approximate` |

`method` is `percentile`, `sign-flip` or `uniform` for a mean over problems (`cluster_bootstrap`). `cluster_order` is
the order in which the clusters are numbered before the resampling: alphabetical (`name`) or as in the file with the
values (`file`). With `file, by solutions`, problems with two and with four solutions are resampled separately. Two
tests need more than one value per problem: `permutation` compares the agreement of two lists of defaults with that
after shuffling one of them (`permuted_agreement`), and `ratio` compares two ratios of sums over problems
(`ratio_difference`).

`other_tests.csv` lists the 54 tests that belong to the same families but that the paper does not report, and the
reason. 48 of them are other runs of a test that it does report. `test_p`, `holm_p` and `passes` are as in
`tests.csv`, with the criteria and, on ZebraLogic, the reader of the time. `docs/reproducibility.md` discusses the
runs that decide differently.

## `values/`: the value of every problem

One file per task, `followups.csv` for the further designs of the appendix (the tests of `searchorder/followups/`),
and `stages.csv` for the training stages.

`value` is what the test averages, `cluster` the unit that the bootstrap resamples. `records` is 1, or larger if only
the mean over several problems of a cluster is known. `presentation` names the presentation of a held-out problem.
`valid` and `solutions` are the numbers of valid answers and of solutions, which the expected modal share depends on.

`basis` says where the value comes from. `recorded` values were stored by the original analysis. `recovered` values
were not stored themselves: the analysis kept other numbers that determine them, in most cases the 2,000 means of the
bootstrap, each of which is a known weighted sum of the values. We solved for the values and checked that they give
the stored numbers.

## `counts/<task>.csv`: how often each solution was given

One row per model, condition, problem and `unit` (the cued solution, or the presentation of a held-out problem).
`counts` has the number of valid answers for each solution, in the order of the solution list; `requests` and `valid`
are the totals. These are the answer counts that the stored analyses contain:

| Task | Models | Conditions |
|---|---|---|
| `symbolic` | the three main models | free generation: unmodified, the other fixed presentations, randomised (with and without renamed entities), random choice, temperature +0.25, enumerate then choose |
| `symbolic` | Qwen3-30B-A3B, Gemma | all |
| `zebra` | Qwen3-30B-A3B, Gemma | all but cued |
| `zebra` | the four earlier models | cued |
| `colouring` | all six models | all |
| `trip` | Qwen3-30B-A3B | all |

For the other fixed presentations of Qwen3-1.7B on `symbolic`, `requests` is empty: up to 48 requests were sent, and
the number per problem was not kept.

## `figures/`, `tables/`

The numbers behind each figure and numeric table, together with the drawn figures and the table bodies. The scripts in
`scripts/` describe the files that they read.

## `checks/`: the mixture of procedures, and post hoc and exploratory analyses of the appendix

Each script in `scripts/checks/` reads the data in the second column and writes, or for `heldout_modal_check.py`
prints, the results in the third.

| Question | Data | Results |
|---|---|---|
| Which searches explain the answers to Symbolic, with which weights, and how much breadth do they forecast? | `mixture_unmodified_counts.csv`, `../counts/symbolic.csv` | `mixture_fit.csv`, `mixture_forecasts.csv` |
| Do the predictions name the most frequent answer? | `heldout_counts_as_generated.csv` | `heldout_modal_check.csv` |
| Where do answers beyond the first rank fall? | `enumeration_rank_counts.csv` | `enumeration_rank_shares.csv` |
| How much longer are responses with an instructed order? | `zebra_output_tokens.csv` | `zebra_output_length.csv` |
| Does the reasoning get longer with the dead ends of a search? | `reasoning_tokens.csv` | `reasoning_length.csv` |
| After how much of its reasoning has a model settled on its answer? | `commitment_by_cut.csv`, `first_trials.csv` | `reasoning_commitment.csv` |
| Do models prefer the solution of the public ZebraLogic puzzle? | `source_solution_counts.csv` | `source_solution.csv` |

`zebra_original_runs.csv` belongs to Appendix F. It has the tests of the first ZebraLogic runs of the three main
models, for the answers as read by the reader of that time (`first`) and by that of the paper (`final`), with the
planned two-sided criterion for the validity. Some cells are empty, because the original analysis did not keep the
number.
