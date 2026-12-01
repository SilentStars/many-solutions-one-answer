# What can be reproduced, and how we checked it

## Without a GPU

| Result | From | How close |
|---|---|---|
| 317 of the 343 components of the 282 tests | values per problem (`results/values/`) | estimate, interval and p-value to at least nine decimals |
| 2 further components | values per problem, rounded in the source | to 0.1 percentage points |
| all 282 Holm-corrected p-values and decisions | the p-values of each family | exact |
| the tests of all six models on graph colouring, of Qwen3-30B-A3B on trip planning, and of Qwen3-30B-A3B and Gemma on Symbolic and ZebraLogic (free generation); also the shared defaults of ten pairs of models on Symbolic and of one on ZebraLogic | answer counts (`results/counts/`), by way of the prompts, predictions and test definitions in this package | exact |
| Figures 1 to 4 and A1 to A4, Tables A4 to A8 | `results/figures/`, `results/tables/`, `results/checks/` | the same pixels with Matplotlib 3.6.3 and the font Liberation Sans, otherwise slightly different spacing; the table bodies are identical |
| the weights of the mixture of procedures, its likelihood and that of the noisy search, and the forecasts of breadth on Symbolic | answer counts (`results/counts/`, `results/checks/`) | identical to at least six decimals |
| the post hoc and exploratory analyses of the appendix | `results/checks/` | identical to at least six decimals, apart from the extended mixture (see below) |
| the 120 Symbolic problems, including cues and presentations | nothing but the generator | identical |
| the derived ZebraLogic, calendar, colouring and trip problems | the public benchmarks | identical |

`python -m pytest` and `python -m searchorder tests` run these comparisons, except for the last row, which needs the
benchmark files. The scripts for the figures, tables and analyses are in `scripts/`.

## The code compared with the original

This package is a rewrite. The original code grew over many separate experiments, and we have replaced it by one
implementation per task that uses the terms of the paper. Before release, we ran both on the same inputs and compared
the results. The numbers say how many we compared. All were identical, apart from what the next section lists.

| Part | Problems, cues and predictions | Prompts | Texts given to the readers | Values of the tests |
|---|---|---|---:|---|
| Symbolic | 120 problems, 288 cues, 18,432 predictions | 213,968 | 382,800 | 22,524, and 59,249 stored numbers |
| ZebraLogic | 160 puzzles, 48 of them selected, 136 cues, 105,216 predictions | 82,432 | 56,308 | 26,462, and 3,406 stored numbers |
| Calendar scheduling | 1,000 instances, 88 of them selected | 81,264 | 283,543 | 192,859, and 1,290 stored numbers |
| Graph colouring | 100 graphs, 56 of them selected | 26,352 | 301,558 | 44,500, and 3,037 stored numbers |
| Trip planning | 1,600 instances, 56 of them selected | 63,264 | 110,115 | 16,541, and 467 stored numbers |
| Follow-up experiments | 42 further problems, 970,752 predictions | 209,310 | 163,604 | 12,544, and 2,891 stored numbers |
| Comparisons of two models | | | | 3,410, and 1,920 stored numbers |
| Mixture of procedures, noisy search | 39,520 ranks | | | all stored weights, likelihoods and forecasts |

*Prompts* are those of all models with every draw. For ZebraLogic they are those of the four earlier models in both
wordings (see below), because the two newer ones got the same prompts. *Values* were computed on synthetic outcomes,
because the original responses are not in the repository from which we made this package. For the same reason, the
readers were compared on answers that we wrote in many correct and incorrect forms, on the examples of the original
unit tests, and on 300 responses to ZebraLogic problems that we had read by hand. *Stored numbers* are results that
the original analyses kept, such as the values per problem behind a published test.

The design `commitment` continues responses within their reasoning. We compared 41,472 of its requests on synthetic
responses, and with a tokenizer that we trained for the purpose, because we had neither the responses nor the
tokenizers of the models at hand. Both versions chose the same responses, cut them at the same places and read the
same answers.

The golden tests in `tests/` keep hashes of the original prompts, so that `python -m pytest` still notices any change.

## Known differences and gaps

### What is missing

**Values that are missing.** 24 of the 343 components have only their published result, because the values per problem
were not kept in the repository: `calendar.earliest_time`, `calendar.stated_order` and `calendar.cued_success` of the
four earlier models, `zebra.reversed_value_order` of the same models, `symbolic.temperature_validity` of Qwen3-1.7B,
`symbolic.shared_defaults_at_scale`, `stages.label_following` and `symbolic.history`. The code of all these tests is
here and runs on new responses.

**Recovered values.** About a quarter of the values in `results/values/` were not stored by the original analysis. We
computed them from numbers that determine them (`docs/results.md`), and marked them.

**Commitment.** For the experiment that continues cut responses, only the mean and the median over the 12 problems at
each cut were kept, and the numbers of agreeing continuations around the first trial.
`scripts/checks/reasoning_commitment.py` starts from these. The original runs cut the saved tokens of a response. The
package has the text and tokenises it again.

**Answers to the held-out problems.** We have the value of each held-out problem for the test, and the answer counts
of the three main models for one of its four presentations. The likelihood of the mixture and of the noisy search on
these problems (Appendices D and E.6) needs all of them.

**Audits of the readers.** Table A9 compares readings with the responses themselves, which are not part of this
package.

**Response lengths** were not recorded for Qwen3-30B-A3B and Gemma, so the comparison of output lengths covers the
four earlier models.

### Which run a number comes from

**Tests that were run more than once.** `results/other_tests.csv` lists the 54 tests that share a Holm family with a
test of the paper but that the paper does not report. Six belong to an exploratory study of single tokens. For each of
the other 48, the paper reports another run of the same test. 35 of them decide as the reported run does. These 13 do
not pass, while the reported run does:

| Test | Model | Run that is not reported | Reported run | Why the decision differs |
|---|---|---|---|---|
| `zebra.reversed_value_order` | the three main models | 0.1, -0.7, 0.6 | 43.9, 29.6, 33.5 | the first run was invalid (see below) |
| `zebra.specified_order` | the three main models | -10.0, -4.4, 0.9 | 26.6, 37.5, 53.9 | the reader for Qwen3-1.7B, probably the wording for the other two |
| `zebra.random_order` | the three main models | -0.9, 22.5, 25.7, but the validity changes by [-76, -63], [-34, -26] and [1, 9] | 11.0, 20.0, 23.7 | the reader; for gpt-oss-20b, the criterion of the paper for the validity would have been enough |
| `zebra.randomised` | gpt-oss-20b | 17.3, validity -2.6 [-5.1, -0.1] | 16.0, validity -0.1 [-1.0, 0.9] | the reader |
| `zebra.randomised_vs_random_choice` | OLMo | 5.4 [-1.4, 12.5] | 7.9 [2.2, 13.7] | probably only the sample |
| `symbolic.randomised_renamed` | OLMo | 41.0, validity 1.8 [0.6, 3.2] | 41.3, validity 2.4 [1.2, 3.8] | the criterion for the validity: the planned one also asked that it does not rise by 3 points |
| `symbolic.renaming_gain` | gpt-oss-20b | 1.9 [-0.8, 4.5] | 2.3 [0.2, 4.4] | 45 and 72 problems |

The numbers are estimates in percentage points, with the 95% interval, or the 90% interval for the validity.

**Two runs of the interventions on Symbolic.** The first run covered 60 of the 72 problems for OLMo and 45 for
gpt-oss-20b. A second run added the rest. The tests `randomised` and `randomised_renamed` of these two models were
decided on the first run, and Figure 4 shows its estimates. The follow-up tests `labels_alone`, `names_or_fact_order`,
`randomised_vs_verbalized` and `randomised_vs_temperature` cover the problems of the first run as well, and the first
two of them one more for OLMo. `renaming_gain`, `randomised_vs_random_choice` and Table A7 use all 72 problems.
`temperature_validity` uses 61 problems for OLMo and 45 for gpt-oss-20b, because the condition with the higher
temperature was never completed. `results/values/` has the values behind each decision, and `results/counts/` has the
counts of the completed run. With them, `python -m searchorder counts symbolic` gives a breadth gain of 37.8 instead
of 37.4 percentage points (OLMo) and 28.1 instead of 30.4 (gpt-oss-20b) under randomised presentation, and 41.0
instead of 41.3 and 30.4 instead of 32.3 with renamed entities. With the criteria of the paper, all decisions are the
same.

**Two runs on ZebraLogic.** The four earlier models were run twice on this task. In the first runs, the prompts of the
two conditions with an instructed order said "from House 3." instead of "from House 1 to House 3.". The paper reports
the second runs, except for the cued success by rank (Figure 2C) and the comparison with higher temperature (Figure
4B) of the three main models, and the share of answers that give the solution of the public puzzle
(`scripts/checks/source_solution.py`). The prompts of all other conditions are the same in both runs, and
`zebra.build_requests(..., original_wording=True)` gives those of the first.

The reader of the first runs rejected many answers because of their layout or spelling. We have therefore read them
again with the reader of the paper (`results/checks/zebra_original_runs.csv`). Three of the tests in the table above
then still do not pass: `specified_order` of OLMo (5.3 [-1.2, 11.4]) and of gpt-oss-20b (0.7 [-5.8, 7.1]), and
`randomised_vs_random_choice` of OLMo (5.8 [-1.2, 12.8]). The corrected p-value of the last one is 0.094, or 0.047 if
the validity in the other tests of its family has the criterion of the paper.

**An invalid run on ZebraLogic.** Before these two runs, the very first study (the family `symbolic-first-run`) had a
mistake in its ZebraLogic prompts: they still showed the clues that we had removed to give the puzzles several
solutions. The paper does not use these answers. The two tests on them, `concentration` and `reversed_value_order`,
count in Holm's correction, because the plan contained them.

**One sample of the unmodified prompt.** The original studies sampled the unmodified prompt more than once, and
compared every intervention with the sample of its own study. The package requests it once for each model.
`results/counts/` has the sample of the interventions. The mixture of procedures was fitted to an earlier one, which
is in `results/checks/mixture_unmodified_counts.csv`.

**Fixed presentations of Qwen3-1.7B.** In the three presentations other than the unmodified one, this model has up to
48 requests per problem, as the paper says. How many of them ran for each problem was not kept, only the valid
answers.

### How a number is defined

**Breadth of a finite sample.** We compute breadth from the observed shares, without a correction for the number of
answers. Even uniform sampling then stays below 100%: with 32 answers, its mean breadth is 97%, 92% and 87% for B = 2,
4 and 6. The conditions of a comparison have the same number of requests.

**Primary search of a model.** `configs/models.yaml` names the search behind the predictions of each model. It is the
one that, on its own, matched the largest share of the valid answers to the 72 main problems, and it was fixed before
the test on held-out problems. For the three main models, this used four presentations. For gpt-oss-120b,
Qwen3-30B-A3B and Gemma, it used the unmodified and the relabelled one. In these two, the facts are listed in the
order of the names, so static MRV with ties by name and with ties by listing order predict the same solutions. The
rule for this case, which was fixed in advance, prefers ties by name. On the held-out problems, the two differ. With
ties by listing order, the estimate of `heldout_prediction` would be 45.5 instead of 44.8 percentage points for
Qwen3-30B-A3B and 19.9 instead of 25.6 for Gemma, and both tests would pass. We do not have the counts for
gpt-oss-120b. For the same reason, the mixtures of Qwen3-30B-A3B and Gemma (Table A4) divide the weight of each such
pair of searches equally.

**Entities without facts.** In five of the 120 Symbolic problems, one entity can take every value. No fact mentions
it, so the prompt does not show its place in the listing order, but the predictions use this place. It makes a
difference only for `listing_order` and `dynamic_mrv_by_listing`. Both are part of the mixture, and neither is the
primary search of a model.

**Baseline with higher temperature.** `randomised_vs_temperature` compares randomised presentation with one of four
settings: the usual temperature plus 0.5 or 1.0 with min-p 0.1, and plus 0.25 or 0.5 with top-p 0.95. It takes the one
that adds most breadth, among those that keep the validity. On Symbolic, this is top-p with plus 0.5 for Qwen3-1.7B
and top-p with plus 0.25 for OLMo and gpt-oss-20b. On ZebraLogic, it is min-p with plus 1.0 for Qwen3-1.7B and
gpt-oss-120b, and top-p with plus 0.25 for OLMo. None of the four keeps the validity of gpt-oss-20b on ZebraLogic.

**Extended mixture on ZebraLogic.** The mixture of procedures expects more breadth than we observe under randomised
presentation. If one adds two fixed solutions to it, that of the public puzzle and an alphabetical one, it closes 0.7%
(Qwen3-1.7B), 1.7% (OLMo) and 4.0% (gpt-oss-20b) of this gap. An earlier version of the analysis used the extended
forecast of Qwen3-1.7B for all three models, which gives 0.7%, 1.3% and 1.9%.

**Ranks beyond the first.** The post hoc comparison of answers at rank 2 with a uniform choice (Appendix E.6) pools
48,421 valid answers. It leaves out 14,000 answers to relabelled problems, for which the relabelling was not undone,
and it counts 363 others that match a different solution by coincidence. Without these 363, the shares change by at
most 1.2 percentage points, and every comparison in the paper still holds. We do not know how the 14,000 would change
them, because their counts were not kept. See `scripts/checks/enumeration_rank_shares.py`.

**Estimates of Qwen3-30B-A3B and Gemma for B = 2.** The Symbolic problems with two solutions come from three
structural classes with eight problems each. For these two models, the descriptive estimates in Figure 2A and the
comparison with random choice in Figure 4 give each class the same weight as a problem with more solutions. The tests
in `results/tests.csv` weight problems equally.

**Folds of the cross-validation.** The mixture of procedures and the noisy-search model are evaluated on held-out
problems by leaving out one of the 51 structural classes at a time. For problems with two solutions these are larger
than the clusters of the bootstrap, in which each of these problems is a cluster of its own.

**Reversed value lists for gpt-oss-120b.** This test compares the first solution for the original value lists with
that for the reversed lists. For gpt-oss-120b, the published value takes the former from the search that starts with
the fewest candidates, and for all other models from the house-by-house search. The two differ in 6 of the 48 puzzles.
In one of them both lists then lead to the same solution, so the value is the mean over 47 puzzles.

**Answers of the training stages with a cue.** `stages.cued_validity` compares the answers that state a complete
assignment. Table A6 counts all requests. The two differ by two answers that could not be read. Over all requests, the
change from SFT to DPO would be -0.6 instead of -0.4 percentage points and that from DPO to RLVR 0.4 instead of 0.3.
Neither differs from zero after Holm's correction in either case.

### How an answer is read

**Reader for the trip-planning answers of gpt-oss-20b.** After the main run of this model, we changed the reader so
that it treats all Unicode spaces as spaces. This changed 48 of 10,416 readings and no decision. The published numbers
and this package use the changed reader.

**Unusual outputs.** The original scripts did not all treat an output without the usual markers around the reasoning
in the same way, nor a gpt-oss output with two final messages. The package has one rule for all studies: what follows
the last end of the reasoning is the answer, and an output without any marker is an answer as a whole.

**Cued ZebraLogic answers.** If the answer to a prompt with a cue is a solution of the problem without the cue, but
not the one that the cue leaves, the package calls it valid and records which solution it is. The original reader
called it invalid. Cued success is the same.

**Answers cut off after the final line.** Two responses of the SFT stage stated a complete answer before they were cut
off by the token limit, and the published results of this stage count them as valid. In the package, a truncated
response is invalid. The change of the modal share with the same prompt would then be 1.66 instead of 1.65 percentage
points.

### Sampling and rounding

**Seeds.** The original runs derived the seed of each request from its name at that time. The package derives seeds
from the names used here in the same way, so new runs have different seeds. The presentations and search orders that
are drawn per request are the original ones. Their random generators are seeded with the original strings, which the
code keeps next to the draws.

**Dates in prompts.** The chat template of gpt-oss writes the current date into the system message. We fixed it for
each experiment, to days between 2 and 23 November 2026. `searchorder/generation.py` has one date for all.

**P-values at ties.** In some of the synthetic comparisons, a p-value differed by up to 4 of 2,001 resamples. This
happens if a resampled mean lies exactly on the bound of the test, because the order of the additions then decides on
which side it falls. All published p-values are reproduced exactly.

## With a GPU

`searchorder/generation.py` sends the requests to vLLM with the settings of `configs/models.yaml`. A response that
hits the token allowance is sampled once more with a larger one and the same seed; if it is truncated again, it counts
as invalid. The paper's runs used vLLM 0.19.1 on one GH200 per run. Sampling in vLLM is not bitwise reproducible
across hardware and batch sizes, so expect a new run to agree with the published estimates within their intervals and
not response by response.
