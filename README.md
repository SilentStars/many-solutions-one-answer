# Many Solutions, One Answer: code and data

This package accompanies the paper *Many Solutions, One Answer: Search Order Shapes the Default Solutions of Language
Models*. The paper asks which solution a language model gives when a problem has several, and shows that the answers
concentrate on the one that an ordered search reaches first.

It contains

* all problems with their solution sets (for ZebraLogic, the code computes them), and the code that builds the
  problems;
* every prompt of every condition, the predictions of the ordered searches, and the readers that turn a response into
  a solution;
* the metrics, the statistical tests and the published results, down to the value of each problem;
* the scripts for all figures, for Tables A4 to A8, and for the post hoc and exploratory analyses of the appendix;
* the code that samples the responses (the only part that needs a GPU).

## Quick start (no GPU, a few minutes)

Python 3.11 or later. Run everything from this folder; nothing has to be installed besides the requirements. (To
import `searchorder` from elsewhere, use `pip install -e .`, because the code reads `data/`, `configs/` and `results/`
here.)

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt

python -m pytest                          # all unit tests and golden tests of the prompts
python -m searchorder tests               # recompute the 282 tests of the paper from per-problem values
python -m searchorder counts colouring    # run the tests of one task on the published answer counts
python scripts/figures/make_figures.py    # redraw Figures 1 to 4 and A1 to A4
python scripts/tables/make_tables.py      # rewrite Tables A4 to A8
```

`python -m searchorder tests` prints one row per test, component and model with the criterion, the recomputed
estimate, interval, p-value and decision, and says whether they equal the published ones. Narrow it down with
`--task`, `--model` and `--test`, for example `--test symbolic.heldout_prediction`.

To see the whole pipeline at work without a GPU, let a simulated model answer:

```bash
python -m searchorder build symbolic qwen3-30b-a3b -o runs/requests.jsonl.gz
python -m searchorder simulate runs/requests.jsonl.gz -o runs/responses.jsonl   # synthetic, not a model's output
python -m searchorder score runs/requests.jsonl.gz runs/responses.jsonl -o runs/outcomes.jsonl
python -m searchorder analyse runs/outcomes.jsonl
```

## Where to find each result of the paper

| Paper | Code | Numbers |
|---|---|---|
| Tables A2 and A3, all tests (`docs/tests.md` defines each) | `python -m searchorder tests` | `results/tests.csv`, `results/values/` |
| Figure 1, two arrangements and one default | `scripts/figures/figure1.py` | `results/figures/figure1_replies.csv` |
| Figure 2, concentration, shared defaults, recoverability | `scripts/figures/figure2.py` | `results/figures/figure2_*.csv` |
| Figure 3, tests of the ordered-search explanation | `scripts/figures/figure3.py` | `results/figures/figure3_order_effects.csv` |
| Figure 4 and Figure A4, interventions | `scripts/figures/figure4.py` | `results/figures/figure4_interventions.csv` |
| Figure A1, one problem and two searches | `scripts/figures/figureA1.py` | `results/figures/figureA1_example.json` |
| Figure A2, free and cued generation by rank | `scripts/figures/figureA2.py` | `results/figures/figure2_rank_profiles.csv` |
| Figure A3, observed and forecast breadth | `scripts/figures/figureA3.py` | `results/figures/figureA3_forecasts.csv` |
| Table A1, models and decoding | | `configs/models.yaml` |
| Table A4, the mixture of procedures; its fit compared with the noisy search; its forecasts of breadth | `scripts/checks/mixture_fit.py`, `scripts/tables/make_tables.py` | `results/checks/mixture_*.csv` |
| Tables A5 to A8 | `scripts/tables/make_tables.py` | `results/figures/figure2_shared_defaults.csv`, `results/tables/` |
| Table A9, audits of the readers | not here, because the audits need the responses | |
| Ordered searches (Section 4, Appendix D) | `searchorder/symbolic/procedures.py`, `searchorder/mixture.py`, `searchorder/noisy_search.py` | predictions are part of each request |
| Comparisons of two models, training stages | `searchorder/comparisons.py` | `results/values/` |
| Follow-up experiments of the appendix | `searchorder/followups/` | `results/values/followups.csv` |
| Post hoc and exploratory analyses of the appendix | `scripts/checks/` | `results/checks/` |

The modules `figure1.py` to `figureA3.py` only define the drawings.
`python scripts/figures/make_figures.py --only figure2` draws one of them.

`python -m searchorder levels TASK MODEL` prints modal share, breadth and validity by condition and number of
solutions, as in Table A7 and Figure 2A, for the models whose answer counts are here (`docs/results.md`).

## Organisation

```
configs/models.yaml     models, pinned revisions, decoding, token allowances
data/<task>/            problems, solutions, cues
prompts/<task>/         one example prompt per condition
searchorder/
  <task>/               problems.py, prompts.py, reader.py, tests.py; the ordered searches are in
                        procedures.py, and for calendar and trip in prompts.py
  followups/            the follow-up experiments of the appendix
  mixture.py            mixture of search procedures (EM) and its forecasts
  noisy_search.py       search that makes occasional errors
  metrics.py, stats.py  modal share, breadth, validity; cluster bootstrap and Holm correction
  generation.py         sampling with vLLM
  scoring.py            from responses to scored outcomes
  analysis.py           runs the tests
  comparisons.py        those that compare two models
results/                published numbers (docs/results.md)
scripts/                figures, tables, post hoc and exploratory analyses
tests/                  unit tests and golden tests
```

The five tasks are `symbolic` (5×5 assignment problems), `zebra` (ZebraLogic variants), `calendar` and `trip` (NATURAL
PLAN) and `colouring` (NPHardEval). Conditions carry the names of the paper: `unmodified`, `randomised`,
`specified_order`, `random_order`, `random_choice`, `cued` and so on; `prompts/README.md` lists them with an example
each. `docs/data.md` describes the data files, and how to build them again from the public benchmarks.

## Running the experiments

This needs a GPU with enough memory for the model (we used one NVIDIA GH200 per run) and vLLM 0.19.1:

```bash
pip install -r requirements.txt vllm==0.19.1
python -m searchorder build symbolic qwen3-1.7b -o runs/requests.jsonl.gz
python -m searchorder generate runs/requests.jsonl.gz -o runs/responses.jsonl  # can be interrupted and resumed
python -m searchorder score runs/requests.jsonl.gz runs/responses.jsonl -o runs/outcomes.jsonl
python -m searchorder analyse runs/outcomes.jsonl
```

`build` writes the requests of the paper for one model and task, and `--conditions`, `--problems` and `--draws` narrow
them down. For a small start, add `--problems 8 --draws 4`: this takes 8 main problems, spread over the numbers of
solutions, and 8 held-out ones, with 4 requests for each condition. The follow-up designs that are compared with the
core conditions (see below) get the same main problems. `analyse` prints a note on what so few requests cannot show.
All runs of the paper together took about 860 GPU hours. On trip planning, Qwen3-1.7B, OLMo and Gemma were not
admitted after their pilot, so `build` writes only the requests of the pilot for them.

`analyse` runs every test that the outcomes allow. For a comparison of two models, such as their shared defaults, give
it the files of both.

**Follow-up experiments.** `--design` builds one of the experiments of the appendix instead of the core conditions:
`baselines` (Verbalized Sampling, and four higher temperatures, of which the test takes the best one that keeps the
validity), `components`, `mentions`, `answer_only`, `reduced_reasoning`, `recommended_decoding`, `same_prompt`
(training stages), and three that continue earlier outputs of the model, `another_solution`, `history` and
`commitment`. The tests of `baselines`, `components`, `answer_only` and `same_prompt` compare with the core
conditions, so analyse both files together. In the last three designs, each round of requests depends on the outputs
so far:

```bash
for round in 1 2 3 4; do
  python -m searchorder build symbolic olmo-3.1-32b --design another_solution --earlier runs/more.jsonl -o runs/turns.jsonl
  python -m searchorder generate runs/turns.jsonl -o runs/more.jsonl
done
python -m searchorder score runs/turns.jsonl runs/more.jsonl -o runs/more_outcomes.jsonl
python -m searchorder analyse runs/outcomes.jsonl runs/more_outcomes.jsonl
```

`commitment` takes two rounds. It cuts responses within their reasoning, for which it loads the tokenizer of the model
from Hugging Face with `transformers` (a dependency of vLLM). It belongs to no test;
`python scripts/checks/reasoning_commitment.py runs/more_outcomes.jsonl` summarises its outcomes.

## What to know before comparing numbers

* **Raw responses are not included.** The package has the problem-level values behind each test, and answer counts by
  problem and condition where we could export them. `docs/results.md` says exactly what is there.
* **New runs will not match response by response.** Each request has its own seed, derived from its name. The original
  runs used other names and so other seeds, and sampling also depends on the hardware and the batch.
* **Some tests were run more than once.** `docs/reproducibility.md` lists the runs that the paper does not report and
  that decide differently, and says why.
* **The code is a cleaned-up version** of the code that produced the results. `docs/reproducibility.md` describes how
  we compared the two, and lists the few places where published numbers cannot be recomputed or need an explanation.

## Licence

The code is released under the MIT licence (`LICENSE`). The problems derived from public benchmarks remain under the
terms of their sources; see `THIRD_PARTY.md`.
