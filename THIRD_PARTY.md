# Sources and licences

Four of the five tasks are derived from three public benchmarks. The Symbolic problems are our own.

| Folder | Source | Terms of the source | What we changed |
|---|---|---|---|
| `data/zebra/` | ZebraLogicBench, configuration `grid_mode`, test split (Lin et al., 2025), <https://huggingface.co/datasets/allenai/ZebraLogicBench>, revision `2f94a44` | The dataset card declares no licence. The evaluation code (ZeroEval) is under Apache 2.0. | Removed clues from 48 puzzles so that two to four arrangements remain; added one cue per arrangement. We do not list the arrangements, so that answers to the test puzzles do not appear in plain text; the code computes them. |
| `data/calendar/`, `data/trip/` | NATURAL PLAN (Zheng et al., 2024), <https://github.com/google-deepmind/natural-plan> | Software under Apache 2.0, all other materials under CC BY 4.0. | Calendar: removed the request for the earliest time. Trip: removed one event. Added the complete solution sets. |
| `data/colouring/` | NPHardEval (Fan et al., 2024), <https://github.com/casmlab/NPHardEval> | Code under Apache 2.0, stated to be for research use only; no separate licence for the data. | Set the number of colours to the chromatic number of each graph and fixed the colours of some vertices, so that two to five colourings remain; added the complete solution sets. |

The system prompt of Verbalized Sampling (`SYSTEM_PROMPT` in `searchorder/followups/variants.py`) is the standard
prompt of that method (Zhang et al., 2026), <https://github.com/CHATS-lab/verbalized-sampling>, under Apache 2.0. We
added its last sentence, which is about the format of the answer.

The derived problems are released under the terms of their sources. If you use them, please cite the original work.

The models are not part of this package. `configs/models.yaml` names the pinned revisions on Hugging Face; all weights
are released under Apache 2.0.

Dependencies: NumPy (BSD), PyYAML (MIT), and optionally Matplotlib (PSF-based), pytest (MIT) and vLLM (Apache 2.0).
