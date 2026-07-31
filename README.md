# CLG Pair Quality: Does Caption Quality Explain DriveMind's Edge Over VLM-RL?

Investigates whether LLM-generated Contrasting Language-Goal (CLG) reward
captions — not just the presence of an LLM in the loop — explain why
DriveMind (2026, dynamic per-episode CLG generation) outperforms VLM-RL
(2025, fixed generic reward captions) on CARLA driving benchmarks
(0.93 → 0.97 success rate).

**Who this is for:** anyone continuing this pilot, reviewing it for BlueDot,
or trying to reproduce the numbers. **Why read it:** the pipeline has a few
non-obvious moving parts (a local LLM, a fixed CLIP checkpoint, a specific
JSON schema between stages) and the current results complicate the original
hypothesis in ways worth knowing before you rerun anything.

---

## Status

Pilot complete: 9 scenarios × 5 frames × 5 LLM paraphrase runs = 225 scored
generated-pair evaluations, plus 45 baseline evaluations. See
`CLG_Pair_Quality_Action_Plan.docx` for the full prioritized next-steps list.

| Metric | Value |
|---|---|
| Generated-pair accuracy (avg. of 5 paraphrase runs) | 46.2% |
| VLM-RL baseline accuracy (fixed pair) | 40.0% |
| Best / worst single paraphrase run | 53.3% / 37.8% |
| Correlation: caption text distance vs. reward margin | r = −0.19 |
| Scenarios that flip predicted safe/unsafe sign across 5 paraphrases | 7 of 9 |

**Headline caveat:** the collision-vs-procedural taxonomy this pilot was
built to test does not currently predict its own results (see Action Plan,
"Where Things Stand"). Treat all numbers above as pilot-stage, not
confirmed findings.

---

## Repository Structure

```
llm-clg-eval/
├── src/
│   ├── data_processing.py   # yt-dlp download + OpenCV frame extraction
│   ├── test.py               # CLG generation (Ollama) + CLIP evaluation
│   └── visualization.py      # charts + executive summary table (real data)
├── data/
│   ├── videos/                # raw downloaded YouTube dashcam segments (.mp4)
│   ├── images/<scenario>/     # extracted frames, 1/sec, 5 per scenario
│   └── scenarios.json         # 9 scenarios × 5 frames, human-labeled ground truth
└── outputs/
    ├── clg_pairs_0.json … clg_pairs_4.json   # 5 independent paraphrase runs
    ├── output.json                            # scored results (one row per scenario × version)
    ├── executive_summary.csv                  # per-scenario stats (mean, SD, accuracy%, r)
    ├── reward_margin_by_scenario.png          # baseline vs. generated, by scenario
    ├── separation_plot.png                    # text separation vs. reward margin, 18 pts
    └── stability_by_scenario.png              # paraphrase stability with ambiguity band
```

---

## Pipeline

```
YouTube dashcam videos
        │  (yt-dlp)
        ▼
data/videos/*.mp4
        │  (OpenCV, 1 fps, 5s clips)
        ▼
data/images/<scenario>/frame_NNNNNN_tX.XXs.jpg  ──┐
                                                    │
scenarios.json (ground truth, hand-labeled)  ──────┤
                                                    ▼
                              test.py: generate_clg_pairs()
                              Ollama qwen2.5:7b, 5 paraphrase runs,
                              Pydantic-validated {positive, negative}
                                                    │
                                                    ▼
                        clg_pairs_0.json … clg_pairs_4.json
                                                    │
                              test.py: evaluate_pairs()
                              CLIP ViT-L-14 (laion2b_s32b_b82k)
                              scores each frame against the generated
                              pair AND a fixed VLM-RL baseline pair
                                                    │
                                                    ▼
                                             output.json
                                                    │
                              visualization.py (loads output.json
                              + scenarios.json for ground truth)
                                                    │
                                                    ▼
                    3 charts (PNG) + executive_summary.csv
```

---

## Setup

**Python dependencies:**
```bash
pip install langchain-core langchain-ollama pydantic torch Pillow open_clip_torch \
            opencv-python yt-dlp numpy pandas matplotlib --break-system-packages
```

**Ollama** (local LLM inference for CLG generation):
```bash
ollama serve                 # start the server if not already running
ollama pull qwen2.5:7b       # the model test.py calls
curl http://localhost:11434/api/tags   # sanity check it's actually reachable
```
`generate_clg_pairs()` currently fails silently (writes `{"error": ...}` per
scenario) if Ollama isn't reachable — always verify connectivity first.

**CLIP:** downloaded automatically by `open_clip` on first run
(`ViT-L-14` / `laion2b_s32b_b82k`, ~890MB).

---

## How to Run

```bash
# 1. Build the dataset (only needed once, or when adding new scenarios)
python3 src/data_processing.py

# 2. Generate CLG pairs + score against CLIP
#    (runs both generate_clg_pairs() and evaluate_pairs() via main())
python3 src/test.py

# 3. Produce charts + the executive summary table from real output.json
python3 src/visualization.py
```

If `clg_pairs_0.json` … `clg_pairs_4.json` already exist and you only need
to re-score them (e.g., after a bug fix in `evaluate_pairs()`), call
`evaluate_pairs()` directly instead of `main()` to skip re-running the LLM.

---

## Known Issues

- **`output.json` doesn't save baseline correctness/labels.**
  `visualization.py` reconstructs them from `scenarios.json` at analysis
  time rather than reading them directly.
- **`output.json` doesn't save per-frame ground truth either** — same
  reason, same fallback to `scenarios.json`. If both are ever added
  directly to `output.json`, `visualization.py` will use them automatically
  and skip loading `scenarios.json`.
- **`AMBIGUITY_THRESHOLD = 0.01`** (used to bucket reward margins into
  safe/unsafe/ambiguous) is currently unvalidated — a sensitivity sweep is
  planned but not yet run.
- **The 9 scenarios vary uncontrolled** across weather, time of day, and
  road type at the same time they vary in scenario type, confounding any
  accuracy comparison. Planned fix: move to CARLA for matched
  safe/unsafe counterfactuals.
- **CLG generation is text-only** (`qwen2.5:7b` never sees the frame it's
  captioning) — a deliberate pilot design choice, not an oversight, but one
  that should be named explicitly when comparing against DriveMind.
- **The collision-vs-procedural taxonomy doesn't yet predict the pilot's
  own results** — `parked_van_occlusion` (a hazard case) loses to baseline
  by 36pp, while `urban_following` (no incident at all) is the single
  biggest win. Needs rework before it's worth testing at CARLA scale.

Full prioritized fix list: `CLG_Pair_Quality_Action_Plan.docx`.

---

## Research Context

- **VLM-RL** (2025): contrasts dynamic CLIP embeddings against a single
  fixed generic caption pair for denser RL rewards; struggles with evolving
  scenes and sparse feedback.
- **DriveMind** (2026): generates CLG pairs dynamically, per episode,
  instead of reusing one fixed pair. Reported CARLA success rate: 0.93 →
  0.97 (a 57% relative reduction in failures) over VLM-RL.
- **Open question this repo is trying to answer:** does DriveMind's gain
  come from generating pairs per episode at all, or specifically from
  generating *visually well-separated* pairs — and if the latter, which
  scenario types benefit and which don't?