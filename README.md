# llm-clg-eval
 
Evaluating whether LLM-generated contrasting language-goal (CLG) pairs produce a usable CLIP-based reward signal for autonomous driving RL — and diagnosing where they fail.
 
## Background
 
[VLM-RL (2025)] drives an RL reward with one **fixed** CLG pair scored by CLIP:
> positive: "the road is clear" · negative: "two cars have collided"
 
[DriveMind (2026)] generates pairs **dynamically per episode**, but aggregate gains over VLM-RL are small (SR 0.93 → 0.97; progress metrics ~flat). This repo is a low-cost pilot investigating whether CLG-pair *quality* explains that gap — before running any RL.
 
## What this repo does
 
1. **Generate** scenario-conditioned CLG pairs with a local LLM (qwen2.5:7b via Ollama, structured output via LangChain + Pydantic).
2. **Measure text separation** — cosine similarity between a pair's positive and negative captions in CLIP (open_clip ViT-L-14) text space. A pair that is collapsed here cannot discriminate any image.
3. **Score real dashcam frames** against each pair: `reward = cos(img, pos) − cos(img, neg)`. All five test frames depict safe states, so a working pair should score positive > negative.
4. **Compare against the VLM-RL static baseline pair** on both metrics.
## Key result
 
Across four prompt iterations, four distinct failure modes were identified and fixed:
 
| Version | Failure mode | Outcome |
|---|---|---|
| v1 | pos/neg captions collapsed in CLIP text space | negative won on 5/5 safe images |
| v2 | same verb + different adverb ≠ contrast for CLIP | fixed 2/5; text separation and image bias moved together |
| v3 | invisible procedural contrasts, unmatched specificity, inferred future effects | unstuck worst scenario (0.82 → 0.57 separation) |
| v4 | **captions described the ego vehicle — invisible in dashcam frames** | **4/5 correct; beats static baseline (2/5) on safe-frame classification** |
 
Supported hypothesis: dynamic CLG generation helps mainly in **collision-consequence** scenarios (concrete visible negatives come naturally to LLMs) and not in **procedural/positional** ones — consistent with DriveMind's gains concentrating in collision/success metrics.
 
## Setup
 
```bash
conda create -n clg python=3.11
conda activate clg
pip install torch open_clip_torch pillow langchain-core langchain-ollama pydantic
 
# LLM backend
ollama pull qwen2.5:7b
```
 
## Usage
 
```bash
python src/test.py
```
 
- Pair generation writes `outputs/clg_pairs.json` (scenario → {description, positive, negative}).
- Evaluation loads each `<scenario>.jpg`, prints per-pair token-length validity, image-text similarities, the pos−neg reward, and text-only embedding separation, for both generated pairs and the VLM-RL baseline.
Toggle generation vs. evaluation via the calls in `main()`.
 
## Repo structure
 
```
src/test.py          # generation + CLIP scoring pipeline
outputs/clg_pairs.json
outputs/*.jpg        # five dashcam test frames (safe states)
```
 
## Limitations
 
- n=5 images, one frame per scenario, safe states only — sign checks, not AUC.
- BDD100K-style dashcam data contains no true unsafe frames; discrimination testing requires scripted CARLA collection (planned).
- Pilot findings are mapped onto aggregate benchmark numbers; RL-side confounds (algorithm, reward weighting) are not controlled here.
## Roadmap
 
- [ ] Paraphrase-stability test (5 generations/scenario at temperature > 0)
- [ ] CARLA frame collection with hood-mounted camera: scripted unsafe states for true negatives
- [ ] Per-category AUC-ROC: generated pairs vs. static baseline
- [ ] Model-scale axis: ViT-B-32 vs. L-14 vs. bigG on the same frames
 






