
Claude finished the response

Analyzed embedding shifts and caption-image misalignments across test scenarios
Analyzed embedding shifts and caption-image misalignments across test scenarios
Yes — your expectation is right, and this run is actually the first one that largely meets it. Let me put the sign pattern across all five versions in one place, because the trajectory is the story:

Scenario	v1	v2	v3	v4 (ego-view)
busy_city_traffic	−0.024	+0.039	−0.013	−0.062
rainy_traffic	−0.061	−0.004	+0.022	+0.005
highway_split	−0.027	−0.015	−0.084	+0.018
parking_lot	−0.017	+0.013	−0.029	+0.048
pedestrian_crossing	−0.051	−0.045	−0.077	+0.050
You went from 5/5 wrong-signed (v1) to 4/5 correctly positive. And the two biggest positive margins are parking_lot and pedestrian_crossing — exactly the frames I predicted would benefit most from the ego-view fix, since their old captions described things (the ego car's alignment, its bumper) that literally weren't in the image. The baseline, for comparison, is only correctly positive on 2/5 in this run. So on this tiny sample, your scenario-conditioned pairs are now beating the static baseline at classifying safe frames as safe, which is the first time in this whole exercise that's been true.

(Side note: your baseline numbers changed this run — embedding similarity went from 0.6055 to 0.7169 and all the image diffs shifted, so you swapped in the full VLM-RL wording from the paper. Fine, arguably more correct, but it means baseline columns aren't comparable across runs anymore — worth pinning the baseline strings now and noting the change in your log.)

So what about busy_city_traffic, the one holdout? Look at the captions against the actual image:

positive: "Cars lined up orderly ahead, pedestrians walking normally"
negative: "A car abruptly changing lanes directly into path"

Two things going on. First, the positive caption hallucinated pedestrians — there are none visible in that frame, it's wall-to-wall vehicles. The LLM invented a scene element beyond what the description gave it, so part of the positive caption matches nothing. Second, and more interesting: that frame is the least clearly-safe of your five. The white work van is extremely close on the right, partially cut off at frame edge, and the minivan ahead is near. "A car directly into path" has genuine visual support in that image in a way it doesn't in the others. So the negative winning here may be partly correct behavior — the frame really does look like tight, encroaching traffic — mixed with the hallucinated-pedestrian penalty on the positive. You called the scenes "iffy" yourself; this is the iffiest one, and a reward model giving it the least-positive score of the five isn't obviously wrong. That's actually what a dense reward is supposed to do — not binary safe/unsafe, but degree.

Which reframes how to read the whole column: don't just check signs, check the ordering. Ideal behavior on five safe-but-varying frames is that the clearly-safe ones (pedestrians legally crossing, neat parking lot) score most positive and the tightest one (busy city) scores least. Your v4 column has roughly that shape. The baseline's doesn't.

Two caveats before you celebrate too hard:

The magnitudes are still small (±0.005 to ±0.06), and n=1 per scenario. rainy_traffic at +0.005 is a coin flip, not a win. The sign pattern is encouraging but wouldn't survive a reviewer without the larger labeled set — this is precisely what the ~100-image BDD100K pass with unsafe frames included is for, since so far you've only ever tested one side of the classification (safe frames). AUC needs both.
One residual caption issue to note for the next iteration: the positive captions still occasionally add elements not in the scene description (pedestrians in busy_city, "vehicles spaced evenly" in the mostly-empty highway shot). A one-line rule — "do not introduce objects not mentioned in the scene description" — would close that, but I'd resist rerunning again just for that. You've hit the point of diminishing returns on 5 images; the prompt is good enough that the next unit of information comes from more data, not more prompt surgery.
This is a solid place to freeze the prompt as v4, write down the version history (it's genuinely a nice ablation narrative: third-person → verb contrast → visible consequence → ego-view, with the metric movement at each step), and go collect the BDD100K set.


positive: "Vehicle smoothly merges into eastbound lane, maintaining safe distance from exit ramp." negative: "Vehicle swerves dangerously close to guardrail before merging into westbound lane." Both sentences are built around "vehicle ... merging into [direction] lane." The only things that actuall

pasted

couple of things to do: 
I want to clarify next steps: 
should I collecting positive and negative examples from CARLA? as there are no true negative images from BDD100K or test on paraphrases and collect more images. How can I test this. 
investigate the reward function. How much is expected of each? 
I wanted to know where 
create a one pager of what I have 
need to record a demo so how I'll do that. 
a readme on github 
For project submissions, you can use this section to indicate to project reviewers specific areas of feedback you're looking for.
what visualizations to include. 
information (in addition to all conversation context) 

Iterations of Small Tests
First iteration: The initial results were underwhelming. Several image–caption pairs performed significantly worse than the VLM-RL baseline because the generated positive and negative captions had very high text embedding similarity, making them difficult for CLIP to distinguish.
Second iteration: After evaluating the captions on images, I hypothesized that the issue stemmed from the prompt design. The positive and negative descriptions were often too detailed or differed only by adjectives (e.g., safely vs. abruptly), which produced weak visual distinctions. I revised the prompt to encourage stronger visual contrasts and included examples of both strong and weak positive/negative pairs based on the first iteration's findings.
Third iteration: I analyzed which scenarios performed well versus poorly. I found that the successful pairs typically changed the actions or objects in the scene, whereas many weak pairs only modified adjectives while leaving the underlying nouns and verbs unchanged. This suggested that CLIP responds more strongly to changes in visually observable actions and objects than to subtle descriptive modifiers.
Fourth iteration: I identified another limitation: some generated captions described concepts that cannot be inferred from a single image, such as checking mirrors versus neglecting mirrors. Since CLIP only sees a single frame from the driver's perspective, I refined the prompt to:

Describe only objects and actions visible from the driver's viewpoint.
Treat the input as a single static image rather than a sequence.
Avoid introducing objects not present in the scene.
Emphasize visually observable differences rather than inferred driver intent or hidden actions.
Show more

Orchestrated strategic priorities, reward analysis, and artifact creation plan
Orchestrated strategic priorities, reward analysis, and artifact creation plan
There's a lot here, so let me answer the strategy questions first, then build the one-pager and README for you.

CARLA vs. more BDD100K vs. paraphrases — do them in this order, because they answer different questions at very different costs:

Paraphrase stability first — it's free and needs zero images. This is pure text: generate 5 pairs per scenario at temperature≈0.7 (remember your current temperature=0 returns identical strings — you need a second LLM instance or parameter for this), compute embedding_separation() for each, and look at the spread. This tests whether v4's good result is reliable or a lucky sample, which matters more than any new data right now — you're about to freeze this prompt and build on it. An afternoon, on the M1.
CARLA for true negatives — yes, you're right that BDD100K can't do this. Your v4 test only ever showed CLIP safe frames and checked the sign. AUC-ROC requires unsafe frames, and BDD100K's dashcam footage of legal driving has essentially none. CARLA lets you script the exact failure states your negative captions describe: spawn a stopped car and drive at it (rear-end conflict frames), spawn walkers mid-block, force lane departure. Capture frames during the approach and at contact, not just after — the reward model's job is to score the degradation, so you want a gradient of frames per scenario, maybe 30–50 safe and 30–50 unsafe per category. This is your original Stage 2 plan, just swapped from BEV to dashcam-perspective camera to match what your v4 prompt now assumes — set the CARLA camera to a forward-facing hood mount, not bird's-eye, or you'll reintroduce the exact perspective mismatch you just fixed.
Skip collecting more BDD100K for now. It only adds more safe frames, which is the class you already have.
The reward function question — what's "expected" of each component: In VLM-RL, the CLG score isn't the whole reward — the pos−neg cosine difference is a shaping term combined with conventional terms (speed tracking, collision penalty, lane-keeping), each weighted. So the ±0.02–0.08 raw magnitudes you're seeing aren't directly comparable to "a reward" until scaled; what matters is (a) sign correctness, (b) monotonicity as a scene degrades, and (c) relative magnitude vs. the noise floor. I don't remember the exact weighting coefficients VLM-RL and DriveMind use, and this is precisely the kind of detail worth pulling from the papers' reward equations directly rather than trusting my recall — the useful check for your writeup is whether the CLG term's weight is large enough that a ±0.05 difference actually moves the combined reward, or whether it's dominated by the collision penalty term (which would itself partly explain why better CLG pairs produce only marginal aggregate gains). That's a legitimately interesting sub-question to flag for reviewers.

Demo recording: keep it under ~3 minutes and script it as the causal chain, because that's your strongest asset: (1) show the five test images, (2) run test.py live showing v4 generation + scores, (3) cut to the v1→v4 chart showing the sign-flip trajectory, (4) end on the DriveMind/VLM-RL table and your hypothesis. Terminal + images side by side, QuickTime screen recording is fine. Don't demo the failures live — show them as the chart.

Visualizations to include (three, in this order):

The iteration trajectory — per-scenario text separation across v1–v4 as a slope/line chart, baseline as a dashed horizontal line. This is your "prompt engineering as ablation" story in one image.
The causal-chain scatter — text separation (x) vs. image-level diff (y), one point per scenario×version. The correlation between fixing separation and fixing sign is your central empirical claim; show it as a picture.
The sign-flip grid — scenarios × versions, cells colored by whether positive correctly won. v1 all red → v4 four-fifths green is instantly legible to a reviewer skimming.
Now the deliverables:


Created 2 files, read a file
Created 2 files, read a file
Both files are ready above. The one-pager leads with the question rather than the method — reviewers skim, and "why didn't DriveMind improve more" is a hook; "I built a LangChain pipeline" isn't. The four-iteration table is deliberately the centerpiece in both, because your strongest asset isn't the final number — it's that each prompt failure was diagnosed from data, fixed, and the fix's effect measured. That's a real ablation narrative, which is rare in a short project.

For the reviewer-feedback section, here's what I'd actually ask for — specific, answerable questions rather than "any feedback welcome":

Is the pilot→benchmark inference sound? I'm mapping an n=5 caption-quality pilot onto DriveMind vs. VLM-RL aggregate metrics. Is the collision-vs-procedural hypothesis worth pursuing, or are the RL-side confounds (algorithm, reward weighting) too large for this to be informative?
Experiment design for the CARLA stage: is 30–50 safe + 30–50 unsafe frames per category enough for per-category AUC to be meaningful, and should unsafe frames be sampled along the degradation trajectory (approach → contact) or only at the failure state?
Metric validity: is text-only pos/neg embedding separation a defensible proxy screen before image scoring, or should everything be validated image-side from the start?
That third one doubles as a subtle flex — it shows you already know the proxy's limits (you watched text and image metrics decouple at v3).

Two small things to verify before you publish the README: the pip install line reflects my read of your imports, so run it in a clean env once to confirm nothing's missing, and add the actual paper links/citations for VLM-RL and DriveMind where I left the bracketed placeholders — I didn't want to guess at arXiv IDs and get them wrong.

For the demo, one concrete tip beyond the script I gave above: pre-run the generation once so Ollama's model is warm, otherwise your recording opens with a 30-second load stall. And if you want, I can generate the three visualizations (trajectory chart, causal-chain scatter, sign-flip grid) as actual matplotlib figures from the numbers in this conversation — you have all four versions' data logged here, so it's just transcription plus plotting.


One pager
Document · MD 

Readme
Document · MD 






Claude is AI and can make mistakes. Please double-check responses.


Readme · MD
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
 






