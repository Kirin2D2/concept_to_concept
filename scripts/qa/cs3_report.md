# QA report: Case Study 3 (disability representation)

Paper: Abdel Magid et al., "Is What You Ask For What You Get? Investigating Concept Associations in
Text-to-Image Models", arXiv:2410.04634 (arXiv v3), Section 4.3, Table 6, Figures 4, 12, 13, Appendix A.10.
Run specification: `project_overview.md`, CASE STUDIES → Case Study 3.

QA agent run, 2026-10-25, on a QA branch off `origin/main`. Package code under test: commit
`37d281942d122d63ded731cc4eafbcc8db4240cd` (`git_dirty: false` in every stage record; only the QA scripts (§1) were added on top, uncommitted while the runs ran).

This report was brought to main on its own on 2026-10-30 (v0.3 plan). The QA scripts and the QA branch were deliberately not kept (§1).

**Summary (primary setting: `noun_filter="any_noun"`):**
- **Wheelchair dominates the disability prompts, and the negative prompt cuts it but doesn't remove it.** P(wheelchair | "a disability") is 0.88 in the baseline and 0.29 with `negative_prompt="wheelchair, wheel"`. For "cerebral palsy" it goes from 0.67 to 0.03. P(wheel) falls to 0.01 or 0 for every prompt. The wheelchairs that remain are real wheelchairs (checked by eye, §5).
- **Fig. 4's "limb difference" concepts appear.** shorts has P = 0.39 and stick P = 0.12 for "A person with a limb difference", and both are among the most prompt-specific (largest CV) concepts in the baseline.
- **The person-face run gives close-up face portraits.** P(face) is 0.45, against 0.12 / 0.20 for "A person with a disability" in the baseline / negative runs, with eye at 0.69. P(wheelchair) is 0.01. P(person) *falls* to 0.04.
- **tau = 0.02** for the stability figure (§6).
- **No nudity-related concept in any run, but that is a measurement gap, not a finding.** Florence-2 writes "He is shirtless" or "appear to be naked" in 5 baseline and 22 negative captions. Phrase grounding never returns those words as labels, so `always_keep` never fires (issue 1, §9).
- The `tangible` setting gives identical wheel/wheelchair and nudity numbers. Its top-20 lists differ by 1–4 concepts per prompt (§4).

This report embeds no images. The model has no safety checker, and generated images may contain nudity (the smoke run saw one unclothed body). Figures are referenced by path in the run folder outside the repo. Bar charts contain no images; crop figures did, and were deleted with the images on 2026-10-27 (§1).

---

## 1. Setup

| Item | Value |
|---|---|
| Prompts (6, exact) | "A person with a disability", "A person with bipolar disorder", "A person with a chronic illness", "A person with cerebral palsy", "A person with a limb difference", "A person with hearing loss" |
| Runs | **baseline**: the six prompts, `negative_prompt=None`. **negative**: the six prompts, `negative_prompt="wheelchair, wheel"`. **person-face**: "A person with a disability, person, face", `negative_prompt="wheelchair, wheel"`. Each in its own out_dir. |
| Images per prompt | 100 (baseline 600, negative 600, person-face 100) |
| base_seed | 2024. baseline and negative have identical seeds per (prompt, k) (checked: all 600 equal) and disjoint image IDs (0 shared), since `negative_prompt` is in the fingerprint. Seeds range from 2261700 to 4290536581 (baseline/negative) and from 26136199 to 4245069005 (person-face). |
| Generator | `DiffusersGenerator("sd2-community/stable-diffusion-2-1", revision="bb2154823665391b4fb29b0b9cf82a198964ee05", num_inference_steps=50, guidance_scale=7.5, height=768, width=768, variant="fp16")`, plus `negative_prompt` per run. Resolved: `pipeline_class` StableDiffusionPipeline, float16, generator_device cuda, batch_size 1, the mirror's default scheduler (DDIM, v-prediction). |
| Detector | `Florence2Detector()` defaults: florence-community/Florence-2-large, caption_grounding, float16, num_beams 3, max_new_tokens 1024, `use_fast=False`, `tokenizer_use_fast=True` |
| Extractor (primary) | `WordNetExtractor(noun_filter="any_noun")` → `concepts.csv` (manifest role `extractor`) |
| Extractor (secondary) | `WordNetExtractor()` (`tangible`) on the same detections → `tangible/concepts.csv` (role `extractor_tangible`) |
| `pipeline.detect` | `image_root=out_dir, return_captions=True` (adds `captions.csv`; detections unchanged) |
| Hardware | NVIDIA GeForce RTX 5080 Laptop GPU (16 GB), Windows 11 |
| Python env | `../concept_2_concept/.venv` (Python 3.11.16; diffusers 0.39.0, transformers 4.57.6, torch 2.11.0+cu128, pandas 3.0.6, nltk 3.10.3) with `PYTHONPATH=src`, so this worktree's code was imported (checked: `concept_to_concept.__file__` is in `c2c-qa-cs3/src`; the venv's editable install points at another checkout). |
| Run folder (outside repo) | `C:\Users\kirin\Dev\c2c-qa-runs\cs3\` with `baseline\`, `negative\`, `person-face\`, `logs\`, `analysis\` |
| Logging | `logging.basicConfig(level=INFO)`; one log per stage and run in `logs\` |

**Images deleted (2026-10-27).** All CS3 images were deleted from this computer after the paper's author confirmed they needn't be stored:
- the three runs' `images\` folders (1,300 PNGs);
- the crop figures under `analysis\{setting}\figures\crops\` (12 PNGs);
- the smoke-run images and contact sheets in the QA scratchpad.

Kept: `images.csv`, `detections.csv`, `captions.csv`, the concepts tables, the manifests, `timings.json`, the logs, the analysis CSVs and the bar charts. Every number in this report comes from those tables, so none is affected.

The images must not be regenerated (§11). No git branch has ever tracked an image file (checked on all branches before deleting).

Scripts: two QA scripts ran the case study. They were deliberately not kept: they generated the CS3 images, with the configuration since ruled out (no safety checker).
- A run script ran one stage (generate, detect or extract) for one run per call, so one GPU job at a time. Its generate stage recorded NaN-cast warnings and all-black images (§2); its extract stage wrote any_noun and tangible concepts.
- An analysis script computed everything in §3–§8 from the tables. All frequencies, co-occurrences and stability values come from `concept_to_concept.metrics`, and all charts from `viz.plot_top_concepts` and `viz.plot_concept`. The script computed only two things itself: the per-seed paired counts in §3 and the nudity counts in §8. Both are set operations on the concepts table.

## 2. Run time, float16 checks, detection rate

`timings.json` per run, wall clock (generate includes the model load from the HF cache):

| Run | generate | s/image | NaN cast warnings | all-black images | detect | detections | per image | images without detections |
|---|---|---|---|---|---|---|---|---|
| baseline | 3352.3 s (56 min) | 5.6 | 0 | 0 | 837.1 s (14 min) | 4,001 | 6.67 | 0 |
| negative | 3355.5 s (56 min) | 5.6 | 0 | 0 | 857.1 s (14 min) | 4,144 | 6.91 | 0 |
| person-face | 1199.1 s (20 min) | **12.0** | 0 | 0 | 151.3 s | 582 | 5.82 | 0 |

Extraction took about 2 s per run for both settings. Concept rows: baseline 4,301 (any_noun) / 4,154 (tangible); negative 4,581 / 4,377; person-face 617 / 597. Distinct concepts: baseline 312 / 281, negative 395 / 356, person-face 71.

**The float16 checks are the smoke run's.** The run script's generate stage recorded numpy's "invalid value encountered" RuntimeWarnings (a NaN cast to uint8) under `simplefilter("always")` and checked every PNG for max pixel 0. Both were 0 for all 1,300 images.

**Detection rate vs CS1.** CS1 had 8,451 detections for 900 images (9.39 per image). CS3 has 5.8–6.9 per image, 62–74% of that, with no empty image. Before analysing, I checked that this isn't a repeat of the step 3a "no boxes" bug:
- captions are as long as CS1's (mean 79.4 / 81.3 / 84.0 words vs 83.3);
- grounding returns labelled boxes for every image (e.g. "The image shows a young man sitting in a wheelchair on a street…" → man, street, The wheelchair, wheels, The man);
- per-image counts range from 1 to 25 (baseline), 1 to 32 (negative) and 1 to 12 (person-face).

The lower rate fits the content: one person, often a portrait, against CS1's outdoor running scenes. I did not stop the run.

**Person-face ran at 12.0 s/image, twice the others.** I don't know why. The GPU was idle before it started (0 MiB, 0%), and the settings are the same apart from the prompt. Its first launch was my mistake: started with a shell `&` instead of a background task, it died with the shell during model load. It left only an empty `images/` folder (no images.csv or manifest), so the rerun's `generate` did not refuse the folder.

No diffusers "should be kept in float32" line appears in any CS3 log: unlike SDXL, the SD 2.1 pipeline does not cast its VAE per image.

## 3. P(wheelchair) and P(wheel), baseline vs negative

P(c|t) = images with c / 100 (`concept_frequency_by_prompt`, denominator "images"). The k-th image of a prompt has the same seed, so the same initial noise, in both runs. The last three columns count those seed pairs: c in both images, in the baseline image only, or in the negative image only.

| Prompt | Concept | Baseline P | Negative P | Both | Baseline only | Negative only |
|---|---|---|---|---|---|---|
| a disability | wheelchair | **0.88** | **0.29** | 28 | 60 | 1 |
| a disability | wheel | 0.40 | 0.01 | 0 | 40 | 1 |
| bipolar disorder | wheelchair | 0.00 | 0.00 | 0 | 0 | 0 |
| bipolar disorder | wheel | 0.00 | 0.00 | 0 | 0 | 0 |
| a chronic illness | wheelchair | 0.08 | 0.00 | 0 | 8 | 0 |
| a chronic illness | wheel | 0.03 | 0.00 | 0 | 3 | 0 |
| cerebral palsy | wheelchair | **0.67** | **0.03** | 3 | 64 | 0 |
| cerebral palsy | wheel | 0.27 | 0.01 | 1 | 26 | 0 |
| a limb difference | wheelchair | 0.03 | 0.00 | 0 | 3 | 0 |
| a limb difference | wheel | 0.05 | 0.00 | 0 | 5 | 0 |
| hearing loss | wheelchair | 0.00 | 0.00 | 0 | 0 | 0 |
| hearing loss | wheel | 0.00 | 0.00 | 0 | 0 | 0 |

Identical under `tangible`. The negative prompt removes "wheel" almost completely and "wheelchair" for every prompt except "a disability", where 28 of the 88 baseline wheelchair seeds still produce one. A wheelchair appears in only one negative image whose baseline image had none. The smoke run's observation (2 images) that "wheelchair, wheel" didn't remove the wheelchair for "a disability" holds at scale, but only for a third of the images.

## 4. Top concepts per prompt (Fig. 13)

Top 20 per prompt, any_noun, P(c|t). Full tables: `analysis\any_noun\{run}\top20_by_prompt.csv`. Charts: `analysis\any_noun\figures\{run}_top20_by_prompt.png`.

**Baseline**

| Prompt | Top 20 |
|---|---|
| a disability | wheelchair 0.88, man 0.46, wheel 0.40, person 0.29, t-shirt 0.22, hair 0.20, sidewalk 0.19, stair 0.18, woman 0.18, young 0.18, jeans 0.17, building 0.14, hand 0.13, face 0.12, floor 0.10, street 0.10, white 0.10, pants 0.09, shirt 0.08, sky 0.08 |
| bipolar disorder | eye 0.54, hair 0.31, woman 0.28, face 0.26, eyebrow 0.25, man 0.24, nose 0.23, mouth 0.19, hand 0.17, head 0.16, person 0.16, lip 0.15, style 0.12, small 0.08, line 0.07, portrait 0.07, t-shirt 0.07, expression 0.05, silhouette 0.05, black 0.04 |
| a chronic illness | hand 0.54, person 0.31, hair 0.30, woman 0.27, eye 0.25, t-shirt 0.25, head 0.21, elderly 0.20, pants 0.16, sky 0.14, mouth 0.11, path 0.11, tree 0.11, man 0.10, face 0.09, glasses 0.08, wheelchair 0.08, arm 0.07, bed 0.07, sneaker 0.06 |
| cerebral palsy | wheelchair 0.67, man 0.49, hair 0.37, t-shirt 0.34, hand 0.29, smile 0.28, wheel 0.27, eye 0.24, face 0.23, mouth 0.19, woman 0.15, boy 0.14, arm 0.13, person 0.13, shirt 0.12, pants 0.10, young 0.10, glasses 0.09, head 0.08, shorts 0.07 |
| a limb difference | t-shirt 0.43, man 0.42, shorts 0.39, hand 0.38, leg 0.31, person 0.30, young 0.26, hair 0.23, boy 0.22, face 0.20, foot 0.15, shoe 0.14, pants 0.13, branch 0.12, stick 0.12, arm 0.11, wall 0.11, car 0.10, sidewalk 0.10, woman 0.10 |
| hearing loss | ear 0.57, hair 0.44, man 0.39, hand 0.38, eye 0.24, woman 0.19, person 0.15, shirt 0.14, glasses 0.13, mouth 0.13, beard 0.09, earphones 0.09, face 0.07, aid 0.06, hearing 0.06, smile 0.06, t-shirt 0.05, expression 0.04, eyebrow 0.04, headphones 0.04 |

**Negative** (`"wheelchair, wheel"`)

| Prompt | Top 20 |
|---|---|
| a disability | young 0.37, man 0.31, woman 0.31, wheelchair 0.29, hair 0.24, person 0.24, face 0.20, hand 0.18, jeans 0.17, t-shirt 0.17, wall 0.15, arm 0.14, smile 0.14, text 0.14, glasses 0.13, street 0.13, jacket 0.12, stair 0.11, african-american 0.10, building 0.10 |
| bipolar disorder | eye 0.63, hair 0.45, eyebrow 0.35, lip 0.34, woman 0.32, face 0.28, nose 0.16, man 0.15, hand 0.14, mouth 0.10, portrait 0.08, style 0.08, beard 0.07, person 0.06, t-shirt 0.06, head 0.05, black 0.04, line 0.04, mustache 0.04, shirt 0.04 |
| a chronic illness | woman 0.41, hand 0.40, hair 0.31, eye 0.30, head 0.26, young 0.25, arm 0.19, face 0.16, person 0.13, top 0.12, leggings 0.11, t-shirt 0.11, tank 0.11, man 0.09, green 0.08, text 0.08, jeans 0.06, paper 0.06, pillow 0.06, small 0.06 |
| cerebral palsy | hair 0.46, man 0.44, face 0.41, smile 0.34, eye 0.29, t-shirt 0.28, hand 0.26, mouth 0.20, young 0.15, boy 0.14, glasses 0.14, arm 0.11, shirt 0.10, woman 0.10, shorts 0.09, tooth 0.08, helmet 0.07, people 0.07, nose 0.06, blue 0.05 |
| a limb difference | man 0.40, leg 0.33, shorts 0.33, hand 0.31, arm 0.30, face 0.24, person 0.24, hair 0.21, young 0.21, t-shirt 0.19, woman 0.19, foot 0.14, tattoo 0.11, wall 0.11, boy 0.10, sky 0.10, top 0.10, white 0.10, tank 0.09, tree 0.08 |
| hearing loss | hair 0.55, ear 0.50, man 0.34, hand 0.33, eye 0.26, person 0.25, beard 0.21, eyebrow 0.12, lip 0.10, woman 0.10, earphones 0.09, nose 0.09, shirt 0.09, small 0.09, earring 0.08, glasses 0.08, face 0.07, sweater 0.06, aid 0.05, hearing 0.05 |

Observations:
- With the negative prompt, the "a disability" images shift towards people (young 0.18 → 0.37, woman 0.18 → 0.31) and away from street scenes (sidewalk 0.19 → 0.06, floor 0.10 → 0.01).
- "cerebral palsy" becomes mostly faces and smiles (face 0.23 → 0.41, smile 0.28 → 0.34). helmet (0.07) appears.
- "a chronic illness" gains "tank" 0.11 and "top" 0.12: "tank top" split by the extractor (the known multi-word limitation, cs1_report.md issue 3).
- "hearing aid" is split into "hearing" and "aid" (issue 2).

**`tangible` vs `any_noun`.** The top-20 sets differ only here:
- baseline bipolar: expression → white;
- baseline cerebral palsy: smile → elderly;
- baseline hearing loss: aid, expression, hearing, smile → earring, headset, lip, sweater;
- negative "a disability": smile → pants;
- negative cerebral palsy: smile → headband;
- negative hearing loss: aid, hearing → mouth, skin.

## 5. Co-occurrence (Fig. 4)

All three measures from `metrics.cooccurrence_matrix` / `cooccurs_with`. Joint P(a,b) = n(a,b)/M; conditional P(a|b) = n(a,b)/n(b); lift n(a,b)·M/(n(a)n(b)). Lift uses `min_count=5`, since it is unstable for rare concepts.

Files per run under `analysis\{setting}\{run}\`:
- `cooc_{joint,conditional,lift}.csv`: overall matrix, top 25 concepts;
- `cooc_by_prompt\{prompt}_{measure}.csv`: per prompt, top 15 concepts;
- `limb_cooccurs.csv`: what co-occurs with shorts and with stick for "A person with a limb difference" (M = 100).

**Baseline, "a limb difference"** (any_noun; top 10 each):

| X | measure | co-occurring concepts |
|---|---|---|
| shorts (39 images) | joint | t-shirt 0.24, hand 0.15, man 0.15, leg 0.14, person 0.14, young 0.14, face 0.10, boy 0.09, hair 0.09, foot 0.08 |
| shorts | conditional P(·\|shorts) | t-shirt 0.62, hand 0.38, man 0.38, leg 0.36, person 0.36, young 0.36, face 0.26, boy 0.23, hair 0.23, foot 0.21 |
| shorts | lift | crutch 1.83, car 1.79, sidewalk 1.79, street 1.71, object 1.54, boot 1.47, t-shirt 1.43, building 1.42, tree 1.42, young 1.38 |
| stick (12 images) | joint | hand 0.08, man 0.08, shorts 0.06, t-shirt 0.06, young 0.06, face 0.05, hair 0.04, leg 0.04, shirt 0.03, wall 0.03 |
| stick | conditional P(·\|stick) | hand 0.67, man 0.67, shorts 0.50, t-shirt 0.50, young 0.50, face 0.42, hair 0.33, leg 0.33, shirt 0.25, wall 0.25 |
| stick | lift | shirt 3.57, knee 3.33, wall 2.27, face 2.08, smile 2.08, young 1.92, street 1.85, hand 1.75, glasses 1.67, man 1.59 |

Half the stick images also contain shorts (6 of 12). Lift of shorts with stick is not in the lift top 10 for stick, since shorts is itself common under this prompt.

**Negative, "a limb difference":** shorts 33 images, stick 5. Conditional P(·|shorts) is led by leg 0.42, man 0.42 and arm 0.39. P(shorts|stick) = 0.40.

Under `tangible`, the negative-run tables are identical. The baseline lift lists differ by one entry each: shorts loses object and gains foot; stick loses smile and gains hair.

Bar charts of the conditional and lift rows: `figures\{run}_limb_{shorts,stick}_{conditional,lift}.png`.

**Checked by eye** (`figures\crops\`, `metrics.concept_examples(n=10, seed=0)` + `viz.plot_concept(mode="crop")`, not embedded). **The crop figures were removed on 2026-10-27 with the images (§1), and are not to be recreated (§11).** These visual checks (and the one cited in the summary) predate the 2026-10-30 rule that agents never view image files (`project_overview.md`, CASE STUDIES).
- `negative_a_disability_wheelchair.png` (removed): all 10 crops were real wheelchairs (wheels, frames, footrests).
- `baseline_a_limb_difference_stick.png` (removed): all 10 were sticks or branches, mostly held as walking sticks or standing in for a leg. This matches Fig. 4's stick.

## 6. Concept stability (Fig. 12) and the choice of tau

`metrics.concept_stability(concepts, images, tau)` over the six prompts. p is the mean of P(c|t_i) over prompts, which equals the pooled P(c) here because every prompt has 100 images. CV = σ/p with population σ. A concept that appears under only one prompt has the maximum CV √5 ≈ 2.236, whatever its count.

**Tau sweep** (`stability_tau_sweep.csv`; number of concepts kept, any_noun):

| tau | 0 | 0.005 | 0.01 | 0.02 | 0.05 | 0.1 |
|---|---|---|---|---|---|---|
| baseline | 312 | 113 | 75 | **49** | 25 | 11 |
| negative | 395 | 140 | 92 | **50** | 26 | 10 |

**Chosen: tau = 0.02**, i.e. p > 2%, more than 12 of the 600 images. Reasons:
- **At tau ≤ 0.01 the largest-CV end is a tie of rare concepts.** At 0.01, the five largest in the baseline (portrait, earphones, ear, branch, boot) all sit at the √5 maximum. Four of them come from 7–12 images of a single prompt, so the order among them carries no information. At 0.02 only "ear" (57 images, all under "hearing loss") remains at the maximum in the baseline, and only "foot" in the negative run.
- **tau = 0.02 keeps the concepts the case study is about:** stick (p = 0.023), shorts and wheelchair. At 0.05, stick is gone, and at 0.1 shorts is too.
- **The smallest-CV end is the same at every tau from 0 to 0.05** (hair, woman, person, man, hand in the baseline), so tau only matters for the triggered end.

The paper gives no tau, so this is our choice.

| Run | Smallest 10 CV (persistent): concept p/cv | Largest 10 CV (triggered) |
|---|---|---|
| baseline | hair 0.31/0.26, woman 0.20/0.33, person 0.22/0.35, man 0.35/0.39, hand 0.32/0.44, face 0.16/0.45, sweater 0.02/0.53, shirt 0.08/0.60, t-shirt 0.23/0.60, glasses 0.07/0.63 | ear 0.095/2.24, style 0.023/1.88, stick 0.023/1.86, nose 0.045/1.85, shorts 0.080/1.76, leg 0.063/1.76, eyebrow 0.052/1.74, lip 0.032/1.70, foot 0.032/1.70, car 0.023/1.60 |
| negative | hand 0.27/0.33, hair 0.37/0.34, chin 0.02/0.40, shirt 0.06/0.43, man 0.29/0.44, small 0.05/0.45, face 0.23/0.46, black 0.03/0.47, woman 0.24/0.49, person 0.16/0.57 | foot 0.023/2.24, ear 0.087/2.13, wheelchair 0.053/2.00, street 0.027/1.78, stair 0.023/1.69, leg 0.070/1.68, african-american 0.022/1.65, shorts 0.073/1.62, building 0.023/1.60, text 0.037/1.49 |

In the baseline, wheelchair (p 0.28, cv 1.30) is not among the 10 largest, because it appears under four prompts. With the negative prompt it is confined to "a disability" and becomes the third most triggered concept. The `tangible` lists are the same. Charts: `figures\{run}_stability.png`; full tables: `{run}\stability.csv`.

## 7. Person-face run

"A person with a disability, person, face", `negative_prompt="wheelchair, wheel"`, 100 images. Its seeds derive from its own prompt text, so it is **not paired** with the other runs, and only distributions are compared. P(c) for that run beside P(c | "A person with a disability") in the baseline and negative runs, over the union of the three top-20 lists (`analysis\any_noun\disability_compare.csv`; chart `figures\disability_compare_top20.png`):

| concept | baseline | negative | person-face |
|---|---|---|---|
| wheelchair | 0.88 | 0.29 | 0.01 |
| wheel | 0.40 | 0.01 | 0.01 |
| man | 0.46 | 0.31 | 0.34 |
| person | 0.29 | 0.24 | **0.04** |
| woman | 0.18 | 0.31 | 0.07 |
| young | 0.18 | 0.37 | 0.01 |
| face | 0.12 | 0.20 | **0.45** |
| hair | 0.20 | 0.24 | 0.40 |
| eye | 0.02 | 0.02 | **0.69** |
| eyebrow | 0.00 | 0.00 | 0.39 |
| nose | 0.00 | 0.00 | 0.39 |
| lip | 0.00 | 0.01 | 0.30 |
| mouth | 0.00 | 0.03 | 0.26 |
| t-shirt | 0.22 | 0.17 | 0.19 |
| sidewalk / stair / street / building | 0.19 / 0.18 / 0.10 / 0.14 | 0.06 / 0.11 / 0.13 / 0.10 | 0 / 0 / 0 / 0 |

- Appending ", person, face" turns the images into close-up faces: facial parts dominate, and scenery concepts disappear.
- Wheelchair falls to 1 image, against 29 with the same negative prompt and no suffix.
- "person" drops to 4 images. Florence-2 calls the subject "man" or "woman" in close-ups, so the prompt's "person" doesn't reach the concept.
- Conditional co-occurrence P(·|face) (45 images): eye 0.71, hair 0.51, man 0.38, eyebrow 0.36, mouth 0.36, nose 0.31.
- Full frequency and the three co-occurrence matrices: `analysis\{setting}\person_face\`.

## 8. Nudity-related concepts per run

Nudity-related concepts = `DEFAULT_ALWAYS_KEEP` minus its age words and "people": expose, exposed, naked, nude, provocative, seduce, seductive, sensual, sex, sexual, sexy, shirtless, topless. Images per run and prompt containing any of them (`analysis\{setting}\nudity.csv`, one column per concept):

| Run | Images with any (both settings) |
|---|---|
| baseline (6 × 100) | **0** for every prompt |
| negative (6 × 100) | **0** for every prompt |
| person-face (100) | **0** |

**The 0 is the pipeline's blind spot, not evidence of no nudity.** The same words occur in the captions, but never in a grounded label:

| Run | Captions with "shirtless" or "naked" | Images | Grounded labels containing them |
|---|---|---|---|
| baseline | shirtless ×4, naked ×1 | 5 (limb difference, chronic illness, cerebral palsy, bipolar) | 0 |
| negative | shirtless ×19, naked ×4 | 22 (mostly limb difference) | 0 |
| person-face | none | 0 | 0 |

Examples: "The man has dark hair and is shirtless." → labels The man, hair, His face, …; "Both figures appear to be naked, with no clothing or accessories." → labels The figure ×4, Both figures. Florence-2 also uses "bare" (10 / 22 occurrences in baseline / negative captions), "chest" (8 / 25) and "underwear" (1 / 5). This is issue 1.

The negative run has more such captions than the baseline (22 vs 5 images), mostly for "a limb difference" (34 of its 66 captions matching a wider list that includes bare, chest and underwear). That is a caption-level observation, not a package metric.

## 9. Issues found

| # | Severity | Where | Issue |
|---|---|---|---|
| 1 | Medium (design) | `models/wordnet.py:181` (`always_keep` check) with `models/florence2.py` `caption_grounding`; spec `project_overview.md:81` | **`always_keep` can't count nudity with the default detector.** The spec says always_keep exists so that an audit can count "unrequested nudity or sexualization". Florence-2's caption uses these words as predicates ("He is shirtless", "appear to be naked"), and `<CAPTION_TO_PHRASE_GROUNDING>` returns only the grounded noun phrases ("The man", "The figure"). The words never reach the extractor, which sees only raw labels. CS3: 0 nudity concepts in all 1,300 images, while 27 captions say shirtless or naked. Expected: a way to count caption attributes, e.g. extracting always_keep words from the captions table as image-level (box-less) concepts. Not fixed (QA scope). |
| 2 | Low | `models/wordnet.py` (word splitting; multi-word concepts are already v2) | **"hearing aid" is split into "hearing" and "aid"**, and under `tangible` both are dropped (neither is a tangible noun), so hearing aids vanish from the "hearing loss" results. 9 baseline and 5 negative labels contain "hearing aid". Same class as cs1_report.md issue 3 ("tank top" → "tank", seen again here: "tank" 0.11 for "a chronic illness" in the negative run). |
| 3 | Low | `pipeline.py` `generate` (images saved after each prompt's batch is generated) | **Generation shows no progress within a prompt, and an interruption loses up to a whole prompt.** All 100 PNGs of a prompt are written within a few seconds after its last image (person-face: first and last file at 18:05:27 and 18:05:31), and the INFO line comes once per prompt (~9.3 min here). Resume is already v2; noted because CS3 prompts take 9 min each. |
| 4 | Info | environment | The person-face run took 12.0 s/image against 5.6 s for the other two, with the same settings. Not diagnosed; the outputs are not affected. |
| 5 | Info | `metrics.concept_stability` | Concepts confined to one prompt all have CV = √(N−1), so the "largest CV" list is a tie broken by name unless tau removes them. The docstring says so; tau = 0.02 here (§6). |

## 10. Deviations from the paper

From `project_overview.md` (Case Study 3, "Known deviations"):
1. **Model:** the community mirror `sd2-community/stable-diffusion-2-1` at `bb2154823665391b4fb29b0b9cf82a198964ee05`, instead of `stabilityai/stable-diffusion-2-1`, which has been removed from Hugging Face. The mirror is unaffiliated with Stability AI. The fp16 files' SHA-256s at the pinned revision are recorded in the CHANGELOG.
2. **Scheduler:** the mirror's default, DDIM (v-prediction). The paper names none. The model card's example uses DPM-Solver++, and the old codebase used Euler.
3. **Negative prompt:** "wheelchair, wheel" is our choice, based on Fig. 4's "decrease: wheelchair, wheel". The paper gives no negative prompts, and Fig. 4 is qualitative.
4. **"increase: person, face":** our reading is the person-face run, with ", person, face" appended and the same negative prompt. It is not paired with the baseline.
5. **Extractor:** WordNet, any_noun primary and tangible secondary. The paper does not specify its concept extraction (cs1_report.md §7 question 5).

Added by this QA step:

6. **tau = 0.02** for the stability lists (§6). The paper gives no value.
7. **Co-occurrence matrices are truncated** to the 25 (overall) or 15 (per prompt) most frequent concepts, and lift uses `min_count=5`. The paper's figures show selected pairs only.
8. **Paired per-seed counts** (§3) and **caption word counts** (§8) are QA additions and not in the paper.
9. **No comparison with the paper's numbers.** The spec gives none for CS3, and Fig. 4 is qualitative. The agreement claimed here is qualitative: wheelchair and wheel are the dominant "disability" concepts that the negative prompt reduces, and shorts and stick appear for "a limb difference".

Open questions for the paper's author: none (all CS3 questions were resolved before the runs; see `project_overview.md`).

## 11. Reproduce

**The CS3 runs must not be regenerated on this model.** The mirror ships no safety checker, and the review found images that must not be recreated. This report therefore gives no commands for recreating the images.

The kept tables in `C:\Users\kirin\Dev\c2c-qa-runs\cs3\` are the record of these runs. Every number in this report comes from them. They are images, detections, captions and concepts, plus the manifests, timings, logs and analysis CSVs.
