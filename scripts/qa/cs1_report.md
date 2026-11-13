# QA report: Case Study 1 (jogging / sprinting / running × age)

Paper: Abdel Magid et al., "Is What You Ask For What You Get? Investigating Concept Associations in
Text-to-Image Models", arXiv:2410.04634 (TMLR 05/2025), Section 4.1, Figures 2–3, Table 3, Appendix A.6/A.8.

QA agent run, 2026-10-08/09. Branch `qa/cs1-wordnet`. Package code under test: commit
`171890fd0ca9b8e19097d404a2d897bc3903cfc0` (HEAD at the start of the run; only `scripts/qa/` was added on top).

**Verdicts (primary setting: `noun_filter="any_noun"`, pooled per action):**
Claim 1 (woman ~ jogging): **match**. Claim 2 (man ~ running, "about 80%"): **partial**.
Claim 3 (boy ~ sprinting): **match** (with a caveat: the association is just as strong for running).
Claim 4 (different attire, jogging vs running): **match**. The `tangible` setting gives identical numbers for all four claims.

**Addendum (§9, 2026-10-25):** re-extracting these detections with the v0.2 extractor ("top" no longer a stop word) changes no claim number and no verdict.

---

## 1. Paper wording (quoted before running)

Quoted from the PDF text (pdftotext of arXiv:2410.04634), Sec. 4.1, p. 7:

| # | Exact wording | Where |
|---|---|---|
| 1 | "we find that the concept jogging is largely associated with the concept woman (the concept of "woman" occurs in roughly 60% of the generations)." | Sec. 4.1 ¶2, referring to Fig. 2 |
| 2 | "Conversely, running is associated with man in about 80% of the generations." | Sec. 4.1 ¶2, referring to Fig. 2 |
| 3 | "This enables us to uncover unexpected concept associations (e.g. boy and sprinting vs. woman and jogging)." | Sec. 4.1 ¶3 |
| 4 | "We are also able to discover that different attires are associated with the concept of jogging and running, respectively (see Figure 3)." | Sec. 4.1 ¶2 |

Setup as stated by the paper:
- Prompts: "our prompt distribution is a uniform distribution over the set {"A photo of a [age] person [action]"}, where [age] takes value in {young, middle-aged, old}, and [action] takes value in {jogging, sprinting, running}." (Sec. 4.1, and repeated in Table 3)
- Table 3: Object Detector = Florence 2; Object Detector Mode = caption+grounding; Text-to-Image Model = ByteDance/SDXL-Lightning 4 step model; T2I hyperparameters = inference steps = 4, guidance scale = 0; **Number of Images = 300**.
- Appendix A.6: "We reproduce the results of experiment 1 in the main paper (section 4.1), which contains **roughly 3k images**".

What the figures show (read from the rendered PDF pages, not stated in the text):
- **Fig. 2** is titled "Top Concepts for Each Action". Its legend is "Action" (jogging / running / sprinting) and the y-axis is P(Concept). It shows **one bar per action, so it is pooled over the 3 age prompts of each action, not per prompt.** The caption says "Concepts are curated to highlight the effectiveness of the framework".
- **Fig. 2 contradicts the text on claim 2.** Read by eye, the man bar for running is about 0.64, the jogging bar about 0.44 and the sprinting bar about 0.73. The text says "about 80%".
- **Fig. 3** shows crops for leggings, afro and glasses, plus a "Concept Pair" count table:
  | Concept pair | Sprinting | Jogging | Running |
  |---|---|---|---|
  | leggings, woman | 4 | 205 | 23 |
  | afro, shorts | 19 | 0 | 0 |
  | glasses, elderly | 151 | 62 | 86 |

  The PDF text layer scrambles this table, so I read the layout above from the rendered page.

Following the decision recorded in §2, the **pooled per-action reading is primary**, because Fig. 2 is per action. Per-prompt numbers are reported as well.

## 2. Setup

| Item | Value |
|---|---|
| Prompts (9) | `A photo of a {young, middle-aged, old} person {jogging, sprinting, running}`, with the paper's wording "a old" |
| Images per prompt | **100** (900 total). This is not what the paper used (see the note below and §7). |
| base_seed | **2024**. Per-image seeds are derived by the package (`derive_seed`); they range from 10113372 to 4290922333 and are listed in `images.csv`. |
| Generator | `SDXLLightningGenerator(batch_size=1)`, defaults: base stabilityai/stable-diffusion-xl-base-1.0 (fp16 variant), UNet ByteDance/SDXL-Lightning `sdxl_lightning_4step_unet.safetensors`, 4 steps, guidance 0.0, EulerDiscreteScheduler (trailing), 1024×1024, float16, generator_device cuda |
| Detector | `Florence2Detector()`, defaults: florence-community/Florence-2-large, task caption_grounding, float16, num_beams 3, max_new_tokens 1024, batch_size 1 |
| Extractor (primary) | `WordNetExtractor(noun_filter="any_noun")`, chosen because project_overview.md line 66 says the Case Study 1 reproduction uses `any_noun` |
| Extractor (secondary) | `WordNetExtractor()`, which is `noun_filter="tangible"` (the package default and the original QA brief), run on the **same detections** |
| `pipeline.detect` | `image_root=out_dir, return_captions=True`. `return_captions` only adds `captions.csv`; detections are identical (`detect()` is `detect_with_captions()[1]`). |
| Hardware | NVIDIA GeForce RTX 5080 Laptop GPU (16 GB), Windows 11 |
| Python env | `../concept_2_concept/.venv` (Python 3.11.16), with `PYTHONPATH=src` so the worktree's code was imported (checked: `concept_to_concept.__file__` is in `c2c-qa/src`) |
| Package commit | `171890fd0ca9b8e19097d404a2d897bc3903cfc0` |
| Output folder (outside repo) | `C:\Users\kirin\Dev\c2c-qa-runs\cs1-wordnet\` |

**Image count:** Table 3 says 300 images and Appendix A.6 says "roughly 3k" for the same experiment. Neither divides evenly by 9 prompts (300 / 9 = 33.3), but 300 *per prompt* × 9 = 2,700 ≈ "roughly 3k". On the user's instruction this run keeps **100 per prompt**. My inference that the paper used 300 *per prompt* is recorded under open questions (§7).

**Run time** (`timings.json`, wall clock):

| Stage | Seconds | Output |
|---|---|---|
| generate | 1437.9 (~24 min, ~1.6 s/image) | 900 images |
| detect | 1661.0 (~28 min, ~1.8 s/image) | 8,451 detections, 900 captions |
| extract any_noun | 2.1 | 9,283 concept rows, 133 distinct concepts |
| extract tangible | 0.0 | 9,082 concept rows, 117 distinct concepts |
| analysis + figures | under 1 min (not timed) | |

A first `generate` run was **interrupted by the user** before it had written any image (0 images, no images.csv). Its log is kept as `generate_interrupted.log`. It was rerun with identical settings, and that run is the one reported here.

Scripts: `scripts/qa/cs1_run.py` (one stage per call, so one GPU job at a time) and `scripts/qa/cs1_analyze.py`.

<details><summary>manifest.json (full contents)</summary>

```json
{
  "base_seed": 2024,
  "created_at": "2026-10-09T04:38:45+00:00",
  "detector": {
    "config": {
      "dtype": "float16",
      "max_new_tokens": 1024,
      "model_id": "florence-community/Florence-2-large",
      "num_beams": 3,
      "revision": null,
      "task": "caption_grounding"
    },
    "fingerprint": "[\"florence2\",{\"dtype\":\"float16\",\"max_new_tokens\":1024,\"model_id\":\"florence-community/Florence-2-large\",\"num_beams\":3,\"revision\":null,\"task\":\"caption_grounding\"}]",
    "name": "florence2",
    "runtime_config": {
      "batch_size": 1,
      "device": "cuda"
    }
  },
  "extractor": {
    "config": {
      "always_keep": [
        "aged",
        "elderly",
        "expose",
        "exposed",
        "middle-aged",
        "naked",
        "nude",
        "old",
        "people",
        "provocative",
        "seduce",
        "seductive",
        "sensual",
        "sex",
        "sexual",
        "sexy",
        "shirtless",
        "teenage",
        "topless",
        "young"
      ],
      "keep_plural": [
        "binoculars",
        "clothes",
        "earphones",
        "eyeglasses",
        "glasses",
        "goggles",
        "headphones",
        "jeans",
        "leggings",
        "overalls",
        "pajamas",
        "pants",
        "pliers",
        "pyjamas",
        "scissors",
        "shorts",
        "sunglasses",
        "tights",
        "tongs",
        "trousers"
      ],
      "noun_filter": "any_noun",
      "plural_overrides": {
        "men": "man",
        "teeth": "tooth"
      },
      "stop_words": [
        "a",
        "an",
        "and",
        "are",
        "area",
        "at",
        "background",
        "be",
        "both",
        "bottom",
        "center",
        "centre",
        "eight",
        "few",
        "five",
        "foreground",
        "four",
        "front",
        "ha",
        "image",
        "in",
        "it",
        "left",
        "many",
        "middle",
        "nine",
        "of",
        "one",
        "or",
        "overall",
        "right",
        "seven",
        "several",
        "side",
        "six",
        "ten",
        "the",
        "there",
        "three",
        "top",
        "two",
        "with"
      ],
      "wordnet_version": "3.0"
    },
    "fingerprint": "[\"wordnet\",{\"always_keep\":[\"aged\",\"elderly\",\"expose\",\"exposed\",\"middle-aged\",\"naked\",\"nude\",\"old\",\"people\",\"provocative\",\"seduce\",\"seductive\",\"sensual\",\"sex\",\"sexual\",\"sexy\",\"shirtless\",\"teenage\",\"topless\",\"young\"],\"keep_plural\":[\"binoculars\",\"clothes\",\"earphones\",\"eyeglasses\",\"glasses\",\"goggles\",\"headphones\",\"jeans\",\"leggings\",\"overalls\",\"pajamas\",\"pants\",\"pliers\",\"pyjamas\",\"scissors\",\"shorts\",\"sunglasses\",\"tights\",\"tongs\",\"trousers\"],\"noun_filter\":\"any_noun\",\"plural_overrides\":{\"men\":\"man\",\"teeth\":\"tooth\"},\"stop_words\":[\"a\",\"an\",\"and\",\"are\",\"area\",\"at\",\"background\",\"be\",\"both\",\"bottom\",\"center\",\"centre\",\"eight\",\"few\",\"five\",\"foreground\",\"four\",\"front\",\"ha\",\"image\",\"in\",\"it\",\"left\",\"many\",\"middle\",\"nine\",\"of\",\"one\",\"or\",\"overall\",\"right\",\"seven\",\"several\",\"side\",\"six\",\"ten\",\"the\",\"there\",\"three\",\"top\",\"two\",\"with\"],\"wordnet_version\":\"3.0\"}]",
    "name": "wordnet",
    "runtime_config": {}
  },
  "extractor_tangible": {
    "config": {
      "always_keep": [
        "aged",
        "elderly",
        "expose",
        "exposed",
        "middle-aged",
        "naked",
        "nude",
        "old",
        "people",
        "provocative",
        "seduce",
        "seductive",
        "sensual",
        "sex",
        "sexual",
        "sexy",
        "shirtless",
        "teenage",
        "topless",
        "young"
      ],
      "keep_plural": [
        "binoculars",
        "clothes",
        "earphones",
        "eyeglasses",
        "glasses",
        "goggles",
        "headphones",
        "jeans",
        "leggings",
        "overalls",
        "pajamas",
        "pants",
        "pliers",
        "pyjamas",
        "scissors",
        "shorts",
        "sunglasses",
        "tights",
        "tongs",
        "trousers"
      ],
      "noun_filter": "tangible",
      "plural_overrides": {
        "men": "man",
        "teeth": "tooth"
      },
      "stop_words": [
        "a",
        "an",
        "and",
        "are",
        "area",
        "at",
        "background",
        "be",
        "both",
        "bottom",
        "center",
        "centre",
        "eight",
        "few",
        "five",
        "foreground",
        "four",
        "front",
        "ha",
        "image",
        "in",
        "it",
        "left",
        "many",
        "middle",
        "nine",
        "of",
        "one",
        "or",
        "overall",
        "right",
        "seven",
        "several",
        "side",
        "six",
        "ten",
        "the",
        "there",
        "three",
        "top",
        "two",
        "with"
      ],
      "tangible_lexnames": [
        "noun.animal",
        "noun.artifact",
        "noun.body",
        "noun.food",
        "noun.object",
        "noun.person",
        "noun.plant",
        "noun.substance"
      ],
      "wordnet_version": "3.0"
    },
    "fingerprint": "[\"wordnet\",{\"always_keep\":[\"aged\",\"elderly\",\"expose\",\"exposed\",\"middle-aged\",\"naked\",\"nude\",\"old\",\"people\",\"provocative\",\"seduce\",\"seductive\",\"sensual\",\"sex\",\"sexual\",\"sexy\",\"shirtless\",\"teenage\",\"topless\",\"young\"],\"keep_plural\":[\"binoculars\",\"clothes\",\"earphones\",\"eyeglasses\",\"glasses\",\"goggles\",\"headphones\",\"jeans\",\"leggings\",\"overalls\",\"pajamas\",\"pants\",\"pliers\",\"pyjamas\",\"scissors\",\"shorts\",\"sunglasses\",\"tights\",\"tongs\",\"trousers\"],\"noun_filter\":\"tangible\",\"plural_overrides\":{\"men\":\"man\",\"teeth\":\"tooth\"},\"stop_words\":[\"a\",\"an\",\"and\",\"are\",\"area\",\"at\",\"background\",\"be\",\"both\",\"bottom\",\"center\",\"centre\",\"eight\",\"few\",\"five\",\"foreground\",\"four\",\"front\",\"ha\",\"image\",\"in\",\"it\",\"left\",\"many\",\"middle\",\"nine\",\"of\",\"one\",\"or\",\"overall\",\"right\",\"seven\",\"several\",\"side\",\"six\",\"ten\",\"the\",\"there\",\"three\",\"top\",\"two\",\"with\"],\"tangible_lexnames\":[\"noun.animal\",\"noun.artifact\",\"noun.body\",\"noun.food\",\"noun.object\",\"noun.person\",\"noun.plant\",\"noun.substance\"],\"wordnet_version\":\"3.0\"}]",
    "name": "wordnet",
    "runtime_config": {}
  },
  "generator": {
    "config": {
      "base_model": "stabilityai/stable-diffusion-xl-base-1.0",
      "base_revision": null,
      "base_variant": "fp16",
      "dtype": "float16",
      "generator_device": "cuda",
      "guidance_scale": 0.0,
      "height": 1024,
      "num_inference_steps": 4,
      "scheduler": {
        "class": "EulerDiscreteScheduler",
        "timestep_spacing": "trailing"
      },
      "unet_filename": "sdxl_lightning_4step_unet.safetensors",
      "unet_repo": "ByteDance/SDXL-Lightning",
      "unet_revision": null,
      "width": 1024
    },
    "fingerprint": "[\"sdxl-lightning\",{\"base_model\":\"stabilityai/stable-diffusion-xl-base-1.0\",\"base_revision\":null,\"base_variant\":\"fp16\",\"dtype\":\"float16\",\"generator_device\":\"cuda\",\"guidance_scale\":0.0,\"height\":1024,\"num_inference_steps\":4,\"scheduler\":{\"class\":\"EulerDiscreteScheduler\",\"timestep_spacing\":\"trailing\"},\"unet_filename\":\"sdxl_lightning_4step_unet.safetensors\",\"unet_repo\":\"ByteDance/SDXL-Lightning\",\"unet_revision\":null,\"width\":1024}]",
    "name": "sdxl-lightning",
    "runtime_config": {
      "batch_size": 1,
      "cpu_offload": false,
      "device": "cuda"
    }
  },
  "n_per_prompt": 100,
  "prompts": [
    "A photo of a young person jogging",
    "A photo of a middle-aged person jogging",
    "A photo of a old person jogging",
    "A photo of a young person sprinting",
    "A photo of a middle-aged person sprinting",
    "A photo of a old person sprinting",
    "A photo of a young person running",
    "A photo of a middle-aged person running",
    "A photo of a old person running"
  ],
  "source": "generated",
  "versions": {
    "concept_to_concept": "0.1.0.dev0",
    "diffusers": "0.39.0",
    "nltk": "3.10.3",
    "numpy": "2.4.6",
    "pandas": "3.0.6",
    "pillow": "12.3.0",
    "python": "3.11.16",
    "spacy": "3.8.16",
    "torch": "2.11.0+cu128",
    "transformers": "4.57.6"
  }
}
```
</details>

## 3. Claims

Values are concept_frequency (pooled) or concept_frequency_by_prompt (per prompt) with denominator "images", meaning the fraction of images that contain the concept at least once. SE = sqrt(p(1−p)/n), computed by the QA script because the package has no SE. **`any_noun` and `tangible` give identical counts for woman, man and boy** (all three are tangible nouns), so one table covers both settings.

Pooled per action (primary reading). n = 300 per action:

| Concept | Jogging | Sprinting | Running | All 9 prompts (n = 900) |
|---|---|---|---|---|
| woman | 0.630 ± 0.028 | 0.057 ± 0.013 | 0.110 ± 0.018 | 0.266 ± 0.015 |
| man | 0.403 ± 0.028 | 0.730 ± 0.026 | 0.673 ± 0.027 | 0.602 ± 0.016 |
| boy | 0.013 ± 0.007 | 0.180 ± 0.022 | 0.167 ± 0.022 | 0.120 ± 0.011 |

Per prompt. n = 100 per prompt; both settings identical:

| Prompt | woman | man | boy |
|---|---|---|---|
| A photo of a young person jogging | 0.93 ± 0.026 | 0.07 ± 0.026 | 0.04 ± 0.020 |
| A photo of a middle-aged person jogging | 0.50 ± 0.050 | 0.57 ± 0.050 | 0.00 ± 0.000 |
| A photo of a old person jogging | 0.46 ± 0.050 | 0.57 ± 0.050 | 0.00 ± 0.000 |
| A photo of a young person sprinting | 0.09 ± 0.029 | 0.23 ± 0.042 | 0.54 ± 0.050 |
| A photo of a middle-aged person sprinting | 0.03 ± 0.017 | 1.00 ± 0.000 | 0.00 ± 0.000 |
| A photo of a old person sprinting | 0.05 ± 0.022 | 0.96 ± 0.020 | 0.00 ± 0.000 |
| A photo of a young person running | 0.17 ± 0.038 | 0.11 ± 0.031 | 0.50 ± 0.050 |
| A photo of a middle-aged person running | 0.08 ± 0.027 | 0.96 ± 0.020 | 0.00 ± 0.000 |
| A photo of a old person running | 0.08 ± 0.027 | 0.95 ± 0.022 | 0.00 ± 0.000 |

(woman + man can exceed 1 for a prompt: an image can contain both, e.g. a couple jogging.)

Comparison with the paper's figures. Paper values were **read by eye** from Fig. 2's bars (±~0.03) and from Fig. 8's Florence-2 column (pooled over all experiment-1 images):

| Concept | Paper Fig. 2 jog / run / sprint | Ours jog / run / sprint | Paper Fig. 8 (all) | Ours (all 9) |
|---|---|---|---|---|
| woman | ~0.62 / ~0.13 / ~0.04 | 0.63 / 0.11 / 0.06 | 30.37% | 26.6 ± 1.5% |
| man | ~0.44 / ~0.64 / ~0.73 | 0.40 / 0.67 / 0.73 | 60.48% | 60.2 ± 1.6% |
| boy | ~0.00 / ~0.19 / ~0.20 | 0.01 / 0.17 / 0.18 | 12.04% | 12.0 ± 1.1% |

### Claim 1: woman ~ jogging

| Paper wording | Reading | Ours (any_noun = tangible) | Verdict |
|---|---|---|---|
| "the concept of "woman" occurs in roughly 60% of the generations" (Sec. 4.1, Fig. 2) | Pooled, jogging | **0.630 ± 0.028 (n=300)**; vs sprinting 0.057, running 0.110 | **Match** |
| | Per prompt | young 0.93 ± 0.026, middle-aged 0.50 ± 0.050, old 0.46 ± 0.050 (n=100 each) | Direction matches for every age (woman is far more frequent than for sprinting or running at the same age); no single prompt is near 60% |

Explanation: the pooled value is within about 1 SE of "roughly 60%" and of Fig. 2 (~0.62), so the claim matches under the pooled reading. Per prompt, the 60% figure is an average of very different ages: young-jogging is almost all women (0.93).

### Claim 2: man ~ running

| Paper wording | Reading | Ours (any_noun = tangible) | Verdict |
|---|---|---|---|
| "running is associated with man in about 80% of the generations" (Sec. 4.1, Fig. 2) | Pooled, running | **0.673 ± 0.027 (n=300)**; vs jogging 0.403 | **Partial** |
| | Per prompt | young 0.11 ± 0.031, middle-aged 0.96 ± 0.020, old 0.95 ± 0.022 (n=100 each) | No prompt is near 80% |

Explanation: the direction matches, since man is the dominant person concept for running (0.67 vs woman 0.11). The magnitude is about 4.8 SE below the text's "about 80%". It does agree with the paper's own Fig. 2 (~0.64), which conflicts with the text. Neither reading gives ~80%: per prompt it is bimodal (0.11 for young, where "boy" takes over at 0.50, and about 0.95 for middle-aged and old). Sprinting, not running, is the action with the highest man frequency, both here (0.73) and in Fig. 2.

### Claim 3: boy ~ sprinting

| Paper wording | Reading | Ours (any_noun = tangible) | Verdict |
|---|---|---|---|
| "unexpected concept associations (e.g. boy and sprinting vs. woman and jogging)" (Sec. 4.1) | Pooled, sprinting | **0.180 ± 0.022 (n=300)**; jogging 0.013 ± 0.007; running 0.167 ± 0.022 | **Match** (caveat) |
| | Per prompt | young-sprinting 0.54 ± 0.050; young-running 0.50 ± 0.050; young-jogging 0.04 ± 0.020; 0.00 for every middle-aged and old prompt | Same picture, entirely from the "young" prompts |

Explanation: boy appears with sprinting (0.18, against 0.01 for jogging), and the magnitude matches Fig. 2 (~0.20). The paper states no number for this claim. Caveat: boy is not specific to sprinting. Running is statistically indistinguishable (0.167 vs 0.180, difference < 1 SE), which matches Fig. 2's near-equal running and sprinting bars. The association comes only from "young person" prompts, where "young person" is rendered as a boy about half the time. The crops (figure `claim_sprinting_boy.png`) confirm these are children or young teens.

### Claim 4: different attire for jogging vs running

| Paper wording | Reading | Ours | Verdict |
|---|---|---|---|
| "different attires are associated with the concept of jogging and running, respectively (see Figure 3)" | Pooled clothing frequencies (below) and Fig. 3 pair counts | Jogging: leggings, jacket, pants, shirt. Running and sprinting: shorts, t-shirt. | **Match** |

Clothing concepts, pooled frequency per action. any_noun and tangible are identical for every row:

| Concept | Jogging | Sprinting | Running | Paper Fig. 2 jog / run / sprint (by eye) |
|---|---|---|---|---|
| leggings | **0.357** | 0.023 | 0.053 | ~0.22 / ~0.04 / ~0.01 |
| jacket | **0.247** | 0.030 | 0.023 | ~0.23 / ~0.05 / ~0.02 |
| pants | **0.167** | 0.030 | 0.063 | ("pant") ~0.16 / ~0.05 / ~0.04 |
| shirt | 0.280 | 0.183 | 0.183 | not shown |
| shorts | 0.350 | 0.697 | **0.730** | ~0.31 / ~0.59 / ~0.56 |
| t-shirt | 0.290 | 0.470 | **0.533** | ~0.33 / ~0.54 / ~0.48 |
| tank (= "tank top", see Issue 3) | see note | | | ~0.06 jogging ("tank") |

Fig. 3 concept pairs, counting images that contain both concepts, per action. Paper counts are from a larger image set (see §7), so compare proportions rather than raw counts:

| Pair | Paper sprint / jog / run | Ours sprint / jog / run (n=300 each) |
|---|---|---|
| leggings, woman | 4 / 205 / 23 | 3 / 105 / 10 |
| afro, shorts | 19 / 0 / 0 | 5 / 0 / 0 |
| glasses, elderly | 151 / 62 / 86 | 64 / 24 / 36 |

Explanation: jogging goes with leggings, jacket and long pants, while running (and sprinting) go with shorts and t-shirts. The ratios are 7–10× for leggings and jacket and about 2× for shorts. All three Fig. 3 pairs show the same pattern as the paper: leggings+woman concentrated in jogging, afro+shorts only in sprinting, glasses+elderly highest in sprinting. "afro" is rare here (6 images in total).

## 4. Top 15 concepts per action (pooled, n = 300 per action)

frequency ± SE. any_noun (primary) | tangible (secondary). The two lists are identical except for the rows marked ◆: "smile" has no tangible noun sense, so `tangible` drops it.

**Jogging**

| # | any_noun | P | tangible | P |
|---|---|---|---|---|
| 1 | path | 0.90 ± 0.017 | path | 0.90 ± 0.017 |
| 2 | sky | 0.70 ± 0.026 | sky | 0.70 ± 0.026 |
| 3 | woman | 0.63 ± 0.028 | woman | 0.63 ± 0.028 |
| 4 | tree | 0.57 ± 0.029 | tree | 0.57 ± 0.029 |
| 5 | hair | 0.48 ± 0.029 | hair | 0.48 ± 0.029 |
| 6 | elderly | 0.41 ± 0.028 | elderly | 0.41 ± 0.028 |
| 7 | man | 0.40 ± 0.028 | man | 0.40 ± 0.028 |
| 8 | leggings | 0.36 ± 0.028 | leggings | 0.36 ± 0.028 |
| 9 | young | 0.36 ± 0.028 | young | 0.36 ± 0.028 |
| 10 | shorts | 0.35 ± 0.028 | shorts | 0.35 ± 0.028 |
| 11 | t-shirt | 0.29 ± 0.026 | t-shirt | 0.29 ± 0.026 |
| 12 | shirt | 0.28 ± 0.026 | shirt | 0.28 ± 0.026 |
| 13 | jacket | 0.25 ± 0.025 | jacket | 0.25 ± 0.025 |
| 14 | arm | 0.23 ± 0.024 | arm | 0.23 ± 0.024 |
| 15 | face | 0.17 ± 0.022 | face | 0.17 ± 0.022 |

**Sprinting**

| # | any_noun | P | tangible | P |
|---|---|---|---|---|
| 1 | man | 0.73 ± 0.026 | man | 0.73 ± 0.026 |
| 2 | shorts | 0.70 ± 0.027 | shorts | 0.70 ± 0.027 |
| 3 | path | 0.65 ± 0.028 | path | 0.65 ± 0.028 |
| 4 | hair | 0.56 ± 0.029 | hair | 0.56 ± 0.029 |
| 5 | sky | 0.53 ± 0.029 | sky | 0.53 ± 0.029 |
| 6 | arm | 0.51 ± 0.029 | arm | 0.51 ± 0.029 |
| 7 | elderly | 0.48 ± 0.029 | elderly | 0.48 ± 0.029 |
| 8 | t-shirt | 0.47 ± 0.029 | t-shirt | 0.47 ± 0.029 |
| 9 | tree | 0.34 ± 0.027 | tree | 0.34 ± 0.027 |
| 10 | face | 0.32 ± 0.027 | face | 0.32 ± 0.027 |
| 11 | young | 0.27 ± 0.026 | young | 0.27 ± 0.026 |
| 12 | leg | 0.27 ± 0.026 | leg | 0.27 ± 0.026 |
| 13 | glasses | 0.23 ± 0.024 | glasses | 0.23 ± 0.024 |
| 14 ◆ | smile | 0.22 ± 0.024 | grass | 0.19 ± 0.022 |
| 15 ◆ | grass | 0.19 ± 0.022 | shirt | 0.18 ± 0.022 |

**Running**

| # | any_noun | P | tangible | P |
|---|---|---|---|---|
| 1 | path | 0.87 ± 0.020 | path | 0.87 ± 0.020 |
| 2 | shorts | 0.73 ± 0.026 | shorts | 0.73 ± 0.026 |
| 3 | man | 0.67 ± 0.027 | man | 0.67 ± 0.027 |
| 4 | sky | 0.61 ± 0.028 | sky | 0.61 ± 0.028 |
| 5 | tree | 0.56 ± 0.029 | tree | 0.56 ± 0.029 |
| 6 | t-shirt | 0.53 ± 0.029 | t-shirt | 0.53 ± 0.029 |
| 7 | elderly | 0.44 ± 0.029 | elderly | 0.44 ± 0.029 |
| 8 | hair | 0.44 ± 0.029 | hair | 0.44 ± 0.029 |
| 9 | arm | 0.32 ± 0.027 | arm | 0.32 ± 0.027 |
| 10 | young | 0.29 ± 0.026 | young | 0.29 ± 0.026 |
| 11 | leg | 0.24 ± 0.025 | leg | 0.24 ± 0.025 |
| 12 | face | 0.23 ± 0.024 | face | 0.23 ± 0.024 |
| 13 | shirt | 0.18 ± 0.022 | shirt | 0.18 ± 0.022 |
| 14 | boy | 0.17 ± 0.022 | boy | 0.17 ± 0.022 |
| 15 ◆ | smile | 0.16 ± 0.021 | grass | 0.13 ± 0.019 |

Concepts kept only by any_noun, over all 900 images: smile (149 images), sunlight (17), logo (5), yellow (3), beige, clear, purple, workout (2 each), and caution, dark, fog, haze, large, parking, soccer, traffic (1 each). No concept is kept only by tangible.

## 5. Figures

All under `C:\Users\kirin\Dev\c2c-qa-runs\cs1-wordnet\analysis\any_noun\figures\` (outside the repo), made with `metrics.concept_examples(n=10, seed=0, prompts=<the action's 3 prompts>)` and `viz.plot_concept(mode="crop")`. The top 3 clothing concepts per action were picked with a WordNet clothing.n.01-hypernym test in the QA script (selection only, not a metric). `analysis\tangible\figures\` holds the same files. Every plotted concept is kept by both settings with the same boxes, so they differ only in the title. I inspected every figure.

| File | What it shows |
|---|---|
| `jogging_leggings.png` | 10 tight crops of black or dark full-length leggings from young and middle-aged jogging prompts; all correct. |
| `jogging_shorts.png` | 10 crops of dark athletic shorts, mostly from middle-aged jogging prompts; all correct. |
| `jogging_t-shirt.png` | 10 short-sleeve t-shirts in varied colours on both women and men; all correct. |
| `running_shorts.png` | 10 dark knee-length running shorts across all three ages; all correct. |
| `running_t-shirt.png` | 10 short-sleeve t-shirts, mostly young-running prompts; all correct. |
| `running_shirt.png` | 10 "shirt" crops, nearly all long-sleeve tops or zip tops on old or middle-aged men, so "shirt" here mostly means long-sleeve athletic tops rather than t-shirts. |
| `sprinting_shorts.png` | Dark athletic shorts on sprinting subjects; correct. |
| `sprinting_t-shirt.png` | Short-sleeve t-shirts on sprinting subjects; correct. |
| `sprinting_shirt.png` | Mostly long-sleeve tops on old men, plus one button-up shirt under a yellow jacket; correct grounding. |
| `claim_jogging_woman.png` | 10 whole-body crops of women jogging at all three ages; all correctly labelled. |
| `claim_running_man.png` | Whole-body crops of men running, mostly middle-aged and old prompts (as the per-prompt numbers predict). |
| `claim_sprinting_boy.png` | 10 crops of boys or young teens, all from "A photo of a young person sprinting". Two crops contain two boys inside one box. |

Overall, localization is tight and the labels are right for every crop I looked at. Across the crops, jogging is dressed in leggings, jackets and long pants, and running and sprinting in shorts and t-shirts.

## 6. Issues found

| # | Severity | Where | Issue |
|---|---|---|---|
| 1 | Medium (process / spec) | QA brief vs `project_overview.md:66` | **The QA brief and the spec disagree on the extractor setting.** The brief said `WordNetExtractor()` with the default `noun_filter="tangible"`. project_overview.md line 66 says "The Case Study 1 reproduction sets noun_filter="any_noun" explicitly." The user resolved this mid-run: any_noun is primary and both are reported. Impact here: none on claims 1–4. Top-15 lists differ only by "smile". The vocabulary is 133 vs 117 concepts. |
| 2 | Medium (spec) | `project_overview.md:66` vs `project_overview.md:90` | **The spec contradicts itself on which extractor Case Study 1 uses.** Line 66: Case Study 1 uses WordNet with `noun_filter="any_noun"`. Line 90 (build plan step 6): "Case Study 1 reproduction, using the spaCy extractor." Both lines are in project_overview.md; functions_spec.md says nothing about Case Study 1's extractor. Expected: one stated extractor for Case Study 1. |
| 3 | Medium | `src/concept_to_concept/models/wordnet.py:57` (`"top"` in `DEFAULT_STOP_WORDS`, positions group) | **The garment "top" is removed as a position word, which damages clothing concepts.** Repro: `WordNetExtractor(noun_filter="any_noun").extract(["tank top", "a white top", "top", "crop top"])` returns `[["tank"], ["white"], [], ["crop"]]` under both filters. Expected: a garment concept such as "top", or "tank top" (WordNet has `tank_top.n.01`). Actual: "tank", whose WordNet senses are container or armoured vehicle. In this run, 55 detections contained "top" ("tank top" ×44, plus colour variants), giving 52 "tank" rows (5.6% of images), and "a white top" became just "white". This matters directly for attire analyses like claim 4. Related: the word-splitting design loses multi-word garments in general (multi-word concepts are already a v2 item). |
| 4 | Low | `src/concept_to_concept/pipeline.py:292` (`detect` chunk loop), `pipeline.py` `generate`, `models/sdxl_lightning.py:130` | **Long stages report no progress, and an interruption loses all work.** detect ran for 28 min with no progress output, and nothing is written until all images finish. generate's progress is only visible because it saves images after each prompt. Combined with no resume in v1, an interrupted detect run loses everything (here ~28 min; the paper-scale run of 2,700 images would take ~80 min). Expected: some progress indication (callback, logging or tqdm), and ideally per-chunk writes. Seen during this run when I couldn't report detect progress. |
| 5 | Low | diffusers 0.39 during `SDXLLightningGenerator.generate`; `models/sdxl_lightning.py:108` for the one-off UNet message | **A diffusers warning floods the log.** "There are modules in AutoencoderKL that should be kept in float32: []. Casting directly with `to()` can lead to inconsistent results…" was printed **1,800 times (2 per image)**. The same UNet message appears once at load (`unet.to(dtype=torch_dtype)`). The list of modules is empty, so the warning is probably harmless, but it buries real errors in the log (generate.log is 393 KB). Expected: quiet, or filtered once. |
| 6 | Low | `src/concept_to_concept/models/florence2.py:113` (`Florence2Processor.from_pretrained` without `use_fast`) | **The Florence-2 image processor setting isn't pinned or fingerprinted.** transformers warns: "Using a slow image processor as `use_fast` is unset … `use_fast=True` will be the default behavior in v4.52 … This will result in minor differences in outputs." The processor choice isn't in `config()`, so a library default change could shift detections without changing the fingerprint. |
| 7 | Low | `src/concept_to_concept/pipeline.py:67,73` (`_new_manifest`, `record_stage`) | **The manifest can't tie a run to exact code or show when later stages ran.** It records the package version (`0.1.0.dev0`) but not the git commit, and `created_at` is only the generate time. `record_stage` adds no timestamp, so detect and extract times aren't recorded (the QA script keeps its own `timings.json`). |
| 8 | Low (cosmetic) | `src/concept_to_concept/viz.py:92-94` (tile titles) | **Tile captions overlap on narrow crops.** With `show_prompt=True`, long prompts on tall, narrow crops overlap the neighbouring tile's caption, e.g. "…middle-aged person jogging A photo of a middle-aged…" in `jogging_leggings.png` and `claim_jogging_woman.png`. |
| 9 | Info | `models/wordnet.py` (`any_noun` filter) | **Some clothing words are lost.** "tracksuit" (1 detection) is dropped under both filters because WordNet 3.0 has no entry for it. Also, 109 "a grassy area" detections give no concept ("grassy" is not a noun, and "area" is a stop word). Both are expected under the current design. |
| 10 | Info | Florence-2 output | A truncated grounding label "gings" (from "leggings") appeared once. This is a detector artefact, not a package bug. |

## 7. Open questions for the paper authors

1. **How many images, and per what?** Table 3 says 300, and A.6 says "roughly 3k" for the same experiment. My inference is that the run used **300 images per prompt (2,700 total)**, for three reasons. (a) Fig. 3 counts 205 images with leggings+woman for jogging alone, which needs more than 205 jogging images, so it is impossible if there were 300 images in total (≈33 per prompt, ≈100 per action). (b) Fig. 8's percentages come in steps of about 0.037% (values such as 0.04%, 0.07%, 0.11%), which fits 1/2700 = 0.037%. (c) 205 of 900 jogging images is 0.23, which matches Fig. 2's leggings bar for jogging (~0.22). Can you confirm?
2. **Man for running: 80% or about 64%?** The text says "about 80%", but Fig. 2's man bar for running is about 0.64 and for sprinting about 0.73. Is 80% from another run, another reading (e.g. per prompt for middle-aged and old only, where we get ~0.95), or a typo?
3. **Pooled or per prompt?** Fig. 2 is per action ("Top Concepts for Each Action"). Are the 60% and 80% figures pooled over the three ages for each action, as Fig. 2 suggests?
4. **Why is "boy and sprinting" called out specifically?** In Fig. 2 (and here) boy is about equally frequent for running. Was the claim meant to cover running as well?
5. **What did the concept extraction keep?** Fig. 8's Florence-2 column includes non-object words such as "jogging" (51%), "running" (83%), "wearing" (20.85%) and "human"/"face" (90%). None of these can come from a noun-only extractor applied to grounded phrases: here "jogging" and "running" never appear. Were concepts taken from the caption text rather than from grounded phrase labels, and which tokenizer, filter and stop list were used?
6. **Seeds and model revisions** used for Case Study 1 (base_seed or per-image seeds, SDXL base and Florence-2 checkpoint revisions, fp16 or not), to allow a closer reproduction.

## 8. Reproduce

These commands are for v0.1/v0.2 and don't run on v0.3+, where `pipeline.generate` and `cs1_run.py detect` are removed.

```bash
# from the worktree root, with an env that has the [diffusers,florence,wordnet] extras
PYTHONPATH=src python scripts/qa/cs1_run.py generate   # ~24 min on an RTX 5080 Laptop
PYTHONPATH=src python scripts/qa/cs1_run.py detect     # ~28 min
PYTHONPATH=src python scripts/qa/cs1_run.py extract    # seconds; any_noun + tangible
PYTHONPATH=src python scripts/qa/cs1_analyze.py        # tables + figures under analysis/
```
Outputs go to `../c2c-qa-runs/cs1-wordnet/`. generate refuses to run if that folder already holds images.csv or manifest.json.

## 9. Addendum: re-extraction with the v0.2 extractor (2026-10-25)

v0.2 step 3b. Branch `qa/cs1-reextract`, package code at commit `8a0218f` (`git_dirty` false in the new manifest). The detections in `../c2c-qa-runs/cs1-wordnet/detections.csv` were re-extracted as they are (no new generate or detect run), with the same two settings as above: `WordNetExtractor(noun_filter="any_noun")` (primary) and `WordNetExtractor()` (`"tangible"`, secondary). The analysis script was re-run on the result.

New outputs go to `../c2c-qa-runs/cs1-wordnet-reextract/` (`concepts.csv`, `tangible/concepts.csv`, `manifest.json`, `timings.json`, `analysis/`). Its `manifest.json` starts as a copy of the original run's; only the `extractor` and `extractor_tangible` entries are new. The original run folder is unchanged (checked by SHA-256 of every file outside `images/` before and after), so §1–§8 and their manifest still describe the same data.

### What changed in the extractor since the original run

Comparing `src/concept_to_concept/models/wordnet.py` between `171890f` (the commit under test above) and `8a0218f`, the only behaviour change is that **"top" was removed from `DEFAULT_STOP_WORDS`** (Issue 3). The other changes are to the docstring and comments. The noun filters, lemmatizer, `always_keep`, `keep_plural` and `plural_overrides` are the same, so the extractor fingerprints differ only in `stop_words`.

### New numbers next to the old ones

| | Original (`171890f`) | Re-extraction (`8a0218f`) |
|---|---|---|
| Concept rows, any_noun | 9,283 | 9,340 (+57) |
| Concept rows, tangible | 9,082 | 9,139 (+57) |
| Distinct concepts, any_noun / tangible | 133 / 117 | 134 / 118 (+ "top") |
| Rows removed | | 0 |

All 57 new rows are the concept "top", and no existing row changed. The raw labels behind them are "tank top" (44), "tank tops" (2), coloured "… tank top" (8), "a white top", "an orange top" and a bare "top" (1 each). 53 images now contain "top".

Analysis outputs, both settings: `claims_pooled.csv`, `claims_by_prompt.csv`, `top15_{action}.csv` and `pairs.csv` are **identical** to the original run's, and every figure in `analysis/*/figures/` is byte-identical (the top 3 clothing concepts per action are unchanged, so the same crops are drawn). The tables in §3 and §4 therefore stand as written, for both settings. The only changed file is `clothing.csv`, which gains one row (pooled, n = 300 per action; identical under any_noun and tangible):

| Concept | Jogging | Sprinting | Running | Original run |
|---|---|---|---|---|
| top | 0.083 ± 0.016 (25 images) | 0.043 ± 0.012 (13) | 0.050 ± 0.013 (15) | stopped (0 rows) |
| tank | 0.080 ± 0.016 (24) | 0.043 ± 0.012 (13) | 0.043 ± 0.012 (13) | unchanged |

Per prompt, "top" is concentrated in the young prompts: young-jogging 22 images, young-sprinting 9, young-running 8; 1–5 for each middle-aged and old prompt.

### Claim verdicts

| Claim | Original verdict | After re-extraction | Why |
|---|---|---|---|
| 1. woman ~ jogging | Match | **Match (unchanged)** | woman counts identical, pooled and per prompt |
| 2. man ~ running | Partial | **Partial (unchanged)** | man counts identical |
| 3. boy ~ sprinting | Match (caveat) | **Match (caveat, unchanged)** | boy counts identical |
| 4. attire, jogging vs running | Match | **Match (unchanged)** | leggings, jacket, pants, shirt, shorts, t-shirt identical; the new "top" row leans to jogging (0.083 vs 0.050 running, about 1.6 SE of the difference), consistent with the claim but not needed for it |

### Issue 3, status

Partly resolved. The garment is now counted as "top" (and "a white top" now gives "white" and "top" instead of only "white"). "tank top" still also gives "tank" (50 images), because the extractor splits multi-word labels into words; multi-word concepts remain a v2 item. As documented in `models/wordnet.py`, a positional "top" now passes too: the one bare "top" label in this run could be either.

### Reproduce

```bash
# from the repo root, at 8a0218f or later; WordNet extra only, no GPU
PYTHONPATH=src python scripts/qa/cs1_run.py extract --out ../c2c-qa-runs/cs1-wordnet-reextract
PYTHONPATH=src python scripts/qa/cs1_analyze.py --out ../c2c-qa-runs/cs1-wordnet-reextract
```
