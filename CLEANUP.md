# Cleanup list

Known problems in the code as inherited, found by reading it and by running the full pipeline locally (Windows 11, RTX 5080, Python 3.11, 2026-09-26). Line numbers refer to the code as extracted in commit `e79f36f`.

**Status:** *confirmed* = reproduced in a run; *read* = found by reading the code, not yet reproduced.

## Target users

Practitioners auditing **their own** text-to-image models and prompt datasets, not only people reproducing the paper. So the bring-your-own-images path (paper Application 2: detection on existing images) has to be a documented, first-class input, not demo scaffolding.

## Questions for the original author

- [ ] **Where must it run?** Local Jupyter and VS Code only, or Google Colab too? This affects how the widget frontend is built and tested, and how the GPU-heavy steps (generation, detection) are presented.
- [ ] **Should the widget run without a notebook?** Today it needs a notebook frontend (JupyterLab, VS Code, Colab), even if only a one-cell notebook. Would a command like `c2c view my_audit/`, which opens the widget as a standalone page in the browser (e.g. via Voilà or Solara), make it easier for practitioners to adopt? It would be extra work, so probably after the cleanup.
- [ ] **Is image generation in scope?** Should the package ship `generate_images` (it would be an optional install, since diffusers is heavy), or should users bring their own images? Two of its four models can't currently be downloaded (P10). or should it just contain the widget and the analysis code, and maybe we provide the helper scripts downloaded from the google drive in the demo notebook?
- [ ] **Package name and ownership.** What name should it have on PyPI (currently `concept_association_tool` on TestPyPI, imported as `concept_to_concept`)? Who owns the PyPI project and publishes releases?
- [ ] **License.** The wheel has no license file or license metadata. Needed before publishing.
- [ ] **Upstream repo.** Is there one with the real `package.json` and build setup for the frontend?
- [ ] **Probability definition.** Is dividing by the number of detections (see B1) intended, or should it be the fraction of images? Also, for confidence_lift, should we divide by the row total for the analysis concept (the total number of i pairs with every j) or the number of images containing i?
- [ ] **Reproduction scope** What tests do we want to recreate? For now, is it sufficient to show it is working on the original demo notebook's use case? 
- [ ] **Models** what should the default generators and detectors be? 

## Bugs

- [ ] **B1. "Probabilities" use the wrong denominator** *(confirmed)*. [`__init__.py:125`](concept_to_concept/__init__.py#L125) divides by the total number of detections for the prompt instead of the number of images. In the 30-image run, `park` appears in 27/30 images (0.90), but Python sends 0.0765. The frontend multiplies by a hardcoded 10 ([`AssociatedConcepts.jsx:206`](js/components/AssociatedConcepts.jsx#L206), "Keep the original *10"), so the chart shows 0.765. That's only close because this run averaged about 11.8 concepts per image. With fewer than 10 per image, values come out too high and are clipped by the axis `max: 1` (line 201). With more, they come out too low. Ranking is unaffected. Fix: divide by the number of images in Python and remove the `* 10` (needs P7). The same denominator is used per prompt for persistence ([`__init__.py:152`](concept_to_concept/__init__.py#L152)), so those scores can be skewed too.
- [ ] **B2. Co-occurrence crashes on small datasets** *(confirmed)*. If no concept pair appears together more than 5 times, `get_high_cooc` returns a DataFrame with no columns, and [`utils.py:830`](concept_to_concept/utils.py#L830) raises `ValueError: Columns must be same length as key`. Reproduced with 2 images per prompt.
- [ ] **B3. spaCy model download uses the wrong interpreter** *(confirmed)*. [`clean_utils.py:42`](concept_to_concept/clean_utils.py#L42) runs a bare `"python"`, which can resolve to a different Python than the one running the code. It also needs `pip`, which uv-created venvs don't include. The model should be a declared dependency, with no download at import time.
- [ ] **B4. Only 2 image tiles for "young"** *(confirmed)*. "young" was the prompt value for 10 images, but the widget found 2 crops for it versus 10 for "elderly". Cause: Florence-2 labels the young joggers `woman`/`man`, and "young" appears in only 2 images' dense labels. Likewise, it never says `old` (0 images) and says `elderly` instead (19). Prompt variation values don't line up with detected concepts. See Q9.
- [ ] **B5. Re-running generation overwrites images and duplicates CSV rows** *(read)*. `global_idx` restarts at 0 on every run ([`utils.py:149`](utils.py#L149)), so image files get overwritten, while both CSVs are opened in append mode ([`utils.py:189`](utils.py#L189), [`florence2_utils.py:161`](florence2_utils.py#L161)).
- [ ] **B6. Default concepts can crash widget startup** *(read)*. `concept_one="elderly"` / `concept_two="young"` ([`__init__.py:46`](concept_to_concept/__init__.py#L46), [`:49`](concept_to_concept/__init__.py#L49)) are looked up in `__init__`. If a dataset doesn't contain them, this raises `KeyError`. It didn't trigger on the jogging data.
- [ ] **B7. Image cropping can crash** *(read)*. If an image matches via the caption fallback but none of its dense labels contain the concept, `random.sample([], 1)` raises `ValueError`. That happens outside the `try` in `crop_images` ([`clean_utils.py:902`](concept_to_concept/clean_utils.py#L902)).
- [ ] **B8. Stale CLIP cache is silently used** *(read)*. If `./clip_embeddings.npy` exists, it's loaded without checking that it matches the current labels ([`clean_utils.py:614`](concept_to_concept/clean_utils.py#L614)).

## Packaging and dependencies

- [ ] **P1.** Add `pyproject.toml`, and bring top-level [`utils.py`](utils.py) and [`florence2_utils.py`](florence2_utils.py) into the package. `utils` is too generic a top-level module name.
- [ ] **P2.** Declare the dependencies that are currently missing: `diffusers`, `accelerate`, `einops`, `timm`, `hf_xet`, `en_core_web_sm`. Remove the unused `easydict` import ([`demo_of_concept2concept_jupyter.py:38`](demo_of_concept2concept_jupyter.py#L38)).
- [ ] **P3.** Loosen the `transformers==4.49.0` pin only after checking Florence-2's remote code still works. It works with 4.49.0.
- [ ] **P4.** Pin Florence-2's `trust_remote_code` download to a specific revision ([`florence2_utils.py:39`](florence2_utils.py#L39)). Currently whatever code is on the Hugging Face repo gets executed.
- [ ] **P5.** Import each diffusion pipeline only when that model is selected ([`utils.py:57-64`](utils.py#L57-L64)). Today a `diffusers` version missing `LuminaText2ImgPipeline` breaks the whole module.
- [ ] **P6.** Don't download data at import time: `nltk.download("wordnet")` runs on every import ([`utils.py:326`](concept_to_concept/utils.py#L326), [`clean_utils.py:35`](concept_to_concept/clean_utils.py#L35)).
- [ ] **P7.** Rebuild the frontend. There's no `package.json` or build script. From the bundle: React 18.3.1, `@anywidget/react`, most likely MUI v6 (uses `@mui/material/Grid2`), MUI X Charts and Data Grid, esbuild. Exact versions are unknown.
- [ ] **P10. Two of the four generator models can't be downloaded as-is** *(checked 2026-09-26)*. `stable_diffusion` uses `stabilityai/stable-diffusion-2`, which Hugging Face reports as not found. Replace or drop it. `sd3_medium` (`stabilityai/stable-diffusion-3.5-medium`) is gated: users must accept the license and log in with an HF token. Document that.
- [ ] **P8.** Fix `__version__`, which looks up the package name `"widget"` ([`__init__.py:18`](concept_to_concept/__init__.py#L18)).
- [ ] **P9.** Turn the demo into a notebook that works outside Colab: `!pip`/`!gdown` lines, helper files fetched from Google Drive. Clear the outputs from the 18 MB `.ipynb`.

## Portability

- [ ] **X1.** CUDA is hardcoded even where a CPU fallback exists: [`utils.py:74`](utils.py#L74), [`florence2_utils.py:59`](florence2_utils.py#L59).
- [ ] **X2.** Model cache goes to the working directory (`cache_dir="./"`, [`utils.py:69`](utils.py#L69), [`florence2_utils.py:11`](florence2_utils.py#L11)). Use the standard Hugging Face cache or make it configurable.
- [ ] **X3.** CSVs store paths with mixed separators (`.../images\image_0.png`, [`utils.py:173`](utils.py#L173)). Store paths relative to the dataset folder, with `/`.
- [ ] **X4.** Image paths are resolved relative to the working directory, including the `"experiments/" +` prefix hack ([`clean_utils.py:917`](concept_to_concept/clean_utils.py#L917)). `processFilename` ([`__init__.py:242`](concept_to_concept/__init__.py#L242)) never matches anything.
- [ ] **X5.** `lemmed()` uses `multiprocessing.Pool` ([`utils.py:199`](concept_to_concept/utils.py#L199)). On Windows, a plain script that builds the widget needs an `if __name__ == "__main__":` guard, or it spawns workers endlessly. A pool is overkill for lemmatising a few hundred words.

## Code quality

- [ ] **Q1.** `utils.py` and `clean_utils.py` in the package duplicate many functions with small differences (e.g. `get_high_3`, `filter_df_by_label`, `get_agg_results`). `casestudy_utils.py` is imported but never used ([`__init__.py:8`](concept_to_concept/__init__.py#L8)).
- [ ] **Q2.** `spacy.load("en_core_web_sm")` runs 4 times at import ([`utils.py:327`](concept_to_concept/utils.py#L327), `:430`, `:474`, [`clean_utils.py:39`](concept_to_concept/clean_utils.py#L39)).
- [ ] **Q3.** Co-occurrence is computed twice during widget startup ([`__init__.py:93`](concept_to_concept/__init__.py#L93) and [`:183`](concept_to_concept/__init__.py#L183)).
- [ ] **Q4.** Leftover debug `print(self.concept_prompts)` dumps a large dict on every load ([`__init__.py:238`](concept_to_concept/__init__.py#L238)).
- [ ] **Q5.** Hardcoded word lists (stopwords, "tangible" overrides including an NSFW list at [`utils.py:147`](concept_to_concept/utils.py#L147), `exclude`/`clarify` for the jogging case study) are scattered through the analysis code. Collect them and make them configurable.
- [ ] **Q6.** Plotting helpers from the paper figures are mixed into library code. They write `topConcepts.pdf` / `temp.pdf` to the working directory.
- [ ] **Q7.** Bare `except:` clauses hide real errors (e.g. `extract_labels`).
- [ ] **Q8.** Unused bundled assets `chart-fix.js`, `chart-styles.css`, `charts.css` were left out on extraction. Confirm nothing needs them.
- [ ] **Q9. Concept extraction is word-level, with no phrase or synonym handling** *(confirmed)*. `extract_labels` ([`utils.py:177`](concept_to_concept/utils.py#L177)) splits labels into single words and drops only `the`/`a`/`at`/`with`. Words are then kept if WordNet gives them a tangible noun sense, lemmatised, and filtered by `DROP`. Effects seen in the reference run:
  - Phrases are broken up: "running shoe" and "woman running" both count toward `running`, and colours become concepts.
  - Synonyms stay separate: `footwear` 27 / `shoe` 10 / `sneaker` 3 images; `human` 26 / `person` 2.
  - The tangibility filter lets `in` and `or` through (WordNet: inch, indium), and only `DROP` removes them.
  - Misspellings from the detector (`leggins`) are silently dropped.
  - Potential future direction: hierarchical concepts, e.g., top level: "footwear", inspecting closer: "shoe", 'sneaker', inspecting closer: "red shoe", "jogging shoe", ....

  Consider noun-phrase extraction (spaCy noun chunks) and synonym merging (WordNet synsets or embeddings).

## Performance

- [ ] **F1.** About 11 s per image with SDXL-Lightning (4 steps) on an RTX 5080 Laptop. Expected about 1–2 s. Check for GPU memory spilling into system RAM, laptop power limits, or pipeline setup.
- [ ] **F2.** Widget startup took about 11 minutes on 30 images, including the first CLIP download. CLIP embeds every label × 22 templates one at a time ([`clean_utils.py:600`](concept_to_concept/clean_utils.py#L600)). Batch it.
- [ ] **F3.** `crop_images` sends image crops to the browser as nested Python lists of pixels, and [`ImageVis.jsx`](js/components/ImageVis.jsx) draws each pixel as its own SVG `<rect>`. That's roughly 10k DOM elements per tile, up to 20 tiles. Send encoded PNG/JPEG and render an `<img>` instead.
- [ ] **F4.** Deprecated diffusers usage: `from_config(repo_id)` ([`utils.py:81`](utils.py#L81)) will be removed in diffusers 1.0. Float16 is set with `.to()` instead of `torch_dtype`.

## Reference run

`experiments_full/` (git-ignored) holds the output of the unmodified pipeline: 3 age values × 10 images, SDXL-Lightning, Florence-2 `combo`. Use it to compare results before and after refactoring. Widget summary from that run: 110 co-occurrence pairs, 9 "surprising" pairs, top associated concepts `park`, `footwear`, `human`, `face`, `jogging`.
