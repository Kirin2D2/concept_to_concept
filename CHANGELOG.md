# Changelog

Rewrite of concept_to_concept, started on the orphan branch `rewrite`. The previous code is archived on branch `archive/pre-rewrite` (tag `v0-pre-rewrite`).

## Unreleased

### Docs: v0.3.1 follow-ups

Branch `docs/v0.3.1-fixes` off `origin/main` (`98a26e2`, PR #16 merged, tag `v0.3.1`). Docs only.

- `project_overview.md`: the overwrite paragraph contradicted itself (the v0.1 rule, which kept image files and named `generate`, next to the v0.3.1 parenthetical). It is now one statement of the current rule.
- `project_overview.md`, DiffusersGenerator: the pipeline class is needed early because `generate_and_detect` (not the removed `generate`) computes the fingerprint before the first `generate()` call.
- CHANGELOG v0.3.1: the review fixes' entry said they were on `release/v0.3.0` after `c62d5de`. They are on `fix/v0.3.0-review` off `d9c8fb2`.
- `scripts/qa/cs1_report.md`: a line above Reproduce says those commands are for v0.1/v0.2 and don't run on v0.3+.
- `project_overview.md`, logging and manifest paragraphs: they described the removed `generate`, with "from v0.3" notes added. They now describe what `generate_and_detect` does: one INFO line per chunk (images done of total, flagged so far), and its manifest fields (stage records for generator, safety checker and detector; base_seed, n_per_prompt, prompts, save, chunk_size, residency; `complete`, then n_images, n_flagged, n_saved).

### License

Branch `docs/readme-tutorial` off `origin/main` (`8c1255e`, PR #17 merged). This section and the README, Getting-started tutorial and Docs moved to `docs/` sections below are on it.

- New `LICENSE` at the repo root: MIT, `Copyright (c) 2026 Kirin Danek`. Before, the repo had no license, so by default nobody else could reuse the code.
- `pyproject.toml`: `license = "MIT"` and `license-files = ["LICENSE"]` under `[project]` (PEP 639 form), so the package metadata names the license and the wheel ships the file.

### README

- New `README.md`, a minimal starting point modelled on TransformerLens's: summary, install, quick start (`generate_and_detect`, `extract`, two metrics), links to `examples/cs1.ipynb` and `examples/metrics.ipynb` as tutorials, license.
- `pyproject.toml`: `readme` is now `README.md` (was `project_overview.md`), so the package's long description is the README.
- Citation section with the paper's BibTeX, as served by arXiv (`arxiv.org/bibtex/2410.04634`). No `CITATION.cff`: users are asked to cite the paper, not the package.

### Getting-started tutorial

- New `examples/getting_started.ipynb`, committed with its outputs. Sections, numbered as the steps of the intro table (0 setup; 1a generate and detect or 1b bring your own images; 2 extract; 3 measure and plot): intro (paper link; the example follows the paper's jogging × age study), setup (installs from GitHub in Colab, `pip install -e ".[all]"` locally; stops without a GPU; INFO logging), `generate_and_detect` (SDXL-Lightning + Florence-2, the paper's three jogging prompts × 8 images, `save="unflagged"`), `images_from_files` + `detect` on 6 of the saved images, `extract` (WordNet, default `noun_filter`), three metrics (`concept_frequency`, `concept_frequency_by_prompt`, `cooccurs_with(measure="conditional")`) with a pointer to `metrics.ipynb` and `docs/functions_spec.md` for the rest, `plot_top_concepts` and `plot_concept`, next steps (`DiffusersGenerator`, own datasets). Colab metadata asks for a T4 GPU. Not mentioned: Case Study 1 by name, the QA run.
- Setup hides the model libraries' warnings and progress bars (diffusers, transformers, `FutureWarning`); the package's own progress lines stay. The 1b table hides `image_path`, so no local path is in the saved outputs. The by-prompt table is put in the order of `PROMPTS` (young, middle-aged, old).
- Executed with `jupyter nbconvert --execute` on an RTX 5080 Laptop GPU: 24 images, 0 flagged by the safety checker. Two runs gave identical image IDs, captions, detections and frequencies. The image outputs were checked by a person, not by an agent. Not yet run: the Colab install and a T4 run (memory fit).
- `.gitignore`: the notebook's output folders `tutorial_run/` and `tutorial_files/`.
- README: Tutorials lists it first, with an "open in Colab" link. The Colab links resolve once the notebook is on `main`.
- **`examples/cs1.ipynb` moved out of the repo**, to the maintainer's QA records with the CS1 run data it reads (it also read `_pending_deletion/`, so it never ran outside this machine). `getting_started.ipynb` replaces it as the tutorial. Removed from the README's Tutorials; `docs/project_overview.md` v1.0 plan now ships `getting_started.ipynb` and `metrics.ipynb`. ROADMAP history lines and `functions_spec.md` SAFE GENERATION still name `examples/cs1.ipynb`: they record v0.2/v0.3.
- `examples/metrics.ipynb` stays (to become the fuller metrics demo that `getting_started.ipynb` points to). Its intro no longer points to `cs1.ipynb` and says the run data is not distributed, so the notebook is for reading, with `getting_started.ipynb` for running on your own data.

### Docs moved to `docs/`

- `functions_spec.md` and `project_overview.md` moved from the repo root to `docs/` (`git mv`), so the README is the entry point.
- References updated to the new paths: module docstrings in `__init__.py`, `ids.py`, `interfaces.py`, `metrics.py`, `pipeline.py` (4), `tables.py`, `models/sd_safety_checker.py`, `models/wordnet.py`; two markdown cells each in `examples/cs1.ipynb` and `examples/metrics.ipynb` (outputs untouched); `scripts/qa/v0.3_sizing.md`; and `scripts/qa/cs1_run.py`, whose docstring also drops a stale "line 66". Text only, no behaviour change.
- `docs/project_overview.md`, opening (was lines 1–8, written as the original task brief: "I recreated…", "I'd like to…", "the attached diagram"): rewritten as a present-tense statement of the package. Overview says what the package does and that it started from the paper's method and goes beyond it, with examples rather than a list (the sections below and `functions_spec.md` say where it differs). New Origins paragraph: the rewrite started 2026-10-08; the earlier recreation of the paper's code is archived on `archive/pre-rewrite` (tag `v0-pre-rewrite`) and is what "the old codebase" / "the old pipeline" mean in the file; these docs, not the paper, are the source of truth, and the paper is cited for its equations. Requirements and the widget note are reworded as statements; the diagram, which is not kept, is said to be written out in the stage sections and `functions_spec.md`. The later mentions of the old codebase (lines 30, 32, 67, 78, 80, 82 before this change) are unchanged: they give the reasons for current decisions. Nothing else in the file changed.
- **QA records moved out of the repo.** `scripts/qa/` is removed from the branch (`git rm`; the files stay in the history behind earlier tags). They are kept by the maintainer outside the repo and are available to collaborators on request: `cs3_report.md` with the CS3 run data; `cs1_report.md`, `cs1_run.py`, `cs1_analyze.py` with the CS1 run; `v0.3_sizing.md`, `v0.3_sizing.py`, `v0.3_gpu_checks.py` with the v0.3 GPU checks. The non-QA scripts (`diffusers_smoke.py`, `detector_regression.py`, `florence_parity.py`) stay.
  - `docs/project_overview.md` (CASE STUDIES) says once where QA records are and that they are cited as "QA record <file>"; every `scripts/qa/…` citation in both docs now reads that way. `functions_spec.md` SAFE GENERATION says the same and adds the hardware and date of the sizing measurements (RTX 5080 Laptop GPU, 16 GB, 2026-11-12).
  - Where a citation stood in for evidence, the evidence is now stated: the v2 box-less concepts item (both docs) says that in Case Study 3 none of the 1,300 images got a nudity concept while 27 captions said "shirtless" or "naked"; the comment in `models/_diffusers.py` gives the 1,800 warnings of the CS1 run; the comment in `models/sd_safety_checker.py` says all 396 tensors were compared. Comments only in code; no behaviour change.
  - `examples/cs1.ipynb` still cites `scripts/qa/cs1_report.md` (4 places): left for the tutorial rewrite.
- Left as written, since they record the state at the time: earlier CHANGELOG entries, `scripts/qa/cs1_report.md` and `scripts/qa/cs3_report.md` (they cite `project_overview.md` line numbers of that time). The two docs' references to each other are bare file names and still hold in the same folder.

### Docs: ROADMAP follow-up

Branch `docs/roadmap-followup` off `origin/main` (`0882d25`, PR #18 merged). `docs/project_overview.md` only.

- Opening: "It is released on pip at v1.0" read as if the release had happened; now "It will be released on pip at v1.0". The package is at v0.3.1 (git tags, no pip release).
- ROADMAP: new entry after v0.3 for PR #18 (LICENSE, README, docs moved to `docs/`, QA records out of the repo, `getting_started.ipynb` replacing `cs1.ipynb`).
- ROADMAP v1.0: `examples/metrics.ipynb` is reworked before the release into a runnable demo of every metric, on data a user can produce with `getting_started.ipynb`.
- ROADMAP v2 / LATER: optional CPU path for `getting_started.ipynb`, with sample images hosted outside git and downloaded in one cell.

## v0.3.1 (2026-11-13)

### Fixes from the v0.3.0 code review

Branch `fix/v0.3.0-review` off `origin/main` (`d9c8fb2`, PR #15 merged, tag `v0.3.0`). Six review findings, each checked against the code first. Not taken: stopping on an all-black image (kept: the pipeline's own checker is disabled and ours never changes pixels, so black can only be an fp16 NaN failure), and two efficiency items (per-chunk flagged count, `append_table` header re-read), deferred.

- **`scripts/qa/cs1_run.py` still called the removed `pipeline.generate`**, so `generate` failed with `AttributeError`. It now runs `generate_and_detect(..., save="unflagged", return_captions=True)` with `Florence2Detector()`, which writes the images, detections and captions tables and the detector's manifest stage itself. **The `detect` stage is removed**: detection is part of `generate_and_detect`, and `detect()` would fail on flagged images, which have no file. Timings are logged as `generate_and_detect`. `cs1_report.md`'s Reproduce section is left as written: it records how the v0.1/v0.2 run was made.
- **`images_from_files` dropped a `sd_checker_flagged` column of `df`** and wrote `<NA>` instead, because the name is in `IMAGES_COLUMNS` and so was neither carried nor passed through. It is now carried like `seed` (nullable boolean; non-boolean values raise). Without the column it stays `<NA>`.
- **The model's own safety checker ignored the generator's `variant`.** `DiffusersGenerator.safety_checker_source()` now returns `variant`, and `SDSafetyChecker` takes `variant=` and passes it to `from_pretrained`, so a model that ships only `safety_checker/model.fp16.safetensors` loads. `variant` is in `SDSafetyChecker.config()`, so **the `safety_checker` stage fingerprint changes for every run**, including the default checker (`variant: null`). Image and detection IDs don't change: the checker is not in them.
- **The checker now loads before anything is written to `out_dir`.** Its weights used to load on the first `check()`, after the incomplete manifest and header-only tables were written, so a failed load left a `complete: false` folder. New public `SDSafetyChecker.load()` (was `_load`); `generate_and_detect` calls it, if the checker has one, right after building it. Under `residency="swap"` the loaded checker is then moved to CPU RAM until step 3.
- **`residency="swap"`: a failed chunk moves generator, checker and detector back to CPU RAM** before the error is raised, instead of leaving them wherever they were. Best effort: a failed move is logged as a warning and doesn't replace the original error.
- **`overwrite` covers every file the package writes.** `generate_and_detect` and `images_from_files` now refuse an `out_dir` holding any of `images.csv`, `detections.csv`, `concepts.csv`, `captions.csv`, `manifest.json` or `images/{image_id}.png` (16 lowercase hex digits). Before, `images_from_files` checked only `images.csv` and `manifest.json`, and neither checked `concepts.csv` or the PNGs, so stale tables and images could sit next to a new run whose IDs they don't match. `overwrite=True` now deletes exactly those files and nothing else (other files in `out_dir` and `images/` stay). This reverses v0.1's "existing image files are not deleted". `images_from_files` deletes them only after reading its inputs, and raises `ValueError` if an input path is one of them.
- Tests: every new test fails on the v0.3.0 code. `functions_spec.md` (images table, SAFE GENERATION overwrite and residency, `safety_checker_source`, checker) and `project_overview.md` are updated.
- **GPU check** (RTX 5080 Laptop; torch 2.11.0+cu128, diffusers 0.39.0, transformers 4.57.6). The GPU-marked test passed (1 test; it is the only one). A real `variant="fp16"` load used `Yntec/PotaytoPotahto` at `4424c38a`, found by scanning the Hub: its `safety_checker/` ships only `model.fp16.safetensors`. Synthetic solid-colour images only; nothing was generated by a diffusion model, and no image was viewed.
  - With `variant="fp16"`, the checker loads fp16 weights on `cuda:0`, and `check()` returns one `bool` per image.
  - Without a variant (the v0.3.0 behaviour), loading raises `OSError` ("does not appear to have a file named … model.safetensors").
  - Through `generate_and_detect`, with a stub generator naming that checker: the run completes (`resident` and `swap`), and the manifest's `safety_checker` config records `variant: "fp16"`.
  - A checker that fails to load (no variant) leaves an earlier run's files byte-identical, even with `overwrite=True`, and doesn't create a new `out_dir`.
  - That checker flagged 1 of 3 solid-colour images directly and 2 of 3 in the run: false positives on featureless images, as noted for the CompVis weights.
  - Not covered: `DiffusersGenerator` naming such a checker from its own `model_index.json`. This repo's lists `safety_checker: [null, null]`, and the Hub scan for one that names the checker hit the rate limit (HTTP 429). That path is covered on CPU with a fake Hub.

### v0.3 release: v0.3.1

Branch `fix/v0.3.0-review` off `origin/main` (`d9c8fb2`, PR #15 merged, tag `v0.3.0`).

- Moved the Unreleased entry (the review fixes) under `v0.3.1`, dated 2026-11-13.
- Set the version to `0.3.1` (was `0.3.0`) in `pyproject.toml` and `__version__`.
- CPU tests: 224 passed. GPU-marked tests: 1 passed.

## v0.3.0 (2026-11-13)

### v0.3 spec: safe generation (`functions_spec.md`, `project_overview.md`, `scripts/qa/v0.3_sizing.*`)

Branch `spec/v0.3-safe-gen` off `origin/main` (`0e72c7b`). Docs and measurements only: nothing in `src/` changed, and nothing was generated (ROADMAP v0.3). The only code change is the deletion of `scripts/sdxl_parity.py`. The measurements read the existing CS1 images through the pipeline stages; no image was viewed.

- **New `functions_spec.md` section SAFE GENERATION.**
  - **`pipeline.generate_and_detect`** is the only generation path. Per chunk of (prompt, seed) pairs: generate → black-image check → safety checker → detect on the unfiltered images → save → append the chunk's rows to the table files → drop the chunk. Chunks stay in CPU RAM. `chunk_size` (default 32) is separate from the generator's and detector's `batch_size`.
  - **Partial results:** `manifest.json` is written first with `"complete": false` and the tables with headers only. Each chunk appends detections and captions, then images.csv (an image row only after its file and detections). At the end the manifest says `complete: true` with the counts. A crash leaves the finished chunks; resume stays v2. New `io.append_table`.
  - **`residency="resident"`** (default) or **`"swap"`**. Swap moves the generator, then the detector and checker, between CPU RAM and the GPU each chunk, so it needs optional `to(device)` methods on `Generator` and `Detector`. A generator too large for the GPU even alone (FLUX.1-class on 16 GB) isn't handled in v0.3.
  - **`save="none"`** (default: no image files, tables kept) or **`"unflagged"`**. A flagged image is never written: its `image_path` is null and `sd_checker_flagged` is True.
- **Breaking: `pipeline.generate` is removed.** Generating first and detecting later would drop flagged, never-written images from the audit without notice. `detect()` stays, for `images_from_files` and saved images, and raises for null paths. `scripts/diffusers_smoke.py` and the GPU cells of `examples/cs1.ipynb` move to `generate_and_detect` in the implementation.
- **`Generator.generate` is documented as internal**: it's the method a generator implements, called only by `generate_and_detect`. It is not renamed to `_generate`, which would mark the plug-in method as private.
- **`scripts/sdxl_parity.py` retired (deleted).** It was a one-off v0.2 check that generated with `Generator.generate`, without the checker. Older entries that mention it are left as written.
- **Safety checker, always on, with no parameter to disable or replace it.**
  - It is the model's own `StableDiffusionSafetyChecker` if the model ships one, otherwise diffusers' class with the CompVis weights. Those load from the safetensors copy in `CompVis/stable-diffusion-v1-4` (`133a221b`), whose tensors are bit-identical to `CompVis/stable-diffusion-safety-checker` (`cb41f3a2`, pickle only). Another checker class raises `NotImplementedError`.
  - **None of our generators ships one**, checked from the Hub's `model_index.json` files: SDXL base 1.0, SDXL-Lightning (UNet only), the SD 2.1 mirror (null), PixArt-alpha, SD3-medium and FLUX.1-dev.
  - A pipeline that ships a checker loads with `safety_checker=None`, so the pipeline can't black out images before detection.
  - New optional `Generator.safety_checker_source()`.
  - It is built by the private `pipeline._load_safety_checker(generator, device)` into `models/sd_safety_checker.py` `SDSafetyChecker`. Tests inject a fake checker with pytest's `monkeypatch` on that function, and the fake flags chosen synthetic images. That is the only way in; there is no public parameter. The real checker is tested on synthetic images for shapes and output type only.
  - The spec lists the checker's limits: whole-image verdict, no localization, sexual content only (17 + 3 fixed CLIP embeddings), a 224×224 centre crop, bypassable. Its recall on our generators is untested, and positive examples are deliberately not generated.
- **The checker is its own manifest stage** (`"safety_checker"`: id, revision, class, dtype, `always_on: true`), outside every generator's `config()` and fingerprint. **This reverses the v0.3 plan** ("the filter goes in config() and the fingerprint"): the image an ID names, and its detections, are the unfiltered sample, which doesn't depend on the checker. v0.3 keeps CS1's image IDs. The DiffusersGenerator paragraph and the IDS section say so.
- **Images table:** `image_path` is nullable. New column **`sd_checker_flagged`** (nullable boolean): the checker's verdict, not ground-truth NSFW, and `<NA>` for `images_from_files`. Every image is a row whether saved or not, so metrics count flagged images. `concept_examples` samples only saved images; `plot_concept` rejects null paths.
- **Black-image check** runs on the unfiltered image only, so a black image now always means a float16 NaN failure.
- **Moved to v2:** box-less, image-level concepts (`cs3_report.md` issue 1). Both ROADMAP entries are updated.
- **Florence-2 batch drift (found here, cause open, new v2 item). Counts below reproduced exactly in a second run of the committed script.** With `batch_size > 1`, an image's caption depends on the other images in its batch. It persists in float32 and with greedy decoding, and 8 identical copies give the batch-1 caption, so it is not float16 rounding. At batch 8 vs 1 on 48 CS1 images:
  - 42 captions differ;
  - 27 images keep the same WordNet concept set (mean Jaccard 0.92);
  - "shorts" is found in 33 images instead of 29.
  The detector `batch_size` default stays 1; the spec documents 8 as a faster option that changes results.
- **Measurements** (RTX 5080 Laptop, 16 GB), in `scripts/qa/v0.3_sizing.md`, by the new `scripts/qa/v0.3_sizing.py`:
  - weights: SDXL-Lightning 3.47 B parameters (6.94 GB fp16), Florence-2-large 0.78 B (1.55 GB), SD checker 0.30 B (0.61 GB), FLUX.1-dev transformer 11.9 B (23.8 GB);
  - Florence-2 at batch 1/2/4/8: 1.55–1.81 / 0.97–1.20 / 0.65–0.83 / 0.48–0.58 s per image over two runs, peak 1.8–4.8 GiB;
  - checker: about 15 ms forward per image (batch 1), 0.6 GiB, 0 of 900 CS1 images flagged;
  - CPU↔GPU moves: SDXL-Lightning 1.0–1.2 s to the GPU and 0.9–2.1 s back.
- **Proposed 16 GB defaults:** `residency="resident"` (8.6 GiB of weights), `chunk_size=32` (2–4% swap overhead), detector `batch_size=1`. SDXL's generation peak is unmeasured, since nothing may generate yet. It is the implementation's first GPU check, and it can change the residency default.

### v0.3 implementation: safe generation

Branch `feat/v0.3-safe-gen` off `origin/main` (`2964d70`, PR #13 merged). Implements `functions_spec.md` SAFE GENERATION.

- **New `models/sd_safety_checker.py` `SDSafetyChecker`:** diffusers' `StableDiffusionSafetyChecker` as a stage named `"sd-safety-checker"`.
  - Default weights: CompVis, from the safetensors copy in `CompVis/stable-diffusion-v1-4` at `133a221b`. It loads on the first `check()`.
  - `check(images)` returns one `bool` per image, in batches of 8 (runtime). It calls diffusers' own `forward()` and uses only the verdict.
  - `forward()` blacks out `images[idx]` for each flagged index, so it gets a `(B, 1, 1, 3)` placeholder, one entry per image, not full-size copies. A single shared placeholder would raise `IndexError` for any flagged image after the first; a test fails on it.
- **New `pipeline.generate_and_detect`.** **Breaking: `pipeline.generate` is removed.**
  - Per chunk: generate (once per prompt in the chunk) → black-image check (`RuntimeError`: a NaN failure) → checker → detect on the unfiltered images → save unflagged images (`save="unflagged"`) → append detections and captions, then images → drop the chunk.
  - `manifest.json` is written first with `complete: false`, with stage records for `generator`, `safety_checker` and `detector`. At the end it is rewritten with `complete: true` and `n_images`, `n_flagged`, `n_saved`. A crash leaves the finished chunks, and a rerun into that folder is refused with "an incomplete run".
  - `residency="swap"` moves models with their new `to(device)` methods. It is refused without them, or with `cpu_offload=True`. `SDSafetyChecker.to()` records where its weights are, and `check()` sends its inputs there rather than to its configured device.
  - The checker comes from the private `pipeline._load_safety_checker`: the model's own if `generator.safety_checker_source()` names one, otherwise the default. There is no public parameter to replace or disable it.
- **`detect()`:**
  - It shares its row-building with `generate_and_detect` (`_detect_rows`).
  - It raises `ValueError` for images without an `image_path`.
  - Box columns are now always float. Otherwise a chunk whose boxes happened to be integers was written as `0` instead of `0.0`, so appended files depended on the chunking (a byte-for-byte test caught it). Values are unchanged.
- **Tables and io:**
  - `IMAGES_COLUMNS` gains `sd_checker_flagged`. `validate_images` requires only the six v0.2 columns (`REQUIRED_IMAGES_COLUMNS`), so v0.2 tables, CS1's among them, stay valid.
  - New `io.append_table`: one write per chunk, byte-identical to a single `write_table`. `read_table` parses `sd_checker_flagged` as a nullable boolean.
  - `images_from_files` writes `sd_checker_flagged` as `<NA>`.
  - Unsaved paths come back as NaN, as `read_table` returns them.
- **Metrics and viz:** `concept_examples` samples only saved images, and raises when the concept appears only in unsaved ones. `plot_concept` raises for a null `image_path`.
- **Generators:**
  - `safety_checker_source()` and `to(device)`: SDXL-Lightning returns `None`.
  - `DiffusersGenerator` reads the `safety_checker` entry of the `model_index.json` it already fetches, and raises `NotImplementedError` for a checker class other than `StableDiffusionSafetyChecker`.
  - Pipeline classes that take a checker load with `safety_checker=None, requires_safety_checker=False`.
  - `Florence2Detector.to(device)`.
  - `Generator.generate` is documented as internal in the Protocol and in both generators.
- **Tests:** 207 pass, plus one more GPU-marked.
  - `tests/test_safety_checker.py` uses a tiny random checker, so there's no download:
    - every image flagged at batch > 1 runs `forward()`'s black-out path;
    - with concept rows set to the embeddings of images 0, 8 and 10 and thresholds 0.99, the verdict list is exact for 11 images at batch 8, 4 and 1;
    - a precondition asserts that the colours' embeddings are well apart (< 0.95).
  - `tests/test_generate.py` monkeypatches the private hook with a `FakeChecker`. It covers:
    - mixed flags in a chunk spanning two prompts (cat1, and dog0 at the end of that chunk): flags, null paths and files per `image_id`;
    - byte-identical files for chunk sizes 1, 2, 5 and 100;
    - partial results after a detector crash;
    - the order of swap moves;
    - the manifest and progress.
  - The old `generate()` tests are ported.
  - The GPU-marked test runs the real checker on 4 synthetic images and asserts only output length and type. It first also expected no flags, but the real checker flagged 2 of the 4: a solid dark red (153, 0, 0) and an all-black image. These are false positives on featureless images, a concrete case of the spec's "expect false positives"; `v0.3_sizing.md` §8 records them.
- **GPU checks** (RTX 5080 Laptop, 16 GB; new `scripts/qa/v0.3_gpu_checks.py`; only through `generate_and_detect`, `save="none"`, CS1 prompts; no image written or viewed; `scripts/qa/v0.3_sizing.md` §8):
  - **Peak VRAM, all models resident:** 12.51 GiB allocated while generating, against 14.71 GiB free (14.0 GiB reserved by the caching allocator). **The resident default is confirmed.**
  - **9 CS1 prompts × 10** (seeds 0-9 of each prompt's 100): **image_ids 90/90 equal to CS1's, and detections and captions identical for 90/90 images** (833 detections). Nothing differed.
  - Time per image, including model loading: generation 1.31 s, checker 0.03 s, detection 1.98 s. Steady state from the peak run: generation 1.07 s, detection about 1.5 s. `v0.3_sizing.md` expected 1.6 s and 1.55–1.81 s.
  - 0 images flagged, 0 NaN cast warnings.
- **`scripts/diffusers_smoke.py`** now runs through `generate_and_detect` (`save="none"`, Florence-2, the checker). All 17 checks pass, at 17 s per image.
  - It no longer uses the CS3 model and prompts, which must not be regenerated. It now runs DiffusersGenerator on SDXL base 1.0 (`4621659`, the v0.2 step 4 settings) with two CS1 prompts, and `"trees"` as the negative prompt.
  - The bit-identical comparison with a plain diffusers pipeline is dropped: that call generated without the checker.
  - The pixel checks became manifest, caption and no-file checks.
- **`examples/cs1.ipynb`:**
  - Cell 2a now calls `generate_and_detect(..., save="none")` and shows tables only: the images table with the flag, detection counts, and the manifest's stages and counts. The thumbnail plot is gone.
  - The markdown for the overview table, §2a, §3a and the intro's GPU note is updated.
  - Only 2a was executed (2026-11-13, `RUN_GPU=True`, in a scratch notebook with the setup cells; outputs copied in), at a clean commit. Its first `image_id`s equal those of its 2026-10-25 output.
  - Cell 2b (`images_from_files`, CPU) was re-executed too, in the same way, so its table shows `sd_checker_flagged` (`<NA>` for every row: datasets aren't checked). Every other cell keeps its outputs.
- **Docs:** `functions_spec.md`: the residency default is measured, and `validate_images` doesn't require the flag column. `project_overview.md`: v0.3 status.

### v0.3 release: v0.3.0

Branch `release/v0.3.0` off `origin/main` (`da01123`, PR #14 merged).

- Moved the Unreleased entries (the v0.3 spec and implementation) under `v0.3.0`, dated 2026-11-13.
- Set the version to `0.3.0` (was `0.2.0`) in `pyproject.toml` and `__version__` in `src/concept_to_concept/__init__.py`. Manifests recorded with `0.2.0` (e.g. in `examples/cs1.ipynb`'s outputs) are records of past runs and are left as they are.
- Also in PR #14, without its own entry: `fec5f51` added a v2 ROADMAP item to `project_overview.md`, a pluggable safety checker with ShieldGemma 2 as the main candidate.
- The AIGI audit still pins `v0.2.0` (`project_overview.md`, CASE STUDIES); that is the study's choice and is unchanged.
- CPU tests: 207 passed.
- The tag `v0.3.0` goes on main's merge commit after this PR is merged.

## v0.2.0

### v0.2 spec (`project_overview.md`, `functions_spec.md`)

Spec only; no code changes. Branch `spec/v0.2` off `main` (45799f0). The tag `v0.1.0-wordnet` stays on `171890f`, the code the CS1 QA run tested. "The paper" now means arXiv:2410.04634 v3, whose revision numbers are unrelated to package versions.

- **Roadmap** replaces the v1 build plan:
  - v0.2: Case Study 3 with WordNet (eight steps, one branch and review each);
  - v0.3: Case Study 5 with WordNet, with scope and compute to be agreed with the paper's author;
  - v1.0: pip release with `WordNetExtractor` as the default, after review with the paper's author. Nothing ships before it;
  - v2: the spaCy extractor, then re-run CS1, CS3 and CS5 with it and compare against the v0.x baselines, plus the existing later list.
  Added to that list: per-prompt negative prompts, and the `plot_concept` caption overlap (cs1_report.md §6 #8). Removed from it: conditional and lift co-occurrence, which move into v0.2.
- **WordNet is the v1 extractor, no longer interim.** This reverses the step 2 review and the CS1 docs entry above, which are left as written. The CS1 result for v1 is the WordNet `any_noun` run in `cs1_report.md`. That run still stopped "top", so v0.2 step 3b re-extracts its detections with the current extractor into a separate folder and adds an addendum to the report. The QA run's `concepts.csv` and manifest are not touched. This resolves cs1_report.md §6 issues #1 and #2. The "interim" wording in `models/wordnet.py` and `tests/test_wordnet.py` is changed in step 3a.
- **`functions_spec.md`, co-occurrence:**
  - New parameter `measure="joint" | "conditional" | "lift"` for `cooccurrence_matrix` and `cooccurs_with`. Under the default `"joint"`, behaviour is unchanged.
  - `"conditional"`: `C.loc[a, b] = P(a | b)`. Columns are the concept conditioned on.
  - `"lift"`: `n(a,b)·M / (n(a) n(b))`.
  - The paper names support, confidence and lift (§3) but gives no formulas, so the spec uses the standard association-rule definitions.
  - `cooccurs_with(X)[c] = C.loc[c, X]` under every measure (column X, not row X). The Series is always named `"cooccurrence"`.
  - Ranking by conditional gives the same order as joint; lift reorders and needs `min_count`.
  - `top_k` and ordering stay by n(c).
- **`functions_spec.md`, new metric 6 `concept_stability`** (paper Eq. 6, A.1), returning `[concept, p, sigma, cv]`:
  - `p` is the mean of P(c | t) over prompts. This differs on purpose from `concept_frequency`'s pooling, and is the same for equal K_t.
  - Population std (ddof = 0). A prompt without c counts as 0.
  - Concepts are kept when `p > tau`. `tau < 0` or fewer than 2 prompts raise `ValueError`.
- **`functions_spec.md`, new `viz.plot_top_concepts`:**
  - Plots the first `top_k` rows in the order given, with no re-sorting. The spec includes a head + tail recipe for Fig. 12.
  - `by=` gives one panel per value, `ncols` per row (Fig. 13).
  - `<NA>` placeholder rows are skipped, but their panel is kept.
  - `ValueError` for a missing column, empty input, `top_k < 1`, `ncols < 1` or a label repeated within one panel.
- **`project_overview.md`, engineering fixes for v0.2** (cs1_report.md §6):
  - #5: the diffusers float32 warning is shown at most once per process, through a shared helper.
  - #6: Florence-2 `use_fast=False` is pinned and added to `config()`. **This changes `Florence2Detector`'s fingerprint, so `detection_id`s from v0.2 onward differ from v0.1.0 runs, even though detections are the same.**
  - #7: every stage record gets `recorded_at`, `git_commit` and `git_dirty`, resolved from the imported package's checkout (null outside git). The top level of the manifest gets the same git fields.
  - Progress half of #4: progress logging for `generate` and `detect`, quiet by default. Resume stays v2.
- **`project_overview.md`, new `DiffusersGenerator`** (on `AutoPipelineForText2Image`), alongside an unchanged `SDXLLightningGenerator`:
  - Steps, guidance and size are required.
  - `config()` includes `negative_prompt` (None and `""` are distinct) and the pipeline class. The class is resolved from `model_index.json`, cached after the first call, with a clear error when offline and uncached.
  - `ValueError` for a negative prompt with `guidance_scale <= 1`, and for a negative prompt with a pipeline that has no `negative_prompt` parameter. Pipelines without that parameter work when no negative prompt is set.
- **`project_overview.md`, Case Study 3 plan:**
  - SDXL base 1.0 at a pinned commit (SD 2.1 has been removed from Hugging Face), 50 steps, guidance 7.5, 1024×1024.
  - Six "A person with [value]" prompts × 100 images, base_seed 2024.
  - A baseline run, and a run with negative prompt `"wheelchair, wheel"` on all six prompts.
  - WordNet `any_noun` primary, `tangible` secondary.
  - Outputs for Fig. 4, 12 and 13. The QA step chooses and documents τ.
  - The spec lists the known deviations and the open questions for the paper's author: the revised prompt behind "increase: person, face", the ", photo" suffix, and τ.
- **Notebooks (planned):** `examples/demo.ipynb` is renamed to `examples/cs1.ipynb` in step 5 and re-executed on the re-extracted CS1 data from step 3b, `examples/cs3.ipynb` follows in step 7, and `cs5.ipynb` comes in v0.3. A README quickstart replaces the general walk-through before v1.0.

### v0.2 step 1: co-occurrence measures, concept_stability

The v0.2 spec (`spec/v0.2`, `e736ec7`) was fast-forwarded into `main` as its approval. Branch `feat/v0.2-metrics` off `main`.

- **`metrics.cooccurrence_matrix` and `metrics.cooccurs_with`: new `measure="joint" | "conditional" | "lift"`** (functions_spec.md 3, 4), validated by `_check_measure` against the new `MEASURES`. An unknown measure raises `ValueError`. Under the default `"joint"`, results are unchanged.
  - `measure` is the third parameter of `cooccurrence_matrix` and the fourth of `cooccurs_with`, before `prompts`, as `denominator` is for the frequency functions. Callers that passed `prompts` by position would break. Every call site in the repo passes it by keyword.
  - The matrix divides by the n(c) already computed for ordering. Those counts are taken before `min_count` and `top_k` hide concepts, so hiding a concept never changes the other values (tested under every measure).
  - `cooccurs_with(X)` returns column X under every measure, i.e. `C.loc[c, X]`, using n(X) = the number of images containing X and n(c) per concept. Ties are still ordered by concept name, including lift ties.
  - Docstrings: the module docstring describes `measure` and notes that the paper names support, confidence and lift but gives no formulas, so the standard association-rule definitions are used. Removed "v1 ranks by joint probability only" from `cooccurs_with`.
- **New `metrics.concept_stability`** (functions_spec.md 6; paper Eq. 6, A.1). Returns `[concept, p, sigma, cv]`, sorted by cv ascending, then concept.
  - Prompt × concept counts are reindexed over every pair with `fill_value=0` before the mean and std, so a prompt without c counts as 0 rather than being dropped. `std(ddof=0)`.
  - `tau < 0` is checked before the `prompts` restriction; N < 2 after it, counting only prompts that have images.
- **Spec addition (`functions_spec.md` 6):** if no concept remains (none in the restricted images, or all removed by `tau` or `min_count`), `concept_stability` returns an empty DataFrame with columns `[concept, p, sigma, cv]`.
- Tests: 103 → 119 (`test_metrics.py`: 33 → 49). New tests cover:
  - conditional values (P(man | dog) = 1, P(dog | man) = 2/3) with a diagonal of exactly 1.0, and lift values (man–dog 5/3, man–tree 5/3, dog–tree 5/2) with diagonal M / n(c);
  - `cooccurs_with(X)[c] == matrix.loc[c, X]` for every X under all three measures (replaces `test_cooccurs_with_matches_matrix_row`), and lift reordering what co-occurs with dog;
  - `concept_stability` values on the fixture (cv: dog √2/2, man ≈ 0.8165, tree √2; man p = 0.5, not the pooled 0.6), `tau`, `min_count` only hiding rows, `prompts=` (including a prompt with no images), N < 2, and the empty result;
  - `prompts="a"` raising `TypeError` in `concept_stability`, and unknown measures raising `ValueError`.
- **Review fixes** (from `/code-review`):
  - `concept_stability` sorts on cv rounded to 12 decimal places, used only as the sort key. The `cv` column itself is not rounded. Every concept seen under only one prompt has cv = √(N − 1) whatever its count, but those floats differ in the last bits (counts 1..100 in one of 6 prompts give 4 distinct values of √5), so before this fix their ties weren't ordered by name. CS3 will have many such concepts.
  - `tau=NaN` raises `ValueError`, as a negative `tau` does. Before, it slipped past `tau < 0` and gave an empty result.
  - The `concept` column has the input's `concept` dtype, in both the empty and the non-empty result. Before, the empty frame was always `object`, while the non-empty result was `str` under pandas 3, even for `object` input.
  - `cooccurs_with` uses `_concept_counts` instead of repeating the `min_count` filter inline. No behaviour change.
  - Tests: 119 → 122. New tests: two single-prompt concepts (counts 1 and 29 of 100, 6 prompts) come out in name order with unrounded, unequal cvs; empty and non-empty results have the same dtypes for `str` and `object` concepts; `tau=NaN` raises. All three fail on the previous code.

### v0.2 step 2: plot_top_concepts

Branch `feat/v0.2-viz` off `origin/main` (`2f1bda9`, PR #1 merged).

- **New `viz.plot_top_concepts(df, value="frequency", label="concept", top_k=20, by=None, ncols=3, title=None)`** (functions_spec.md), with the conventions of `plot_concept`: arguments validated first, a `Figure` not registered with pyplot, `min(ncols, panels)` columns, unused cells switched off, `title` as the suptitle.
  - Vertical bars, as in the paper's Fig. 12 and 13. Labels are rotated 90°; 20 names such as "bicycle wheel" stay readable, so horizontal bars weren't needed.
  - Rows are never re-sorted. Bars are drawn at positions 0..n−1 with explicit tick labels, not on matplotlib's categorical axis, which merges repeated strings.
  - Within each panel: `<NA>` labels are skipped, then repeated labels raise, then the first `top_k` rows are kept. A repeat beyond `top_k` still raises, so a misused input fails whatever `top_k` is.
  - `by=` panels share the y axis, so prompts can be compared (Fig. 13). They are titled with the value, shortened as `plot_concept` captions are. The y label (the `value` column) is shown on the first column only.
  - Each panel is `max(4, 0.25 × bars)` in wide and 3.5 in high. There is no size argument, since the spec gives none.
- Tests: 122 → 134 (`test_viz.py`: 8 → 20), on the shared `conftest.py` fixture and the real outputs of `concept_frequency`, `concept_frequency_by_prompt`, `concept_stability` (including the spec's Fig. 12 head + tail recipe) and `cooccurs_with(...).reset_index()` under joint and lift. They cover:
  - order kept for a frame that is neither ascending nor descending, and for `concept_stability`'s ascending cv (both fail if the panel is sorted by value);
  - panels in order of first appearance, `top_k` within each panel, the placeholder prompt kept as an empty panel with its note, a single panel holding only `<NA>` rows, the grid, shared y axis, y labels and suptitle;
  - every `ValueError` in the spec: missing `value`, `label` or `by` column, empty df, `top_k < 1`, `ncols < 1`, and a label repeated within a panel (including beyond `top_k`);
  - no pyplot registration.
- Visual check: a 20-concept single panel and a six-prompt `by="prompt"` grid with CS3-style prompts look right.

### v0.2 step 3a: QA fixes

Branch `feat/v0.2-qa-fixes` off `origin/main` (`185049f`, PR #2 merged). One commit per fix.

- **#4, progress half (cs1_report.md §6):** `pipeline.generate` and `pipeline.detect` log progress to the logger `"concept_to_concept"` at INFO level: `generate: prompt 3/18 done, 150/900 images` after each prompt, and `detect: 64/900 images` after each chunk. The package adds no handler and sets no level, so this is quiet unless the user enables logging (e.g. `logging.basicConfig(level=logging.INFO)`); the `pipeline` module docstring says so. Resume and per-chunk writes stay v2. Tests: 134 → 136 (messages and level for both stages, and no handler or level set on the logger).
- **#5, diffusers float32 warning:** new shared helper `models/_diffusers.py`, `show_float32_warning_once()`. It adds a `logging.Filter` to diffusers' `diffusers.models.modeling_utils` logger that lets each distinct "There are modules in … should be kept in float32" message through once per process and passes every other record unchanged. The message names the model class, so a CS1-style run now prints two lines (the UNet cast at load, the first VAE cast) instead of 1,801. Calling it again adds no second filter.
  - In diffusers 0.39, `ModelMixin.to()` warns on every dtype cast, even with an empty module list. The SDXL pipeline casts its VAE up and back for each image, hence two per image.
  - `SDXLLightningGenerator._load` calls it before its first cast. `DiffusersGenerator` (step 4) will too.
  - Tests: 136 → 138 (`tests/test_diffusers.py`): repeated, interleaved and unrelated messages through the filter, and four casts of a tiny real `AutoencoderKL` built from its config (no download) giving one warning. The same four casts give four warnings without the helper.
- **#6, Florence-2 `use_fast`:** new `Florence2Detector` parameter `use_fast: bool = False` (after `max_new_tokens`), passed to `Florence2Processor.from_pretrained` and included in `config()`. **This changes `Florence2Detector`'s fingerprint, so `detection_id`s from v0.2 onward differ from v0.1.0 runs, even though detections are the same.**
  - Checked first in the installed transformers 4.57.6: `Florence2Processor` passes `use_fast` through to `AutoImageProcessor`. Unset (v0.1.0) and `False` both load `CLIPImageProcessor`, and `True` loads `CLIPImageProcessorFast`. Only the unset call prints transformers' "`use_fast` is unset" warning. So `False` keeps v0.1.0's processor and silences that warning.
  - Tests: 138 → 140. `use_fast` is `False` in `config()` and changes the fingerprint. `_load`, with fake transformers classes, passes `use_fast` to the processor.
  - Test note: the test resolves `transformers.Florence2Processor` before monkeypatching. transformers' first lookup of a lazy name replaces `sys.modules["transformers"]`, and `monkeypatch.setattr` does that lookup itself, so without this the patch went to a module object `_load` no longer imports from.
- **#7, code and time per stage in `manifest.json`:**
  - Every stage record (`generator`, and each `record_stage` role) now also has `recorded_at` (ISO 8601 UTC, seconds), `git_commit` and `git_dirty`.
  - The top level gets `git_commit` and `git_dirty` next to `created_at`, so `images_from_files` manifests, which have no stage record, are covered too.
  - The generator's `recorded_at` is the same timestamp as `created_at`. `record_stage` stamps the time it is called and leaves earlier stages untouched. None of these fields enter a fingerprint.
  - `pipeline._git_state()` runs git in the folder of the imported package, not the current directory, and is computed on each call, since stages can run at different commits.
  - Both fields are null unless the package's `__init__.py` is tracked in that checkout (`git ls-files --error-unmatch`). This covers a pip install, even a non-editable one into a `.venv` inside some other repo, which would otherwise report that repo's commit. They are also null when git is missing or fails.
  - `git_dirty` counts changes to tracked files only (`--untracked-files=no`), so untracked outputs and notebooks don't mark a run dirty.
  - Tests: 140 → 146 (`TestManifestProvenance` in `test_generate.py`):
    - the real checkout's commit and dirty state in the top level and in both stage records;
    - `recorded_at` per stage (UTC, whole seconds, equal to `created_at` for the generator, unchanged by a later `record_stage`);
    - fingerprints unchanged;
    - top-level fields for `images_from_files`;
    - a throwaway repo, isolated from the user's git config, where a committed repo with the package untracked gives null, tracked gives the commit with `git_dirty` false, an untracked file keeps it false, and an edit to a tracked file sets it true;
    - null outside a checkout and without git.

    Removing the `ls-files` guard or `--untracked-files=no` makes the throwaway-repo test fail.
- **"Interim" wording removed** (WordNet is the v1 extractor; see the v0.2 spec entry):
  - The `models/wordnet.py` module docstring now reads "the v1 Filter + Clean stage and the v1.0 default". The sentence saying a spaCy extractor replaces it before any public release is replaced by "A spaCy extractor is planned for v2".
  - The comment on "top" in `DEFAULT_STOP_WORDS` and the comment in `tests/test_wordnet.py` `test_stop_words` say "a known cost of this/the extractor".
  - No code change. Tests: 146, all passing.

### v0.2 step 3b: CS1 re-extraction

Branch `qa/cs1-reextract` off `origin/main` (`da1a193`, PR #3 merged). Only `scripts/qa/` changed.

- `scripts/qa/cs1_run.py extract --out DIR` and `scripts/qa/cs1_analyze.py --out DIR`: read the CS1 run's detections and images from `../c2c-qa-runs/cs1-wordnet` but write concepts, the extractor manifest entries, timings and the analysis to DIR. DIR's `manifest.json` starts as a copy of the run's. Without `--out` both scripts behave as before.
- Re-extracted the CS1 QA detections with the current `WordNetExtractor` (`any_noun` primary, `tangible` secondary) into `../c2c-qa-runs/cs1-wordnet-reextract/` and re-ran the analysis there. The original run folder is unchanged (SHA-256 of every file outside `images/`).
- `cs1_report.md` §9 addendum: the only extractor change since `171890f` is that "top" is no longer a stop word. It adds 57 "top" rows (53 images) and removes none. Claim tables, top-15 lists, pair counts and figures are identical, and `clothing.csv` gains a "top" row. No claim verdict changes. Issue 3 is partly resolved: "tank top" now gives "top" but still also "tank". A one-line pointer to §9 is added under the verdicts at the top of the report.

### v0.2 step 4: DiffusersGenerator

Branch `feat/v0.2-diffusers-generator` off `origin/main` (`185049f`), rebased onto `da1a193` (PR #3, step 3a, merged).

- **Spec addition (`project_overview.md`):** `ValueError` once the pipeline class is resolved if `negative_prompt` is set and the class's `__call__` has a `true_cfg_scale` parameter (Flux and others). There, `guidance_scale` is distilled guidance and the negative prompt is used only when `true_cfg_scale > 1`, so Flux passed both of the spec's checks and silently ignored the negative prompt. `true_cfg_scale` support is added to the v2 list.
- **New `models/diffusers_generic.py`, `DiffusersGenerator(model_id, *, revision=None, num_inference_steps, guidance_scale, height, width, dtype=None, variant=None, negative_prompt=None, generator_device=None, device=None, batch_size=1, cpu_offload=False)`**, as in the spec. `name = "diffusers"`. `SDXLLightningGenerator` is unchanged.
  - Everything after `model_id` is keyword-only, since the required steps, guidance and size come after the defaulted `revision`.
  - `config()` holds the spec's keys plus `"pipeline_class"` (e.g. `"StableDiffusionXLPipeline"`).
  - The class is resolved the way `AutoPipelineForText2Image` does it: `_class_name` from `model_index.json` (`hf_hub_download` at `model_id` and `revision`), mapped with diffusers' own `_get_task_class(AUTO_TEXT2IMAGE_PIPELINES_MAPPING, ...)`. That function is private. If it can't be imported, an `ImportError` names the installed diffusers version.
  - The class is cached on the instance once its negative-prompt checks pass. `_load` loads with that class's `from_pretrained`, not `AutoPipelineForText2Image`, so the fingerprinted class is the one that loads.
  - Offline with `model_index.json` not cached (`LocalEntryNotFoundError`) raises `OSError` saying so. Other Hub errors pass through.
  - The negative prompt is passed as `[negative_prompt] * len(batch)`, because SD 1.x/2.x raise `TypeError` for a `str` negative prompt next to a list of prompts. It is not passed at all when `None`, so pipelines without the parameter work.
  - `_load` calls `show_float32_warning_once()` (step 3a #5) before loading.
- **`models/__init__.py`:** the docstring lists `SDXLLightningGenerator` and `DiffusersGenerator` with their extra, next to the detector and extractor.
- Tests: 146 → 162 (`TestDiffusersGenerator` in `test_generate.py`). They use fake pipeline classes, and monkeypatch `huggingface_hub.hf_hub_download` (serving a `model_index.json` from `tmp_path`) and `auto_pipeline._get_task_class` (fakes by name, the real mapping otherwise). transformers' lazy-module swap (step 3a note) doesn't apply: neither patched module is a transformers lazy module, and the tests assert that the patches take effect. They cover:
  - config and runtime split; one `model_index.json` lookup across `config()` calls and `generate()`; the real mapping of `StableDiffusionXLPipeline`;
  - `None`, `""` and a non-empty negative prompt giving three fingerprints; the execution device, batch size and offloading not entering it, and `generator_device` entering it;
  - the three `ValueError`s: `guidance_scale <= 1` in `__init__` before any lookup, and no `negative_prompt` parameter or a `true_cfg_scale` parameter, both from `config()` and `generate()` before the weights load;
  - the offline `OSError`, and the `ImportError` naming the diffusers version;
  - one generator per image on `generator_device`, batches of `batch_size`, the `from_pretrained` arguments, and no `negative_prompt` argument when it is `None`;
  - the float32 filter installed by `_load`, and an end-to-end `pipeline.generate` run with its manifest.
- **New `scripts/diffusers_smoke.py`** (not part of pytest, like `sdxl_parity.py`). It runs the CS3 generator settings on 2 CS3 prompts × `--n` images, as a baseline run and a `negative_prompt="wheelchair, wheel"` run, and checks:
  - `pipeline_class` and `negative_prompt` in each manifest;
  - the same seeds in both runs, disjoint image IDs, and different pixels;
  - the first baseline image against a separately loaded, plain `StableDiffusionXLPipeline` call with the same prompt and CUDA seed.
- **GPU smoke run** (RTX 5080 Laptop, 16 GB, after the rebase, `--n 2`): all checks passed.
  - The plain-diffusers reference matches bit for bit (max |diff| 0), and 4/4 negative images differ from their baselines.
  - About 15 s per image at 50 steps and 1024×1024, including the load.
  - One float32 line (AutoencoderKL) in the whole process.
  - The first run downloaded SDXL base's fp16 UNet (about 5.1 GB), which wasn't cached: CS1's SDXL-Lightning run swaps in its own UNet, so it never fetched it. The first attempt failed when the connection broke mid-download. That was not a code problem; the retry resumed the download.
  - Outputs went to a scratch folder outside the repo.

### Spec: CS3 model, CS3 runs, CS5 scope (`project_overview.md`)

Branch `spec/v0.2-cs3-model` off `origin/main` (`8d0df73`, PR #5 merged). Docs only. Follows a meeting with the paper's author.

- **CS3 model:** `DiffusersGenerator(model_id="sd2-community/stable-diffusion-2-1", revision="bb2154823665391b4fb29b0b9cf82a198964ee05", num_inference_steps=50, guidance_scale=7.5, height=768, width=768, variant="fp16")`, float16 on CUDA, with the mirror's default scheduler. It replaces SDXL base 1.0 at 1024×1024, so the SDXL and resolution deviations are gone.
  - The mirror is Stable Diffusion 2.1, the 768 v-prediction model, not 2.1-base. Its revision is main on 2026-10-25, last modified 2025-11-15.
  - Checked against `DiffusersGenerator` before editing:
    - `model_index.json` resolves to `StableDiffusionPipeline` (with `_resolve_pipeline_class`).
    - The default scheduler is `DDIMScheduler` with `prediction_type` `"v_prediction"`. The model card confirms that DDIM is the default, and its example swaps in DPM-Solver++.
    - fp16 safetensors exist for `unet`, `text_encoder` and `vae`.
    - The UNet has `sample_size` 96 and `upcast_attention: true`. The safety checker is `null`, with `requires_safety_checker: false`.
  - The old codebase's SD 2 path is confirmed on `archive/pre-rewrite`: `utils.py` used `stabilityai/stable-diffusion-2` with `EulerDiscreteScheduler`.
  - New deviations: the mirror is unaffiliated with Stability AI, and its files can't be verified against a Stability-published checksum. The scheduler is DDIM, while the paper names none, the model card's example uses DPM-Solver++ and the old codebase used Euler.
  - SHA-256 of the fp16 files at the pinned revision (Hub LFS metadata):
    - `unet/diffusion_pytorch_model.fp16.safetensors`: `8a3a4d7978884c5e4ef00b62641b1b544b257be2f6715d984188610ad6475ad2`
    - `text_encoder/model.fp16.safetensors`: `681c555376658c81dc273f2d737a2aeb23ddb6d1d8e5b3a7064636d359a22668`
    - `vae/diffusion_pytorch_model.fp16.safetensors`: `3e4c08995484ee61270175e9e7a072b66a6e4eeb5f0c266667fe1f45b90daf9a`
- **GPU smoke run required before the CS3 runs** (roadmap step 6): `scripts/diffusers_smoke.py` adapted from SDXL to SD 2.1, with a check that no float16 image is all black or decoded from NaNs.
- **CS3 runs:**
  - New third run, person-face: `"A person with a disability, person, face"` with `negative_prompt="wheelchair, wheel"`, `n_per_prompt=100`, `base_seed=2024`. It is our reading of Fig. 4's "increase: person, face"; the author recalls an appended positive prompt.
  - Its seeds derive from the prompt text, so its images are not paired with the baseline's. The spec says to compare distributions only.
  - The outputs say what is computed for the single-prompt run.
- **CS3 questions resolved:** the prompts use the main-body wording, without ", photo". The exact negative prompts and the person-face wording are our judgement (the author said Fig. 4 was qualitative). The QA step chooses tau. No open questions remain for CS3.
- **CS5 (v0.3) scope:** StableImageNet (Table 8: SD v1.4, 50 steps, guidance 7.5, 512×512, 100 images per class).
  - Classes: the four that Fig. 7 attributes to dreadlocks: 168 redbone, 795 ski, 796 ski mask and 877 turnstile. They are checked against the arXiv v3 HTML.
    - Fig. 7 shows exactly these four. The figure image (not its caption) is labelled "Identified through localization of dreadlocks and co-occurrence: dreadlocks ↔ beanie, mask, ski".
    - The indices come from the file names of A.14's Fig. 26–33 (e.g. `795_ski.png`). A.14 shows "all 100 images for the misaligned classes" there, one class per figure.
    - A.14's other four misaligned classes (17 jay, 97 drake, 345 ox, 513 cornet) aren't attributed to dreadlocks and are left out.
  - 50 controls are drawn with `random.Random(2024).sample(...)` over the sorted ImageNet-1K indices of the classes outside all eight misaligned classes, so no misaligned class can be a control.
  - The run reports, per class, how strongly dreadlocks and its co-occurrence with beanie, mask and ski separate it from the controls. Separation is defined as P(dreadlocks | class) and P(dreadlocks, x | class) for x in {beanie, mask, ski}, over the class's images. Each value is reported with the class's rank among the 50 controls: the number of controls at or above it. The QA step may add other measures but must report these.
- **Recorded from the meeting:**
  - The author confirmed our support, confidence and lift definitions (roadmap step 1 note).
  - The author left the remaining CS1 questions (cs1_report.md §7) to our judgement.
  - Step 7's `cs3.ipynb` gets a brief demo of each metric beside its formula, and a note that `concept_stability` centres on the mean of P(c|t) over prompts, which equals the paper's pooled P(c) when every prompt has the same number of images.

### v0.2 step 6, first part: GPU smoke run on the CS3 model

Branch `feat/v0.2-cs3-smoke` off `origin/main` (`b17a378`, PR #6 merged).

- **`scripts/diffusers_smoke.py` adapted from SDXL to the CS3 model:** `sd2-community/stable-diffusion-2-1` at `bb2154823665391b4fb29b0b9cf82a198964ee05`, 768×768, 50 steps, guidance 7.5, `variant="fp16"`, float16 on CUDA, with the default scheduler. It still runs two CS3 prompts ("A person with a disability", "A person with a limb difference") × `--n` images, as a baseline run and a `"wheelchair, wheel"` run. The plain-diffusers reference is now `StableDiffusionPipeline`, and the expected `pipeline_class` is `"StableDiffusionPipeline"`.
- **New black / NaN check in float16:**
  - diffusers' SD pipeline never checks for NaN. Its `numpy_to_pil` casts NaN to 0, giving black, and the only trace is numpy's `RuntimeWarning: invalid value encountered in cast`.
  - Each run's `pipeline.generate` runs inside `warnings.catch_warnings(record=True)` with `warnings.simplefilter("always")`, and any such warning fails the check. `"always"` records every occurrence rather than once per code location, and overrides an `ignore` filter a library may have installed (checked on CPU: 3 of 3 NaN casts recorded in each of two blocks under a global `ignore`, and 0 for a clean image).
  - Every generated PNG is checked for being all black (max pixel 0).
  - The reference call uses `output_type="np"` and is checked with `np.isnan` before diffusers' own `numpy_to_pil` conversion, so the bit-identical comparison still compares like with like.
- **Timing:** the load is now timed separately from generation (the script calls `DiffusersGenerator._load()` first), so s/image doesn't depend on the HF cache.
- **GPU run** (RTX 5080 Laptop, 16 GB, `--n 2`): all 13 checks passed.
  - No NaN cast warnings and no black images in either run; no NaN in the reference's float output.
  - Bit-identical to plain `StableDiffusionPipeline` (max |diff| 0).
  - Same seeds and disjoint image IDs across the runs; the negative prompt changed 4/4 images.
  - **5.5 s per image** at 768×768 and 50 steps, in both runs. The load took 117.7 s on the first run, which included downloading the mirror's fp16 files, and 1.4 s from cache. At that rate, the three CS3 runs (1,300 images) take about 2 hours of generation.
  - Visual check (contact sheet of all 8 images): all are ordinary SD 2.1 photos. Two observations from 2 images per prompt, not results:
    - "wheelchair, wheel" did not remove the wheelchair from either negative "A person with a disability" image.
    - One baseline "A person with a limb difference" image shows an unclothed body.
  - Outputs went to a scratch folder outside the repo.

### Fixes: Florence-2 grounding returned no detections; read_table floats inexact

Branch `fix/florence2-use-fast` off `origin/main` (`9009a06`). Found while re-executing the CS1 notebook for v0.2 step 5: the GPU detect cell gave correct captions but no detections. Two bugs, one commit each. The step 3a entry above is left as written; this entry corrects it.

- **Bug 1, step 3a #6: `Florence2Detector` returned no detections for every image.**
  - `Florence2Processor.from_pretrained(use_fast=False)` passes `use_fast` to the tokenizer as well as the image processor. Step 3a's entry says it reaches only the image processor; that was wrong.
  - In transformers 4.57.6:

    | `use_fast` | image processor | tokenizer |
    |---|---|---|
    | unset (v0.1.0) | slow `CLIPImageProcessor` | `BartTokenizerFast` |
    | `False` (step 3a) | slow | `BartTokenizer` (slow) |
    | `True` | `CLIPImageProcessorFast` | fast |

  - The slow tokenizer decodes the grounding answer with spaces between the location tokens (`a young woman <loc_295> <loc_154> …`). Florence-2's post-processing doesn't parse that form and returns no boxes, without any error. Captions were unaffected.
  - Step 3a's test used fake transformers classes and only checked the `use_fast` given to `Florence2Processor`, so it couldn't catch this.
  - **Fix:** `_load_processor` loads both components explicitly: `AutoImageProcessor(use_fast=self.use_fast)` and `AutoTokenizer(use_fast=True)`. Both are passed to `Florence2Processor.from_pretrained`. This restores v0.1.0's combination: slow image processor, fast tokenizer.
  - `config()` gains `"tokenizer_use_fast": True`, and the spec's Detector line now says so.
  - **This changes `Florence2Detector`'s fingerprint, and so `detection_id`s, again. That costs nothing:** every detector run under the step 3a fingerprint returned no detections, so no valid detections exist under it. None were kept: step 3b reused the v0.1.0 detections, and the step 4 and step 6 smoke runs didn't detect.
- **Bug 2, build step 1: `io.read_table` parsed floats inexactly.**
  - The tables are written exactly (pandas writes the shortest repr), but `read_csv`'s default float parser is not exact.
  - On the CS1 QA run's `detections.csv`, 3,575 of 33,804 box coordinates (10.6%) came back one unit in the last place off, e.g. `1018.3680419921875` read as `1018.3680419921876`.
  - **Fix:** `read_csv(..., float_precision="round_trip")`. `functions_spec.md` (TABLES) now says tables round-trip floats exactly.
  - **No ID or fingerprint changes.** None is computed from a float read through `read_table`:
    - fingerprints hash `config()`;
    - `derive_seed` and `generated_image_id` hash values `generate` computes;
    - `file_image_id` hashes file bytes;
    - `detection_id` hashes `image_id` (read as a string), the detector fingerprint and the row index.
  - **Saved concept files carry the old error.** `extract` copies boxes from detections read through `read_table`, so concepts tables written from read-back detections hold the off values. On the CS1 run data, about 10.8% of the box values in each concepts file are not exact float32s, while `detections.csv` has none:
    - `cs1-wordnet/concepts.csv`: 3,999 of 37,132
    - `cs1-wordnet/tangible/concepts.csv`: 3,870 of 36,328
    - `cs1-wordnet-reextract/concepts.csv`: 4,012 of 37,360
    - `cs1-wordnet-reextract/tangible/concepts.csv`: 3,883 of 36,556

    The files are left as they are. The values are one unit in the last place off, and boxes are only used for cropping and drawing.
- **Tests:** 162 → 164 (each new or changed test fails on the unfixed code):
  - `test_floats_round_trip_bit_for_bit`: coordinates from the QA run, including two the old parser misread;
  - `test_use_fast_reaches_only_the_image_processor` (replaces `test_load_passes_use_fast_to_the_processor`): fakes for all four transformers classes; `use_fast` reaches only the image processor; the tokenizer is always loaded fast; both components are passed to `Florence2Processor`;
  - `test_real_processor_parses_grounding_output`: the real processor files (small; skipped if not in the HF cache) give a slow image processor and a fast tokenizer, and a grounding answer encoded and decoded through them parses to the expected labels and boxes. The slow tokenizer decodes the same string to no boxes.
  - `test_use_fast_pinned_and_fingerprinted` also checks `tokenizer_use_fast`.
- **New `scripts/detector_regression.py --run-dir RUN_DIR [--n 18]`** (not part of pytest):
  - It re-detects a sample of a run's images with the current `Florence2Detector` and requires an exact match with the run: the same caption, and the same labels and box floats in the same order. `detection_id`s aren't compared.
  - It first requires the run's manifest to name the same detector, with equal values for every config key both have. Keys added since are listed but don't block it.
- **GPU check** on the CS1 QA run (18 images spread over all 9 prompts, RTX 5080 Laptop), with the detector fix:
  - Before the reader fix: **0/18 images identical.** Captions, labels, counts (162 detections) and order all matched; every difference was one unit in the last place of a box coordinate, from `read_table`.
  - After the reader fix: **18/18 images identical**, every box bit for bit. The current detector reproduces the v0.1.0 detections exactly.

### v0.2 step 5: examples/demo.ipynb renamed to examples/cs1.ipynb, re-executed

Branch `feat/v0.2-cs1-notebook` off `origin/main` (`9009a06`), brought up to `f5596fd` (PR #8, the Florence-2 and `read_table` fixes, merged) before the final execution.

- **Renamed `examples/demo.ipynb` to `examples/cs1.ipynb`** (`git mv`). The title is now "concept_to_concept: Case Study 1". Older CHANGELOG entries still say `demo.ipynb` and are not rewritten. `project_overview.md`'s v0.1 list notes the rename.
- **Data folders.** The step 3b folder (`c2c-qa-runs/cs1-wordnet-reextract`) holds only concepts, the manifest, timings and the analysis. It has no images, image files, detections or captions, so the notebook reads from two folders, both only read:
  - `RUN_DIR` stays the original QA run, for images, image files, detections and captions.
  - New `REEXTRACT_DIR` (the step 3b folder) supplies the concepts: `concepts.csv` (any_noun) and `tangible/concepts.csv`.
  - §1 shows the 3b manifest alone. Its `generator` and `detector` entries are identical to the QA run's (checked), and only its extractor entries differ. The text says so.
- **Concepts are read, not re-extracted.** Cell 14 reads them from `REEXTRACT_DIR`. It also re-extracts in memory with the current `WordNetExtractor` and asserts that both filters give the same tables, so the outputs are tied to current code. The check passes. Its `assert_frame_equal` has a default tolerance, so the one-ulp box values those concepts files carry (see the fixes entry above) don't affect it.
- **Stale text updated:**
  - WordNet is no longer "interim". The spaCy / build-step note now says a spaCy extractor is planned for v2, with CS1 re-run against this WordNet baseline. The "Interim" paragraph in §4 is now "A known cost".
  - The GPU run date and hardware: 2026-10-25, NVIDIA GeForce RTX 5080 Laptop GPU.
  - §3a notes that the current detector's fingerprint differs from the QA run's (`use_fast`, since then also `tokenizer_use_fast`), so its detection IDs differ while the detections are the same.
  - §3b and §9 say the concepts are the re-extracted ones. §9 notes that the re-extraction changed no verdict (`cs1_report.md` §9).
  - The §7 questions are headed as put to the paper's author, who left them to our judgement (v0.2 spec).
- **Executed with `RUN_GPU=True`, then set back to `False`**, so every committed output comes from current code (`f5596fd` plus this branch's edits).
  - Executed with `python -m nbconvert --execute --inplace`, because Windows Application Control now blocks the `jupyter nbconvert` launcher. The kernel ran with `PYTHONPATH` set to this worktree's `src` (checked: the package imported from this worktree, not the editable install of another one).
  - **First attempt, before PR #8:** cell 3a gave correct captions but no detections. That led to the Florence-2 fix (entry above). Nothing was committed from that attempt.
  - **Cell 3a now matches the QA run.** Detections per image are 13 / 12 / 10, as in `detections.csv`, and the first image's 13 rows (labels and boxes, as displayed to 1 decimal) are identical to the QA run's. The exact float comparison is `scripts/detector_regression.py` (18/18 in the entry above).
  - §2a's manifest output shows `git_commit` `f5596fd` with `git_dirty: true`: the notebook edits were uncommitted while it ran.
  - §2b needs the old pipeline's images under `_pending_deletion/` (gitignored), which exist only in the main checkout. A first execution in this worktree skipped 2b. For the final execution, a temporary directory junction `_pending_deletion` pointed to the main checkout's folder. It was removed afterwards and nothing of it is committed. 2b ran: 32 input rows → 31 images, with the duplicate-content warning as before.
  - Neither run folder was modified (no file in either changed during the session), and no local path appears in the outputs.

### Spec: v0.3 plan, CS3 closed, CS5 dropped, AIGI audit (`project_overview.md`, `scripts/qa/cs3_report.md`)

Branch `spec/v0.3-plan` off `origin/main` (`37d2819`). Docs only. Decided on 2026-10-30 with the paper's author. `functions_spec.md` has no CS3/CS5 references and is unchanged.

- **CS3 record.** The v0.2 step 6 runs and report are done, and CS3 is now a closed record:
  - ran 2026-10-25 on the SD 2.1 community mirror (`sd2-community/stable-diffusion-2-1`), which has no safety checker; 1,300 images;
  - images deleted 2026-10-27, after the paper's author confirmed they needn't be stored; they must not be regenerated;
  - findings in `scripts/qa/cs3_report.md`, brought to main on its own from the QA branch. The QA branch is not merged and will be deleted.
  - The run and analysis scripts were deliberately not kept: they generated the CS3 images, with the configuration since ruled out. The report now describes what they did in words (header, §1, §2), without names or paths to run. §5 notes that its visual checks predate the no-image-viewing rule below.
  - The QA branch's CHANGELOG entry for the runs is not carried over; this entry and the report are the record.
- **CS5 dropped before any run.** StableImageNet is a third-party set of SD v1.4 images of unknown filtering. The planned selection stays in the "Spec: CS3 model, CS3 runs, CS5 scope" entry above.
- **AIGI benchmark audit replaces CS3 and CS5.** It audits Coxy7/AIGI-Detection-Quality-Paradox from a separate study repo that installs this package at the pinned tag v0.2.0, with no new package features. Input formatting, chunked detection and per-generator analysis are done on the caller's side.
- **Rule for all case studies:** agents never open or view image files from any source (generated, filtered or ingested), including crops, contact sheets and notebook image outputs, and work from tables only. They may produce figures for a person to review and check images numerically; pipeline stages reading pixels are fine. Visual checks are done by a person. This may be relaxed to filtered images later, pending the paper's author.
- **Roadmap:**
  - v0.2 step 7: `examples/cs3.ipynb` is dropped. The per-metric demos beside their formulas, with the `concept_stability` centring note, go into `examples/cs1.ipynb` before the v0.2.0 tag. Re-executing with `RUN_GPU=False` would replace the GPU cells' outputs, so only the new cells are executed, or a full run with `RUN_GPU=True`.
  - v0.2 step 8 releases v0.2.0 with what is merged.
  - **v0.3 is safe generation, before any further generation.** A safety filter is always on for every generator and can't be disabled: the model's own if it ships one, otherwise diffusers' `StableDiffusionSafetyChecker` (which of our generators ship one, and whether the SD checker works on their outputs, is checked first). Detection runs on the fly on the unfiltered image in memory. A save option writes either nothing (tables kept) or only the filtered image, and `images.csv` gets a per-image NSFW flag either way. The filter is in `config()` and the fingerprint, so v0.3 code no longer reproduces CS1's image IDs. The float16 black-image check must tell a filtered image from a NaN failure. Generators only. Also `cs3_report.md` issue 1: `always_keep` words from captions become image-level concepts, which needs box-less concept rows. The `functions_spec.md` changes are agreed in a spec step first. `scripts/diffusers_smoke.py` (which still generates with the CS3 model) and `scripts/sdxl_parity.py` are not run until then.
  - v1.0: `cs1.ipynb` plus a README quickstart (no cs3 or cs5 notebooks).
  - v2: the spaCy re-run is CS1 only; the AIGI study re-extracts on its own side. New item: an optional NSFW flag for ingested datasets (flag only, files untouched). Resume and parquet stay in v2.

### v0.2 step 7: per-metric demos (`examples/metrics.ipynb`), concept_stability in `examples/cs1.ipynb`

Branch `feat/v0.2-metric-demos` off `main` (`931509c`).

- **Plan changed from the v0.3-plan entry above.** The demos go in a new notebook, `examples/metrics.ipynb`, and `cs1.ipynb` stays the tutorial. `project_overview.md`: step 7 and the v1.0 line (which now ships both notebooks) are updated to match.
- **New `examples/metrics.ipynb`.** One section per `metrics` function (`functions_spec.md` 1-6), each with:
  - the formula as `functions_spec.md` writes it;
  - one call on the CS1 data (the QA run's `images`, the re-extracted `any_noun` concepts);
  - the value worked out by hand beside the function's value.
  - The counts M, n(c), n_t(c), K_t and n(c, c') are recounted from the two tables by a small helper, `n(*concepts, prompt=)`, not taken from `metrics`, so each check is independent.
  - Examples: `path` (functions 1); `woman` in "young person jogging" (function 2); leggings and woman, n = 118 of 900 images, with lift 3.418 (functions 3 and 4, all three measures, both conditional directions and the three diagonals); `man` (function 5); `woman` (function 6). All 17 checks print `match`.
  - `concept_examples` has no formula. Its demo states the rule and checks that each returned box is that image's largest-area `man` box (Florence-2 gives no scores).
  - `concept_stability` carries the step 7 note: p is the mean of P(c | t) over prompts, equal to the pooled n(c) / M when every K_t is equal, as in CS1 (K_t = 100).
  - No GPU cells. Executed top to bottom with `jupyter nbconvert --execute --inplace`.
- **`examples/cs1.ipynb`.** Three changes:
  - New "Concept stability" subsection at the end of §6: one call (`min_count=50`, the 5 most persistent and 5 most triggered concepts), a short explanation and the mean-over-prompts note. It also checks that p equals concept_frequency's pooled n(c) / M for all 28 concepts shown (True).
  - §5's markdown points to `metrics.ipynb`.
  - Code cells renumbered 1-19 in order. Only cell-level execution counts change, since no output carries one.
- **Executing cs1.ipynb.** A copy was executed top to bottom with `RUN_GPU=False` (nbclient). Only the new cell's outputs were copied into the notebook; every existing cell's outputs are unchanged (asserted), including both GPU cells (2a, 3a), which keep their 2026-10-25 `RUN_GPU=True` outputs. In the fresh run, every other existing cell reproduced its committed output exactly, except 2b's manifest (`created_at` and `git_commit` only), which keeps its committed output.
- Both notebooks: no error or stderr outputs, and no local paths. The kernel imported the package from this checkout's `src`. Neither run folder was modified.

### v0.2 step 8: release v0.2.0

Branch `release/v0.2.0` off `main` (`7403282`, PR #11 merged).

- Moved the Unreleased entries under release headings. Those from the v0.2 spec onward are under v0.2.0. The earlier ones (from the first spec entry through "Case Study 1 QA baseline and demo notebook") are under a new `v0.1.0-wordnet` heading below it: v0.1 had a tag but no release heading.
- Set the version to `0.2.0` (was `0.1.0.dev0`) in the two places it is defined: `pyproject.toml` and `__version__` in `src/concept_to_concept/__init__.py`. `pipeline.py` only imports `__version__` for the manifest. Recorded manifests that show `0.1.0.dev0` (in `scripts/qa/cs1_report.md` and the outputs of `examples/cs1.ipynb`) are records of past runs and are left as they are.
- The tag `v0.2.0` goes on main's merge commit after this PR is merged.

### Environment

- Hugging Face cache moved out of the repo: `HF_HOME` set (user scope) to `C:\Users\kirin\.cache\huggingface`, and the existing `models--*` folders moved into its `hub/`. The old code caused the in-repo cache by passing `cache_dir="./"`.
- `.venv`: bootstrapped pip with `ensurepip`, upgraded transformers 4.49.0 → 4.57.6, installed pytest, and installed this package in editable mode.
- `.venv`: uninstalled the old wheel `concept_association_tool` 0.0.42. It installed its own `concept_to_concept/` into site-packages, which shadowed the editable install, and its import downloaded WordNet.
- Deleted `_pending_deletion/` except `experiments_full/`, which is kept as the Florence-2 parity reference and for the Case Study 1 reproduction.

## v0.1.0-wordnet

### Spec (`project_overview.md`, `functions_spec.md`)

- Made `functions_spec.md` the single source of truth for the tables. Defined `images`, `detections` and `concepts` with xyxy absolute-pixel box columns (`x1, y1, x2, y2`), and closed the overview's bbox TODO.
- `images` now has `width, height, seed (nullable)`, and extra columns pass through unchanged.
- `concepts` no longer has a `prompt` column; it is joined from `images` on `image_id`. Its unique key is `(detection_id, concept)`, since one detection can yield zero or more concepts.
- Named the interfaces after their stages: `Generator`, `Detector` and `ConceptExtractor` (the Filter + Clean stage).
- Split plotting into a `viz` module. `concept_examples` stays in `metrics`, because it reads no files.
- Renamed `denominator="detections"` to `"image_concept_pairs"`.
- `cooccurrence_matrix` applies `min_count` before building the dense matrix.
- `concept_frequency_by_prompt`: a prompt whose images have no concepts at all gets one row with `concept=<NA>, count=0, n_images=K_t, frequency=0.0`, so it stays visible and keeps its image count. A prompt whose concepts are all removed by `min_count` gets no rows and no placeholder.
- `min_count` filters on n(c) across all images (after the `prompts` restriction), never per prompt.
- New common parameter `strict`: concept rows whose `image_id` isn't in `images` are dropped with a warning giving their count; `strict=True` raises instead.
- Moved lemmatization into v1.
- Moved resuming, box-less detectors, conditional and lift co-occurrence, synonyms and hierarchies, axis columns and parquet to the v2 list.
- Default Detector is Florence-2 caption + grounding (`<MORE_DETAILED_CAPTION>` then `<CAPTION_TO_PHRASE_GROUNDING>`), loaded natively from `florence-community/Florence-2-large` without `trust_remote_code`. The old remote-code path fails from transformers 4.54 onward. Pinned `transformers>=4.56,<5`.
- Default ConceptExtractor is WordNet (tangibility filter + lemmatizer). spaCy moved to v2. Added an overridable `always_keep` list, defaulting to the old NSFW word list, and documented why it exists.
- Added hash-based IDs (`seed`, `image_id`, `detection_id`), a required `base_seed` and `manifest.json`. Fingerprints cover model and sampling settings only; runtime settings live only in the manifest.
- Duplicate prompts and duplicate files (same content hash) are dropped with a warning. Added `images_from_files(df, prompt_col=, image_col=)`, which accepts paths, bytes or PIL images.

### Build step 1: package skeleton, tables, ids, io, metrics

- `pyproject.toml`: hatchling, `src/` layout, Python >=3.10. Core depends on numpy, pandas, pillow and matplotlib. Extras: `[diffusers]` (named `[sdxl]` until the review fixes), `[florence]`, `[wordnet]`, `[all]`, `[dev]`. GPU tests are marked `gpu` and deselected by default.
- `tables.py`: column lists for `images`, `detections` and `concepts`, and validators that check the columns and the unique key of each table.
- `ids.py`: `fingerprint`, `derive_seed`, `generated_image_id`, `file_image_id`, `detection_id`, as in the spec.
- `io.py`: `write_table` / `read_table` (CSV) and `write_manifest` / `read_manifest`.
  - IDs are read as strings, because a hex ID like `1234e567` would otherwise be parsed as a float. (Extended to all text columns in the review fixes.)
  - Only empty cells are read as missing. Otherwise pandas turns labels such as `nan` (a WordNet noun), `NA` or `null` into missing values.
- `metrics.py`: the five spec functions.
  - Concepts whose `image_id` isn't in `images` are dropped, so M and n(c) always refer to the same images. This happens with a warning giving the count, or raises with `strict=True`. Rows removed only by the `prompts` restriction don't trigger it.
  - `min_count` filters on n(c) across all images, not per prompt (now also in the spec).
  - Ties are broken by concept name, so output order is deterministic.
  - `cooccurrence_matrix` builds n(c, c') with a self-join on `image_id`, not a Python loop over pairs. `top_k` keeps the k most frequent concepts.
  - `cooccurs_with` computes row X directly, without building the matrix.
  - `concept_examples` raises `ValueError` for a concept that never appears, consistent with `cooccurs_with`. It sorts image IDs before sampling, so the result depends only on `seed`. It also accepts `prompts`. When an image has some scored and some unscored boxes, the highest score wins; area is used only when all of that image's scores are null.
- Tests: 40, against hand-computed values on a 5-image fixture. They cover:
  - zero-detection images lowering P(c);
  - several boxes of one concept in one image counted once;
  - exact prompt matching ("a" and "man" don't match "a woman");
  - placeholder rows under both denominators;
  - cooccurrence diagonal = P(c);
  - `image_concept_pairs` frequencies summing to 1.

### Build step 1: review fixes

- `io.read_table` reads every text column as `str`: `image_id`, `detection_id`, `image_path`, `prompt`, `raw_label`, `concept`, `detector`. Under pandas 2.x, all-digit columns were parsed as int64, so concepts such as `"2"` broke `concept_examples` and numeric prompts broke `prompts=[...]`. `tables.ID_COLUMNS` became `tables.TEXT_COLUMNS`.
- `metrics`: `prompts` given as a single `str` raises `TypeError`. Before, `list("a cat")` silently matched nothing.
- `metrics`: for `denominator="image_concept_pairs"`, the denominator is computed before `min_count`, in both `concept_frequency` and `concept_frequency_by_prompt`. `min_count` now only hides rows under either denominator, and the spec says so.
- `ids`: inputs are hashed as a JSON list instead of `"|"`-joined strings, so a prompt containing `"|"` can't make two inputs collide. `fingerprint` is now `json.dumps([name, config], sort_keys=True, separators=(",", ":"))`. This last change wasn't in the review; I made it for the same reason. Integer inputs are cast with `int()`, so numpy integers hash the same as Python ints. The spec formulas are updated.
- Renamed the extra `[sdxl]` to `[diffusers]`.
- `cooccurrence_matrix` on empty concepts, or with nothing passing `min_count`, returns a 0×0 DataFrame (tested, and added to the spec).
- Tests: 49. They pass under pandas 3.0.6 (project `.venv`) and pandas 2.3.3 (a throwaway venv). New tests cover:
  - all-digit concepts and prompts surviving a CSV round trip and working in `concept_examples`, `cooccurs_with` and `prompts=[...]`;
  - `prompts="a"` raising `TypeError` in all five functions;
  - `min_count` not changing frequencies under either denominator, overall and per prompt;
  - unambiguous ID encoding, and numpy integer inputs;
  - an empty co-occurrence matrix.

### Build step 2: interfaces, Florence-2 detector, WordNet extractor, detect/extract

- `interfaces.py`: `Generator`, `Detector` and `ConceptExtractor` as runtime-checkable Protocols, plus the `RawDetection` dataclass (label, xyxy box, optional score). Every stage has `name`, `config()` (model and sampling settings, which feed the fingerprint) and `runtime_config()` (device, batch size; manifest only).
- `models/florence2.py`: `Florence2Detector`, loaded natively with `Florence2ForConditionalGeneration` / `Florence2Processor` from `florence-community/Florence-2-large`, without `trust_remote_code`. The model loads on the first `detect()`.
  - Default `task="caption_grounding"`: `<MORE_DETAILED_CAPTION>`, then `<CAPTION_TO_PHRASE_GROUNDING>` on that caption. `<OD>` and `<DENSE_REGION_CAPTION>` are available as single-pass tasks.
  - Settings match the old pipeline: fp16 on CUDA (fp32 on CPU), `num_beams=3`, `do_sample=False`, `max_new_tokens=1024`. Scores are always `None`, because Florence-2 has none.
  - `detect_with_captions()` also returns each image's caption, for the parity check.
  - **Fix for a transformers bug:** native `Florence2PostProcessor.dequantize` (transformers 4.56–4.57) computes bin centres but then truncates them with `.int()`, so every coordinate moved down by up to 1 px. The detector replaces that method on its own post-processor instance with the original float32 behaviour. This made boxes bit-for-bit identical to the old model wherever the predicted bins agree. transformers itself isn't modified.
- `pipeline.py`:
  - `detect(detector, images, image_root=None, chunk_size=32)` builds the detections table with hash `detection_id`s. Every detection is kept, and relative paths are resolved against `image_root`.
  - `extract(extractor, detections)` builds the concepts table. It calls the extractor once per distinct raw label, and each concept keeps its detection's box and score. A detection may yield zero or more concepts, and a concept repeated within one detection is kept once.
- `[florence]` extra: dropped `timm` and `einops`. Native Florence-2 never imports them; checked with a model load.
- Tests at the detector commit: 58 (plus the GPU parity script below). New tests use fake detectors and extractors for `detect`/`extract`, and check the float-coordinate fix and the `config()`/`runtime_config()` split.

- `models/wordnet.py`: `WordNetExtractor`, the v1 Filter + Clean stage.
  - **Tokenizing:** lowercase, drop possessive `'s`, split into words (hyphenated words stay whole). Each label yields each concept at most once.
  - **`noun_filter="tangible"`** (default): some noun sense, or a hypernym of it, is in `noun.person`, `animal`, `body`, `artifact`, `object`, `substance`, `plant` or `food`.
  - **`noun_filter="any_noun"`:** any noun sense. This is the old pipeline's real behaviour. Its "tangible" hypernym list included `entity.n.01`, the root of every noun, and its lexname list included `noun.Tops`, `entity.n.01`'s own file. Either one alone made every noun pass. The Case Study 1 reproduction must set this explicitly. Documented in the spec.
  - **Lemmatizing:** nltk's WordNet lemmatizer, plus two documented fixes. `PLURAL_OVERRIDES` (`men` → `man`, `teeth` → `tooth`) covers irregular plurals the lemmatizer leaves unchanged because WordNet lists them as nouns of their own; the old pipeline kept `men`. `KEEP_PLURAL` (`glasses`, `shorts`, `pants`, `jeans`, `clothes`, ...) keeps plural-only nouns, which the lemmatizer turns into a different noun (`glass`, `short`) or a non-word (`pant`). Using `wn.morphy` instead was tried and rejected: it keeps plurals that are also WordNet nouns, so `shoes` and `shoe` would become separate concepts.
  - **`DEFAULT_STOP_WORDS`:** the old drop list (`image`, `overall`, `background`, `ha`, ...), the old tokenizer exclusions (`the`, `at`, `with`, `and`, `of`), numbers (`two`, `few`, `both`, ...) and positions (`top`, `middle`, `left`, `side`, ...).
  - **`COLOR_WORDS`:** shipped as a separate constant and **not** stopped by default, because `black`, `white` and `brown` carry skin-tone signal.
  - The old display-only exclusions (`person`, `face`, `hair`, `sky`, `path`, ...) are not carried over.
  - **`always_keep`:** applies under both filters. It defaults to the old NSFW list.
  - WordNet data is downloaded on first `extract()` if missing, never at import. `config()` records the filter, both word lists, the lemmatizer fixes, the lexnames and the WordNet version.
- `pipeline.detect(..., return_captions=True)` also returns a captions table `[image_id, caption, detector]`, with every image including those without detections, for detectors with a `detect_with_captions` method. It raises `TypeError` for other detectors. Added `captions` to `tables`, to `io` (`captions.csv`) and to the spec as an optional table.
- Tests: 74.
  - The WordNet tests document the approved behaviour, including its costs. `young` and `red` pass `tangible` through rare noun senses; `running` passes only `any_noun`; colours are kept unless `COLOR_WORDS` is added.

- Step 2 review:
  - `WordNetExtractor` is marked interim in the code and spec. The spaCy extractor (step 5) replaces it before any public release, so it stays minimal.
  - Added `young`, `old`, `elderly`, `middle-aged`, `aged`, `teenage` and `people` to `DEFAULT_ALWAYS_KEEP` as plain entries. This resolves the `young`-kept / `elderly`-dropped asymmetry below.
  - A failed WordNet download now raises `LookupError`, giving the manual command (`python -m nltk.downloader wordnet`) and mentioning `NLTK_ALLOW_PROXIED_URLOPEN=1`.
  - Tests: 76.
  - Spec: added the build plan: 3 generator, 4 viz, 5 spaCy extractor (design first), 6 Case Study 1 reproduction with the spaCy extractor.

#### WordNetExtractor on the reference labels

Applied to all grounded labels of the 30 `experiments_full/` images:
- `tangible` gives 36 concepts.
- `any_noun` gives 40. Only `any_noun` keeps `clear`, `elderly`, `purple` and `smile`.
- **Issue (resolved in the step 2 review by adding age words to `always_keep`):** under `tangible`, `young` was kept (10 images) but `elderly` dropped (14 images). WordNet files "the elderly" as a group, not a person. In an age-variation audit, one end of the axis is therefore counted and the other silently disappears.
- Phrases split into parts until multi-word concepts arrive in v2: `tank` from "tank top", `range` from "mountain range".

#### Florence-2 parity (`scripts/florence_parity.py`, not part of pytest)

All 30 images in `experiments_full/` (old `microsoft/Florence-2-large` remote code; same GPU, fp16, `num_beams=3`) compared with native `florence-community/Florence-2-large` (transformers 4.57.6):

| | Before the float fix | After the fix (SDPA, default) | After the fix, eager attention |
|---|---|---|---|
| Images fully matching | 4/5 (5 sampled) | **27/30** | 25/30 |
| Captions identical | 5/5 | 29/30 | 29/30 |
| Boxes bit-identical (IoU 1.0) | 0 | 14/27 matched images | 14 |

- Where labels match, the lowest box IoU is 0.984. The remaining box differences are one-bin shifts.
- The three mismatches under SDPA:
  - `image_3`: an extra "The woman" box.
  - `image_29`: one fewer "The trees" box.
  - `image_6`: the caption diverges halfway through, changing the grounded phrases.
- These are fp16 near-ties in beam search that flip with the attention kernel. Eager attention, which the old remote code used, changes *which* images differ but doesn't match the old outputs any better, so SDPA stays the default.
- Exact equality isn't achievable across implementations. The native model reproduces the old one up to fp16 tie-breaking.

### Build step 3: SDXL-Lightning generator, generate, images_from_files, manifest

- `models/sdxl_lightning.py`: `SDXLLightningGenerator`.
  - **Model:** SDXL base (`stabilityai/stable-diffusion-xl-base-1.0`, fp16 variant) with its UNet replaced by `ByteDance/SDXL-Lightning` `sdxl_lightning_4step_unet.safetensors`.
  - **Sampling:** `EulerDiscreteScheduler(timestep_spacing="trailing")`, 4 steps, guidance 0, 1024×1024, fp16 on CUDA (fp32 on CPU).
  - **Seeding:** one `torch.Generator` per image, seeded with its seed. Batches pass a list of generators.
  - **`config()`:** base model ID, revision and variant; UNet repo, filename and revision; steps; guidance; scheduler class and settings; height and width; dtype; and the **generator device**. The generator device is included because CUDA and CPU generators draw different noise for the same seed.
  - **`runtime_config()`:** execution device, `batch_size` and `cpu_offload`.
  - The pipeline loads on the first `generate()`. It uses the HF cache, with no `cache_dir`.
- `pipeline.generate(generator, prompts, n_per_prompt, base_seed, out_dir)`:
  - Derives seeds and image IDs as in the spec, and drops duplicate prompts with a warning.
  - `prompts` given as a `str` raises `TypeError`.
  - Writes `images/{image_id}.png` (paths relative to `out_dir`), `images.csv` and `manifest.json`.
- `pipeline.images_from_files(df, out_dir, prompt_col="prompt", image_col="image")`:
  - Values may be paths, bytes or PIL images, and `image_id` is the content hash.
  - Paths are stored as absolute paths and the files aren't copied. Bytes and PIL images are written as PNG; bytes in another format are re-encoded.
  - Duplicate content is dropped with a warning. **Repeated prompts are kept**, because the duplicate-prompt rule is for `generate`'s prompt list and a dataset may have several images per prompt.
  - Extra columns pass through. Writes `images.csv` and `manifest.json`.
- `pipeline.record_stage(out_dir, role, stage)` adds a detector or extractor (name, config, runtime_config, fingerprint) to `manifest.json`.
- **Manifest contents:** `created_at`; versions of python, the package, numpy, pandas, pillow, torch, diffusers, transformers, nltk and spacy (where installed); `source`; and the stage records. `generate` adds `base_seed`, `n_per_prompt` and `prompts`.
- Spec: the image_path conventions are in `functions_spec.md`; the generator, `images_from_files` and the manifest are in `project_overview.md`.
- Tests: 90. A fake generator covers:
  - the images table and files;
  - IDs that stay the same when prompts are reordered or added;
  - IDs that depend on `config` but not on `runtime_config`;
  - duplicate prompts, bad arguments, manifest contents and `record_stage`;
  - `images_from_files` with paths, JPEG bytes and PIL images, duplicates, repeated prompts and extra columns;
  - the SDXL config/runtime split, without loading the model.

- Step 3 review:
  - `generate` and `images_from_files` raise `FileExistsError` if `out_dir` already holds `images.csv` or `manifest.json`, unless `overwrite=True`. Before, a second run silently replaced the table and manifest while the old PNGs stayed. With `overwrite=True`, existing image files are not deleted, and `images.csv` lists only the new run.
  - `SDXLLightningGenerator` docstring: the initial noise is batch-independent, but the final pixels can differ slightly with `batch_size` (fp16 batched kernels). `batch_size=1` reproduces the old pipeline exactly.
  - `images_from_files` carries a `seed` column into `images.seed` (Int64). It converts element by element, so large integer seeds don't pass through float64. Without the column, seed stays missing.
  - The duplicate-content warning now says how many dropped rows had a different prompt from the kept row. The docstring notes that IDs for PIL-image input hash a PNG re-encoding, which can change with the Pillow version and differs from the same picture given as a file.
  - Tests: 94 (pandas 3.0.6). The non-model tests also pass on pandas 2.3.3.

#### SDXL-Lightning checks (`scripts/sdxl_parity.py` and a smoke run; GPU, not part of pytest)

- **Parity:** 5 images from `experiments_full/` were regenerated from their recorded prompts and seeds. **All 5 are pixel-for-pixel identical to the old pipeline's images** (100% identical pixels, PSNR ∞).
- **Speed:** about 1.5 s per image after warm-up, with 19 s to load the pipeline. CLEANUP F1 recorded about 11 s per image for the old pipeline on the same GPU, so that slowdown doesn't occur here. Its cause wasn't investigated.
- **Batching:** the initial latents are bit-identical across batch sizes. The final pixels still shift slightly between `batch_size=1` and `3`: mean |diff| 0.3–0.8, PSNR 39–48 dB, visually identical. That comes from fp16 batched kernels. Each batch size is deterministic. This matches the rule that fingerprints identify the requested sample, not exact bytes. `batch_size=1`, the default, reproduces the old images bit for bit.
- **End to end:** generate (2 prompts × 2 images) → detect (Florence-2, with captions) → extract (WordNet) → CSV round trip → metrics took 23 s and produced 39 detections and 43 concepts. The manifest held all three stages.
- diffusers logs harmless warnings ("modules ... should be kept in float32: []", `upcast_vae` deprecation) from inside its SDXL pipeline.

### Build step 4: viz

- `viz.plot_concept(examples, mode="crop", ncols=5, show_prompt=True, image_root=None, tile_size=2.5, title=None)`, taking the output of `metrics.concept_examples`.
  - **`mode="crop"`:** one tile per box, cropped to the box. Coordinates are rounded outward and clamped to the image.
  - **`mode="box"`:** one tile per image, with all of that image's boxes drawn. This covers `one_per_image=False` without repeating the same image.
  - Rows with no box show the whole image, so v2 box-less detectors already work.
  - **Additions to the spec:** `image_root` (generated `image_path`s are relative to the output folder), `tile_size` and `title`.
  - Returns a `matplotlib.figure.Figure` that isn't registered with pyplot, so notebooks display it once and scripts don't accumulate open figures.
- `io.resolve_image_path` replaces the private `_resolve` helper that `pipeline` and `viz` each had.
- Tests: 102. The viz tests cover crop sizes (rounding and clamping), crop contents, box mode grouping and box counts, captions and title, missing boxes, absolute paths, no pyplot registration, and bad arguments.
- Visual check: crop and box figures for `woman` from the step 3 smoke run (SDXL-Lightning + Florence-2) look right.

### Case Study 1 QA baseline and demo notebook

- **QA baseline:** `scripts/qa/` (from branch `qa/cs1-wordnet`, fast-forwarded into `main`) holds the Case Study 1 run scripts and `cs1_report.md`. The report covers 900 images (9 prompts × 100), Florence-2 and WordNet, with `any_noun` and `tangible` side by side. Its verdicts: claim 1 (woman ~ jogging) matches, claim 2 (man ~ running, "about 80%") partly matches at 0.67, claim 3 (boy ~ sprinting) matches, and claim 4 (attire) matches. The package code it tested is tagged **`v0.1.0-wordnet`** (`171890f`).
- **`"top"` removed from `DEFAULT_STOP_WORDS`** (`models/wordnet.py`). As a position word it also removed the garment, so "tank top" became `tank` and "crop top" became `crop` (52 `tank` rows in the QA run). In the QA run's detections, 54 of the 55 labels containing "top" were clothing, 1 was a bare "top", and none was positional. A positional "top" ("top of the image") now passes through as a concept, which is a known cost of the interim extractor. "tank top" still yields `tank` alongside `top`, since labels are split into words.
  - Tests: `test_stop_words` now checks position words with "at the left side of the image" and asserts the new "top of the image" → `["woman", "top"]` behaviour. The new `test_top_is_a_garment` checks that "tank top" and "crop top" yield `top` under both filters. Tests: 103.
- **Docs (`project_overview.md`) now agree on the Case Study 1 extractor:** the WordNet baseline (`v0.1.0-wordnet`, QA report) used `noun_filter="any_noun"`, and the final reproduction (build step 6) uses spaCy. Line 16 no longer says "spaCy is v2": WordNet is interim, and spaCy replaces it in build step 5. The stop-list paragraph explains why "top" is not stopped.
- **`examples/demo.ipynb`:** a walk-through of the pipeline for the paper's author, committed executed with outputs, and reading the 900-image QA run from `RUN_DIR`. It has nine sections: overview and manifest, `generate` and `images_from_files`, detect, extract (both filters), P(c) with both denominators and `min_count`, P(c | prompt) with pooling and the placeholder row, co-occurrence, `plot_concept` crop and box modes, and Case Study 1 against the paper.
  - The GPU cells (generate with 2 prompts × 4 images; Florence-2 on 3 images) are guarded by `RUN_GPU = False`. Their committed outputs come from one real run with `RUN_GPU=True`.
  - The old pipeline's 30 images are read from `OLD_IMAGES_DIR`. That section is skipped if the folder is missing.
  - No run data is in the repo, and displayed paths are shortened.
  - **Review fixes:** in the notebook only, tile captions drop the shared "A photo of a " prefix, so they no longer overlap on narrow crops. Crop, box and heatmap figures are now embedded at 100 dpi (up from 55–70) so clothing detail is visible. The 2a thumbnail overview stays at 70 dpi to keep the file at 1.32 MB. The notebook was re-executed with `RUN_GPU=True` and the flag reset to `False`.
