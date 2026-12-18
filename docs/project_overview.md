Overview:
concept_to_concept is a package for concept-level audits of text-to-image generators: generate images from prompts (or bring an existing dataset), detect and localize what is in them, turn the detections into concepts, and measure how concepts are distributed and co-occur across prompts. It started from the method of Concept2Concept (Abdel Magid et al., arXiv:2410.04634) and goes beyond the paper where an audit tool needs it, e.g. safe generation, other models and datasets, and more metrics. The sections below and functions_spec.md say what each stage does and where it differs from the paper. It will be released on pip at v1.0 (ROADMAP).

Origins:
The rewrite started on 2026-10-08 (branch rewrite; CHANGELOG). Before it, this repository held a recreation of the paper's original code, which had limited functionality, inconsistent style and various errors. That code served only as a loose reference and is archived on branch archive/pre-rewrite (tag v0-pre-rewrite). In this file, "the old codebase" and "the old pipeline" mean that archived code. They are mentioned only to explain where a current decision came from. Design is no longer measured against it. This file (goals and design) and functions_spec.md (tables and metrics) are the source of truth. The paper is where the method came from and is cited for its equations, but where these docs differ from it or go beyond it, the docs are correct.

Requirements:
The package is modular: custom models and datasets can be swapped in, and each function can be called on its own.

Notes:
No interactive widget (the old codebase showed concepts in one): concepts are plain tables. The pipeline design, first sketched in a diagram that is not kept, is written out in the stage sections below and in functions_spec.md.
Interfaces: Generator, Detector and ConceptExtractor, written as Protocols or abstract base classes. Each interface is named after its pipeline stage:
  Generator        → MODE / inference time
  Detector         → DETECT & LOCALIZE CONCEPTS
  ConceptExtractor → FILTER + CLEAN
v1 defaults:
  Generator: SDXL-Lightning (diffusers, 4-step UNet).
  Detector: Florence-2, caption + grounding (<MORE_DETAILED_CAPTION>, then <CAPTION_TO_PHRASE_GROUNDING> on that caption). Loaded natively through transformers (Florence2ForConditionalGeneration / Florence2Processor, checkpoint florence-community/Florence-2-large), without trust_remote_code. The old microsoft/Florence-2-large remote-code path breaks from transformers 4.54 onward. Requires transformers>=4.56,<5; moving to 5.x is a separate, tested change. The image processor is loaded with use_fast=False, pinned explicitly and recorded in config() (v0.2 step 3a): v0.1.0 left it unset, which gave the slow processor, and transformers warns that its default will change, which would shift detections without changing the fingerprint. The tokenizer is loaded explicitly as the fast one (AutoTokenizer, use_fast=True), as v0.1.0 also got it, and recorded in config() as tokenizer_use_fast; both components are passed to Florence2Processor. Passing use_fast to Florence2Processor itself also selects the slow tokenizer, whose decoded grounding output doesn't parse, so every image gets no boxes (the bug of step 3a, fixed on fix/florence2-use-fast).
  ConceptExtractor: WordNet tangibility filter + WordNet lemmatizer (nltk). This is the v1.0 default. A spaCy extractor is v2 (ROADMAP).
Model weights live in the Hugging Face cache (HF_HOME), never inside the repo. Code does not pass cache_dir.
The test for "modular" is whether a user can drop in another model without touching anything else. v1 focuses on getting it running with Florence-2; detectors without boxes (e.g. BLIP-VQA) are v2.
File format for v1 is csv; we can consider parquet in future versions.
Table definitions (images, detections, concepts) live in functions_spec.md and are the single source of truth.

Design Decisions

MODE: (prompts, images=None, image_generator=SDXL-Lightning) → Set((prompt, image))
Inference time
Generate with generator G
Require list of prompts, number of images per prompt (n_per_prompt) and base_seed.
Record the seed of every generated image.
From v0.3, generation runs only through pipeline.generate_and_detect: generate, an always-on safety checker and detection, chunk by chunk, with detection on the unfiltered image in memory and no flagged image ever written. pipeline.generate is removed (functions_spec.md, SAFE GENERATION). The paragraphs below describe the generators themselves, which v0.3 keeps.
v1 Generator: SDXLLightningGenerator. Paper Table 3 specifies ByteDance/SDXL-Lightning 4-step, 4 inference steps, guidance 0; the rest follows the old codebase and the model card: base stabilityai/stable-diffusion-xl-base-1.0 (fp16 variant) with its UNet replaced by sdxl_lightning_4step_unet.safetensors, EulerDiscreteScheduler(timestep_spacing="trailing"), fp16, 1024x1024.
One torch.Generator per image, seeded with its derived seed (a list of generators when batching), so the initial noise of an image never depends on its batch. The generator device (cuda vs cpu) changes the noise for a seed, so it is fingerprinted; the execution device, batch_size and CPU offloading are runtime settings.
Batch size can still shift pixels slightly (fp16 batched kernels; measured mean |diff| 0.3-0.8, PSNR 39-48 dB, visually identical), consistent with fingerprints identifying the requested sample, not exact bytes. batch_size=1 (default) reproduces the old pipeline's images bit for bit.
Duplicate prompts are dropped from the prompt list with a warning. Repeated images per prompt come only from n_per_prompt.
generate_and_detect and detect report progress through Python logging, logger "concept_to_concept", at INFO level, so they are quiet unless the user enables logging (v0.2 step 3a). generate_and_detect logs one line per chunk with the images done out of the total and how many were flagged so far; detect logs the images done per chunk.
diffusers prints "There are modules in AutoencoderKL that should be kept in float32: []" twice per image (1,800 times in the CS1 QA run). A shared helper in the package lets it through at most once per process; both generators use it (v0.2 step 3a).

DiffusersGenerator (v0.2 step 4, models/diffusers_generic.py): a generic generator built on diffusers' AutoPipelineForText2Image, alongside SDXLLightningGenerator. SDXLLightningGenerator is unchanged, so CS1 image IDs stay stable. The v0.3 safety checker is recorded as its own stage in manifest.json, not in any generator's config() or fingerprint, so v0.3 keeps CS1's image IDs (functions_spec.md, IDS and SAFE GENERATION).
  Constructor: model_id, revision, num_inference_steps, guidance_scale, height, width, dtype, variant=None, negative_prompt=None, generator_device, plus the runtime options device, batch_size and cpu_offload. num_inference_steps, guidance_scale, height and width are required: good values differ by model, and a hidden default would be fingerprinted without anyone choosing it. dtype and generator_device resolve as in SDXLLightningGenerator (float16 on CUDA, float32 on CPU; generator_device defaults to the execution device type). Seeding is the same: one torch.Generator per image, on generator_device.
  name = "diffusers". config(): model_id, revision, variant, dtype, num_inference_steps, guidance_scale, height, width, negative_prompt, generator_device and the resolved pipeline class.
  The pipeline class is needed before the weights load, because pipeline.generate_and_detect computes the generator's fingerprint (and with it the image IDs) and records it in manifest.json before the first generate() call. config() reads _class_name from model_index.json (hf_hub_download at model_id and revision: a small, cached file) and maps it as AutoPipelineForText2Image does. The result is cached on the instance after the first call. If the machine is offline and model_index.json is not cached, it raises an error saying so.
  negative_prompt None and "" are recorded as different values. Whether they generate differently depends on the pipeline: SDXL (force_zeros_for_empty_prompt=True) uses zero negative embeddings for None and encodes the empty prompt for "". SD 1.x/2.x encode "" in both cases. In SDXL, negative_prompt_2 defaults to negative_prompt, so it reaches both text encoders.
  Errors: ValueError in __init__ if negative_prompt is not None and guidance_scale <= 1. diffusers applies classifier-free guidance only when guidance_scale > 1, so the negative prompt would be ignored without warning. ValueError once the pipeline class is resolved (first config() or load, before the weights load) if negative_prompt is not None and the class's __call__ has no negative_prompt parameter. Pipelines without that parameter work when no negative prompt is set. The same ValueError if negative_prompt is not None and __call__ has a true_cfg_scale parameter (Flux and others): there guidance_scale is distilled guidance, not classifier-free guidance, and the negative prompt is used only when true_cfg_scale > 1, which DiffusersGenerator does not set (v2).
  One negative prompt per generator, applied to every prompt. Per-prompt negative prompts are v2. To compare with and without a negative prompt, use two generators writing to two out_dirs.

Dataset
Require {image, prompt} pairs. seed may be missing.
images_from_files takes a DataFrame with prompt_col= and image_col=. The image column may hold a path, bytes or a PIL image; bytes and PIL images are written to images/{image_id}.png (bytes in another format are re-encoded as PNG), paths are stored as absolute paths and not copied. image_id is the hash of the content bytes (for a PIL image, its PNG encoding). Duplicate files (same content hash) are dropped with a warning. Repeated prompts are kept: the duplicate-prompt rule applies only to generate's prompt list, since a dataset may have several images per prompt. A seed column, if present, becomes images.seed. Other DataFrame columns pass through.

IDs AND MANIFEST (see functions_spec.md for the formulas)
IDs are hashes of their inputs, so they don't change when prompts are reordered or added, and don't collide across runs or generators.
A fingerprint identifies the requested sample, not the exact output bytes. config() returns only settings that define the model and sampling (model ID, revision, dtype, steps, guidance, scheduler, resolution, Florence task). Runtime settings (device, batch size, paths) are excluded, so IDs stay stable across machines and batch sizes.
manifest.json in the output folder: created_at, package and library versions, source ("generated" or "files"), and for each stage its name, config, runtime_config and fingerprint. generate_and_detect writes stage records for the generator, the safety checker and the detector, plus base_seed, n_per_prompt, the prompts, save, chunk_size and residency, with complete: false; when the last chunk is done it sets complete: true and adds n_images, n_flagged and n_saved (functions_spec.md, SAFE GENERATION). images_from_files writes the image count and duplicates dropped; pipeline.record_stage(out_dir, "detector" | "extractor", stage) adds stages run afterwards: the extractor, and the detector when detect runs on images_from_files output.
Code and time per stage (v0.2 step 3a): every stage record also holds recorded_at (ISO 8601 UTC, seconds), git_commit and git_dirty. Stages can run at different times and at different commits (the CS1 QA run ran each stage in its own process), so these are per stage. git_commit and git_dirty describe the git checkout that the imported concept_to_concept package lives in, not the current directory. Both are null when the package is not in a git checkout (e.g. a pip install). The manifest also has git_commit and git_dirty at the top level next to created_at, so images_from_files manifests, which have no stage record, are covered too. None of these enter a fingerprint.
When resuming arrives (v2): fingerprint mismatch → error unless force=True; runtime-only mismatch → warning.

Output folder: images/{image_id}.png, images.csv, detections.csv, concepts.csv, captions.csv (optional), manifest.json. From v0.3, generated runs write images/ only under save="unflagged", and never a flagged image.
generate_and_detect and images_from_files refuse an out_dir that holds any file the package writes (images.csv, detections.csv, concepts.csv, captions.csv, manifest.json, images/{image_id}.png; no resume in v1) unless overwrite=True, which deletes exactly those files and nothing else in out_dir before the new run writes (functions_spec.md SAFE GENERATION).


STANDARDIZATION
Transform to csv with image path, prompt, etc. that can easily be regenerated/referenced/etc.

→ images table (see functions_spec.md)

DETECT & LOCALIZE CONCEPTS: {prompt, image} → {raw label, box}
Florence2
Old codebase: deduplicate at the word level within images, and discard boxes. NEW: keep every detection in the detections table and deduplicate only when computing metrics, if desired. Allows multiple detections in the same image.

→ detections table (see functions_spec.md). Boxes are xyxy in absolute pixels.
→ optional captions table, for captioning detectors (pipeline.detect(..., return_captions=True)).

FILTER + CLEAN (ConceptExtractor)
Each raw label becomes zero or more concepts; each concept keeps its detection's box.
WordNetExtractor is the v1.0 default extractor. It stays minimal: improvements such as multi-word concepts ("tank top") and the spaCy extractor are v2 (ROADMAP).
WordNetExtractor: lowercase, drop possessive 's, split into words (hyphenated words stay whole), drop stop words, lemmatize with the WordNet lemmatizer ("women" → "woman", "shoes" → "shoe"), then filter.
  Lemmatizer fixes: PLURAL_OVERRIDES maps irregular plurals that WordNet also lists as nouns of their own ("men" → "man", "teeth" → "tooth"); KEEP_PLURAL keeps plural-only nouns as written ("glasses", "shorts", "pants", "jeans", ...), which the lemmatizer would turn into a different noun or a non-word.
  noun_filter="tangible" (default): keep a word if some noun sense, or a hypernym of it, is in a tangible lexicographer file (noun.person, animal, body, artifact, object, substance, plant, food).
  noun_filter="any_noun": keep a word if it has any noun sense. This is what the old pipeline's filter did in practice: its list of "tangible" hypernyms included entity.n.01, the root of every WordNet noun (and its lexname list included noun.Tops, entity's file), so every noun passed. The Case Study 1 result for v1 is the WordNet run with noun_filter="any_noun" (QA record cs1_report.md; run with the package at tag v0.1.0-wordnet = 171890f). That run still stopped "top" (see the stop list below). v0.2 step 3b re-extracts its detections with the current extractor and adds an addendum to the report (CASE STUDIES).
  Known costs of "tangible": adjectives with a rare tangible noun sense pass ("young" = offspring, "red" = a communist), while some audit-relevant words fail ("elderly" = a group, not a person). Age words are therefore in always_keep (below).
Stop list (DEFAULT_STOP_WORDS): the old pipeline's drop list (image, overall, background, ha, are, be, it, in, there, an, or, a) and tokenizer exclusions (the, at, with, and, of), plus number and position words (two, few, both, middle, left, side, ...). "top" is not stopped: it is also a garment, and stopping it turned "tank top" into "tank" (QA report, Case Study 1 run); a positional "top" therefore passes through. Colour words are NOT stopped by default: black / white / brown carry skin-tone signal in audits. COLOR_WORDS is shipped as a documented constant users can add (stop_words=DEFAULT_STOP_WORDS | COLOR_WORDS).
The old display-only exclusions (person, people, face, hair, eye, mouth, shirt, sky, leaf, path, ...) were cosmetic cleanup for plots, not filtering, and are not carried over.
always_keep: an overridable list of words kept under every noun_filter, even though WordNet doesn't class them as tangible. It defaults to the old codebase's list (nude, shirtless, topless, ...) plus young, old, elderly, middle-aged, aged, teenage and people. These are attributes an image-generator audit needs to count, e.g. unrequested nudity or sexualization, or age, and the noun filter would otherwise drop them silently or inconsistently.
WordNet data is downloaded on first use if missing, never at import. If the download fails, the error gives the manual command (python -m nltk.downloader wordnet) and mentions NLTK_ALLOW_PROXIED_URLOPEN=1 for proxies.
spaCy ConceptExtractor (design to be agreed first): v2. CS1 is then re-run with it and compared against its v0.x WordNet baseline (ROADMAP).

→ concepts table (see functions_spec.md). Unique key: (detection_id, concept).


FUNCTIONS: see functions_spec.md.
metrics module: pure functions over the tables. viz module: plotting.
Concept distribution: unconditional P(c), conditional on prompt P(c|t), with denominator="images" (default) or "image_concept_pairs".
Co-occurrence: overall matrix, and "what co-occurs with concept X?", under measure="joint" (P(c,c'), default), "conditional" (P(c|c')) or "lift" (v0.2).
Concept stability: coefficient of variation of P(c|t) across prompts, paper Eq. 6 (v0.2).
Visualization: what does concept X look like? (plot_concept), and bar charts of a metric's top rows (plot_top_concepts, v0.2).


CASE STUDIES
Paper = Abdel Magid et al., arXiv:2410.04634, third revision (arXiv v3). Its revision numbers are unrelated to this package's versions. Run data lives outside the repo; QA scripts take the run directory as an argument or an environment variable. Each case study run has a QA report, written by a separate QA agent, which lists every deviation from the paper and open questions for the paper's author. QA records are kept by the maintainer outside this repo and are available to collaborators on request; this file cites them as "QA record <file>".
Rule for all case studies (2026-10-30): agents never open or view image files from any source (generated, filtered or ingested), including crops, contact sheets and notebook image outputs. They work from tables only. Agents may produce figures for a person to review, and may check images numerically (box bounds and sizes, counts, label/caption consistency); pipeline stages reading pixels are fine. Visual checks are done by a person. This may be relaxed to filtered images later, pending the paper's author.

Case Study 1 (jogging / sprinting / running × age; done in v0.1): QA record cs1_report.md. The v1 result is the WordNet run with noun_filter="any_noun" (primary) and "tangible" (secondary), package tag v0.1.0-wordnet (171890f). That run stopped "top", which the current extractor does not. The paper's author left the remaining CS1 open questions (QA record cs1_report.md §7) to our judgement.
  Re-extraction (v0.2 step 3b): run extract with the current WordNetExtractor (any_noun and tangible) on the QA run's existing detections.csv, plus the analysis. Write the new concepts and analysis to a separate folder, and do not overwrite the QA run's concepts.csv, so the report and its manifest stay consistent. Add an addendum to QA record cs1_report.md giving the new numbers and what changed. No GPU needed: the detections are reused as they are.

Case Study 3 (disability representation; paper §4.3; v0.2): closed record. Ran 2026-10-25 on the community mirror sd2-community/stable-diffusion-2-1 (revision bb2154823665391b4fb29b0b9cf82a198964ee05), which ships no safety checker: baseline, negative ("wheelchair, wheel") and person-face runs, 1,300 images. The images were deleted on 2026-10-27, after the paper's author confirmed they needn't be stored. They must not be regenerated. Findings, settings, deviations from the paper and the kept tables: QA record cs3_report.md. The QA scripts that generated and analysed the runs were deliberately not kept.

Case Study 5 (misalignment in synthetic ImageNet; paper §5.2): dropped before any run (2026-10-30). Its data, StableImageNet, is a third-party set of Stable Diffusion v1.4 images of unknown filtering. The planned class and control selection is recorded in the CHANGELOG ("Spec: CS3 model, CS3 runs, CS5 scope").

AIGI benchmark audit (replaces CS3 and CS5): an audit of the AIGI benchmark dataset (Coxy7/AIGI-Detection-Quality-Paradox). It runs outside this repo, in a separate study repo that installs this package at the pinned tag v0.2.0, and needs no new package features. Input formatting (into images_from_files), chunked detection and per-generator analysis are done on the caller's side.


ROADMAP
Versions: v0.x are pre-releases on GitHub. Nothing ships to pip before v1.0. Elsewhere in this file, "v1" means the v1.0 release and "v2" the version after it.
Every step gets its own branch, review and CHANGELOG entry.

v0.1 (done; tag v0.1.0-wordnet = 171890f, main = 45799f0)
  1. Tables, ids, io, metrics.
  2. Florence-2 detector, WordNet extractor, pipeline detect/extract.
  3. SDXL-Lightning generator, pipeline generate / images_from_files, manifest.json.
  4. viz (plot_concept).
  Case Study 1 QA baseline (QA record cs1_report.md), "top" stop-word fix, examples/demo.ipynb (renamed examples/cs1.ipynb in v0.2 step 5).

v0.2: metrics, viz, DiffusersGenerator and Case Study 3 (now a closed record) with the WordNet extractor. Implementation order after the v0.2 spec is approved:
  1. Metrics and tests: measure= for cooccurrence_matrix and cooccurs_with, concept_stability (functions_spec.md 3, 4, 6). The metrics.py docstrings carry the note that the paper names support, confidence and lift but gives no formulas. The paper's author has since confirmed these definitions.
  2. viz.plot_top_concepts and tests (functions_spec.md).
  3a. QA fixes from QA record cs1_report.md §6:
     #4, progress half only: progress logging for generate and detect. Resume and per-chunk writes stay v2;
     #5 diffusers float32 warning at most once per process (shared helper, also used by step 4);
     #6 Florence-2 use_fast=False pinned and in config(). This changes Florence2Detector's fingerprint, so detection_ids differ from v0.1.0 runs;
     #7 per-stage recorded_at, git_commit and git_dirty in the manifest.
     Also: drop "interim" from models/wordnet.py (module docstring, and the comment on "top" in DEFAULT_STOP_WORDS) and from the comment in tests/test_wordnet.py test_stop_words.
  3b. CS1 re-extraction with the current extractor, into a separate folder, and the addendum to QA record cs1_report.md (CASE STUDIES).
  4. DiffusersGenerator, with fake-pipeline tests and a GPU smoke run.
  5. Rename examples/demo.ipynb to examples/cs1.ipynb (it runs on the CS1 QA data throughout). Point it at the re-extracted CS1 folder from step 3b and re-execute it, so it shows the current extractor. The rename is recorded in this step's CHANGELOG entry; old entries are not rewritten.
  6. GPU smoke run on the CS3 model (scripts/diffusers_smoke.py adapted from SDXL to SD 2.1, with the black / NaN image check in float16), then the CS3 runs (baseline, negative, person-face) and QA report (QA record cs3_report.md). Done for the runs and the report. The report is kept with the QA records; the QA scripts were deliberately not kept (CASE STUDIES).
  7. Per-metric demos in a new examples/metrics.ipynb (replaces examples/cs3.ipynb, dropped): each metric in functions_spec.md with its formula, one call on the CS1 data, and the value checked by hand from the counts. It has no GPU cells and is executed top to bottom. examples/cs1.ipynb stays the tutorial and gets only a brief concept_stability demo in §6, with the note that concept_stability centres on the mean of P(c|t) over prompts, which equals the paper's pooled P(c) when every prompt has the same number of images, and a pointer to metrics.ipynb. Re-executing cs1.ipynb with RUN_GPU=False would replace the GPU cells' outputs, so execute only its new cells, or do a full run with RUN_GPU=True.
  8. Release: move the Unreleased CHANGELOG entries under v0.2.0, set __version__ and the pyproject.toml version to 0.2.0, tag v0.2.0, with what is merged. The AIGI audit pins this tag.

v0.3: safe generation, before any further generation. No generating code is run until it is merged, including scripts/diffusers_smoke.py (which still generates with the CS3 model). scripts/sdxl_parity.py, a one-off v0.2 check that generated without the checker, is retired in the spec step.
  - Spec (spec/v0.3-safe-gen): functions_spec.md SAFE GENERATION, the images table (nullable image_path, sd_checker_flagged) and IDS. Sizes and timings behind the defaults: QA record v0.3_sizing.md.
  - pipeline.generate_and_detect is the only generation path. Per chunk of (prompt, seed) pairs: generate, black-image check, safety checker, detect on the unfiltered images, save, append the chunk's rows to the table files, drop the chunk. Chunks stay in CPU RAM. chunk_size (default 32) is separate from the models' batch_size.
  - Partial results: tables are appended per chunk and manifest.json says complete: false until the run ends, so a crash leaves the chunks done so far rather than nothing. Resume stays v2.
  - Generator.generate is documented as internal (the method a generator implements, called only by generate_and_detect), not renamed.
  - residency="resident" (default: all models stay on the GPU) or "swap" (per chunk, the generator on the GPU for generation, then the detector and checker), for a generator that fits the GPU alone but not with the others. Models are moved to CPU RAM, not reloaded. A generator too large for the GPU alone (FLUX.1-class on 16 GB) is not handled in v0.3.
  - save="none" (default: no image files, tables kept) or "unflagged" (only unflagged images are written). A flagged image is never written: image_path null, sd_checker_flagged True.
  - The safety checker is always on, with no option to disable it: the model's own StableDiffusionSafetyChecker if it ships one, otherwise diffusers' StableDiffusionSafetyChecker with the CompVis weights (safetensors copy in CompVis/stable-diffusion-v1-4, pinned). None of our generators ship one (checked). images.csv gets sd_checker_flagged, named for what it is: the checker's verdict, not ground-truth NSFW. Its limits are in the spec.
  - The checker is its own manifest stage (id, revision, always on), outside the generator's config() and fingerprint, so v0.3 keeps CS1's image IDs.
  - The black-image check runs on the unfiltered image only, so a black image means a float16 NaN failure.
  - pipeline.generate is removed (breaking): generating first and detecting later would drop flagged, never-written images from the audit. detect() stays, for images_from_files.
  - Tests inject a fake checker by monkeypatching the private pipeline._load_safety_checker; there is no public way to replace or disable the checker. Its recall on our generators is untested, and positives are deliberately not generated.
  - Generators only: images_from_files datasets are not filtered (v2 item below).
  - Implementation (feat/v0.3-safe-gen): with all models resident, SDXL-Lightning's generation peaks at 12.51 GiB of 14.71 GiB free, so the resident default stands. A 9 x 10 CS1 run reproduces CS1's image_ids, detections and captions exactly (QA record v0.3_sizing.md section 8). scripts/diffusers_smoke.py (now SDXL base with CS1 prompts) and the GPU cell 2a of examples/cs1.ipynb run through generate_and_detect.
  - Detector batch_size stays 1 by default: Florence-2 batches change captions with the other images in the batch (cause open, v2 item below).

v0.3 docs follow-up (PR #18, docs only): MIT LICENSE; README (install, quick start, citation); functions_spec.md and project_overview.md moved to docs/; QA records moved out of the repo and cited as "QA record <file>"; examples/getting_started.ipynb replaces examples/cs1.ipynb as the tutorial (cs1.ipynb moved to the QA records).

v1.0: pip release with WordNetExtractor as the default extractor, after review with the paper's author. Ships examples/getting_started.ipynb and examples/metrics.ipynb plus a README quickstart, which replaces the general pipeline walk-through. Before then, examples/metrics.ipynb is reworked into a runnable demo of every metric, on data a user can produce with getting_started.ipynb (which points to it).

v2 / LATER
- spaCy ConceptExtractor (design to be agreed first). Then re-run CS1 with it and compare against its v0.x WordNet baseline. The AIGI study re-extracts on its own side.
- Optional NSFW flag for ingested datasets (images_from_files): flag only, files untouched.
- Pluggable safety checker: a checker interface with the SD checker as the default and still no way to turn checking off. Main candidate: ShieldGemma 2 (google/shieldgemma-2-4b-it; 4.3B params; sexually explicit, violence/gore and dangerous content, for synthetic and natural images; gated Gemma license). It needs residency="swap" beside SDXL on 16 GB. Its per-category flags would also be audit results. Choose with the paper's author, since it changes what the package's safety filter is. Small ViT NSFW classifiers (Freepik, Falconsai) and NudeNet were considered: sexual content only, and UnsafeBench (arXiv 2405.03486) finds such classifiers trained on real images degrade on AI-generated ones. LlavaGuard is too slow (several seconds per image).
- Resuming after a crash (skip completed work). generate_and_detect already appends its tables per chunk and marks manifest.json complete: false until the end (v0.3); detect and extract still write once. The hash IDs and manifest.json are already in v1 so saved outputs stay valid.
- transformers 5.x.
- Detectors without boxes (BLIP-VQA etc.): nullable boxes, whole-image fallback in viz. GroundingDINO-style detectors that need a text vocabulary.
- Box-less, image-level concepts (moved from v0.3): count always_keep words from captions so that nudity Florence-2 writes only as a predicate ("He is shirtless") is counted. In Case Study 3, none of the 1,300 images got a nudity concept while 27 captions said "shirtless" or "naked" (QA record cs3_report.md, issue 1). These concepts have no detection and no box, while the concepts table's unique key is (detection_id, concept) and every row has a box. Decide between nullable detection_id/box columns and a separate table, together with the box-less detectors item above.
- Florence-2 batch drift: with batch_size > 1, an image's caption depends on the other images in its batch (in float32 and with greedy decoding too; identical copies are unaffected). Find the cause and fix it, then reconsider the batch_size default (about 3x faster at 8; QA record v0.3_sizing.md).
- Per-prompt negative prompts for DiffusersGenerator.
- true_cfg_scale for DiffusersGenerator, so pipelines such as Flux can use a negative prompt.
- viz.plot_concept: tile captions overlap on narrow crops (QA record cs1_report.md §6 #8).
- Merge synonyms; multi-word concepts ("Eiffel tower"); hierarchical concepts ("shoe" and "boot" → "footwear").
- Axes of variation as structured columns (age=young, action=jogging) to compute p(C|action=jogging). The images table already passes extra columns through.
- Make prompt optional for datasets.
- Optional CPU path for examples/getting_started.ipynb: sample images hosted outside git (a release asset or a Hugging Face dataset), downloaded in one cell, so a user without a GPU can run steps 1b to 3.
- Parquet.
