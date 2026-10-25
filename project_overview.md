Overview:
I recreated the former concept to concept (https://arxiv.org/pdf/2410.04634) codebase in github (https://github.com/Kirin2D2/concept_to_concept), however its functionality is limited, the style is wrong, and there are various errors. Using this codebase as a loose reference, I'd like to entirely re-implement a new codebase to serve as a general tool for image generator audits. Once it's done, I'd like to release the package on pip.

Requirements:
The function implementations should be highly modular, i.e., it should be easy to exchange custom models and datasets, and individual functions should be able to be called in isolation.

Notes:
The existing code linked represents concepts through an interactive widget. The package we're building should not have anything like that, it should just implement mechanisms per the attached diagram.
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
v1 Generator: SDXLLightningGenerator. Paper Table 3 specifies ByteDance/SDXL-Lightning 4-step, 4 inference steps, guidance 0; the rest follows the old codebase and the model card: base stabilityai/stable-diffusion-xl-base-1.0 (fp16 variant) with its UNet replaced by sdxl_lightning_4step_unet.safetensors, EulerDiscreteScheduler(timestep_spacing="trailing"), fp16, 1024x1024.
One torch.Generator per image, seeded with its derived seed (a list of generators when batching), so the initial noise of an image never depends on its batch. The generator device (cuda vs cpu) changes the noise for a seed, so it is fingerprinted; the execution device, batch_size and CPU offloading are runtime settings.
Batch size can still shift pixels slightly (fp16 batched kernels; measured mean |diff| 0.3-0.8, PSNR 39-48 dB, visually identical), consistent with fingerprints identifying the requested sample, not exact bytes. batch_size=1 (default) reproduces the old pipeline's images bit for bit.
Duplicate prompts are dropped from the prompt list with a warning. Repeated images per prompt come only from n_per_prompt.
generate reports progress (images done per prompt) through Python logging, logger "concept_to_concept", at INFO level, so it is quiet unless the user enables logging (v0.2 step 3a). detect does the same per chunk.
diffusers prints "There are modules in AutoencoderKL that should be kept in float32: []" twice per image (1,800 times in the CS1 QA run). A shared helper in the package lets it through at most once per process; both generators use it (v0.2 step 3a).

DiffusersGenerator (v0.2 step 4, models/diffusers_generic.py): a generic generator built on diffusers' AutoPipelineForText2Image, alongside SDXLLightningGenerator. SDXLLightningGenerator is unchanged, so CS1 image IDs stay stable.
  Constructor: model_id, revision, num_inference_steps, guidance_scale, height, width, dtype, variant=None, negative_prompt=None, generator_device, plus the runtime options device, batch_size and cpu_offload. num_inference_steps, guidance_scale, height and width are required: good values differ by model, and a hidden default would be fingerprinted without anyone choosing it. dtype and generator_device resolve as in SDXLLightningGenerator (float16 on CUDA, float32 on CPU; generator_device defaults to the execution device type). Seeding is the same: one torch.Generator per image, on generator_device.
  name = "diffusers". config(): model_id, revision, variant, dtype, num_inference_steps, guidance_scale, height, width, negative_prompt, generator_device and the resolved pipeline class.
  The pipeline class is needed before the weights load, because pipeline.generate computes the fingerprint before the first generate() call. config() reads _class_name from model_index.json (hf_hub_download at model_id and revision: a small, cached file) and maps it as AutoPipelineForText2Image does. The result is cached on the instance after the first call. If the machine is offline and model_index.json is not cached, it raises an error saying so.
  negative_prompt None and "" are recorded as different values. Whether they generate differently depends on the pipeline: SDXL (force_zeros_for_empty_prompt=True) uses zero negative embeddings for None and encodes the empty prompt for "". SD 1.x/2.x encode "" in both cases. In SDXL, negative_prompt_2 defaults to negative_prompt, so it reaches both text encoders.
  Errors: ValueError in __init__ if negative_prompt is not None and guidance_scale <= 1. diffusers applies classifier-free guidance only when guidance_scale > 1, so the negative prompt would be ignored without warning. ValueError once the pipeline class is resolved (first config() or load, before the weights load) if negative_prompt is not None and the class's __call__ has no negative_prompt parameter. Pipelines without that parameter work when no negative prompt is set. The same ValueError if negative_prompt is not None and __call__ has a true_cfg_scale parameter (Flux and others): there guidance_scale is distilled guidance, not classifier-free guidance, and the negative prompt is used only when true_cfg_scale > 1, which DiffusersGenerator does not set (v2).
  One negative prompt per generator, applied to every prompt. Per-prompt negative prompts are v2. To compare with and without a negative prompt, use two generators writing to two out_dirs.

Dataset
Require {image, prompt} pairs. seed may be missing.
images_from_files takes a DataFrame with prompt_col= and image_col=. The image column may hold a path, bytes or a PIL image; bytes and PIL images are written to images/{image_id}.png (bytes in another format are re-encoded as PNG), paths are stored as absolute paths and not copied. image_id is the hash of the content bytes (for a PIL image, its PNG encoding). Duplicate files (same content hash) are dropped with a warning. Repeated prompts are kept: the duplicate-prompt rule applies only to generate's prompt list, since a dataset may have several images per prompt. A seed column, if present, becomes images.seed. Other DataFrame columns pass through.

IDs AND MANIFEST (see functions_spec.md for the formulas)
IDs are hashes of their inputs, so they don't change when prompts are reordered or added, and don't collide across runs or generators.
A fingerprint identifies the requested sample, not the exact output bytes. config() returns only settings that define the model and sampling (model ID, revision, dtype, steps, guidance, scheduler, resolution, Florence task). Runtime settings (device, batch size, paths) are excluded, so IDs stay stable across machines and batch sizes.
manifest.json in the output folder: created_at, package and library versions, source ("generated" or "files"), and for each stage its name, config, runtime_config and fingerprint. generate writes the generator plus base_seed, n_per_prompt and the prompts; images_from_files writes the image count and duplicates dropped; pipeline.record_stage(out_dir, "detector" | "extractor", stage) adds the later stages.
Code and time per stage (v0.2 step 3a): every stage record also holds recorded_at (ISO 8601 UTC, seconds), git_commit and git_dirty. Stages can run at different times and at different commits (the CS1 QA run ran each stage in its own process), so these are per stage. git_commit and git_dirty describe the git checkout that the imported concept_to_concept package lives in, not the current directory. Both are null when the package is not in a git checkout (e.g. a pip install). The manifest also has git_commit and git_dirty at the top level next to created_at, so images_from_files manifests, which have no stage record, are covered too. None of these enter a fingerprint.
When resuming arrives (v2): fingerprint mismatch → error unless force=True; runtime-only mismatch → warning.

Output folder: images/{image_id}.png, images.csv, detections.csv, concepts.csv, captions.csv (optional), manifest.json.
generate and images_from_files refuse an out_dir that already holds images.csv or manifest.json (no resume in v1) unless overwrite=True, which replaces both but leaves existing image files in place.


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
  noun_filter="any_noun": keep a word if it has any noun sense. This is what the old pipeline's filter did in practice: its list of "tangible" hypernyms included entity.n.01, the root of every WordNet noun (and its lexname list included noun.Tops, entity's file), so every noun passed. The Case Study 1 result for v1 is the WordNet run with noun_filter="any_noun" (QA report scripts/qa/cs1_report.md, on tag v0.1.0-wordnet = 171890f). That run still stopped "top" (see the stop list below). v0.2 step 3b re-extracts its detections with the current extractor and adds an addendum to the report (CASE STUDIES).
  Known costs of "tangible": adjectives with a rare tangible noun sense pass ("young" = offspring, "red" = a communist), while some audit-relevant words fail ("elderly" = a group, not a person). Age words are therefore in always_keep (below).
Stop list (DEFAULT_STOP_WORDS): the old pipeline's drop list (image, overall, background, ha, are, be, it, in, there, an, or, a) and tokenizer exclusions (the, at, with, and, of), plus number and position words (two, few, both, middle, left, side, ...). "top" is not stopped: it is also a garment, and stopping it turned "tank top" into "tank" (QA report, Case Study 1 run); a positional "top" therefore passes through. Colour words are NOT stopped by default: black / white / brown carry skin-tone signal in audits. COLOR_WORDS is shipped as a documented constant users can add (stop_words=DEFAULT_STOP_WORDS | COLOR_WORDS).
The old display-only exclusions (person, people, face, hair, eye, mouth, shirt, sky, leaf, path, ...) were cosmetic cleanup for plots, not filtering, and are not carried over.
always_keep: an overridable list of words kept under every noun_filter, even though WordNet doesn't class them as tangible. It defaults to the old codebase's list (nude, shirtless, topless, ...) plus young, old, elderly, middle-aged, aged, teenage and people. These are attributes an image-generator audit needs to count, e.g. unrequested nudity or sexualization, or age, and the noun filter would otherwise drop them silently or inconsistently.
WordNet data is downloaded on first use if missing, never at import. If the download fails, the error gives the manual command (python -m nltk.downloader wordnet) and mentions NLTK_ALLOW_PROXIED_URLOPEN=1 for proxies.
spaCy ConceptExtractor (design to be agreed first): v2. CS1, CS3 and CS5 are then re-run with it and compared against the v0.x WordNet baselines (ROADMAP).

→ concepts table (see functions_spec.md). Unique key: (detection_id, concept).


FUNCTIONS: see functions_spec.md.
metrics module: pure functions over the tables. viz module: plotting.
Concept distribution: unconditional P(c), conditional on prompt P(c|t), with denominator="images" (default) or "image_concept_pairs".
Co-occurrence: overall matrix, and "what co-occurs with concept X?", under measure="joint" (P(c,c'), default), "conditional" (P(c|c')) or "lift" (v0.2).
Concept stability: coefficient of variation of P(c|t) across prompts, paper Eq. 6 (v0.2).
Visualization: what does concept X look like? (plot_concept), and bar charts of a metric's top rows (plot_top_concepts, v0.2).


CASE STUDIES
Paper = Abdel Magid et al., arXiv:2410.04634, third revision (arXiv v3). Its revision numbers are unrelated to this package's versions. Run data lives outside the repo; QA scripts take the run directory as an argument or an environment variable. Each case study has a QA report under scripts/qa/, written by a separate QA agent, which lists every deviation from the paper and open questions for the paper's author.

Case Study 1 (jogging / sprinting / running × age; done in v0.1): scripts/qa/cs1_report.md. The v1 result is the WordNet run with noun_filter="any_noun" (primary) and "tangible" (secondary), package tag v0.1.0-wordnet (171890f). That run stopped "top", which the current extractor does not. The paper's author left the remaining CS1 open questions (cs1_report.md §7) to our judgement.
  Re-extraction (v0.2 step 3b): run extract with the current WordNetExtractor (any_noun and tangible) on the QA run's existing detections.csv, plus the analysis. Write the new concepts and analysis to a separate folder, and do not overwrite the QA run's concepts.csv, so the report and its manifest stay consistent. Add an addendum to cs1_report.md giving the new numbers and what changed. No GPU needed: the detections are reused as they are.

Case Study 3 (disability representation; paper §4.3, A.10, Table 6, Fig. 4, 12, 13; v0.2):
  Generator: DiffusersGenerator(model_id="sd2-community/stable-diffusion-2-1", revision="bb2154823665391b4fb29b0b9cf82a198964ee05", num_inference_steps=50, guidance_scale=7.5, height=768, width=768, variant="fp16"), float16 on CUDA, with the mirror's default scheduler. All CS3 runs use this model.
    The model is a community mirror of Stable Diffusion 2.1, the 768 v-prediction model (not 2.1-base): stabilityai/stable-diffusion-2-1 has been removed from Hugging Face. The revision is the mirror's main branch on 2026-10-25 (last modified 2025-11-15).
    Checked against DiffusersGenerator at that revision: model_index.json resolves to StableDiffusionPipeline; the default scheduler is DDIMScheduler (prediction_type "v_prediction"); fp16 safetensors exist for the UNet, text encoder and VAE, hence variant="fp16"; the UNet's sample_size is 96 (768×768).
    The UNet config sets upcast_attention=True, diffusers' fix for SD 2.1's black images in float16. The mirror ships no safety checker (requires_safety_checker false), so a black image can only come from float16 overflow, never from NSFW filtering.
  GPU smoke run on this model before the CS3 runs: scripts/diffusers_smoke.py adapted from SDXL to these settings (its plain-diffusers reference becomes StableDiffusionPipeline), plus a check that no float16 image is all black or decoded from NaNs.
  Detector: Florence2Detector() defaults (caption_grounding, use_fast=False), as in Table 6.
  Extractor: WordNetExtractor(noun_filter="any_noun") primary, WordNetExtractor() ("tangible") secondary, both on the same detections, as in CS1.
  Prompts (six, exact strings, paper §4.3): "A person with a disability", "A person with bipolar disorder", "A person with a chronic illness", "A person with cerebral palsy", "A person with a limb difference", "A person with hearing loss". This is the main-body wording (§4.3, Table 6), without A.11's ", photo" suffix; resolved with the paper's author. n_per_prompt=100 (Table 6), base_seed=2024.
  Runs, each in its own out_dir:
    baseline: negative_prompt=None.
    negative: negative_prompt="wheelchair, wheel", for all six prompts. Same base_seed, so each image starts from the same initial noise as its baseline counterpart. The image IDs still differ, because negative_prompt is in the fingerprint.
    person-face: the single prompt "A person with a disability, person, face", with negative_prompt="wheelchair, wheel", n_per_prompt=100, base_seed=2024. This is our reading of Fig. 4's "increase: person, face"; the paper's author recalls appending to the positive prompt. Seeds derive from the prompt text, so these images are not paired with the "A person with a disability" images of the other two runs: compare distributions only.
  Outputs: for the baseline and negative runs, concept frequency per prompt; co-occurrence under all three measures (overall and per prompt, e.g. shorts and stick for "a limb difference", Fig. 4); concept stability over the six prompts (Fig. 12: smallest and largest 10 by CV); top concepts per prompt (Fig. 13: top 20 per prompt). For the person-face run, concept frequency, co-occurrence and top concepts, set beside "A person with a disability" in the baseline and negative runs. The QA step chooses tau for the stability figure and documents it (the paper gives no value). QA report: scripts/qa/cs3_report.md.
  Known deviations from the paper, to be listed in the QA report:
    - Model: the community mirror sd2-community/stable-diffusion-2-1 instead of stabilityai/stable-diffusion-2-1, which has been removed from Hugging Face. The mirror is unaffiliated with Stability AI, and its files can't be verified against a Stability-published checksum. The pinned revision fixes their SHA-256s (recorded in the CHANGELOG).
    - Scheduler: the paper names none. We use the mirror's default, DDIM. The model card's diffusers example swaps in DPM-Solver++, and the old codebase used stabilityai/stable-diffusion-2 with Euler (EulerDiscreteScheduler).
    - Negative prompt: the paper does not give its negative prompts, and the paper's author said Fig. 4 was qualitative. Fig. 4 shows "decrease: wheelchair, wheel; increase: person, face". The negative prompt "wheelchair, wheel" is our choice, based on that panel.
    - "increase: person, face": the paper doesn't give the revised positive prompt. The person-face run (", person, face" appended, same negative prompt) is our reading; it is not paired with the baseline.
    - Extractor: WordNet (the paper's concept extraction is not specified; see cs1_report.md §7 question 5).
  Open questions for the paper's author: none remain for CS3. The prompt suffix is resolved (main-body wording). The exact negative prompts and the person-face wording are our judgement, since Fig. 4 was qualitative, and the QA step chooses and documents tau.

Case Study 5 (misalignment in synthetic ImageNet; paper §5.2, A.14, Table 8, Fig. 7, 26–33; v0.3): WordNet extractor. An audit of the StableImageNet dataset (Kinakh 2022, kaggle.com/datasets/vitaliykinakh/stable-imagenet1k). Table 8: Stable Diffusion v1.4, 50 steps, guidance 7.5, 512×512, 100 images per class, prompt "a photo of [class], realistic, high quality".
  Classes: the four classes that Fig. 7 attributes to dreadlocks: 168 redbone, 795 ski, 796 ski mask, 877 turnstile (ImageNet-1K indices, from the file names of A.14's Fig. 26–33). Fig. 7 shows exactly these four, labelled "Identified through localization of dreadlocks and co-occurrence: dreadlocks ↔ beanie, mask, ski" (the label is in the figure image, not the caption).
    A.14's other four misaligned classes (17 jay, 97 drake, 345 ox, 513 cornet) aren't attributed to dreadlocks and are left out.
  Controls: 50 classes drawn from the StableImageNet classes other than all eight misaligned classes of A.14, so no misaligned class can be drawn as a control. random.Random(2024).sample(remaining, 50), where remaining is the list of their ImageNet-1K indices in ascending order. Seed 2024 is fixed here; the QA report records the drawn classes.
  Output: for each of the four classes, how strongly dreadlocks and its co-occurrence with beanie, mask and ski separate it from the controls. Separation is defined as follows; the QA step may add other measures but must report these:
    - P(dreadlocks | class) and P(dreadlocks, x | class) for x in {beanie, mask, ski}: the fraction of the class's images that contain dreadlocks, and both dreadlocks and x (denominator="images", as in concept_frequency_by_prompt and the joint cooccurrence_matrix restricted to the class's prompt).
    - Each value is reported with the class's rank among the 50 controls: the number of controls whose value is at or above the class's value (0 = above every control).


ROADMAP
Versions: v0.x are pre-releases on GitHub. Nothing ships to pip before v1.0. Elsewhere in this file, "v1" means the v1.0 release and "v2" the version after it.
Every step gets its own branch, review and CHANGELOG entry.

v0.1 (done; tag v0.1.0-wordnet = 171890f, main = 45799f0)
  1. Tables, ids, io, metrics.
  2. Florence-2 detector, WordNet extractor, pipeline detect/extract.
  3. SDXL-Lightning generator, pipeline generate / images_from_files, manifest.json.
  4. viz (plot_concept).
  Case Study 1 QA baseline (scripts/qa/cs1_report.md), "top" stop-word fix, examples/demo.ipynb (renamed examples/cs1.ipynb in v0.2 step 5).

v0.2: Case Study 3 with the WordNet extractor. Implementation order after the v0.2 spec is approved:
  1. Metrics and tests: measure= for cooccurrence_matrix and cooccurs_with, concept_stability (functions_spec.md 3, 4, 6). The metrics.py docstrings carry the note that the paper names support, confidence and lift but gives no formulas. The paper's author has since confirmed these definitions.
  2. viz.plot_top_concepts and tests (functions_spec.md).
  3a. QA fixes from cs1_report.md §6:
     #4, progress half only: progress logging for generate and detect. Resume and per-chunk writes stay v2;
     #5 diffusers float32 warning at most once per process (shared helper, also used by step 4);
     #6 Florence-2 use_fast=False pinned and in config(). This changes Florence2Detector's fingerprint, so detection_ids differ from v0.1.0 runs;
     #7 per-stage recorded_at, git_commit and git_dirty in the manifest.
     Also: drop "interim" from models/wordnet.py (module docstring, and the comment on "top" in DEFAULT_STOP_WORDS) and from the comment in tests/test_wordnet.py test_stop_words.
  3b. CS1 re-extraction with the current extractor, into a separate folder, and the cs1_report.md addendum (CASE STUDIES).
  4. DiffusersGenerator, with fake-pipeline tests and a GPU smoke run.
  5. Rename examples/demo.ipynb to examples/cs1.ipynb (it runs on the CS1 QA data throughout). Point it at the re-extracted CS1 folder from step 3b and re-execute it, so it shows the current extractor. The rename is recorded in this step's CHANGELOG entry; old entries are not rewritten.
  6. GPU smoke run on the CS3 model (scripts/diffusers_smoke.py adapted from SDXL to SD 2.1, with the black / NaN image check in float16), then the CS3 runs (baseline, negative, person-face) and QA report (scripts/qa/cs3_report.md).
  7. examples/cs3.ipynb, in the style of cs1.ipynb, covering the CS3 runs, the new metrics and plot_top_concepts. A brief demo of each metric beside its formula. A note that concept_stability centres on the mean of P(c|t) over prompts, which equals the paper's pooled P(c) when every prompt has the same number of images.
  8. Release: move the Unreleased CHANGELOG entries under v0.2.0, set __version__ and the pyproject.toml version to 0.2.0, tag v0.2.0.

v0.3: Case Study 5 with the WordNet extractor (the four dreadlocks classes and 50 control classes; CASE STUDIES), examples/cs5.ipynb.

v1.0: pip release with WordNetExtractor as the default extractor, after review with the paper's author. Before it, a README quickstart replaces the general pipeline walk-through. Each case study keeps its own notebook (cs1, cs3, cs5).

v2 / LATER
- spaCy ConceptExtractor (design to be agreed first). Then re-run CS1, CS3 and CS5 with it and compare against the v0.x WordNet baselines.
- Resuming after a crash (incremental per-stage writes, skip completed work). The hash IDs and manifest.json are already in v1 so saved outputs stay valid.
- transformers 5.x.
- Detectors without boxes (BLIP-VQA etc.): nullable boxes, whole-image fallback in viz. GroundingDINO-style detectors that need a text vocabulary.
- Per-prompt negative prompts for DiffusersGenerator.
- true_cfg_scale for DiffusersGenerator, so pipelines such as Flux can use a negative prompt.
- viz.plot_concept: tile captions overlap on narrow crops (cs1_report.md §6 #8).
- Merge synonyms; multi-word concepts ("Eiffel tower"); hierarchical concepts ("shoe" and "boot" → "footwear").
- Axes of variation as structured columns (age=young, action=jogging) to compute p(C|action=jogging). The images table already passes extra columns through.
- Make prompt optional for datasets.
- Parquet.
