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
  Detector: Florence-2, caption + grounding (<MORE_DETAILED_CAPTION>, then <CAPTION_TO_PHRASE_GROUNDING> on that caption). Loaded natively through transformers (Florence2ForConditionalGeneration / Florence2Processor, checkpoint florence-community/Florence-2-large), without trust_remote_code. The old microsoft/Florence-2-large remote-code path breaks from transformers 4.54 onward. Requires transformers>=4.56,<5; moving to 5.x is a separate, tested change.
  ConceptExtractor: WordNet tangibility filter + WordNet lemmatizer (nltk). Interim: a spaCy extractor replaces it in build step 5.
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

Dataset
Require {image, prompt} pairs. seed may be missing.
images_from_files takes a DataFrame with prompt_col= and image_col=. The image column may hold a path, bytes or a PIL image; bytes and PIL images are written to images/{image_id}.png (bytes in another format are re-encoded as PNG), paths are stored as absolute paths and not copied. image_id is the hash of the content bytes (for a PIL image, its PNG encoding). Duplicate files (same content hash) are dropped with a warning. Repeated prompts are kept: the duplicate-prompt rule applies only to generate's prompt list, since a dataset may have several images per prompt. A seed column, if present, becomes images.seed. Other DataFrame columns pass through.

IDs AND MANIFEST (see functions_spec.md for the formulas)
IDs are hashes of their inputs, so they don't change when prompts are reordered or added, and don't collide across runs or generators.
A fingerprint identifies the requested sample, not the exact output bytes. config() returns only settings that define the model and sampling (model ID, revision, dtype, steps, guidance, scheduler, resolution, Florence task). Runtime settings (device, batch size, paths) are excluded, so IDs stay stable across machines and batch sizes.
manifest.json in the output folder: created_at, package and library versions, source ("generated" or "files"), and for each stage its name, config, runtime_config and fingerprint. generate writes the generator plus base_seed, n_per_prompt and the prompts; images_from_files writes the image count and duplicates dropped; pipeline.record_stage(out_dir, "detector" | "extractor", stage) adds the later stages.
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
v1 (WordNetExtractor) is INTERIM: a spaCy extractor (step 5) replaces it before any public release, so it is kept minimal and no further infrastructure is built around it.
WordNetExtractor: lowercase, drop possessive 's, split into words (hyphenated words stay whole), drop stop words, lemmatize with the WordNet lemmatizer ("women" → "woman", "shoes" → "shoe"), then filter.
  Lemmatizer fixes: PLURAL_OVERRIDES maps irregular plurals that WordNet also lists as nouns of their own ("men" → "man", "teeth" → "tooth"); KEEP_PLURAL keeps plural-only nouns as written ("glasses", "shorts", "pants", "jeans", ...), which the lemmatizer would turn into a different noun or a non-word.
  noun_filter="tangible" (default): keep a word if some noun sense, or a hypernym of it, is in a tangible lexicographer file (noun.person, animal, body, artifact, object, substance, plant, food).
  noun_filter="any_noun": keep a word if it has any noun sense. This is what the old pipeline's filter did in practice: its list of "tangible" hypernyms included entity.n.01, the root of every WordNet noun (and its lexname list included noun.Tops, entity's file), so every noun passed. The WordNet baseline (tag v0.1.0-wordnet, QA report scripts/qa/cs1_report.md) reproduced Case Study 1 with noun_filter="any_noun"; the final reproduction (build step 6) uses the spaCy extractor.
  Known costs of "tangible": adjectives with a rare tangible noun sense pass ("young" = offspring, "red" = a communist), while some audit-relevant words fail ("elderly" = a group, not a person). Age words are therefore in always_keep (below).
Stop list (DEFAULT_STOP_WORDS): the old pipeline's drop list (image, overall, background, ha, are, be, it, in, there, an, or, a) and tokenizer exclusions (the, at, with, and, of), plus number and position words (two, few, both, middle, left, side, ...). "top" is not stopped: it is also a garment, and stopping it turned "tank top" into "tank" (QA report, Case Study 1 run); a positional "top" therefore passes through. Colour words are NOT stopped by default: black / white / brown carry skin-tone signal in audits. COLOR_WORDS is shipped as a documented constant users can add (stop_words=DEFAULT_STOP_WORDS | COLOR_WORDS).
The old display-only exclusions (person, people, face, hair, eye, mouth, shirt, sky, leaf, path, ...) were cosmetic cleanup for plots, not filtering, and are not carried over.
always_keep: an overridable list of words kept under every noun_filter, even though WordNet doesn't class them as tangible. It defaults to the old codebase's list (nude, shirtless, topless, ...) plus young, old, elderly, middle-aged, aged, teenage and people. These are attributes an image-generator audit needs to count, e.g. unrequested nudity or sexualization, or age, and the noun filter would otherwise drop them silently or inconsistently.
WordNet data is downloaded on first use if missing, never at import. If the download fails, the error gives the manual command (python -m nltk.downloader wordnet) and mentions NLTK_ALLOW_PROXIED_URLOPEN=1 for proxies.
Step 5: spaCy ConceptExtractor (design to be agreed first) replaces WordNetExtractor as the default.

→ concepts table (see functions_spec.md). Unique key: (detection_id, concept).


FUNCTIONS: see functions_spec.md.
metrics module: pure functions over the tables. viz module: plotting.
Concept distribution: unconditional P(c), conditional on prompt P(c|t), with denominator="images" (default) or "image_concept_pairs".
Co-occurrence P(c,c'): overall matrix, and "what co-occurs with concept X?".
Visualization: what does concept X look like?


BUILD PLAN (v1)
1. Tables, ids, io, metrics. (done)
2. Florence-2 detector, interim WordNet extractor, pipeline detect/extract. (done)
3. SDXL-Lightning generator, pipeline generate / images_from_files, manifest.json. (done)
4. viz. (done)
5. spaCy ConceptExtractor (design to be agreed first).
6. Case Study 1 reproduction, using the spaCy extractor.

V2 / LATER
- Resuming after a crash (incremental per-stage writes, skip completed work). The hash IDs and manifest.json are already in v1 so saved outputs stay valid.
- transformers 5.x.
- Detectors without boxes (BLIP-VQA etc.): nullable boxes, whole-image fallback in viz. GroundingDINO-style detectors that need a text vocabulary.
- cooccurs_with ranked by conditional probability P(c|X) or lift, not just joint probability.
- Merge synonyms; multi-word concepts ("Eiffel tower"); hierarchical concepts ("shoe" and "boot" → "footwear").
- Axes of variation as structured columns (age=young, action=jogging) to compute p(C|action=jogging). The images table already passes extra columns through.
- Make prompt optional for datasets.
- Parquet.
