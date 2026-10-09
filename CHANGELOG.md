# Changelog

Rewrite of concept_to_concept, started on the orphan branch `rewrite`. The previous code is archived on branch `archive/pre-rewrite` (tag `v0-pre-rewrite`).

## Unreleased

### Spec (`project_overview.md`, `functions_spec.md`)

- Made `functions_spec.md` the single source of truth for the tables. Defined `images`, `detections` and `concepts` with xyxy absolute-pixel box columns (`x1, y1, x2, y2`), and closed the overview's bbox TODO.
- `images` now has `width, height, seed (nullable)`, and extra columns pass through unchanged.
- `concepts` no longer has a `prompt` column; it is joined from `images` on `image_id`. Its unique key is `(detection_id, concept)`, since one detection can yield zero or more concepts.
- Named the interfaces after their stages: `Generator`, `Detector` and `ConceptExtractor` (the Filter + Clean stage).
- Split plotting into a `viz` module. `concept_examples` stays in `metrics`, because it reads no files.
- Renamed `denominator="detections"` to `"image_concept_pairs"`.
- `cooccurrence_matrix` applies `min_count` before building the dense matrix.
- `concept_frequency_by_prompt`: a prompt with no concepts gets one row with `concept=<NA>, count=0, n_images=K_t, frequency=0.0`, so it stays visible and keeps its image count.
- Moved lemmatization into v1.
- Default Detector is Florence-2 caption + grounding (`<MORE_DETAILED_CAPTION>` then `<CAPTION_TO_PHRASE_GROUNDING>`), loaded natively from `florence-community/Florence-2-large` without `trust_remote_code`. The old remote-code path fails from transformers 4.54 onward. Pinned `transformers>=4.56,<5`.
- Default ConceptExtractor is WordNet (tangibility filter + lemmatizer). spaCy moved to v2. Added an overridable `always_keep` list, defaulting to the old NSFW word list, and documented why it exists.
- Added hash-based IDs (`seed`, `image_id`, `detection_id`), a required `base_seed` and `manifest.json`. Fingerprints cover model and sampling settings only; runtime settings live only in the manifest.
- Duplicate prompts and duplicate files (same content hash) are dropped with a warning. Added `images_from_files(df, prompt_col=, image_col=)`, which accepts paths, bytes or PIL images.

### Environment

- Hugging Face cache moved out of the repo: `HF_HOME` set (user scope) to `C:\Users\kirin\.cache\huggingface`, and the existing `models--*` folders moved into its `hub/`. The old code caused the in-repo cache by passing `cache_dir="./"`.
- `.venv`: bootstrapped pip with `ensurepip`, upgraded transformers 4.49.0 → 4.57.6, installed pytest.
- Deleted `_pending_deletion/` except `experiments_full/`, which is kept as the Florence-2 parity reference and for the Case Study 1 reproduction.
- Moved resuming, box-less detectors, conditional and lift co-occurrence, synonyms and hierarchies, axis columns and parquet to the v2 list.
