# Changelog

Every change to the code inherited in commit `e79f36f` (the original wheel, extracted). IDs such as `B2` or `P6` refer to items in [CLEANUP.md](CLEANUP.md).

Baseline for comparison: the Widget's computed values on `experiments_full/` using the original code (110 co-occurrence pairs, 9 surprising pairs, 17 labels with CLIP distances, top concept `park` at 0.0765).

## Unreleased

### `concept_to_concept/clean_utils.py`

- **P6, B3, Q2: no downloads or spaCy loading at import time.**
  - Removed `nltk.download("wordnet")`, which ran on every import.
  - Removed the import-time `spacy.load("en_core_web_sm")` and its fallback `subprocess.run(["python", "-m", "spacy", "download", ...])`. That fallback called whichever `python` was on PATH, not necessarily the running one.
  - `nlp` is now a function that loads spaCy on first call and raises a clear `ImportError` with install instructions if spaCy or its model is missing.
  - Removed the now-unused `import spacy` and `import subprocess`.
  - Why: importing the package shouldn't download anything, and the Widget never uses spaCy. Only helper functions it doesn't call (`is_noun`, `is_relevant`, `contextual_nouns`) do.
  - Note: WordNet is still needed. Its download has to move to the point of use (pending, `utils.py`).
  - *Status: applied, not yet verified.*
- **B2 (part): `get_clip_distances` returns an empty matrix for an empty label list.**
  - Previously it loaded CLIP and then failed in `cosine_similarity` on an empty array.
  - *Status: applied, not yet verified.*
