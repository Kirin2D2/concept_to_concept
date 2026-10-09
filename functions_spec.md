FUNCTIONS
Equation numbers refer to Abdel Magid et al., "Is What You Ask For What You Get?" (arXiv:2410.04634).
This file is the single source of truth for table definitions. project_overview.md refers here.

MODULES
  metrics: pure functions. They take DataFrames and return DataFrames or Series, with no file I/O.
           Functions 1-5 below.
  viz:     plotting. Allowed to read image files. plot_concept below.

TABLES
Boxes are xyxy in absolute pixels (Florence-2's native output). Box columns are x1, y1, x2, y2,
never a single bbox column.

  images:     one row per image
              [image_id, image_path, prompt, width, height, seed (nullable)]
              Extra columns are allowed and passed through unchanged (reserved for v2 axes of variation).
              image_path: relative to the output folder for images the package wrote
              (images/{image_id}.png); absolute for existing files given to images_from_files
              (they are not copied). detect() resolves relative paths against image_root.

  detections: one row per raw detector output (Detect & Localize stage)
              [detection_id, image_id, raw_label, x1, y1, x2, y2, score (nullable), detector]
              Every detection is kept. Nothing is deduplicated at this stage.

  concepts:   one row per concept extracted from a detection (Filter + Clean stage)
              [image_id, detection_id, concept, x1, y1, x2, y2, score (nullable)]
              Each concept keeps its detection's box and score.
              A detection yields zero or more concepts: "man in red jacket" gives man and jacket;
              "the background" may give none. detection_id is therefore NOT unique here.
              Unique key: (detection_id, concept).
              There is no prompt column; join to images on image_id.

  captions:   optional; one row per image, from detectors that caption images
              (pipeline.detect(..., return_captions=True), e.g. Florence-2 caption + grounding)
              [image_id, caption, detector]
              Every image appears, including images with no detections.

IDS
  Inputs are hashed as a JSON list (Python json.dumps with default settings, UTF-8), so no
  prompt text can make two different inputs encode the same way. All hashes are sha256 hex
  digests; "[:16]" keeps the first 16 hex chars.
  fingerprint(stage) = json.dumps([name, stage.config()], sort_keys=True, separators=(",", ":"))
                       config() holds model and sampling settings only; runtime settings such as
                       device, batch size and paths are excluded.
  seed       = int(sha256(json.dumps([base_seed, prompt, k])), 16) mod 2**32, for k in 0..n_per_prompt-1
  image_id   = sha256(json.dumps([generator_fingerprint, prompt, seed]))[:16]   (generated images)
             = sha256(file bytes)[:16]                                           (images_from_files)
  detection_id = sha256(json.dumps([image_id, detector_fingerprint, index]))[:16]
               where index is the detection's position in the detector's output for that image.

Notation (the paper uses N = number of prompts and K = images per prompt; this spec avoids N):
  M      = total number of images = rows in `images` (the paper's N × K).
           Count from `images`, NOT from `concepts`, so images with zero detections are included.
  n(c)   = number of distinct images containing concept c. Deduplicate `concepts` on
           (image_id, concept) before counting. This matches the paper's indicator 𝕀[c ∈ C(x)].
  n(c,c') = number of distinct images containing both c and c'.
  For prompt t (exact string match, never substring):
    K_t    = number of images in `images` with prompt == t
    n_t(c) = n(c) restricted to those images
  If the same prompt string appears more than once, its images are pooled.

Common optional params:
  prompts: list[str] | None = None   restrict to images from these prompts (exact match).
                                     A single str raises TypeError.
  min_count: int = 1                 drop concepts with n(c) < min_count. n(c) is counted across all
                                     images (after the prompts restriction), never per prompt.
                                     min_count only hides rows: both denominators are computed
                                     before it is applied.
  top_k: int | None = None           keep only the top k rows
  strict: bool = False               concept rows whose image_id is not in `images` are dropped with a
                                     warning giving their count; strict=True raises ValueError instead.

1. concept_frequency(concepts, images, denominator="images", ...) -> DataFrame
   Columns [concept, count, frequency], sorted by frequency, highest first.
   denominator="images" (default, paper Eq. 4):
       frequency = n(c) / M
   denominator="image_concept_pairs" (variant, not in the paper):
       frequency = n(c) / sum over c' of n(c')
       i.e. the share of distinct (image, concept) pairs, not of raw box rows. The sum runs over
       all concepts, including those later hidden by min_count.
   Note: with "images", frequencies can sum to more than 1. With unequal K_t, n(c)/M weights
   prompts by their image count. That is intended (the paper's empirical estimator); do not
   replace it with an average over prompts.

2. concept_frequency_by_prompt(concepts, images, denominator="images", ...) -> DataFrame
   Columns [prompt, concept, count, n_images, frequency], sorted by prompt, then by frequency,
   highest first. top_k applies within each prompt.
   denominator="images" (default, empirical P(c|t) from paper Eq. 3):
       frequency = n_t(c) / K_t
   denominator="image_concept_pairs":
       frequency = n_t(c) / sum over c' of n_t(c'), summed before min_count is applied.
   A prompt whose images have no concepts at all gets one placeholder row:
   concept=<NA>, count=0, n_images=K_t, frequency=0.0 (under either denominator).
   min_count filters on n(c) across all images, not per prompt. A prompt whose concepts are all
   removed by min_count gets no rows and no placeholder.

3. cooccurrence_matrix(concepts, images, ...) -> square DataFrame indexed by concept
   C[c, c'] = P(c, c') = n(c, c') / M   (paper Eq. 5)
   Symmetric. Diagonal C[c, c] = P(c). No concepts (or none passing min_count) → 0×0 DataFrame.
   min_count is applied BEFORE building the matrix. The matrix is dense (vocabulary² cells),
   so raw detector vocabularies of thousands of labels need min_count or prompts to keep it small.

4. cooccurs_with(concepts, images, concept, ...) -> Series indexed by concept
   "What co-occurs with concept X?" = row X of the cooccurrence matrix:
   for every c != X with n(c, X) > 0, value = P(c, X) = n(c, X) / M, sorted highest first.
   Raise ValueError if X never appears.
   v1 ranks by joint probability only (see v2 list in project_overview.md).

5. concept_examples(concepts, images, concept, n=10, seed=0, one_per_image=True) -> DataFrame
   Sample up to n distinct images containing X, using the given seed. Match concept == X exactly.
   Columns [image_id, prompt, image_path, x1, y1, x2, y2].
   If one_per_image is True, take the box with the highest score; if scores are null,
   take the largest-area box. If one_per_image is False, return all of X's boxes in each
   sampled image.
   Stays in metrics: it returns only paths and boxes and reads no files.

viz.plot_concept(examples, mode="crop", ncols=5, show_prompt=True, image_root=None,
                 tile_size=2.5, title=None) -> matplotlib Figure
   Takes the output of concept_examples.
   mode="crop": one tile per box, cropped to the box (rounded outward, clamped to the image).
   mode="box":  one tile per image, the full image with all of its boxes drawn (several boxes
                per image when concept_examples was called with one_per_image=False).
   A row whose box columns are all missing shows the whole image, with no box.
   show_prompt captions each tile with its prompt. Relative image paths are resolved against
   image_root (the output folder for generated images). ValueError for an unknown mode,
   empty examples or ncols < 1.
   The Figure is not registered with pyplot, so a notebook displays it once; save it with
   fig.savefig().
