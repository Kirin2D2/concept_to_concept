FUNCTIONS
Equation, section, table and figure numbers refer to Abdel Magid et al., "Is What You Ask For What
You Get?" (arXiv:2410.04634), third revision (arXiv v3; unrelated to this package's versions).
This file is the single source of truth for table definitions and metrics. project_overview.md
refers here.

MODULES
  metrics: pure functions. They take DataFrames and return DataFrames or Series, with no file I/O.
           Functions 1-6 below.
  viz:     plotting. Allowed to read image files. plot_concept and plot_top_concepts below.

TABLES
Boxes are xyxy in absolute pixels (Florence-2's native output). Box columns are x1, y1, x2, y2,
never a single bbox column.
Tables round-trip floats exactly: io.read_table returns the float values io.write_table wrote,
bit for bit (CSV parsed with float_precision="round_trip").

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

Co-occurrence measures (functions 3 and 4):
  measure: "joint" | "conditional" | "lift" = "joint"
  The paper names support, confidence and lift (§3) but gives no formulas for them (the appendix
  it refers to has none either). These are the standard association-rule definitions, with
  images as transactions and concepts as items. For concepts a, b:
    "joint" (support; default, paper Eq. 5):
        C.loc[a, b] = P(a, b) = n(a, b) / M
        Symmetric. Diagonal C.loc[a, a] = P(a).
    "conditional" (confidence):
        C.loc[a, b] = P(a | b) = n(a, b) / n(b)
        The row label a is the concept being counted; the column label b is the concept being
        conditioned on. Reading down column b answers "in images that contain b, how often
        does each concept appear?". Not symmetric. Diagonal = 1.
    "lift":
        C.loc[a, b] = P(a, b) / (P(a) P(b)) = n(a, b) · M / (n(a) n(b))
        Symmetric. Diagonal C.loc[a, a] = 1 / P(a) = M / n(a). 1 means a and b co-occur as
        often as if they were independent; above 1, more often.
  M, n(a) and n(b) follow the rules above: counted after the prompts restriction, before
  min_count hides rows.
  Lift is unstable for rare pairs: a concept seen in a single image, which also contains X,
  gets lift M / n(X), the largest value possible. Use lift with min_count.
  An unknown measure raises ValueError. With the default "joint", behaviour is unchanged from
  v0.1.

3. cooccurrence_matrix(concepts, images, measure="joint", ...) -> square DataFrame indexed by concept
   C as defined by `measure` (above).
   Rows and columns are ordered by n(c), highest first, ties by concept name, under every
   measure. top_k keeps the k most frequent concepts by n(c), never by the measure's value.
   No concepts (or none passing min_count) → 0×0 DataFrame.
   min_count is applied BEFORE building the matrix. The matrix is dense (vocabulary² cells),
   so raw detector vocabularies of thousands of labels need min_count or prompts to keep it small.

4. cooccurs_with(concepts, images, concept, measure="joint", ...) -> Series indexed by concept,
   named "cooccurrence" under every measure
   "What co-occurs with concept X?":
       cooccurs_with(X)[c] = C.loc[c, X]   for every c != X with n(c, X) > 0
   i.e. column X of the matrix for `measure` (the same as row X for joint and lift, which are
   symmetric). So the value is P(c, X) for "joint", P(c | X) = n(c, X) / n(X) for
   "conditional", and n(c, X) · M / (n(c) n(X)) for "lift".
   Sorted highest first, ties by concept name. Ranking by "conditional" gives the same order as
   "joint": n(X) is constant within one call, so the values differ only by the factor M / n(X).
   "lift" reorders.
   min_count filters the other concepts on n(c). X itself only needs to appear.
   Raise ValueError if X never appears.
   s.reset_index() gives the frame [concept, cooccurrence] (for plot_top_concepts).

5. concept_examples(concepts, images, concept, n=10, seed=0, one_per_image=True) -> DataFrame
   Sample up to n distinct images containing X, using the given seed. Match concept == X exactly.
   Columns [image_id, prompt, image_path, x1, y1, x2, y2].
   If one_per_image is True, take the box with the highest score; if scores are null,
   take the largest-area box. If one_per_image is False, return all of X's boxes in each
   sampled image.
   Stays in metrics: it returns only paths and boxes and reads no files.

6. concept_stability(concepts, images, prompts=None, tau=0.0, min_count=1, strict=False) -> DataFrame
   Coefficient of variation of each concept across prompts (paper Eq. 6, Appendix A.1).
   Columns [concept, p, sigma, cv], sorted by cv ascending (most persistent first), ties by
   concept name. Small cv: a persistent concept, which appears regardless of the prompt. Large
   cv: a triggered concept, which depends on the prompt (paper A.1).
   Over the N prompts t_1 .. t_N:
       P(c | t_i) = n_{t_i}(c) / K_{t_i}
                    A prompt whose images never contain c contributes 0. It is not dropped.
       p(c)     = (1/N) · sum over i of P(c | t_i)
       sigma(c) = sqrt( (1/N) · sum over i of (P(c | t_i) - p(c))² )
                  population standard deviation (ddof = 0), not pandas' default ddof = 1
       cv(c)    = sigma(c) / p(c)
   p is the mean over prompts of P(c | t_i), not the pooled n(c) / M. This is deliberate, and
   it differs on purpose from concept_frequency, which keeps pooling (function 1). With equal K
   per prompt (the paper's design) the two are identical. With unequal K_t, the mean is the
   right centre for a variance across prompts, since each prompt then counts once.
   Keep concepts with p > tau. The paper's threshold τ applies to P(c) (Eq. 4); with equal K_t
   that is the same. tau < 0 raises ValueError.
   N = number of distinct prompt strings in `images` after the prompts restriction. Repeated
   prompt strings are pooled, as elsewhere. A prompt listed in `prompts` that has no images does
   not count toward N. N < 2 raises ValueError.
   min_count only hides rows (n(c) counted across all restricted images); it never changes p or
   sigma. The vocabulary is the concepts present in the images that remain after the prompts
   restriction, so p > 0 and cv is defined for every row.
   If no concept remains (none in the restricted images, or all removed by tau or min_count),
   the result is an empty DataFrame with columns [concept, p, sigma, cv].
   For stability within a group of prompts (e.g. per action, Fig. 11), restrict with prompts=.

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

viz.plot_top_concepts(df, value="frequency", label="concept", top_k=20, by=None, ncols=3,
                      title=None) -> matplotlib Figure
   Bar chart of a metric's output: one bar per row, `label` on the category axis, `value` as
   the bar height. Inputs:
     concept_frequency                                (value="frequency")
     concept_frequency_by_prompt with by="prompt"     (one panel per prompt; Fig. 13)
     concept_stability                                (value="cv"; Fig. 12)
     a cooccurs_with Series converted with s.reset_index()   (value="cooccurrence")
   Plots the first top_k rows in the order given, within each panel when `by` is set. It does
   not re-sort: every metric already returns its rows in a meaningful order.
   Fig. 12 (smallest and largest 10 concepts by CV):
       s = concept_stability(...)
       plot_top_concepts(pd.concat([s.head(10), s.tail(10)]).drop_duplicates("concept"),
                         value="cv", top_k=20)
   by: a column whose distinct values each get a panel, titled with the value, in order of first
   appearance, ncols panels per row. by=None gives a single panel.
   Rows whose `label` is <NA> (the placeholder rows of concept_frequency_by_prompt) are skipped.
   A panel left with no rows is kept, empty, with a "no concepts" note, so its prompt stays
   visible.
   ValueError for a missing column (value, label or by), empty df, top_k < 1, ncols < 1, or a
   label repeated within one panel (e.g. concept_frequency_by_prompt output without by="prompt").
   The Figure is not registered with pyplot, as for plot_concept.
