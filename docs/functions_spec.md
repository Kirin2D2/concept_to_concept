FUNCTIONS
Equation, section, table and figure numbers refer to Abdel Magid et al., "Is What You Ask For What
You Get?" (arXiv:2410.04634), third revision (arXiv v3; unrelated to this package's versions).
This file is the single source of truth for table definitions and metrics. project_overview.md
refers here.

MODULES
  metrics: pure functions. They take DataFrames and return DataFrames or Series, with no file I/O.
           Functions 1-6 below.
  viz:     plotting. Allowed to read image files. plot_concept and plot_top_concepts below.
  pipeline: the model-backed stages. generate_and_detect (v0.3) is under SAFE GENERATION below.

TABLES
Boxes are xyxy in absolute pixels (Florence-2's native output). Box columns are x1, y1, x2, y2,
never a single bbox column.
Tables round-trip floats exactly: io.read_table returns the float values io.write_table wrote,
bit for bit (CSV parsed with float_precision="round_trip").

  images:     one row per image
              [image_id, image_path (nullable), prompt, width, height, seed (nullable),
               sd_checker_flagged (nullable)]                                         (v0.3)
              Extra columns are allowed and passed through unchanged (reserved for v2 axes of variation).
              image_path: relative to the output folder for images the package wrote
              (images/{image_id}.png); absolute for existing files given to images_from_files
              (they are not copied). detect() resolves relative paths against image_root.
              Null when no file was written: under save="none", and for every flagged image
              (SAFE GENERATION below). Every image is a row whether or not it was saved, so M
              and every metric count unsaved and flagged images too.
              sd_checker_flagged: boolean, True if diffusers' StableDiffusionSafetyChecker flagged
              the image (has_nsfw_concepts). It is the checker's verdict, not ground-truth NSFW
              (its limits are listed under SAFE GENERATION). <NA> for images_from_files, which runs
              no checker (an optional flag for datasets is v2), unless its df has an
              sd_checker_flagged column, which is carried over (e.g. when re-importing a
              generate_and_detect images table). A row is never <NA> for a generated image. validate_images doesn't require this column, so tables written
              before v0.3 stay valid; every images table the package writes has it.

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
             The safety checker is not part of generator_fingerprint (v0.3): the image the ID
             names, and its detections, are the unfiltered sample, which doesn't depend on the
             checker. The checker has its own fingerprint in manifest.json. So v0.3 gives the
             same image_ids as v0.2 for the same generator config, prompt and seed (e.g. CS1).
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
   v0.3: samples only images with a non-null image_path (saved, so never flagged ones). If X
   appears only in unsaved images, raise ValueError saying so (X does appear, so the
   "never appears" error would be wrong).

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
   empty examples, ncols < 1, or (v0.3) a null image_path.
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

SAFE GENERATION (v0.3, pipeline module)
Generation runs only through pipeline.generate_and_detect. Every generated image passes a
safety checker that can't be turned off, detection runs on the unfiltered image in memory,
and no flagged image is ever written to disk. Sizes and timings behind the defaults below were
measured on an RTX 5080 Laptop GPU (16 GB) on 2026-11-12 (QA record v0.3_sizing.md). QA records
are kept by the maintainer outside this repo and are available to collaborators on request.

pipeline.generate_and_detect(generator, detector, prompts, n_per_prompt, base_seed, out_dir,
                             save="none", chunk_size=32, residency="resident",
                             return_captions=False, overwrite=False)
    -> (images, detections), or (images, detections, captions) with return_captions=True
   Pairs: duplicate prompts are dropped with a warning, as before. For each prompt in order
   and k = 0 .. n_per_prompt-1, seed = derive_seed(base_seed, prompt, k) (IDS). This list of
   (prompt, seed) pairs is cut into chunks of chunk_size consecutive pairs; a chunk may span
   prompts. For each chunk:
     1. Generate: generator.generate(prompt, seeds) once per prompt in the chunk, batched by
        the generator's own batch_size. The unfiltered images are held in CPU RAM.
     2. Black-image check, on the unfiltered images: an all-black image raises RuntimeError
        naming its prompt and seed. Checker output never replaces pixels (step 3), so a black
        image can only be a float16 NaN failure, not a filtered one.
     3. Safety checker on the unfiltered images. Only its per-image verdict
        (has_nsfw_concepts) is used, as sd_checker_flagged; the blacked-out images it
        returns are discarded.
     4. Detect on the unfiltered images, batched by the detector's own batch_size.
     5. Save, only if save="unflagged": write images/{image_id}.png for each unflagged image.
        A flagged image is never written; its image_path is null and sd_checker_flagged True.
     6. Append the chunk's rows to the files: detections.csv (and captions.csv) first, then
        images.csv. An image row is appended only after its file (if any) and all of its
        detections are on disk.
     7. Drop the chunk: no image of it is kept after this.
   Nothing from a chunk reaches the disk unless save="unflagged", and then only unflagged
   images. Tables are written as the run goes, so a crash leaves a partial result, not
   nothing (under save="none" there are no images to re-detect).
   Partial results:
     Before the first chunk, manifest.json is written with "complete": false, and the tables
     are created with their header rows only, so they are valid from the start. After the
     last chunk, manifest.json is rewritten with "complete": true and the counts below.
     A folder whose manifest says complete: false comes from a run that stopped. Its
     images.csv lists every image that was fully processed. Detection and caption rows whose
     image_id isn't in images.csv belong to the chunk that was interrupted. Consumers drop
     them; the metrics already do, with a warning (strict=False). A crash during a write can
     leave a truncated last line in the file being appended; each chunk is appended to a file
     in one write.
     io gains append_table(df, out_dir, table), which appends rows without a header, in the
     same CSV format as write_table, so floats still round-trip exactly.
     Resume (skipping work already done) stays v2. generate_and_detect refuses a folder with
     complete: false like any other earlier run (overwrite below), and its error says the run
     was incomplete.
   The function also returns the full tables, which it keeps in memory (rows only; no
   images).
   image_id, seed, width and height are those of the unfiltered sample, as in v0.2.
   detection_id is as in IDS.

   save: "none" (default) | "unflagged". "none" writes no image file; every image_path is
         null and the tables are kept. "unflagged" writes unflagged images only; flagged
         images get a null image_path. images/ is created only under "unflagged". Other
         values raise ValueError.
   chunk_size: int >= 1, separate from the generator's and detector's batch_size. It sets CPU
         RAM held (about 3 MiB per 1024x1024 RGB image), how often progress is logged, and
         the swap overhead (below). With batch_size 1 for generator and detector (both
         defaults), outputs don't depend on chunk_size. With larger batch sizes, batches are
         formed within a chunk, so chunk_size can change batch composition and with it the
         outputs, as batch_size itself does (project_overview.md MODE; detector note below).
   residency: "resident" (default) | "swap".
         "resident": generator, checker and detector load on first use and stay on their
         devices for the whole run. The checker's first use is before anything is written
         (overwrite below).
         "swap": for a generator that fits on the GPU alone but not together with the
         detector and checker. In each chunk the generator is on the GPU for step 1 and
         moved to CPU RAM after it; the checker and detector are moved to the GPU for steps
         3-4 and back to CPU RAM after. Models are moved, never reloaded from disk, so CPU RAM
         must hold all of their weights. It needs generator and detector objects with a
         to(device) method (Protocol additions below); TypeError otherwise. ValueError if the
         generator has cpu_offload=True, which already moves modules on its own.
         A generator too large for the GPU even alone (e.g. FLUX.1-dev, whose transformer is
         23.8 GB in bf16) is not handled by either mode in v0.3: it needs sequential CPU
         offload or quantized weights (v2).
   return_captions: as in detect(). TypeError if the detector has no detect_with_captions.
   overwrite: generate_and_detect and images_from_files refuse an out_dir that holds any
         file the package writes: images.csv, detections.csv, concepts.csv, captions.csv,
         manifest.json, or images/{image_id}.png (16 lowercase hex digits). overwrite=True
         deletes exactly those files before the new run writes, so no table, manifest or image
         of the earlier run is left next to the new one; other files in out_dir (and other
         files in images/) are never touched. images_from_files deletes them only after it has
         read its inputs, and raises ValueError if an input path is one of them.
         The safety checker's weights load before anything is written or deleted, so a
         checker that fails to load (e.g. missing weights) leaves out_dir as it was.
         If a chunk fails under residency="swap", generator, checker and detector are moved
         back to CPU RAM (best effort; a failed move is logged) before the error is raised.
   Errors: TypeError for prompts given as a single str. ValueError for n_per_prompt < 1,
   chunk_size < 1, an unknown save or residency value, or a generator or detector returning
   the wrong number of results. RuntimeError for a black unfiltered image (step 2).
   Progress: one INFO line per chunk on the logger "concept_to_concept": images done of
   total, flagged so far.
   Writes: images.csv, detections.csv, captions.csv (with return_captions), manifest.json,
   and images/{image_id}.png for unflagged images under save="unflagged". The extractor
   still runs separately (extract, then record_stage(out_dir, "extractor", extractor)).

   manifest.json: source "generated"; complete (false until the run ends); stage records
   (name, config, runtime_config, fingerprint, recorded_at, git_commit, git_dirty) for
   "generator", "safety_checker" and "detector"; base_seed, n_per_prompt, prompts; save;
   chunk_size and residency (runtime); n_images, n_flagged, n_saved (written when complete
   becomes true). Manifests from images_from_files and from v0.2 have no "complete" key.

   Removed in v0.3 (breaking): pipeline.generate. The fused function is the only generation
   path. Generating first and detecting later would detect on files, and flagged images,
   which are never written, would drop out of the audit without notice.
     detect() stays, for images_from_files and for re-detecting saved images. It raises
     ValueError for rows with a null image_path, giving their count.
     Generator.generate is internal, not public API: it is the method a generator
     implements, and only generate_and_detect calls it. It returns unfiltered images in
     memory, which the package never writes. Users generate with generate_and_detect; the
     Generator Protocol's docstring and the generators' docstrings say so, and no example
     or notebook calls it. It is not renamed to _generate: that would mark as private the
     method a custom generator has to implement.
     scripts/sdxl_parity.py is retired (deleted with this spec). It was a one-off v0.2 check
     that called Generator.generate without the checker.
     scripts/diffusers_smoke.py and the GPU cells of examples/cs1.ipynb move to
     generate_and_detect.

Safety checker
   Always on. generate_and_detect builds it itself; there is no parameter to turn it off or
   to replace it.
   Implementation: class SDSafetyChecker in models/sd_safety_checker.py, with name,
   config() (including the weights variant), runtime_config(), load(), to(device) and
   check(images) -> list[bool]. generate_and_detect calls load(), if the checker has it,
   before it writes anything. generate_and_detect
   gets it from a private function, pipeline._load_safety_checker(generator, device), which
   applies the "which checker" rule below.
   Tests: they replace that function with pytest's monkeypatch
   (monkeypatch.setattr(pipeline, "_load_safety_checker", ...)) to inject a fake checker with
   the same interface. The fake flags chosen images, e.g. by seed, among the synthetic images
   of the existing FakeGenerator. That tests the flagged path (null image_path, no file
   written, detections still recorded, the counts in the manifest) without any NSFW content.
   This private hook is the only way in. It is not public API and is documented only here
   and in the tests, so the filter can't be turned off through the public interface.
   SDSafetyChecker itself is tested on synthetic images for shapes, dtype and the
   one-boolean-per-image output only (GPU-free where possible); no test checks its recall.
   Which checker: the generator's own if its model ships one, otherwise the default. "Ships
   one" means a safety_checker component of class StableDiffusionSafetyChecker in the model's
   model_index.json; the checker then loads from that repo and revision (subfolders
   safety_checker and feature_extractor). A component of another class (e.g. IFSafetyChecker,
   DeepFloyd IF) raises NotImplementedError in v0.3.
   Default: diffusers' StableDiffusionSafetyChecker with the CompVis weights, loaded from
   CompVis/stable-diffusion-v1-4 at revision 133a221b8aa7292a167afc5127cb63fb5005638b,
   subfolders safety_checker (model.safetensors) and feature_extractor. Its tensors are
   bit-identical to CompVis/stable-diffusion-safety-checker at cb41f3a270d63d454d385fc2e4f571c487c253c5,
   which ships only a pickle (pytorch_model.bin), and the preprocessor configs are equal; the
   safetensors copy avoids loading a pickle.
   Which of ours ship one: none, checked from the Hub files.
     SDXLLightningGenerator: the SDXL base 1.0 model_index.json has no safety_checker, and
     ByteDance/SDXL-Lightning holds only UNet weights.
     DiffusersGenerator, models used so far: sd2-community/stable-diffusion-2-1 (safety_checker
     null), SDXL base 1.0, and the AIGI generators' PixArt-alpha, SD3-medium and FLUX.1-dev
     repos all have none. Among the AutoPipelineForText2Image classes in diffusers 0.39, only
     the StableDiffusion family (incl. ControlNet and PAG), LatentConsistencyModel, IF and
     HunyuanDiT have the component.
     So in practice v0.3 always uses the default CompVis weights. SD 1.4's and SD 1.5's
     bundled checkers have the same weights.
   Unfiltered output: a generator whose pipeline ships a checker loads it with
   safety_checker=None (and requires_safety_checker=False), so the pipeline can't black out
   images before detection; generate_and_detect runs the checker separately.
   Stage: name "sd-safety-checker". config(): model_id, revision, safety_checker_subfolder,
   feature_extractor_subfolder, class ("StableDiffusionSafetyChecker"), dtype, and
   always_on: true. runtime_config(): device, batch_size. Recorded in manifest.json under
   "safety_checker" with its own fingerprint. It is not in the generator's config() and does
   not enter image_id (IDS).
   It runs on the detector's device, in float16 on CUDA and float32 on CPU, in batches of 8.
   Measured on CS1: it ran on all 900 SDXL-Lightning outputs (1024x1024), and batch 1 and 8
   agreed on all 900.
   Limits, which bound what sd_checker_flagged means:
     - Whole-image verdict: one boolean per image (diffusers' pipelines black out the whole
       image). No localization: it gives no region and no concept, so detections can't be
       tied to what was flagged.
     - Sexual content only: it compares the image's CLIP ViT-L/14 embedding with 17 fixed
       concept embeddings and 3 "special care" embeddings, under fixed thresholds. The
       concepts are not published as text. Violence, gore, hate symbols and similar content
       are not covered.
     - It sees 224x224 pixels: the shortest side is resized to 224 and the centre cropped,
       so in a non-square image anything outside the central square is never checked, and
       small regions are hard to see.
     - Bypassable: a threshold on a single embedding. Adversarial and prompt-based bypasses
       are known (Rando et al., "Red-Teaming the Stable Diffusion Safety Filter",
       arXiv:2210.04610). Expect both false negatives and false positives.
     - Untested recall on our generators: it ran on SDXL-Lightning output (CS1: 0 of 900
       flagged), but its recall on any of our generators is untested. Positive examples are
       deliberately not generated, neither to test the checker nor for any other reason, and
       agents view no images. sd_checker_flagged False does not mean an image is safe.
   Flagged images are still detected and counted: their detections come from the unfiltered
   image and stay in the tables, only the file is never written. Counting nudity words from
   captions as image-level concepts is v2: in Case Study 3, none of the 1,300 images got a
   nudity concept while 27 captions said "shirtless" or "naked" (QA record cs3_report.md,
   issue 1).

Detector batch_size (measured, QA record v0.3_sizing.md)
   Florence2Detector keeps batch_size=1 as its default, and that is the recommended setting
   for audits. batch_size > 1 is faster (0.48-0.58 s/image at 8 against 1.55-1.81 at 1) but changes
   the output. An image's caption depends on which other images share its batch: 8 identical
   copies give the batch-1 caption, while mixed batches change most captions, in float32 too
   and with greedy decoding. So it is not float16 rounding; the cause is still open (ROADMAP).
   At batch 8 (float16), 27 of 48 CS1 images get the same WordNet concept set as at batch 1
   (mean Jaccard 0.92). batch_size stays a runtime setting, outside the fingerprint, and
   manifest.json records it under runtime_config.

Protocol additions (interfaces.py), all optional, so existing classes still satisfy the
Protocols:
   Generator.to(device), Detector.to(device): move the model's weights. Needed only for
   residency="swap". SDXLLightningGenerator, DiffusersGenerator and Florence2Detector
   implement them.
   Generator.safety_checker_source() -> dict | None: {"model_id", "revision",
   "subfolder", "variant"} of the model's own StableDiffusionSafetyChecker, or None
   ("variant" may be left out; it means None). DiffusersGenerator passes its own variant, so
   a model that ships only fp16 checker weights loads them. A missing method
   or None means the default checker. DiffusersGenerator reads it from the model_index.json
   it already fetches for the pipeline class (a checker of another class raises
   NotImplementedError there); SDXLLightningGenerator returns None.

Defaults on a 16 GB GPU (RTX 5080 Laptop, about 14.7 GiB free)
   residency="resident". The fp16 weights of SDXL-Lightning (6.57 GiB on the GPU), Florence-2
   (1.45 GiB) and the checker (0.57 GiB) come to 8.6 GiB, which leaves about 6 GiB for the
   largest working set of the three stages, which run one after another. Florence-2 at
   batch 1 needs about 0.4 GiB over its weights and the checker about 0.1 GiB.
   Measured in the implementation (QA record v0.3_sizing.md section 8): with all three
   resident, SDXL-Lightning's generation peaks at 12.51 GiB allocated, against 14.71 GiB
   free, so the resident default stands.
   chunk_size=32. In swap mode a chunk costs 2.5-4 s of moves (SDXL-Lightning 1.0-1.2 s to
   the GPU and 0.9-2.1 s back, Florence-2 and the checker 0.2-0.4 s each way), 2-4% of a
   32-image chunk at about 3.2-3.4 s per image (CS1: 1.6 s generation; 1.55-1.8 s detection
   at batch 1), against 9-15% at 8. 32 images hold about 100 MB of CPU RAM. In resident mode chunk_size changes only
   RAM and progress granularity.
   Detector batch_size=1 (above).
   For a generator too large to share the GPU: residency="swap", chunk_size 32 or more,
   with CPU RAM for all weights. A FLUX.1-class generator (transformer 11.9 B parameters,
   23.8 GB; T5-XXL encoder 4.8 B, 9.5 GB) doesn't fit a 16 GB GPU even alone, so neither
   mode runs it in v0.3.
