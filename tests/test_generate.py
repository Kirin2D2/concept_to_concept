import json
import logging
import re
import shutil
import subprocess
import warnings
from datetime import datetime, timedelta, timezone
from io import BytesIO
from pathlib import Path

import pandas as pd
import pytest
from PIL import Image

from concept_to_concept import io, pipeline, tables
from concept_to_concept.ids import derive_seed, detection_id, fingerprint, generated_image_id
from concept_to_concept.interfaces import Detector, Generator, RawDetection

REAL_LOAD_SAFETY_CHECKER = pipeline._load_safety_checker


def seed_color(seed):
    return (seed % 256, (seed >> 8) % 256, (seed >> 16) % 256)


class FakeGenerator:
    """Makes 8x4 images whose colour encodes the seed, so content differs per seed."""

    name = "fake-generator"

    def __init__(self, version=1, device="cpu", black_seeds=()):
        self.version = version
        self.device = device
        self.black_seeds = set(black_seeds)
        self.calls = []
        self.moves = []

    def config(self):
        return {"version": self.version}

    def runtime_config(self):
        return {"device": self.device}

    def generate(self, prompt, seeds):
        self.calls.append((prompt, list(seeds)))
        return [Image.new("RGB", (8, 4), (0, 0, 0) if s in self.black_seeds else seed_color(s)) for s in seeds]

    def to(self, device):
        self.moves.append(("generator", device))


class FakeDetector:
    """One detection per image, labelled with the image's red value, plus a second one for odd
    red values, so detection counts vary. Records how it is batched and moved."""

    name = "fake-detector"

    def __init__(self, device="cpu", fail_on_call=None):
        self.device = device
        self.fail_on_call = fail_on_call
        self.batches = []
        self.moves = None

    def config(self):
        return {"version": 1}

    def runtime_config(self):
        return {"device": self.device}

    def detect(self, images):
        self.batches.append(len(images))
        if self.fail_on_call == len(self.batches):
            raise RuntimeError("detector crashed")
        out = []
        for image in images:
            red = image.getpixel((0, 0))[0]
            dets = [RawDetection(f"red {red}", 0, 0, 4, 2)]
            if red % 2:
                dets.append(RawDetection("odd", 1.5, 0.25, 8, 4, 0.5))
            out.append(dets)
        return out

    def to(self, device):
        if self.moves is not None:
            self.moves.append(("detector", device))


class FakeCaptioningDetector(FakeDetector):
    def detect_with_captions(self, images):
        return [f"caption {image.getpixel((0, 0))[0]}" for image in images], self.detect(images)


class FakeChecker:
    """Flags images whose colour is that of a seed in flag_seeds. Stands in for SDSafetyChecker."""

    name = "fake-checker"

    def __init__(self):
        self.flag_seeds = set()
        self.batches = []
        self.moves = None
        self.device = None
        self.wrong_count = False
        self.loaded = False
        self.load_error = None

    def config(self):
        return {"always_on": True, "version": 1}

    def runtime_config(self):
        return {"device": self.device}

    def check(self, images):
        self.batches.append(len(images))
        colors = {seed_color(s) for s in self.flag_seeds}
        flags = [image.getpixel((0, 0)) in colors for image in images]
        return flags[:-1] if self.wrong_count else flags

    def load(self):
        if self.load_error is not None:
            raise self.load_error
        self.loaded = True

    def to(self, device):
        if self.moves is not None:
            self.moves.append(("checker", device))


@pytest.fixture(autouse=True)
def checker(monkeypatch):
    """Every generate_and_detect call in this module gets this fake checker (the private hook
    the spec names; there is no public way to replace the checker)."""
    fake = FakeChecker()

    def load(generator, device):
        fake.device = device
        return fake

    monkeypatch.setattr(pipeline, "_load_safety_checker", load)
    return fake


def run(out_dir, prompts=("a cat",), n=1, generator=None, detector=None, **kwargs):
    return pipeline.generate_and_detect(
        generator or FakeGenerator(), detector or FakeDetector(), list(prompts), n, 7, out_dir, **kwargs
    )


def seeds_of(prompts, n, base_seed=7):
    return [derive_seed(base_seed, p, k) for p in prompts for k in range(n)]


def test_fakes_satisfy_interfaces():
    assert isinstance(FakeGenerator(), Generator)
    assert isinstance(FakeDetector(), Detector)


class TestGenerateAndDetect:
    def test_tables_and_ids(self, tmp_path):
        images, detections = run(tmp_path, ["a cat", "a dog"], n=3)
        tables.validate_images(images)
        tables.validate_detections(detections)
        assert list(images.columns) == tables.IMAGES_COLUMNS
        assert images["prompt"].tolist() == ["a cat"] * 3 + ["a dog"] * 3
        assert images["seed"].tolist() == seeds_of(["a cat", "a dog"], 3)
        generator_fp = fingerprint("fake-generator", {"version": 1})
        # The checker doesn't enter image_id: same formula as v0.2.
        assert images["image_id"].tolist() == [
            generated_image_id(generator_fp, p, s) for p, s in zip(images["prompt"], images["seed"])
        ]
        assert (images["width"] == 8).all() and (images["height"] == 4).all()
        assert images["image_path"].isna().all() and not images["sd_checker_flagged"].any()
        assert not (tmp_path / "images").exists()  # save="none" writes no image file
        detector_fp = fingerprint("fake-detector", {"version": 1})
        first = detections[detections["image_id"] == images["image_id"][0]]
        assert first["detection_id"].tolist() == [
            detection_id(images["image_id"][0], detector_fp, k) for k in range(len(first))
        ]
        pd.testing.assert_frame_equal(io.read_table(tmp_path, "images"), images, check_dtype=False)
        assert str(io.read_table(tmp_path, "images")["sd_checker_flagged"].dtype) == "boolean"
        pd.testing.assert_frame_equal(io.read_table(tmp_path, "detections"), detections, check_dtype=False)

    def test_mixed_verdicts_per_image(self, tmp_path, checker):
        # chunk_size 4 over 2 prompts x 3: chunk 1 = cat0 cat1 cat2 dog0 (spans both prompts),
        # chunk 2 = dog1 dog2. Flag cat1 (not the first position) and dog0 (last of the spanning
        # chunk), nothing else.
        seeds = seeds_of(["a cat", "a dog"], 3)
        checker.flag_seeds = {seeds[1], seeds[3]}
        generator = FakeGenerator()
        images, detections = run(tmp_path, ["a cat", "a dog"], n=3, generator=generator, save="unflagged", chunk_size=4)
        assert generator.calls == [("a cat", seeds[:3]), ("a dog", seeds[3:4]), ("a dog", seeds[4:])]
        assert checker.batches == [4, 2]
        expected = [False, True, False, True, False, False]
        assert images["sd_checker_flagged"].tolist() == expected
        for image_id, flagged, path in zip(images["image_id"], expected, images["image_path"]):
            if flagged:
                assert pd.isna(path)
                assert not (tmp_path / "images" / f"{image_id}.png").exists()
            else:
                assert path == f"images/{image_id}.png"
                with Image.open(tmp_path / path) as saved:
                    assert saved.getpixel((0, 0)) == seed_color(int(images.set_index("image_id").loc[image_id, "seed"]))
        assert sorted(p.name for p in (tmp_path / "images").iterdir()) == sorted(
            f"{i}.png" for i, f in zip(images["image_id"], expected) if not f
        )
        # Flagged images are still detected and counted.
        assert set(detections["image_id"]) == set(images["image_id"])
        read = io.read_table(tmp_path, "images")
        assert read["sd_checker_flagged"].tolist() == expected
        assert read["image_path"].isna().tolist() == expected
        manifest = io.read_manifest(tmp_path)
        assert (manifest["n_images"], manifest["n_flagged"], manifest["n_saved"]) == (6, 2, 4)

    @pytest.mark.parametrize("chunk_size", [1, 2, 5, 100])
    def test_chunk_size_does_not_change_outputs(self, tmp_path, checker, chunk_size):
        checker.flag_seeds = {seeds_of(["a cat"], 3)[2]}
        reference = run(tmp_path / "ref", ["a cat", "a dog"], n=3, chunk_size=3)
        out = run(tmp_path / "run", ["a cat", "a dog"], n=3, chunk_size=chunk_size)
        for a, b in zip(reference, out):
            pd.testing.assert_frame_equal(a, b)
        for table in ("images", "detections"):
            assert (tmp_path / "ref" / f"{table}.csv").read_bytes() == (tmp_path / "run" / f"{table}.csv").read_bytes()

    def test_ids_stable_under_reordering_and_additions(self, tmp_path):
        first, _ = run(tmp_path / "one", ["a cat", "a dog"], n=2)
        second, _ = run(tmp_path / "two", ["a bird", "a dog", "a cat"], n=2)
        assert set(first["image_id"]) <= set(second["image_id"])

    def test_ids_depend_on_generator_config_not_runtime(self, tmp_path):
        base, _ = run(tmp_path / "a", n=2)
        other_device, _ = run(tmp_path / "b", n=2, generator=FakeGenerator(device="cuda"))
        other_config, _ = run(tmp_path / "c", n=2, generator=FakeGenerator(version=2))
        assert base["image_id"].tolist() == other_device["image_id"].tolist()
        assert set(base["image_id"]).isdisjoint(other_config["image_id"])

    def test_duplicate_prompts_dropped_with_warning(self, tmp_path):
        generator = FakeGenerator()
        with pytest.warns(UserWarning, match="1 duplicate prompts"):
            images, _ = run(tmp_path, ["a cat", "a dog", "a cat"], n=2, generator=generator)
        assert [p for p, _ in generator.calls] == ["a cat", "a dog"]
        assert len(images) == 4

    @pytest.mark.parametrize(
        "kwargs, error, match",
        [
            (dict(n=0), ValueError, "n_per_prompt"),
            (dict(chunk_size=0), ValueError, "chunk_size"),
            (dict(save="filtered"), ValueError, "save must be one of"),
            (dict(residency="offload"), ValueError, "residency must be one of"),
            (dict(return_captions=True), TypeError, "does not produce captions"),
        ],
    )
    def test_bad_arguments(self, tmp_path, kwargs, error, match):
        with pytest.raises(error, match=match):
            run(tmp_path, **kwargs)
        assert not tmp_path.joinpath("manifest.json").exists()  # checked before anything is written

    def test_prompts_as_a_single_string(self, tmp_path):
        with pytest.raises(TypeError, match="single string"):
            pipeline.generate_and_detect(FakeGenerator(), FakeDetector(), "a cat", 1, 7, tmp_path)

    def test_return_captions(self, tmp_path):
        images, detections, captions = run(tmp_path, ["a cat", "a dog"], n=2, detector=FakeCaptioningDetector(),
                                           return_captions=True, chunk_size=3)
        assert captions["image_id"].tolist() == images["image_id"].tolist()
        assert captions["caption"].tolist() == [f"caption {seed_color(s)[0]}" for s in images["seed"]]
        pd.testing.assert_frame_equal(io.read_table(tmp_path, "captions"), captions, check_dtype=False)

    def test_black_image_is_a_nan_failure(self, tmp_path):
        seed = seeds_of(["a cat"], 2)[1]
        with pytest.raises(RuntimeError, match=f"all-black image for prompt 'a cat', seed {seed}: a NaN failure"):
            run(tmp_path, n=2, generator=FakeGenerator(black_seeds={seed}))

    def test_wrong_result_counts(self, tmp_path, checker):
        class ShortGenerator(FakeGenerator):
            def generate(self, prompt, seeds):
                return super().generate(prompt, seeds)[:-1]

        with pytest.raises(ValueError, match="generator returned 1 images for 2 seeds"):
            run(tmp_path / "a", n=2, generator=ShortGenerator())
        checker.wrong_count = True
        with pytest.raises(ValueError, match="safety checker returned 1 verdicts for 2 images"):
            run(tmp_path / "b", n=2)

    def test_crash_leaves_the_chunks_done(self, tmp_path):
        # The detector fails on its 2nd call: chunk 1 (2 images) is on disk, chunk 2 is not.
        with pytest.raises(RuntimeError, match="detector crashed"):
            run(tmp_path, ["a cat", "a dog"], n=2, detector=FakeDetector(fail_on_call=2), chunk_size=2)
        manifest = io.read_manifest(tmp_path)
        assert manifest["complete"] is False and "n_images" not in manifest
        images = io.read_table(tmp_path, "images")
        assert images["prompt"].tolist() == ["a cat", "a cat"]
        assert set(io.read_table(tmp_path, "detections")["image_id"]) == set(images["image_id"])
        with pytest.raises(FileExistsError, match="incomplete run"):
            run(tmp_path, ["a cat", "a dog"], n=2)

    def test_tables_exist_before_the_first_chunk(self, tmp_path):
        with pytest.raises(RuntimeError, match="detector crashed"):
            run(tmp_path, detector=FakeDetector(fail_on_call=1))
        assert io.read_table(tmp_path, "images").empty and io.read_table(tmp_path, "detections").empty
        assert list(io.read_table(tmp_path, "images").columns) == tables.IMAGES_COLUMNS

    @pytest.mark.parametrize(
        "name, listed",
        [("images.csv", "images.csv"), ("detections.csv", "detections.csv"), ("concepts.csv", "concepts.csv"),
         ("captions.csv", "captions.csv"), ("manifest.json", "manifest.json"),
         ("images/0123456789abcdef.png", "1 image files in images/")],
    )
    def test_refuses_any_file_the_package_writes(self, tmp_path, name, listed):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text("x")
        with pytest.raises(FileExistsError, match=re.escape(listed)):
            run(tmp_path, ["a dog"])

    def test_other_files_are_not_an_earlier_run(self, tmp_path):
        (tmp_path / "images").mkdir()
        for name in ("notes.txt", "images/mine.png", "images/0123456789ABCDEF.png", "tangible/concepts.csv"):
            (tmp_path / name).parent.mkdir(exist_ok=True)
            (tmp_path / name).write_text("x")
        run(tmp_path, ["a dog"])

    def test_overwrite_deletes_the_earlier_run_only(self, tmp_path, checker):
        checker.flag_seeds = {seeds_of(["a cat"], 2)[0]}
        first, _ = run(tmp_path, ["a cat"], n=2, detector=FakeCaptioningDetector(), return_captions=True,
                       save="unflagged")[:2]
        (tmp_path / "concepts.csv").write_text("x")
        mine = ["notes.txt", "images/mine.png", "tangible/concepts.csv"]
        for name in mine:
            (tmp_path / name).parent.mkdir(exist_ok=True)
            (tmp_path / name).write_text("mine")
        with pytest.raises(FileExistsError, match="overwrite=True"):
            run(tmp_path, ["a dog"])
        assert io.read_table(tmp_path, "images")["image_id"].tolist() == first["image_id"].tolist()

        checker.flag_seeds = set()
        second, _ = run(tmp_path, ["a dog"], overwrite=True)  # save="none": writes no PNG
        assert io.read_table(tmp_path, "images")["image_id"].tolist() == second["image_id"].tolist()
        assert io.read_manifest(tmp_path)["prompts"] == ["a dog"]
        # Nothing of the earlier run lingers next to the new one...
        assert not (tmp_path / "captions.csv").exists() and not (tmp_path / "concepts.csv").exists()
        assert sorted(p.name for p in (tmp_path / "images").iterdir()) == ["mine.png"]
        # ...and nothing else was touched.
        assert all((tmp_path / name).read_text() == "mine" for name in mine)

    def test_checker_that_fails_to_load_leaves_out_dir_unchanged(self, tmp_path, checker):
        checker.load_error = OSError("no weights found")
        with pytest.raises(OSError, match="no weights found"):
            run(tmp_path / "new")
        assert not (tmp_path / "new").exists()

        checker.load_error = None
        run(tmp_path / "old", ["a cat"])
        before = {p: p.read_bytes() for p in (tmp_path / "old").iterdir()}
        checker.load_error = OSError("no weights found")
        with pytest.raises(OSError, match="no weights found"):
            run(tmp_path / "old", ["a dog"], overwrite=True)
        assert {p: p.read_bytes() for p in (tmp_path / "old").iterdir()} == before

    def test_manifest(self, tmp_path, checker):
        checker.flag_seeds = {seeds_of(["a cat"], 2)[0]}
        run(tmp_path, ["a cat", "a dog"], n=2, save="unflagged", chunk_size=3)
        manifest = io.read_manifest(tmp_path)
        assert manifest["source"] == "generated" and manifest["complete"] is True
        assert manifest["base_seed"] == 7 and manifest["n_per_prompt"] == 2
        assert manifest["prompts"] == ["a cat", "a dog"]
        assert (manifest["save"], manifest["chunk_size"], manifest["residency"]) == ("unflagged", 3, "resident")
        assert (manifest["n_images"], manifest["n_flagged"], manifest["n_saved"]) == (4, 1, 3)
        for role, name, config in [("generator", "fake-generator", {"version": 1}),
                                   ("safety_checker", "fake-checker", {"always_on": True, "version": 1}),
                                   ("detector", "fake-detector", {"version": 1})]:
            assert manifest[role]["name"] == name and manifest[role]["config"] == config
            assert manifest[role]["fingerprint"] == fingerprint(name, config)
            assert manifest[role]["recorded_at"] == manifest["created_at"]
        assert manifest["safety_checker"]["runtime_config"] == {"device": "cpu"}  # the detector's device
        assert {"python", "concept_to_concept", "pandas", "numpy"} <= set(manifest["versions"])

    def test_progress_is_logged_per_chunk(self, tmp_path, caplog, checker):
        package_logger = logging.getLogger("concept_to_concept")
        assert not package_logger.handlers and package_logger.level == logging.NOTSET
        checker.flag_seeds = {seeds_of(["a cat"], 2)[1]}
        caplog.set_level(logging.INFO, logger="concept_to_concept")
        run(tmp_path, ["a cat", "a dog", "a bird"], n=2, chunk_size=4)
        records = [r for r in caplog.records if r.name == "concept_to_concept"]
        assert [r.getMessage() for r in records] == [
            "generate_and_detect: 4/6 images, 1 flagged",
            "generate_and_detect: 6/6 images, 1 flagged",
        ]

    def test_swap_moves_models_per_chunk(self, tmp_path, checker):
        moves = []
        generator, detector = FakeGenerator(device="cuda"), FakeDetector(device="cuda:1")
        generator.moves = checker.moves = detector.moves = moves
        run(tmp_path, ["a cat"], n=3, generator=generator, detector=detector, residency="swap", chunk_size=2)
        per_chunk = [("generator", "cuda"), ("generator", "cpu"), ("checker", "cuda:1"), ("detector", "cuda:1"),
                     ("checker", "cpu"), ("detector", "cpu")]
        # The checker loads before the first chunk and waits in CPU RAM until it is needed.
        assert moves == [("checker", "cpu")] + per_chunk * 2
        assert checker.device == "cuda:1" and checker.loaded

    @pytest.mark.parametrize(
        "fail, error",
        [("generator", ValueError), ("black", RuntimeError), ("detector", RuntimeError)],
    )
    def test_swap_failure_moves_every_model_back_to_cpu(self, tmp_path, checker, fail, error):
        class ShortGenerator(FakeGenerator):
            def generate(self, prompt, seeds):
                return super().generate(prompt, seeds)[:-1]

        moves = []
        black = {seeds_of(["a cat"], 3)[2]} if fail == "black" else ()
        generator = (ShortGenerator if fail == "generator" else FakeGenerator)(device="cuda", black_seeds=black)
        detector = FakeDetector(device="cuda", fail_on_call=2 if fail == "detector" else None)
        generator.moves = checker.moves = detector.moves = moves
        with pytest.raises(error):
            run(tmp_path, ["a cat"], n=3, generator=generator, detector=detector, residency="swap", chunk_size=2)
        assert moves[-3:] == [("generator", "cpu"), ("checker", "cpu"), ("detector", "cpu")]

    def test_swap_failure_keeps_the_original_error_if_a_move_fails(self, tmp_path, caplog):
        # The detector crashes, then can't be moved back to CPU either; the crash is what's raised.
        class StuckDetector(FakeDetector):
            def to(self, device):
                if device == "cpu":
                    raise RuntimeError("CUDA error")

        generator = FakeGenerator(device="cuda")
        with caplog.at_level(logging.WARNING, logger="concept_to_concept"):
            with pytest.raises(RuntimeError, match="detector crashed"):
                run(tmp_path, generator=generator, detector=StuckDetector(device="cuda", fail_on_call=1),
                    residency="swap")
        assert "couldn't move fake-detector back to cpu" in caplog.text
        assert generator.moves[-1] == ("generator", "cpu")  # the others are still moved

    def test_resident_moves_nothing(self, tmp_path, checker):
        moves = []
        generator, detector = FakeGenerator(), FakeDetector()
        generator.moves = checker.moves = detector.moves = moves
        run(tmp_path, n=3, generator=generator, detector=detector, chunk_size=2)
        assert moves == []

    def test_swap_needs_to_and_no_cpu_offload(self, tmp_path):
        class NoTo(FakeDetector):
            to = None

        class Offloading(FakeGenerator):
            def runtime_config(self):
                return {"device": "cuda", "cpu_offload": True}

        with pytest.raises(TypeError, match="detector with a to"):
            run(tmp_path, detector=NoTo(), residency="swap")
        with pytest.raises(ValueError, match="cpu_offload"):
            run(tmp_path, generator=Offloading(), residency="swap")


class TestLoadSafetyChecker:
    """The real _load_safety_checker (no weights load: SDSafetyChecker loads on first check)."""

    @pytest.fixture(autouse=True)
    def _needs_torch(self):
        pytest.importorskip("torch")
        pytest.importorskip("diffusers")

    def test_default_checker(self):
        from concept_to_concept.models.sd_safety_checker import DEFAULT_MODEL_ID, DEFAULT_REVISION

        checker = REAL_LOAD_SAFETY_CHECKER(FakeGenerator(), "cpu")
        assert checker.name == "sd-safety-checker" and checker._model is None
        assert (checker.config()["model_id"], checker.config()["revision"]) == (DEFAULT_MODEL_ID, DEFAULT_REVISION)
        assert checker.config()["always_on"] is True and checker.runtime_config()["device"] == "cpu"

    def test_the_models_own_checker(self):
        class Shipping(FakeGenerator):
            def safety_checker_source(self):
                return {"model_id": "org/sd15", "revision": "abc", "subfolder": "safety_checker", "variant": "fp16"}

        config = REAL_LOAD_SAFETY_CHECKER(Shipping(), "cpu").config()
        assert (config["model_id"], config["revision"], config["safety_checker_subfolder"], config["variant"]) == (
            "org/sd15", "abc", "safety_checker", "fp16")

    def test_none_means_default(self):
        class NoChecker(FakeGenerator):
            def safety_checker_source(self):
                return None

        from concept_to_concept.models.sd_safety_checker import DEFAULT_MODEL_ID

        assert REAL_LOAD_SAFETY_CHECKER(NoChecker(), "cpu").config()["model_id"] == DEFAULT_MODEL_ID


class TestRecordStage:
    def test_record_stage(self, tmp_path):
        run(tmp_path)

        class Stage:
            name = "fake-extractor"

            def config(self):
                return {"task": "x"}

            def runtime_config(self):
                return {"batch_size": 4}

        manifest = pipeline.record_stage(tmp_path, "extractor", Stage())
        assert io.read_manifest(tmp_path) == manifest
        assert manifest["extractor"]["config"] == {"task": "x"}
        assert manifest["generator"]["name"] == "fake-generator"  # earlier stages kept
        assert manifest["safety_checker"]["name"] == "fake-checker"


needs_git = pytest.mark.skipif(shutil.which("git") is None, reason="needs git")


def git(cwd, *args):
    return subprocess.run(["git", "-C", str(cwd), *args], capture_output=True, text=True, check=True).stdout.strip()


class Stage:
    name = "fake-detector"

    def config(self):
        return {"task": "x"}

    def runtime_config(self):
        return {}


class TestManifestProvenance:
    """recorded_at per stage, and git_commit / git_dirty per stage and at the top level."""

    @needs_git
    def test_records_the_package_checkout(self, tmp_path):
        package_dir = pipeline._PACKAGE_DIR
        try:
            git(package_dir, "ls-files", "--error-unmatch", "__init__.py")
        except subprocess.CalledProcessError:
            pytest.skip("the package is not tracked in a git checkout here")
        run(tmp_path)
        manifest = pipeline.record_stage(tmp_path, "detector", Stage())
        commit = git(package_dir, "rev-parse", "HEAD")
        dirty = bool(git(package_dir, "status", "--porcelain", "--untracked-files=no"))
        for record in (manifest, manifest["generator"], manifest["detector"]):
            assert record["git_commit"] == commit and record["git_dirty"] is dirty

    def test_recorded_at_per_stage(self, tmp_path):
        before = datetime.now(timezone.utc).replace(microsecond=0)
        run(tmp_path)
        generated = io.read_manifest(tmp_path)
        assert generated["generator"]["recorded_at"] == generated["created_at"]
        manifest = pipeline.record_stage(tmp_path, "detector", Stage())
        detector_at = datetime.fromisoformat(manifest["detector"]["recorded_at"])
        assert detector_at.utcoffset() == timedelta(0) and detector_at.microsecond == 0
        assert before <= detector_at <= datetime.now(timezone.utc)
        assert manifest["generator"]["recorded_at"] == generated["created_at"]  # earlier stage untouched

    def test_not_part_of_the_fingerprint(self, tmp_path):
        run(tmp_path)
        record = io.read_manifest(tmp_path)["generator"]
        from concept_to_concept.ids import fingerprint

        assert record["fingerprint"] == fingerprint("fake-generator", {"version": 1})

    def test_images_from_files_has_top_level_git_fields(self, tmp_path):
        pipeline.images_from_files(pd.DataFrame({"prompt": ["p"], "image": [png_bytes((1, 2, 3))]}), tmp_path)
        manifest = io.read_manifest(tmp_path)
        assert {"created_at", "git_commit", "git_dirty"} <= set(manifest)

    @needs_git
    def test_null_unless_the_package_is_tracked(self, tmp_path, monkeypatch):
        # A throwaway repo standing in for the package's folder, isolated from the user's git config.
        monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(tmp_path / "gitconfig"))
        monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
        for var in ("AUTHOR", "COMMITTER"):
            monkeypatch.setenv(f"GIT_{var}_NAME", "test")
            monkeypatch.setenv(f"GIT_{var}_EMAIL", "test@example.com")
        repo = tmp_path / "repo"
        package = repo / "pkg"
        package.mkdir(parents=True)
        (package / "__init__.py").write_text("")
        (repo / "README").write_text("other files")
        git(repo, "init", "-q")
        git(repo, "add", "README")
        git(repo, "commit", "-q", "-m", "readme")
        monkeypatch.setattr(pipeline, "_PACKAGE_DIR", package)
        # A repo with commits, but the package isn't tracked (like a pip install into a venv in a repo).
        assert pipeline._git_state() == {"git_commit": None, "git_dirty": None}

        git(repo, "add", "pkg/__init__.py")
        git(repo, "commit", "-q", "-m", "package")
        commit = git(repo, "rev-parse", "HEAD")
        assert pipeline._git_state() == {"git_commit": commit, "git_dirty": False}
        (repo / "untracked.csv").write_text("x")  # untracked files don't count
        assert pipeline._git_state()["git_dirty"] is False
        (package / "__init__.py").write_text("x = 1")
        assert pipeline._git_state() == {"git_commit": commit, "git_dirty": True}

    def test_null_outside_git_or_without_git(self, tmp_path, monkeypatch):
        monkeypatch.setattr(pipeline, "_PACKAGE_DIR", tmp_path)  # not a git checkout
        assert pipeline._git_state() == {"git_commit": None, "git_dirty": None}

        def no_git(*args, **kwargs):
            raise FileNotFoundError("git")

        monkeypatch.setattr(pipeline.subprocess, "run", no_git)
        run(tmp_path / "run")
        manifest = io.read_manifest(tmp_path / "run")
        assert manifest["git_commit"] is None and manifest["generator"]["git_dirty"] is None


def png_bytes(color, fmt="PNG"):
    buffer = BytesIO()
    Image.new("RGB", (6, 3), color).save(buffer, format=fmt)
    return buffer.getvalue()


class TestImagesFromFiles:
    def test_paths_bytes_and_pil(self, tmp_path):
        source = tmp_path / "source.png"
        source.write_bytes(png_bytes((1, 2, 3)))
        df = pd.DataFrame(
            {
                "prompt": ["p1", "p1", "p2"],
                "image": [str(source), png_bytes((4, 5, 6), "JPEG"), Image.new("RGB", (6, 3), (7, 8, 9))],
                "axis_age": ["young", "old", "young"],
            }
        )
        out = pipeline.images_from_files(df, tmp_path / "run")
        tables.validate_images(out)
        assert out["prompt"].tolist() == ["p1", "p1", "p2"]  # repeated prompts kept
        assert out["axis_age"].tolist() == ["young", "old", "young"]  # extra columns pass through
        assert out["seed"].isna().all()
        assert out["sd_checker_flagged"].isna().all() and str(out["sd_checker_flagged"].dtype) == "boolean"
        assert io.read_table(tmp_path / "run", "images")["sd_checker_flagged"].isna().all()
        assert out["image_path"].iloc[0] == str(source.resolve())  # files aren't copied
        for path in out["image_path"].iloc[1:]:
            assert path.startswith("images/")
            with Image.open(tmp_path / "run" / path) as image:
                assert image.format == "PNG" and image.size == (6, 3)  # JPEG bytes re-encoded
        assert io.read_manifest(tmp_path / "run")["source"] == "files"

    def test_duplicate_content_dropped_with_warning(self, tmp_path):
        data = png_bytes((1, 2, 3))
        path = tmp_path / "same.png"
        path.write_bytes(data)
        df = pd.DataFrame({"text": ["p1", "p2", "p3", "p1"], "file": [data, str(path), png_bytes((9, 9, 9)), data]})
        with pytest.warns(UserWarning, match=r"dropped 2 images .*\(1 of them with a different prompt"):
            out = pipeline.images_from_files(df, tmp_path / "run", prompt_col="text", image_col="file")
        assert out["prompt"].tolist() == ["p1", "p3"]

    def test_seed_column_is_carried(self, tmp_path):
        df = pd.DataFrame({"prompt": ["p", "p"], "image": [png_bytes((1, 1, 1)), png_bytes((2, 2, 2))],
                           "seed": [2**40 + 1, None]})
        out = pipeline.images_from_files(df, tmp_path)
        assert str(out["seed"].dtype) == "Int64"
        assert out["seed"].iloc[0] == 2**40 + 1 and pd.isna(out["seed"].iloc[1])
        assert "seed" not in out.columns[len(tables.IMAGES_COLUMNS):]  # not duplicated as an extra column
        assert list(out.columns) == tables.IMAGES_COLUMNS

    def test_refuses_to_overwrite_an_earlier_run(self, tmp_path):
        df = pd.DataFrame({"prompt": ["p"], "image": [png_bytes((1, 2, 3))]})
        pipeline.images_from_files(df, tmp_path)
        with pytest.raises(FileExistsError, match="images.csv"):
            pipeline.images_from_files(df, tmp_path)
        pipeline.images_from_files(df.assign(prompt="q"), tmp_path, overwrite=True)
        assert io.read_table(tmp_path, "images")["prompt"].tolist() == ["q"]

    def test_refuses_a_generate_and_detect_run(self, tmp_path):
        run(tmp_path)  # images.csv, detections.csv, manifest.json
        (tmp_path / "images.csv").unlink()
        (tmp_path / "manifest.json").unlink()
        df = pd.DataFrame({"prompt": ["p"], "image": [png_bytes((1, 2, 3))]})
        with pytest.raises(FileExistsError, match="detections.csv"):
            pipeline.images_from_files(df, tmp_path)

    def test_overwrite_deletes_the_earlier_run_only(self, tmp_path):
        old = pd.DataFrame({"prompt": ["p", "p"], "image": [png_bytes((1, 2, 3)), png_bytes((4, 5, 6))]})
        first = pipeline.images_from_files(old, tmp_path)
        (tmp_path / "detections.csv").write_text("x")
        (tmp_path / "images" / "mine.png").write_text("mine")
        (tmp_path / "notes.txt").write_text("mine")
        new = pd.DataFrame({"prompt": ["q", "q"], "image": [png_bytes((4, 5, 6)), png_bytes((7, 8, 9))]})
        second = pipeline.images_from_files(new, tmp_path, overwrite=True)
        assert not (tmp_path / "detections.csv").exists()
        kept = {Path(p).name for p in second["image_path"]} | {"mine.png"}
        assert {p.name for p in (tmp_path / "images").iterdir()} == kept
        assert first["image_path"].iloc[0] not in second["image_path"].tolist()  # (1, 2, 3) is gone
        assert (tmp_path / "notes.txt").read_text() == "mine"

    def test_overwrite_refuses_to_delete_its_own_inputs(self, tmp_path):
        first = pipeline.images_from_files(pd.DataFrame({"prompt": ["p"], "image": [png_bytes((1, 2, 3))]}), tmp_path)
        reimport = pd.DataFrame({"prompt": ["q"], "image": [str(tmp_path / first["image_path"].iloc[0])]})
        with pytest.raises(ValueError, match="overwrite=True would delete"):
            pipeline.images_from_files(reimport, tmp_path, overwrite=True)
        assert io.read_table(tmp_path, "images")["prompt"].tolist() == ["p"]  # untouched
        pipeline.images_from_files(reimport, tmp_path / "elsewhere")  # another folder is fine

    def test_sd_checker_flagged_column_is_carried(self, tmp_path):
        df = pd.DataFrame({"prompt": ["p"] * 3, "image": [png_bytes((i, i, i)) for i in (1, 2, 3)],
                           "sd_checker_flagged": pd.array([True, False, None], dtype="boolean")})
        out = pipeline.images_from_files(df, tmp_path)
        assert list(out.columns) == tables.IMAGES_COLUMNS  # not duplicated as an extra column
        assert str(out["sd_checker_flagged"].dtype) == "boolean"
        assert out["sd_checker_flagged"].tolist() == [True, False, pd.NA]
        assert io.read_table(tmp_path, "images")["sd_checker_flagged"].tolist() == [True, False, pd.NA]

    def test_ids_are_content_hashes(self, tmp_path):
        df = pd.DataFrame({"prompt": ["p"], "image": [png_bytes((1, 2, 3))]})
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            a = pipeline.images_from_files(df, tmp_path / "a")
            b = pipeline.images_from_files(df.assign(prompt="other"), tmp_path / "b")
        assert a["image_id"].tolist() == b["image_id"].tolist()

    def test_bad_input(self, tmp_path):
        with pytest.raises(ValueError, match="no column"):
            pipeline.images_from_files(pd.DataFrame({"prompt": ["p"]}), tmp_path)
        with pytest.raises(ValueError, match="no prompt"):
            pipeline.images_from_files(pd.DataFrame({"prompt": [None], "image": [png_bytes((0, 0, 0))]}), tmp_path)
        with pytest.raises(TypeError, match="path, bytes or a PIL image"):
            pipeline.images_from_files(pd.DataFrame({"prompt": ["p"], "image": [3]}), tmp_path)


class TestSDXLLightningConfig:
    """Config checks that don't load the pipeline."""

    @pytest.fixture(autouse=True)
    def _needs_torch(self):
        pytest.importorskip("torch")

    def test_config_split(self):
        from concept_to_concept.models.sdxl_lightning import SDXLLightningGenerator

        g = SDXLLightningGenerator(device="cpu", batch_size=4, cpu_offload=False)
        config = g.config()
        assert config["num_inference_steps"] == 4 and config["guidance_scale"] == 0.0
        assert config["scheduler"] == {"class": "EulerDiscreteScheduler", "timestep_spacing": "trailing"}
        assert config["unet_filename"] == "sdxl_lightning_4step_unet.safetensors"
        assert (config["height"], config["width"]) == (1024, 1024)
        assert config["generator_device"] == "cpu" and config["dtype"] == "float32"
        assert not {"device", "batch_size", "cpu_offload"} & set(config)
        assert g.runtime_config() == {"device": "cpu", "batch_size": 4, "cpu_offload": False}

    def test_generator_device_is_fingerprinted_but_execution_device_is_not(self):
        from concept_to_concept.ids import fingerprint
        from concept_to_concept.models.sdxl_lightning import SDXLLightningGenerator

        def fp(**kwargs):
            g = SDXLLightningGenerator(dtype="float16", **kwargs)
            return fingerprint(g.name, g.config())

        assert fp(device="cuda:0") == fp(device="cuda:1")
        assert fp(device="cuda", generator_device="cpu") != fp(device="cuda")


class FakeDiffusersPipeline:
    """Stands in for a diffusers pipeline class: records loading and calls, makes 8x4 images."""

    loaded = []

    def __init__(self):
        self.calls = []

    @classmethod
    def from_pretrained(cls, model_id, **kwargs):
        FakeDiffusersPipeline.loaded.append((model_id, kwargs))
        return cls()

    def set_progress_bar_config(self, **kwargs):
        pass

    def to(self, device):
        return self

    def __call__(self, prompt, num_inference_steps, guidance_scale, height, width, generator, negative_prompt=None):
        seeds = [g.initial_seed() for g in generator]
        self.calls.append({"prompt": prompt, "steps": num_inference_steps, "guidance": guidance_scale,
                           "size": (height, width), "negative_prompt": negative_prompt, "seeds": seeds,
                           "generator_devices": [g.device.type for g in generator]})

        class Output:
            images = [Image.new("RGB", (8, 4), (s % 256, 0, 0)) for s in seeds]

        return Output()


class FakeNoNegativePipeline(FakeDiffusersPipeline):
    def __call__(self, prompt, num_inference_steps, guidance_scale, height, width, generator):
        return super().__call__(prompt, num_inference_steps, guidance_scale, height, width, generator)


class FakeCheckerPipeline(FakeDiffusersPipeline):
    """Like StableDiffusionPipeline, its constructor takes a safety checker."""

    def __init__(self, safety_checker=None, requires_safety_checker=True):
        super().__init__()


class FakeTrueCfgPipeline(FakeDiffusersPipeline):
    def __call__(self, prompt, num_inference_steps, guidance_scale, height, width, generator,
                 negative_prompt=None, true_cfg_scale=1.0):
        return super().__call__(prompt, num_inference_steps, guidance_scale, height, width, generator, negative_prompt)


class TestDiffusersGenerator:
    """DiffusersGenerator against fake pipelines. model_index.json is served from tmp_path."""

    FAKES = {cls.__name__: cls for cls in (FakeDiffusersPipeline, FakeNoNegativePipeline, FakeTrueCfgPipeline,
                                           FakeCheckerPipeline)}

    @pytest.fixture(autouse=True)
    def _hub(self, tmp_path, monkeypatch):
        pytest.importorskip("torch")
        pytest.importorskip("diffusers")
        import huggingface_hub
        from diffusers.pipelines import auto_pipeline

        self.downloads = []
        self.class_name = "FakeDiffusersPipeline"
        self.model_index = {}  # extra model_index.json entries, e.g. safety_checker
        monkeypatch.setattr(FakeDiffusersPipeline, "loaded", [])

        def fake_download(repo_id, filename, revision=None):
            self.downloads.append((repo_id, filename, revision))
            path = tmp_path / "model_index.json"
            path.write_text(json.dumps({"_class_name": self.class_name, **self.model_index}))
            return str(path)

        real_get_task_class = auto_pipeline._get_task_class

        def fake_get_task_class(mapping, name, *args, **kwargs):
            return self.FAKES[name] if name in self.FAKES else real_get_task_class(mapping, name, *args, **kwargs)

        monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_download)
        monkeypatch.setattr(auto_pipeline, "_get_task_class", fake_get_task_class)

    @staticmethod
    def make(**kwargs):
        from concept_to_concept.models.diffusers_generic import DiffusersGenerator

        settings = dict(num_inference_steps=50, guidance_scale=7.5, height=64, width=32, device="cpu")
        return DiffusersGenerator("org/model", **{**settings, **kwargs})

    def test_satisfies_interface(self):
        assert isinstance(self.make(), Generator)

    def test_settings_are_keyword_only(self):
        from concept_to_concept.models.diffusers_generic import DiffusersGenerator

        with pytest.raises(TypeError):
            DiffusersGenerator("org/model", "main", 50, 7.5, 64, 32)

    def test_config_split(self):
        g = self.make(revision="abc", variant="fp16", batch_size=4)
        assert g.config() == {
            "model_id": "org/model", "revision": "abc", "variant": "fp16", "dtype": "float32",
            "num_inference_steps": 50, "guidance_scale": 7.5, "height": 64, "width": 32,
            "negative_prompt": None, "generator_device": "cpu", "pipeline_class": "FakeDiffusersPipeline",
        }
        assert g.runtime_config() == {"device": "cpu", "batch_size": 4, "cpu_offload": False}
        assert self.downloads == [("org/model", "model_index.json", "abc")]

    def test_pipeline_class_resolved_once(self):
        g = self.make()
        g.config()
        g.config()
        g.generate("a cat", [1])
        assert len(self.downloads) == 1

    def test_sdxl_maps_to_sdxl_pipeline(self):
        self.class_name = "StableDiffusionXLPipeline"
        assert self.make().config()["pipeline_class"] == "StableDiffusionXLPipeline"

    def test_negative_prompt_none_and_empty_fingerprint_differently(self):
        from concept_to_concept.ids import fingerprint

        generators = [self.make(), self.make(negative_prompt=""), self.make(negative_prompt="wheelchair, wheel")]
        assert len({fingerprint(g.name, g.config()) for g in generators}) == 3

    def test_generator_device_is_fingerprinted_but_execution_device_is_not(self):
        from concept_to_concept.ids import fingerprint

        def fp(**kwargs):
            g = self.make(dtype="float16", **kwargs)
            return fingerprint(g.name, g.config())

        assert fp(device="cuda:0") == fp(device="cuda:1") == fp(device="cuda", batch_size=8, cpu_offload=True)
        assert fp(device="cuda", generator_device="cpu") != fp(device="cuda")

    def test_negative_prompt_needs_guidance(self):
        for negative in ("", "wheelchair"):
            with pytest.raises(ValueError, match="guidance_scale > 1"):
                self.make(guidance_scale=1.0, negative_prompt=negative)
        assert self.downloads == []  # raised in __init__, before any lookup
        self.make(guidance_scale=0.0)  # fine without a negative prompt

    @pytest.mark.parametrize("class_name, match", [("FakeNoNegativePipeline", "takes no negative_prompt"),
                                                   ("FakeTrueCfgPipeline", "true_cfg_scale")])
    def test_negative_prompt_unsupported_by_pipeline(self, class_name, match):
        self.class_name = class_name
        g = self.make(negative_prompt="wheelchair")
        with pytest.raises(ValueError, match=match):
            g.config()
        with pytest.raises(ValueError, match=match):
            g.generate("a cat", [1])
        assert FakeDiffusersPipeline.loaded == []  # raised before the weights load
        assert len(self.make().generate("a cat", [1])) == 1  # fine without a negative prompt

    def test_offline_without_cached_model_index(self, monkeypatch):
        import huggingface_hub
        from huggingface_hub.errors import LocalEntryNotFoundError

        def offline(*args, **kwargs):
            raise LocalEntryNotFoundError("no connection")

        monkeypatch.setattr(huggingface_hub, "hf_hub_download", offline)
        with pytest.raises(OSError, match="offline.*not in the HF cache"):
            self.make().config()

    def test_missing_diffusers_helper_names_the_version(self, monkeypatch):
        import diffusers
        from diffusers.pipelines import auto_pipeline

        monkeypatch.delattr(auto_pipeline, "_get_task_class")
        with pytest.raises(ImportError, match=f"diffusers {re.escape(diffusers.__version__)}"):
            self.make().config()

    def test_generate_seeds_batches_and_loads(self):
        import torch

        g = self.make(revision="abc", variant="fp16", batch_size=2, negative_prompt="wheel")
        images = g.generate("a cat", [3, 1, 2])
        assert [image.getpixel((0, 0))[0] for image in images] == [3, 1, 2]
        assert FakeDiffusersPipeline.loaded == [
            ("org/model", {"revision": "abc", "variant": "fp16", "torch_dtype": torch.float32})
        ]
        calls = g._pipe.calls
        assert [c["seeds"] for c in calls] == [[3, 1], [2]]
        assert [c["prompt"] for c in calls] == [["a cat"] * 2, ["a cat"]]
        assert [c["negative_prompt"] for c in calls] == [["wheel"] * 2, ["wheel"]]
        assert [c["generator_devices"] for c in calls] == [["cpu"] * 2, ["cpu"]]
        assert calls[0]["steps"] == 50 and calls[0]["guidance"] == 7.5 and calls[0]["size"] == (64, 32)

    def test_load_shows_float32_warning_once(self):
        from concept_to_concept.models import _diffusers

        logger = logging.getLogger(_diffusers.FLOAT32_LOGGER)

        def installed():
            return [f for f in logger.filters if isinstance(f, _diffusers._Float32WarningOnce)]

        before = installed()
        for f in before:
            logger.removeFilter(f)
        try:
            self.make().generate("a cat", [1])
            assert len(installed()) == 1
        finally:
            for f in installed():
                logger.removeFilter(f)
            for f in before:
                logger.addFilter(f)

    def test_no_negative_prompt_argument_when_none(self):
        self.class_name = "FakeNoNegativePipeline"
        g = self.make()
        g.generate("a cat", [1])
        assert g._pipe.calls[0]["negative_prompt"] is None

    @pytest.mark.parametrize("entry", [None, [None, None]])
    def test_no_safety_checker_shipped(self, entry):
        if entry is not None:
            self.model_index = {"safety_checker": entry}
        assert self.make().safety_checker_source() is None

    def test_ships_an_sd_safety_checker(self):
        self.class_name = "FakeCheckerPipeline"
        self.model_index = {"safety_checker": ["stable_diffusion", "StableDiffusionSafetyChecker"]}
        g = self.make(revision="abc")
        assert g.safety_checker_source() == {
            "model_id": "org/model", "revision": "abc", "subfolder": "safety_checker", "variant": None}
        assert self.make(variant="fp16").safety_checker_source()["variant"] == "fp16"
        g.generate("a cat", [1])
        # Loaded without its own checker, so the pipeline can't black out images before detection.
        kwargs = FakeDiffusersPipeline.loaded[-1][1]
        assert kwargs["safety_checker"] is None and kwargs["requires_safety_checker"] is False

    def test_other_checker_class_not_supported(self):
        self.model_index = {"safety_checker": ["deepfloyd_if", "IFSafetyChecker"]}
        with pytest.raises(NotImplementedError, match="IFSafetyChecker"):
            self.make().safety_checker_source()

    def test_no_checker_kwargs_for_pipelines_without_one(self):
        self.make().generate("a cat", [1])
        assert "safety_checker" not in FakeDiffusersPipeline.loaded[-1][1]

    def test_to_moves_the_loaded_pipeline_only(self):
        g = self.make()
        g.to("cpu")  # not loaded yet: nothing to move
        assert g._pipe is None and FakeDiffusersPipeline.loaded == []

    def test_through_generate_and_detect(self, tmp_path):
        out, _ = pipeline.generate_and_detect(self.make(negative_prompt=""), FakeDetector(), ["a cat", "a dog"], 2, 7,
                                              tmp_path / "run")
        tables.validate_images(out)
        assert len(out) == 4 and out["image_id"].is_unique
        generator = io.read_manifest(tmp_path / "run")["generator"]
        assert generator["name"] == "diffusers"
        assert generator["config"]["pipeline_class"] == "FakeDiffusersPipeline"
        assert generator["config"]["negative_prompt"] == ""
