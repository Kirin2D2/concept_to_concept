import logging
import shutil
import subprocess
import warnings
from datetime import datetime, timedelta, timezone
from io import BytesIO

import pandas as pd
import pytest
from PIL import Image

from concept_to_concept import io, pipeline, tables
from concept_to_concept.ids import derive_seed
from concept_to_concept.interfaces import Generator


class FakeGenerator:
    """Makes 8x4 images whose colour encodes the seed, so content differs per seed."""

    name = "fake-generator"

    def __init__(self, version=1, device="cpu"):
        self.version = version
        self.device = device
        self.calls = []

    def config(self):
        return {"version": self.version}

    def runtime_config(self):
        return {"device": self.device}

    def generate(self, prompt, seeds):
        self.calls.append((prompt, list(seeds)))
        return [Image.new("RGB", (8, 4), (s % 256, (s >> 8) % 256, (s >> 16) % 256)) for s in seeds]


def test_fake_satisfies_interface():
    assert isinstance(FakeGenerator(), Generator)


class TestGenerate:
    def test_images_table_and_files(self, tmp_path):
        out = pipeline.generate(FakeGenerator(), ["a cat", "a dog"], n_per_prompt=3, base_seed=7, out_dir=tmp_path)
        tables.validate_images(out)
        assert len(out) == 6 and out["image_id"].is_unique
        assert out["prompt"].tolist() == ["a cat"] * 3 + ["a dog"] * 3
        assert out["seed"].tolist() == [derive_seed(7, p, k) for p in ["a cat", "a dog"] for k in range(3)]
        assert (out["width"] == 8).all() and (out["height"] == 4).all()
        for path in out["image_path"]:
            assert path.startswith("images/") and (tmp_path / path).is_file()
        pd.testing.assert_frame_equal(io.read_table(tmp_path, "images"), out, check_dtype=False)

    def test_ids_stable_under_reordering_and_additions(self, tmp_path):
        first = pipeline.generate(FakeGenerator(), ["a cat", "a dog"], 2, 7, tmp_path / "one")
        second = pipeline.generate(FakeGenerator(), ["a bird", "a dog", "a cat"], 2, 7, tmp_path / "two")
        assert set(first["image_id"]) <= set(second["image_id"])
        assert set(first["seed"]) <= set(second["seed"])

    def test_ids_depend_on_generator_config_not_runtime(self, tmp_path):
        base = pipeline.generate(FakeGenerator(), ["a cat"], 2, 7, tmp_path / "a")
        other_device = pipeline.generate(FakeGenerator(device="cuda"), ["a cat"], 2, 7, tmp_path / "b")
        other_config = pipeline.generate(FakeGenerator(version=2), ["a cat"], 2, 7, tmp_path / "c")
        assert base["image_id"].tolist() == other_device["image_id"].tolist()
        assert set(base["image_id"]).isdisjoint(other_config["image_id"])

    def test_duplicate_prompts_dropped_with_warning(self, tmp_path):
        generator = FakeGenerator()
        with pytest.warns(UserWarning, match="1 duplicate prompts"):
            out = pipeline.generate(generator, ["a cat", "a dog", "a cat"], 2, 7, tmp_path)
        assert [p for p, _ in generator.calls] == ["a cat", "a dog"]
        assert len(out) == 4

    def test_bad_arguments(self, tmp_path):
        with pytest.raises(TypeError, match="single string"):
            pipeline.generate(FakeGenerator(), "a cat", 2, 7, tmp_path)
        with pytest.raises(ValueError, match="n_per_prompt"):
            pipeline.generate(FakeGenerator(), ["a cat"], 0, 7, tmp_path)

    def test_refuses_to_overwrite_an_earlier_run(self, tmp_path):
        first = pipeline.generate(FakeGenerator(), ["a cat"], 1, 7, tmp_path)
        with pytest.raises(FileExistsError, match="overwrite=True"):
            pipeline.generate(FakeGenerator(), ["a dog"], 1, 7, tmp_path)
        assert io.read_table(tmp_path, "images")["image_id"].tolist() == first["image_id"].tolist()
        second = pipeline.generate(FakeGenerator(), ["a dog"], 1, 7, tmp_path, overwrite=True)
        assert io.read_table(tmp_path, "images")["image_id"].tolist() == second["image_id"].tolist()
        assert io.read_manifest(tmp_path)["prompts"] == ["a dog"]

    def test_manifest_alone_also_blocks(self, tmp_path):
        io.write_manifest({"source": "files"}, tmp_path)
        with pytest.raises(FileExistsError, match="manifest.json"):
            pipeline.generate(FakeGenerator(), ["a cat"], 1, 7, tmp_path)

    def test_manifest(self, tmp_path):
        pipeline.generate(FakeGenerator(), ["a cat", "a dog"], 2, 7, tmp_path)
        manifest = io.read_manifest(tmp_path)
        assert manifest["source"] == "generated"
        assert manifest["base_seed"] == 7 and manifest["n_per_prompt"] == 2
        assert manifest["prompts"] == ["a cat", "a dog"]
        assert manifest["generator"]["name"] == "fake-generator"
        assert manifest["generator"]["config"] == {"version": 1}
        assert manifest["generator"]["runtime_config"] == {"device": "cpu"}
        assert "fake-generator" in manifest["generator"]["fingerprint"]
        assert {"python", "concept_to_concept", "pandas", "numpy"} <= set(manifest["versions"])
        assert "created_at" in manifest

    def test_progress_is_logged_per_prompt(self, tmp_path, caplog):
        # Quiet by default: the package adds no handler and sets no level.
        package_logger = logging.getLogger("concept_to_concept")
        assert not package_logger.handlers and package_logger.level == logging.NOTSET
        caplog.set_level(logging.INFO, logger="concept_to_concept")
        pipeline.generate(FakeGenerator(), ["a cat", "a dog", "a bird"], 2, 7, tmp_path)
        records = [r for r in caplog.records if r.name == "concept_to_concept"]
        assert [r.getMessage() for r in records] == [
            "generate: prompt 1/3 done, 2/6 images",
            "generate: prompt 2/3 done, 4/6 images",
            "generate: prompt 3/3 done, 6/6 images",
        ]
        assert all(r.levelno == logging.INFO for r in records)

    def test_record_stage(self, tmp_path):
        pipeline.generate(FakeGenerator(), ["a cat"], 1, 7, tmp_path)

        class Stage:
            name = "fake-detector"

            def config(self):
                return {"task": "x"}

            def runtime_config(self):
                return {"batch_size": 4}

        manifest = pipeline.record_stage(tmp_path, "detector", Stage())
        assert io.read_manifest(tmp_path) == manifest
        assert manifest["detector"]["config"] == {"task": "x"}
        assert manifest["detector"]["runtime_config"] == {"batch_size": 4}
        assert manifest["generator"]["name"] == "fake-generator"  # earlier stages kept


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
        pipeline.generate(FakeGenerator(), ["a cat"], 1, 7, tmp_path)
        manifest = pipeline.record_stage(tmp_path, "detector", Stage())
        commit = git(package_dir, "rev-parse", "HEAD")
        dirty = bool(git(package_dir, "status", "--porcelain", "--untracked-files=no"))
        for record in (manifest, manifest["generator"], manifest["detector"]):
            assert record["git_commit"] == commit and record["git_dirty"] is dirty

    def test_recorded_at_per_stage(self, tmp_path):
        before = datetime.now(timezone.utc).replace(microsecond=0)
        pipeline.generate(FakeGenerator(), ["a cat"], 1, 7, tmp_path)
        generated = io.read_manifest(tmp_path)
        assert generated["generator"]["recorded_at"] == generated["created_at"]
        manifest = pipeline.record_stage(tmp_path, "detector", Stage())
        detector_at = datetime.fromisoformat(manifest["detector"]["recorded_at"])
        assert detector_at.utcoffset() == timedelta(0) and detector_at.microsecond == 0
        assert before <= detector_at <= datetime.now(timezone.utc)
        assert manifest["generator"]["recorded_at"] == generated["created_at"]  # earlier stage untouched

    def test_not_part_of_the_fingerprint(self, tmp_path):
        pipeline.generate(FakeGenerator(), ["a cat"], 1, 7, tmp_path)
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
        pipeline.generate(FakeGenerator(), ["a cat"], 1, 7, tmp_path / "run")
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

    def test_refuses_to_overwrite_an_earlier_run(self, tmp_path):
        df = pd.DataFrame({"prompt": ["p"], "image": [png_bytes((1, 2, 3))]})
        pipeline.images_from_files(df, tmp_path)
        with pytest.raises(FileExistsError, match="images.csv"):
            pipeline.images_from_files(df, tmp_path)
        pipeline.images_from_files(df.assign(prompt="q"), tmp_path, overwrite=True)
        assert io.read_table(tmp_path, "images")["prompt"].tolist() == ["q"]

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
