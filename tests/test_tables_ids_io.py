import pandas as pd
import pytest

from concept_to_concept import ids, io, tables


class TestValidation:
    def test_valid(self, images, concepts):
        tables.validate_images(images)
        tables.validate_concepts(concepts)

    def test_missing_column(self, images):
        with pytest.raises(ValueError, match="missing columns"):
            tables.validate_images(images.drop(columns="width"))

    def test_extra_columns_allowed(self, images):
        tables.validate_images(images.assign(axis_age="young"))

    def test_concepts_key_is_detection_and_concept(self, concepts):
        # d5 already yields two concepts; a repeated (d5, dog) is the only invalid case.
        with pytest.raises(ValueError, match="duplicate key"):
            tables.validate_concepts(pd.concat([concepts, concepts.iloc[[4]]]))


class TestIds:
    def test_fingerprint_ignores_key_order(self):
        assert ids.fingerprint("g", {"a": 1, "b": 2}) == ids.fingerprint("g", {"b": 2, "a": 1})

    def test_seed_is_stable_and_in_range(self):
        s = ids.derive_seed(42, "a cat", 0)
        assert s == ids.derive_seed(42, "a cat", 0)
        assert 0 <= s < 2**32
        assert len({ids.derive_seed(42, "a cat", k) for k in range(100)}) == 100
        assert s != ids.derive_seed(43, "a cat", 0)

    def test_image_id_depends_on_generator(self):
        g1 = ids.fingerprint("sdxl", {"steps": 4})
        g2 = ids.fingerprint("sdxl", {"steps": 8})
        assert ids.generated_image_id(g1, "a cat", 1) != ids.generated_image_id(g2, "a cat", 1)
        assert len(ids.generated_image_id(g1, "a cat", 1)) == 16

    def test_file_image_id(self):
        assert ids.file_image_id(b"abc") == ids.file_image_id(b"abc") != ids.file_image_id(b"abd")


class TestIo:
    def test_round_trip_keeps_hex_ids_as_strings(self, tmp_path, images):
        images = images.assign(image_id=["1234e567", "00000001", "abc", "1e5", "nan"])
        io.write_table(images, tmp_path, "images")
        back = io.read_table(tmp_path, "images")
        assert back["image_id"].tolist() == ["1234e567", "00000001", "abc", "1e5", "nan"]
        assert str(back["seed"].dtype) == "Int64"
        assert pd.isna(back["seed"].iloc[4])

    def test_na_like_labels_stay_strings(self, tmp_path, concepts):
        concepts = concepts.assign(concept=["nan", "NA", "null", "man", "dog", "tree", "None"])
        io.write_table(concepts, tmp_path, "concepts")
        back = io.read_table(tmp_path, "concepts")
        assert back["concept"].tolist() == concepts["concept"].tolist()
        assert back["score"].isna().all()

    def test_unknown_table(self, tmp_path):
        with pytest.raises(ValueError):
            io.read_table(tmp_path, "boxes")

    def test_manifest_round_trip(self, tmp_path):
        manifest = {"base_seed": 0, "generator": {"name": "g", "config": {"steps": 4}}}
        io.write_manifest(manifest, tmp_path)
        assert io.read_manifest(tmp_path) == manifest
