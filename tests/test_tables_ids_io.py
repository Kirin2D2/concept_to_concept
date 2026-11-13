import pandas as pd
import pytest

from concept_to_concept import ids, io, metrics, tables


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

    def test_encoding_is_unambiguous(self):
        # With "|"-joined strings these pairs would hash identically.
        assert ids.generated_image_id("g", "a|b", 1) != ids.generated_image_id("g|a", "b", 1)
        assert ids.detection_id("i|g", "x", 0) != ids.detection_id("i", "g|x", 0)
        assert ids.derive_seed(1, "2|3", 4) != ids.derive_seed(1, "2", 3)
        assert ids.fingerprint("a|{}", {}) != ids.fingerprint("a", {})

    def test_numpy_ints_accepted(self):
        import numpy as np
        assert ids.derive_seed(np.int64(42), "a cat", np.int64(0)) == ids.derive_seed(42, "a cat", 0)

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

    def test_all_digit_concepts_stay_strings(self, tmp_path, concepts, images):
        concepts = concepts.assign(concept=concepts["concept"].map({"man": "2", "dog": "3", "tree": "007"}))
        io.write_table(concepts, tmp_path, "concepts")
        io.write_table(images, tmp_path, "images")
        back_concepts = io.read_table(tmp_path, "concepts")
        back_images = io.read_table(tmp_path, "images")
        assert back_concepts["concept"].tolist() == concepts["concept"].tolist()
        out = metrics.concept_examples(back_concepts, back_images, "2", prompts=["a"])
        assert set(out["image_id"]) == {"i1", "i2"}
        assert metrics.cooccurs_with(back_concepts, back_images, "2").to_dict() == pytest.approx({"3": 0.4, "007": 0.2})

    def test_all_digit_prompts_stay_strings(self, tmp_path, concepts, images):
        images = images.assign(prompt=images["prompt"].map({"a": "1", "b": "2", "c": "03"}))
        io.write_table(images, tmp_path, "images")
        back = io.read_table(tmp_path, "images")
        assert back["prompt"].tolist() == images["prompt"].tolist()
        out = metrics.concept_frequency(concepts, back, prompts=["1"])
        assert dict(zip(out["concept"], out["count"])) == {"man": 2, "dog": 1}
        assert len(metrics.concept_frequency_by_prompt(concepts, back, prompts=["03"])) == 1

    def test_floats_round_trip_bit_for_bit(self, tmp_path, concepts):
        # Florence-2 box coordinates from the CS1 QA run. pandas' default CSV parser read the
        # first two back one unit in the last place off (…9921876, …44533).
        values = [1018.3680419921875, 112.12800598144531, 302.5920104980469, 0.1 + 0.2, 1e-300, 2.5]
        concepts = concepts.iloc[: len(values)].assign(x1=values, y1=values[::-1], score=values)
        io.write_table(concepts, tmp_path, "concepts")
        back = io.read_table(tmp_path, "concepts")
        for col in ["x1", "y1", "score"]:
            assert back[col].tolist() == concepts[col].tolist()

    def test_unknown_table(self, tmp_path):
        with pytest.raises(ValueError):
            io.read_table(tmp_path, "boxes")

    def test_manifest_round_trip(self, tmp_path):
        manifest = {"base_seed": 0, "generator": {"name": "g", "config": {"steps": 4}}}
        io.write_manifest(manifest, tmp_path)
        assert io.read_manifest(tmp_path) == manifest


class TestV03Io:
    def test_flag_column_round_trips_as_nullable_boolean(self, tmp_path, images):
        flagged = images.assign(sd_checker_flagged=pd.array([True, False, None, False, True], dtype="boolean"),
                                image_path=images["image_path"].where(images["image_id"] != "i1"))
        io.write_table(flagged, tmp_path, "images")
        read = io.read_table(tmp_path, "images")
        assert str(read["sd_checker_flagged"].dtype) == "boolean"
        assert read["sd_checker_flagged"].tolist() == [True, False, pd.NA, False, True]
        assert read["image_path"].isna().tolist() == [True, False, False, False, False]
        tables.validate_images(read)

    def test_v02_tables_without_the_flag_stay_valid(self, images):
        assert "sd_checker_flagged" not in images.columns
        tables.validate_images(images)

    def test_append_matches_a_single_write(self, tmp_path):
        df = pd.DataFrame({"detection_id": ["a", "b", "c"], "x1": [0.1 + 0.2, 1 / 3, 2.0],
                           "raw_label": ["x, y", '"q"', "nan"]})
        io.write_table(df, tmp_path / "one", "detections")
        io.write_table(df.iloc[:0], tmp_path / "two", "detections")
        io.append_table(df.iloc[:2], tmp_path / "two", "detections")
        io.append_table(df.iloc[2:], tmp_path / "two", "detections")
        assert (tmp_path / "one" / "detections.csv").read_bytes() == (tmp_path / "two" / "detections.csv").read_bytes()
        pd.testing.assert_frame_equal(io.read_table(tmp_path / "two", "detections"), df, check_dtype=False)

    def test_append_checks_columns(self, tmp_path):
        df = pd.DataFrame({"a": [1], "b": [2]})
        io.write_table(df, tmp_path, "detections")
        with pytest.raises(ValueError, match="don't match"):
            io.append_table(df[["b", "a"]], tmp_path, "detections")
