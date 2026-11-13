import pandas as pd
import pytest

from concept_to_concept import metrics


def as_dict(df, key, value):
    return dict(zip(df[key], df[value]))


class TestConceptFrequency:
    def test_images_denominator(self, concepts, images):
        out = metrics.concept_frequency(concepts, images)
        assert list(out.columns) == ["concept", "count", "frequency"]
        assert list(out["concept"]) == ["man", "dog", "tree"]
        assert as_dict(out, "concept", "count") == {"man": 3, "dog": 2, "tree": 1}
        assert as_dict(out, "concept", "frequency") == pytest.approx({"man": 0.6, "dog": 0.4, "tree": 0.2})

    def test_image_concept_pairs_denominator(self, concepts, images):
        out = metrics.concept_frequency(concepts, images, denominator="image_concept_pairs")
        assert as_dict(out, "concept", "frequency") == pytest.approx({"man": 3 / 6, "dog": 2 / 6, "tree": 1 / 6})
        assert out["frequency"].sum() == pytest.approx(1.0)

    def test_duplicate_boxes_count_once(self, concepts, images):
        # i1 has two "man" boxes but counts as one image.
        out = metrics.concept_frequency(concepts, images, prompts=["a"])
        assert as_dict(out, "concept", "count") == {"man": 2, "dog": 1}
        assert as_dict(out, "concept", "frequency") == pytest.approx({"man": 1.0, "dog": 0.5})

    def test_prompts_must_not_be_a_string(self, concepts, images):
        for fn in (metrics.concept_frequency, metrics.concept_frequency_by_prompt, metrics.cooccurrence_matrix):
            with pytest.raises(TypeError, match="single string"):
                fn(concepts, images, prompts="a")
        with pytest.raises(TypeError):
            metrics.cooccurs_with(concepts, images, "man", prompts="a")
        with pytest.raises(TypeError):
            metrics.concept_examples(concepts, images, "man", prompts="a")
        with pytest.raises(TypeError, match="single string"):
            metrics.concept_stability(concepts, images, prompts="a")

    @pytest.mark.parametrize("denominator, expected", [
        ("images", {"man": 3 / 5, "dog": 2 / 5}),
        ("image_concept_pairs", {"man": 3 / 6, "dog": 2 / 6}),  # tree still in the denominator
    ])
    def test_min_count_only_hides_rows(self, concepts, images, denominator, expected):
        out = metrics.concept_frequency(concepts, images, denominator=denominator, min_count=2)
        assert as_dict(out, "concept", "frequency") == pytest.approx(expected)

    def test_min_count_and_top_k(self, concepts, images):
        assert list(metrics.concept_frequency(concepts, images, min_count=2)["concept"]) == ["man", "dog"]
        assert list(metrics.concept_frequency(concepts, images, top_k=1)["concept"]) == ["man"]

    def test_bad_denominator(self, concepts, images):
        with pytest.raises(ValueError, match="denominator"):
            metrics.concept_frequency(concepts, images, denominator="detections")

    def test_zero_detection_images_lower_frequency(self, concepts, images):
        # i4 and i5 have no concepts but still count in M.
        with_empty = metrics.concept_frequency(concepts, images)
        without_empty = metrics.concept_frequency(concepts, images[images["image_id"].isin(["i1", "i2", "i3"])])
        assert as_dict(with_empty, "concept", "frequency")["man"] == pytest.approx(3 / 5)
        assert as_dict(without_empty, "concept", "frequency")["man"] == pytest.approx(3 / 3)

    def test_prompts_match_exactly(self, concepts, images):
        images = pd.concat([images, pd.DataFrame([{"image_id": "i6", "image_path": "images/i6.png",
                                                   "prompt": "a woman", "width": 100, "height": 100}])])
        concepts = pd.concat([concepts, pd.DataFrame([{"image_id": "i6", "detection_id": "d7", "concept": "woman",
                                                       "x1": 0, "y1": 0, "x2": 1, "y2": 1, "score": None}])])
        # "a" and "man" are substrings of "a woman" but must not match it.
        assert "woman" not in set(metrics.concept_frequency(concepts, images, prompts=["a"])["concept"])
        assert metrics.concept_frequency(concepts, images, prompts=["man"]).empty
        out = metrics.concept_frequency(concepts, images, prompts=["a woman"])
        assert as_dict(out, "concept", "frequency") == {"woman": 1.0}

    def test_concepts_outside_images_warn(self, concepts, images):
        stray = pd.DataFrame([{"image_id": "zz", "detection_id": "dz", "concept": "cat",
                               "x1": 0, "y1": 0, "x2": 1, "y2": 1, "score": None}])
        with pytest.warns(UserWarning, match="1 concept rows"):
            out = metrics.concept_frequency(pd.concat([concepts, stray]), images)
        assert "cat" not in set(out["concept"])
        with pytest.raises(ValueError, match="1 concept rows"):
            metrics.concept_frequency(pd.concat([concepts, stray]), images, strict=True)

    def test_prompt_restriction_does_not_warn(self, concepts, images, recwarn):
        metrics.concept_frequency(concepts, images, prompts=["a"])
        assert not recwarn.list


class TestConceptFrequencyByPrompt:
    def test_images_denominator(self, concepts, images):
        out = metrics.concept_frequency_by_prompt(concepts, images)
        assert list(out.columns) == ["prompt", "concept", "count", "n_images", "frequency"]
        got = {(r.prompt, r.concept): (r.count, r.n_images, r.frequency)
               for r in out.itertuples() if not pd.isna(r.concept)}
        assert got == {
            ("a", "man"): (2, 2, 1.0),
            ("a", "dog"): (1, 2, 0.5),
            ("b", "dog"): (1, 2, 0.5),
            ("b", "man"): (1, 2, 0.5),
            ("b", "tree"): (1, 2, 0.5),
        }
        assert list(out["prompt"]) == ["a", "a", "b", "b", "b", "c"]

    @pytest.mark.parametrize("denominator", ["images", "image_concept_pairs"])
    def test_prompt_without_concepts_gets_na_row(self, concepts, images, denominator):
        out = metrics.concept_frequency_by_prompt(concepts, images, denominator=denominator)
        row = out[out["prompt"] == "c"]
        assert len(row) == 1
        assert pd.isna(row["concept"].iloc[0])
        assert row[["count", "n_images", "frequency"]].iloc[0].tolist() == [0, 1, 0.0]

    def test_image_concept_pairs_denominator(self, concepts, images):
        out = metrics.concept_frequency_by_prompt(concepts, images, denominator="image_concept_pairs")
        b = out[out["prompt"] == "b"]
        assert b["frequency"].tolist() == pytest.approx([1 / 3] * 3)

    def test_top_k_per_prompt(self, concepts, images):
        out = metrics.concept_frequency_by_prompt(concepts, images, top_k=1)
        assert out.groupby("prompt").size().to_dict() == {"a": 1, "b": 1, "c": 1}

    def test_min_count_only_hides_rows_image_concept_pairs(self, concepts, images):
        # Prompt b: dog, tree, man, 1 image each. min_count=2 hides tree, but tree stays
        # in b's denominator, so dog and man keep 1/3 rather than becoming 1/2.
        out = metrics.concept_frequency_by_prompt(concepts, images, denominator="image_concept_pairs", min_count=2)
        b = out[out["prompt"] == "b"]
        assert as_dict(b, "concept", "frequency") == pytest.approx({"dog": 1 / 3, "man": 1 / 3})

    def test_min_count_uses_counts_across_all_images(self, concepts, images):
        # n(dog) = 2 overall (i1, i3), though only 1 within each prompt.
        out = metrics.concept_frequency_by_prompt(concepts, images, min_count=2)
        assert set(out.loc[out["prompt"] == "b", "concept"]) == {"dog", "man"}

    def test_prompt_emptied_by_min_count_gets_no_rows(self, concepts, images):
        # Restricted to b and c, every concept has n(c) = 1 < 2, so b disappears.
        # c had no concepts to begin with, so it keeps its placeholder.
        out = metrics.concept_frequency_by_prompt(concepts, images, min_count=2, prompts=["b", "c"])
        assert list(out["prompt"]) == ["c"]
        assert pd.isna(out["concept"].iloc[0])

    def test_no_concepts_at_all(self, concepts, images):
        out = metrics.concept_frequency_by_prompt(concepts.iloc[0:0], images)
        assert list(out["prompt"]) == ["a", "b", "c"]
        assert out["count"].tolist() == [0, 0, 0]


class TestCooccurrence:
    def test_matrix(self, concepts, images):
        m = metrics.cooccurrence_matrix(concepts, images)
        assert list(m.index) == ["man", "dog", "tree"]
        assert list(m.columns) == ["man", "dog", "tree"]
        assert m.loc["man", "dog"] == pytest.approx(0.4)
        assert m.loc["man", "tree"] == pytest.approx(0.2)
        assert m.loc["dog", "tree"] == pytest.approx(0.2)
        assert (m.to_numpy() == m.to_numpy().T).all()

    def test_diagonal_is_marginal(self, concepts, images):
        m = metrics.cooccurrence_matrix(concepts, images)
        freq = metrics.concept_frequency(concepts, images)
        for c, p in zip(freq["concept"], freq["frequency"]):
            assert m.loc[c, c] == pytest.approx(p)

    def test_min_count_and_top_k(self, concepts, images):
        assert list(metrics.cooccurrence_matrix(concepts, images, min_count=2).index) == ["man", "dog"]
        assert list(metrics.cooccurrence_matrix(concepts, images, top_k=1).index) == ["man"]

    def test_empty_concepts_give_empty_matrix(self, concepts, images):
        m = metrics.cooccurrence_matrix(concepts.iloc[0:0], images)
        assert m.shape == (0, 0)
        m = metrics.cooccurrence_matrix(concepts, images, min_count=99)
        assert m.shape == (0, 0)

    def test_conditional(self, concepts, images):
        m = metrics.cooccurrence_matrix(concepts, images, measure="conditional")
        assert list(m.index) == ["man", "dog", "tree"]
        assert m.loc["man", "dog"] == pytest.approx(1.0)  # P(man | dog) = 2 / 2
        assert m.loc["dog", "man"] == pytest.approx(2 / 3)  # P(dog | man) = 2 / 3
        assert m.loc["man", "tree"] == pytest.approx(1.0)
        assert m.loc["tree", "man"] == pytest.approx(1 / 3)
        assert (m.to_numpy().diagonal() == 1.0).all()

    def test_lift(self, concepts, images):
        m = metrics.cooccurrence_matrix(concepts, images, measure="lift")
        assert list(m.index) == ["man", "dog", "tree"]
        assert m.loc["man", "dog"] == pytest.approx(5 / 3)
        assert m.loc["man", "tree"] == pytest.approx(5 / 3)
        assert m.loc["dog", "tree"] == pytest.approx(5 / 2)
        assert m.to_numpy() == pytest.approx(m.to_numpy().T)
        assert m.to_numpy().diagonal().tolist() == pytest.approx([5 / 3, 5 / 2, 5 / 1])  # M / n(c)

    def test_measures_ignore_min_count_and_top_k(self, concepts, images):
        # n(tree) and M are counted before tree is hidden, so values don't change.
        for measure in metrics.MEASURES:
            full = metrics.cooccurrence_matrix(concepts, images, measure=measure)
            for kwargs in ({"min_count": 2}, {"top_k": 2}):
                part = metrics.cooccurrence_matrix(concepts, images, measure=measure, **kwargs)
                pd.testing.assert_frame_equal(part, full.loc[["man", "dog"], ["man", "dog"]])

    @pytest.mark.parametrize("measure", metrics.MEASURES)
    def test_cooccurs_with_matches_matrix_column(self, concepts, images, measure):
        m = metrics.cooccurrence_matrix(concepts, images, measure=measure)
        for x in ("man", "dog", "tree"):
            s = metrics.cooccurs_with(concepts, images, x, measure=measure)
            assert s.name == "cooccurrence"
            assert x not in s.index
            assert len(s) == int((m[x].drop(x) > 0).sum())
            for c, v in s.items():
                assert m.loc[c, x] == pytest.approx(v)

    @pytest.mark.parametrize("measure, expected", [
        ("joint", {"dog": 0.4, "tree": 0.2}),
        ("conditional", {"dog": 2 / 3, "tree": 1 / 3}),
        ("lift", {"dog": 5 / 3, "tree": 5 / 3}),
    ])
    def test_cooccurs_with_values(self, concepts, images, measure, expected):
        s = metrics.cooccurs_with(concepts, images, "man", measure=measure)
        assert s.to_dict() == pytest.approx(expected)
        assert list(s.index) == ["dog", "tree"]  # lift ties broken by concept name

    def test_cooccurs_with_lift_reorders(self, concepts, images):
        # With dog: man has n(man, dog) = 2 but lift 5/3; tree has 1 but lift 5/2.
        assert list(metrics.cooccurs_with(concepts, images, "dog")) == pytest.approx([0.4, 0.2])
        assert list(metrics.cooccurs_with(concepts, images, "dog").index) == ["man", "tree"]
        assert list(metrics.cooccurs_with(concepts, images, "dog", measure="lift").index) == ["tree", "man"]

    def test_unknown_measure(self, concepts, images):
        with pytest.raises(ValueError, match="measure"):
            metrics.cooccurrence_matrix(concepts, images, measure="support")
        with pytest.raises(ValueError, match="measure"):
            metrics.cooccurs_with(concepts, images, "man", measure="support")

    def test_cooccurs_with_unknown_concept(self, concepts, images):
        with pytest.raises(ValueError):
            metrics.cooccurs_with(concepts, images, "cat")
        with pytest.raises(ValueError):
            metrics.cooccurs_with(concepts, images, "tree", prompts=["a"])

    def test_cooccurs_with_exact_match(self, concepts, images):
        with pytest.raises(ValueError):
            metrics.cooccurs_with(concepts, images, "ma")


class TestConceptExamples:
    def test_largest_box_when_scores_null(self, concepts, images):
        out = metrics.concept_examples(concepts, images, "man", prompts=["a"])
        assert list(out.columns) == ["image_id", "prompt", "image_path", "x1", "y1", "x2", "y2"]
        i1 = out[out["image_id"] == "i1"]
        assert len(i1) == 1 and i1["x2"].iloc[0] == 50

    def test_highest_score_wins(self, concepts, images):
        scored = concepts.copy()
        scored.loc[scored["detection_id"] == "d1", "score"] = 0.9
        scored.loc[scored["detection_id"] == "d2", "score"] = 0.1
        out = metrics.concept_examples(scored, images, "man", prompts=["a"])
        assert out.loc[out["image_id"] == "i1", "x2"].iloc[0] == 10

    def test_all_boxes(self, concepts, images):
        out = metrics.concept_examples(concepts, images, "man", one_per_image=False)
        assert len(out) == 4
        assert set(out["image_id"]) == {"i1", "i2", "i3"}

    def test_sampling_is_seeded_and_order_independent(self, concepts, images):
        a = metrics.concept_examples(concepts, images, "man", n=2, seed=7)
        b = metrics.concept_examples(concepts.sample(frac=1, random_state=1), images, "man", n=2, seed=7)
        pd.testing.assert_frame_equal(a, b)
        assert len(a) == 2 and a["image_id"].is_unique

    def test_unknown_concept(self, concepts, images):
        with pytest.raises(ValueError):
            metrics.concept_examples(concepts, images, "cat")


class TestConceptStability:
    # P(c | t) for prompts a, b, c (K = 2, 2, 1): man 1, 1/2, 0; dog 1/2, 1/2, 0; tree 0, 1/2, 0.
    def test_values_and_order(self, concepts, images):
        out = metrics.concept_stability(concepts, images)
        assert list(out.columns) == ["concept", "p", "sigma", "cv"]
        assert list(out["concept"]) == ["dog", "man", "tree"]
        assert as_dict(out, "concept", "cv") == pytest.approx({"dog": 2 ** 0.5 / 2, "man": 0.8165, "tree": 2 ** 0.5}, abs=1e-4)
        man = out[out["concept"] == "man"].iloc[0]
        assert man["p"] == pytest.approx(0.5)  # mean over prompts, not the pooled n(man) / M = 0.6
        assert man["sigma"] == pytest.approx((1 / 6) ** 0.5)  # ddof = 0
        assert man["cv"] == pytest.approx((1 / 6) ** 0.5 / 0.5)

    def test_tau(self, concepts, images):
        # p: man 1/2, dog 1/3, tree 1/6.
        assert list(metrics.concept_stability(concepts, images, tau=0.2)["concept"]) == ["dog", "man"]
        assert list(metrics.concept_stability(concepts, images, tau=1 / 3 + 1e-9)["concept"]) == ["man"]
        for tau in (-0.1, float("nan")):
            with pytest.raises(ValueError, match="tau"):
                metrics.concept_stability(concepts, images, tau=tau)

    def test_min_count_only_hides_rows(self, concepts, images):
        full = metrics.concept_stability(concepts, images)
        out = metrics.concept_stability(concepts, images, min_count=2)
        pd.testing.assert_frame_equal(out, full[full["concept"] != "tree"].reset_index(drop=True))

    def test_prompts_restriction(self, concepts, images):
        # N = 2: man 1, 1/2; dog 1/2, 1/2; tree 0, 1/2. "zzz" has no images and does not count.
        for prompts in (["a", "b"], ["a", "b", "zzz"]):
            out = metrics.concept_stability(concepts, images, prompts=prompts)
            assert list(out["concept"]) == ["dog", "man", "tree"]
            assert as_dict(out, "concept", "p") == pytest.approx({"dog": 0.5, "man": 0.75, "tree": 0.25})
            assert as_dict(out, "concept", "cv") == pytest.approx({"dog": 0.0, "man": 1 / 3, "tree": 1.0})

    def test_needs_two_prompts(self, concepts, images):
        with pytest.raises(ValueError, match="2 prompts"):
            metrics.concept_stability(concepts, images, prompts=["a"])
        with pytest.raises(ValueError, match="2 prompts"):
            metrics.concept_stability(concepts, images, prompts=["a", "zzz"])

    def test_no_concepts_gives_empty_frame(self, concepts, images):
        for out in (metrics.concept_stability(concepts.iloc[0:0], images),
                    metrics.concept_stability(concepts, images, tau=0.9),
                    metrics.concept_stability(concepts, images, min_count=99)):
            assert out.empty
            assert list(out.columns) == ["concept", "p", "sigma", "cv"]

    @pytest.mark.parametrize("dtype", [None, object])
    def test_empty_frame_keeps_dtypes(self, concepts, images, dtype):
        concepts = concepts.astype({"concept": dtype}) if dtype else concepts
        full = metrics.concept_stability(concepts, images)
        empty = metrics.concept_stability(concepts.iloc[0:0], images)
        pd.testing.assert_series_equal(empty.dtypes, full.dtypes)

    def test_single_prompt_ties_sort_by_name(self):
        # 6 prompts × 100 images. "a" is in 1 image of p0, "b" in 29: both have cv = sqrt(5),
        # but the two floats differ in the last bits, with b's smaller.
        images = pd.DataFrame({"image_id": [f"i{t}_{k}" for t in range(6) for k in range(100)],
                               "prompt": [f"p{t}" for t in range(6) for k in range(100)]})
        rows = [("i0_0", "a")] + [(f"i0_{k}", "b") for k in range(29)]
        concepts = pd.DataFrame(rows, columns=["image_id", "concept"]).assign(detection_id="d")
        out = metrics.concept_stability(concepts, images)
        assert list(out["concept"]) == ["a", "b"]
        cv = as_dict(out, "concept", "cv")
        assert cv["a"] != cv["b"]  # cv itself is not rounded
        assert cv["a"] == pytest.approx(5 ** 0.5) and cv["b"] == pytest.approx(5 ** 0.5)


class TestConceptExamplesUnsaved:
    """v0.3: images with no image_path (not saved, or flagged) are never sampled."""

    def test_samples_only_saved_images(self, concepts, images):
        images = images.assign(image_path=images["image_path"].where(images["image_id"] != "i1"))
        out = metrics.concept_examples(concepts, images, "man", n=10)
        assert set(out["image_id"]) == {"i2", "i3"}  # man is in i1, i2, i3; i1 isn't saved
        assert out["image_path"].notna().all()

    def test_concept_only_in_unsaved_images(self, concepts, images):
        images = images.assign(image_path=images["image_path"].where(~images["image_id"].isin(["i1", "i3"])))
        with pytest.raises(ValueError, match="appears only in images that were not saved"):
            metrics.concept_examples(concepts, images, "dog")
        with pytest.raises(ValueError, match="does not appear"):
            metrics.concept_examples(concepts, images, "cat")
