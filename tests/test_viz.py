import numpy as np
import pandas as pd
import pytest
from matplotlib.patches import Rectangle
from PIL import Image

from concept_to_concept import metrics, viz


@pytest.fixture
def run(tmp_path):
    """Three 40x20 images under tmp_path/images, with images and concepts tables."""
    (tmp_path / "images").mkdir()
    for k, color in enumerate([(255, 0, 0), (0, 255, 0), (0, 0, 255)]):
        array = np.zeros((20, 40, 3), dtype=np.uint8)
        array[:, :20] = color  # left half coloured, right half black
        Image.fromarray(array).save(tmp_path / "images" / f"i{k}.png")
    images = pd.DataFrame(
        {
            "image_id": ["i0", "i1", "i2"],
            "image_path": [f"images/i{k}.png" for k in range(3)],
            "prompt": ["a red thing", "a green thing", "a blue thing"],
            "width": 40,
            "height": 20,
            "seed": pd.array([1, 2, 3], dtype="Int64"),
        }
    )
    concepts = pd.DataFrame(
        [
            ("i0", "d0", "patch", 0.0, 0.0, 20.0, 20.0, None),
            ("i0", "d1", "patch", 22.5, 2.2, 30.1, 9.9, None),
            ("i1", "d2", "patch", 0.0, 0.0, 20.0, 20.0, None),
            ("i2", "d3", "patch", -5.0, -5.0, 60.0, 60.0, None),  # spills outside the image
        ],
        columns=["image_id", "detection_id", "concept", "x1", "y1", "x2", "y2", "score"],
    )
    concepts["score"] = concepts["score"].astype(float)
    return tmp_path, images, concepts


def shown(ax):
    return ax.get_images()[0].get_array()


def test_crop_one_tile_per_box(run):
    root, images, concepts = run
    examples = metrics.concept_examples(concepts, images, "patch", one_per_image=False)
    fig = viz.plot_concept(examples, image_root=root, ncols=2)
    tiles = [ax for ax in fig.axes if ax.get_images()]
    assert len(tiles) == 4 and len(fig.axes) == 4  # 2x2 grid, all used
    sizes = sorted(shown(ax).shape[:2] for ax in tiles)
    # i0/d1 is rounded outward to x 22..31, y 2..10; i2's box is clamped to the whole image.
    assert sizes == [(8, 9), (20, 20), (20, 20), (20, 40)]


def test_crop_shows_box_contents(run):
    root, images, concepts = run
    examples = metrics.concept_examples(concepts, images, "patch", prompts=["a green thing"])
    fig = viz.plot_concept(examples, image_root=root)
    pixels = shown(fig.axes[0])
    assert pixels.shape[:2] == (20, 20) and (pixels[..., 1] == 255).all()


def test_box_mode_one_tile_per_image_with_all_boxes(run):
    root, images, concepts = run
    examples = metrics.concept_examples(concepts, images, "patch", one_per_image=False)
    fig = viz.plot_concept(examples, mode="box", image_root=root)
    tiles = [ax for ax in fig.axes if ax.get_images()]
    assert len(tiles) == 3
    boxes_per_tile = sorted(sum(isinstance(p, Rectangle) for p in ax.patches) for ax in tiles)
    assert boxes_per_tile == [1, 1, 2]
    assert all(shown(ax).shape[:2] == (20, 40) for ax in tiles)


def test_prompts_as_captions(run):
    root, images, concepts = run
    examples = metrics.concept_examples(concepts, images, "patch")
    with_prompts = viz.plot_concept(examples, image_root=root)
    assert sorted(ax.get_title() for ax in with_prompts.axes) == ["a blue thing", "a green thing", "a red thing"]
    without = viz.plot_concept(examples, image_root=root, show_prompt=False, title="patch")
    assert all(ax.get_title() == "" for ax in without.axes)
    assert without.get_suptitle() == "patch"


def test_missing_box_shows_whole_image(run):
    root, images, concepts = run
    examples = metrics.concept_examples(concepts, images, "patch", prompts=["a red thing"])
    examples[["x1", "y1", "x2", "y2"]] = np.nan
    assert shown(viz.plot_concept(examples, image_root=root).axes[0]).shape[:2] == (20, 40)
    fig = viz.plot_concept(examples, mode="box", image_root=root)
    assert not fig.axes[0].patches


def test_absolute_paths_ignore_image_root(run):
    root, images, concepts = run
    examples = metrics.concept_examples(concepts, images.assign(image_path=[str(root / p) for p in images["image_path"]]), "patch")
    fig = viz.plot_concept(examples, image_root=root / "nowhere")
    assert len([ax for ax in fig.axes if ax.get_images()]) == 3


def test_figure_not_registered_with_pyplot(run):
    import matplotlib.pyplot as plt

    root, images, concepts = run
    before = plt.get_fignums()
    viz.plot_concept(metrics.concept_examples(concepts, images, "patch"), image_root=root)
    assert plt.get_fignums() == before


def test_bad_arguments(run):
    root, images, concepts = run
    examples = metrics.concept_examples(concepts, images, "patch")
    with pytest.raises(ValueError, match="mode"):
        viz.plot_concept(examples, mode="outline", image_root=root)
    with pytest.raises(ValueError, match="empty"):
        viz.plot_concept(examples.iloc[0:0], image_root=root)
    with pytest.raises(ValueError, match="ncols"):
        viz.plot_concept(examples, ncols=0, image_root=root)


# plot_top_concepts. The `concepts` and `images` fixtures come from conftest.py.


def bars(ax):
    """(label, height) of each bar, left to right."""
    labels = [t.get_text() for t in ax.get_xticklabels()]
    return list(zip(labels, [round(p.get_height(), 6) for p in ax.patches]))


def panels(fig):
    return [ax for ax in fig.axes if ax.axison]


def test_top_concepts_frequency(concepts, images):
    fig = viz.plot_top_concepts(metrics.concept_frequency(concepts, images))
    (ax,) = fig.axes
    assert bars(ax) == [("man", 0.6), ("dog", 0.4), ("tree", 0.2)]
    assert ax.get_ylabel() == "frequency" and ax.get_title() == ""


def test_top_concepts_keeps_given_order():
    # Neither ascending nor descending, so any re-sort would change it.
    df = pd.DataFrame({"concept": ["b", "c", "a", "d"], "frequency": [0.2, 0.9, 0.5, 0.1]})
    (ax,) = viz.plot_top_concepts(df).axes
    assert bars(ax) == [("b", 0.2), ("c", 0.9), ("a", 0.5), ("d", 0.1)]


def test_top_concepts_stability_ascending_fig12(concepts, images):
    s = metrics.concept_stability(concepts, images)
    (ax,) = viz.plot_top_concepts(s, value="cv").axes
    assert [name for name, _ in bars(ax)] == ["dog", "man", "tree"]  # cv ascending, as given
    assert [h for _, h in bars(ax)] == pytest.approx([2**0.5 / 2, (2 / 3) ** 0.5, 2**0.5], abs=1e-6)
    # The spec's Fig. 12 recipe: smallest and largest by cv, overlap dropped.
    recipe = pd.concat([s.head(2), s.tail(2)]).drop_duplicates("concept")
    (ax,) = viz.plot_top_concepts(recipe, value="cv", top_k=20).axes
    assert [name for name, _ in bars(ax)] == ["dog", "man", "tree"]
    assert ax.get_ylabel() == "cv"


def test_top_concepts_cooccurs_with(concepts, images):
    df = metrics.cooccurs_with(concepts, images, "man").reset_index()
    (ax,) = viz.plot_top_concepts(df, value="cooccurrence").axes
    assert bars(ax) == [("dog", 0.4), ("tree", 0.2)]
    lift = metrics.cooccurs_with(concepts, images, "man", measure="lift").reset_index()
    (ax,) = viz.plot_top_concepts(lift, value="cooccurrence").axes
    assert bars(ax) == [("dog", round(5 / 3, 6)), ("tree", round(5 / 3, 6))]


def test_top_concepts_by_prompt_fig13(concepts, images):
    df = metrics.concept_frequency_by_prompt(concepts, images)
    fig = viz.plot_top_concepts(df, by="prompt")
    a, b, c = panels(fig)
    assert [ax.get_title() for ax in (a, b, c)] == ["a", "b", "c"]
    assert bars(a) == [("man", 1.0), ("dog", 0.5)]
    assert bars(b) == [("dog", 0.5), ("man", 0.5), ("tree", 0.5)]
    # Prompt c only has the <NA> placeholder: kept, empty, with a note.
    assert bars(c) == [] and [t.get_text() for t in c.texts] == ["no concepts"]
    assert a.get_shared_y_axes().joined(a, c)


def test_top_concepts_panels_in_order_of_first_appearance(concepts, images):
    df = metrics.concept_frequency_by_prompt(concepts, images)
    df = pd.concat([df[df["prompt"] == "c"], df[df["prompt"] == "b"], df[df["prompt"] == "a"]])
    fig = viz.plot_top_concepts(df, by="prompt")
    assert [ax.get_title() for ax in panels(fig)] == ["c", "b", "a"]


def test_top_concepts_top_k_within_each_panel(concepts, images):
    df = metrics.concept_frequency_by_prompt(concepts, images)
    a, b, c = panels(viz.plot_top_concepts(df, by="prompt", top_k=1))
    assert bars(a) == [("man", 1.0)] and bars(b) == [("dog", 0.5)] and bars(c) == []
    (ax,) = viz.plot_top_concepts(metrics.concept_frequency(concepts, images), top_k=2).axes
    assert bars(ax) == [("man", 0.6), ("dog", 0.4)]


def test_top_concepts_only_na_rows_gives_empty_panel(concepts, images):
    df = metrics.concept_frequency_by_prompt(concepts, images, prompts=["c"])
    (ax,) = viz.plot_top_concepts(df).axes
    assert bars(ax) == [] and [t.get_text() for t in ax.texts] == ["no concepts"]


def test_top_concepts_grid_and_title(concepts, images):
    df = metrics.concept_frequency_by_prompt(concepts, images)
    fig = viz.plot_top_concepts(df, by="prompt", ncols=2, title="CS3")
    assert len(fig.axes) == 4 and len(panels(fig)) == 3  # 2x2 grid, last cell off
    assert [ax.get_ylabel() for ax in panels(fig)] == ["frequency", "", "frequency"]  # first column only
    assert fig.get_suptitle() == "CS3"


def test_top_concepts_not_registered_with_pyplot(concepts, images):
    import matplotlib.pyplot as plt

    before = plt.get_fignums()
    viz.plot_top_concepts(metrics.concept_frequency(concepts, images))
    assert plt.get_fignums() == before


def test_top_concepts_bad_arguments(concepts, images):
    df = metrics.concept_frequency(concepts, images)
    with pytest.raises(ValueError, match="cv"):
        viz.plot_top_concepts(df, value="cv")
    with pytest.raises(ValueError, match="name"):
        viz.plot_top_concepts(df, label="name")
    with pytest.raises(ValueError, match="prompt"):
        viz.plot_top_concepts(df, by="prompt")
    with pytest.raises(ValueError, match="empty"):
        viz.plot_top_concepts(df.iloc[0:0])
    with pytest.raises(ValueError, match="top_k"):
        viz.plot_top_concepts(df, top_k=0)
    with pytest.raises(ValueError, match="ncols"):
        viz.plot_top_concepts(df, ncols=0)


def test_top_concepts_repeated_label(concepts, images):
    by_prompt = metrics.concept_frequency_by_prompt(concepts, images)
    with pytest.raises(ValueError, match="repeated"):
        viz.plot_top_concepts(by_prompt)  # without by="prompt", man and dog appear twice
    # Checked over the whole panel, not only the first top_k rows.
    df = pd.DataFrame({"concept": ["a", "b", "a"], "frequency": [0.3, 0.2, 0.1]})
    with pytest.raises(ValueError, match="'a' is repeated"):
        viz.plot_top_concepts(df, top_k=2)


def test_plot_concept_refuses_unsaved_images(run):
    root, images, concepts = run
    examples = metrics.concept_examples(concepts, images, "patch").assign(image_path=None)
    with pytest.raises(ValueError, match="have no image_path"):
        viz.plot_concept(examples, image_root=root)
