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
