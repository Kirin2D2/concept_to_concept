import logging

import pandas as pd
import pytest
from PIL import Image

from concept_to_concept import pipeline, tables
from concept_to_concept.interfaces import ConceptExtractor, Detector, RawDetection


class FakeDetector:
    """Returns fixed labels per image, keyed by image width."""

    name = "fake-detector"

    def __init__(self, labels_by_width):
        self.labels_by_width = labels_by_width
        self.calls = 0

    def config(self):
        return {"version": 1}

    def runtime_config(self):
        return {}

    def detect(self, images):
        self.calls += 1
        return [
            [RawDetection(label, 0, 0, 5, 5) for label in self.labels_by_width[image.width]]
            for image in images
        ]


class FakeExtractor:
    name = "fake-extractor"

    def __init__(self):
        self.seen = []

    def config(self):
        return {}

    def runtime_config(self):
        return {}

    def extract(self, raw_labels):
        self.seen.append(list(raw_labels))
        return [[w for w in label.lower().split() if w not in {"the", "in", "red"}] for label in raw_labels]


@pytest.fixture
def image_dir(tmp_path):
    for name, width in [("a.png", 10), ("b.png", 20), ("c.png", 30)]:
        Image.new("RGB", (width, 10)).save(tmp_path / name)
    return tmp_path


@pytest.fixture
def image_table():
    return pd.DataFrame(
        {
            "image_id": ["ia", "ib", "ic"],
            "image_path": ["a.png", "b.png", "c.png"],
            "prompt": ["p", "p", "q"],
            "width": [10, 20, 30],
            "height": 10,
            "seed": pd.array([1, 2, 3], dtype="Int64"),
        }
    )


def test_fakes_satisfy_interfaces():
    assert isinstance(FakeDetector({}), Detector)
    assert isinstance(FakeExtractor(), ConceptExtractor)


def test_detect(image_dir, image_table):
    detector = FakeDetector({10: ["man in red jacket", "the background"], 20: [], 30: ["dog", "dog"]})
    out = pipeline.detect(detector, image_table, image_root=image_dir, chunk_size=2)
    tables.validate_detections(out)
    assert list(out.columns) == tables.DETECTIONS_COLUMNS
    assert out["image_id"].tolist() == ["ia", "ia", "ic", "ic"]
    assert out["raw_label"].tolist() == ["man in red jacket", "the background", "dog", "dog"]
    assert out["detector"].unique().tolist() == ["fake-detector"]
    assert out["score"].isna().all()
    assert detector.calls == 2  # chunks of 2 images


def test_detect_logs_progress_per_chunk(image_dir, image_table, caplog):
    caplog.set_level(logging.INFO, logger="concept_to_concept")
    pipeline.detect(FakeDetector({10: [], 20: [], 30: []}), image_table, image_root=image_dir, chunk_size=2)
    messages = [r.getMessage() for r in caplog.records if r.name == "concept_to_concept"]
    assert messages == ["detect: 2/3 images", "detect: 3/3 images"]


def test_detection_ids_are_deterministic(image_dir, image_table):
    detector = FakeDetector({10: ["a"], 20: ["b"], 30: ["c"]})
    first = pipeline.detect(detector, image_table, image_root=image_dir)
    shuffled = pipeline.detect(detector, image_table.iloc[::-1], image_root=image_dir)
    assert set(first["detection_id"]) == set(shuffled["detection_id"])
    other = FakeDetector({10: ["a"], 20: ["b"], 30: ["c"]})
    other.config = lambda: {"version": 2}
    assert set(pipeline.detect(other, image_table, image_root=image_dir)["detection_id"]).isdisjoint(first["detection_id"])


def test_detect_rejects_wrong_result_count(image_dir, image_table):
    detector = FakeDetector({10: [], 20: [], 30: []})
    detector.detect = lambda images: [[]]
    with pytest.raises(ValueError, match="results for"):
        pipeline.detect(detector, image_table, image_root=image_dir)


def test_extract_zero_one_or_many_concepts(image_dir, image_table):
    detections = pipeline.detect(
        FakeDetector({10: ["man in red jacket", "the"], 20: [], 30: ["Dog dog"]}), image_table, image_root=image_dir
    )
    extractor = FakeExtractor()
    out = pipeline.extract(extractor, detections)
    tables.validate_concepts(out)
    assert list(out.columns) == tables.CONCEPTS_COLUMNS
    assert out["concept"].tolist() == ["man", "jacket", "dog"]  # "the" yields nothing; "dog dog" once
    man, jacket = out.iloc[0], out.iloc[1]
    assert man["detection_id"] == jacket["detection_id"]
    assert (man[tables.BOX_COLUMNS] == jacket[tables.BOX_COLUMNS]).all()
    assert extractor.seen == [["man in red jacket", "the", "Dog dog"]]  # each label once


def test_extract_no_detections():
    empty = pd.DataFrame(columns=tables.DETECTIONS_COLUMNS)
    out = pipeline.extract(FakeExtractor(), empty)
    assert out.empty and list(out.columns) == tables.CONCEPTS_COLUMNS


class FakeCaptioningDetector(FakeDetector):
    def detect_with_captions(self, images):
        return [f"an image {image.width} px wide" for image in images], self.detect(images)


def test_detect_return_captions(image_dir, image_table):
    detector = FakeCaptioningDetector({10: ["a"], 20: [], 30: ["c"]})
    detections, captions = pipeline.detect(detector, image_table, image_root=image_dir, return_captions=True)
    assert list(captions.columns) == tables.CAPTIONS_COLUMNS
    assert captions["image_id"].tolist() == ["ia", "ib", "ic"]  # every image, even without detections
    assert captions["caption"].tolist() == ["an image 10 px wide", "an image 20 px wide", "an image 30 px wide"]
    assert detections["raw_label"].tolist() == ["a", "c"]


def test_return_captions_needs_a_captioning_detector(image_dir, image_table):
    with pytest.raises(TypeError, match="captions"):
        pipeline.detect(FakeDetector({}), image_table, image_root=image_dir, return_captions=True)


def test_detect_refuses_images_without_a_file(image_dir, image_table):
    table = image_table.assign(image_path=["a.png", None, None])
    with pytest.raises(ValueError, match="2 images have no image_path"):
        pipeline.detect(FakeDetector({10: []}), table, image_root=image_dir)


def test_detect_boxes_are_float(image_dir, image_table):
    out = pipeline.detect(FakeDetector({10: ["a"], 20: [], 30: []}), image_table, image_root=image_dir)
    assert all(out[c].dtype == float for c in ["x1", "y1", "x2", "y2", "score"])
