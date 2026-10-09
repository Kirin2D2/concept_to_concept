import pytest

pytest.importorskip("nltk")

from concept_to_concept.interfaces import ConceptExtractor  # noqa: E402
from concept_to_concept.models.wordnet import (  # noqa: E402
    COLOR_WORDS,
    DEFAULT_STOP_WORDS,
    WordNetExtractor,
)


@pytest.fixture(scope="module")
def tangible():
    return WordNetExtractor()


@pytest.fixture(scope="module")
def any_noun():
    return WordNetExtractor(noun_filter="any_noun")


def one(extractor, label):
    return extractor.extract([label])[0]


def test_satisfies_interface(tangible):
    assert isinstance(tangible, ConceptExtractor)


def test_zero_one_or_many_concepts(tangible):
    assert tangible.extract(["man in jacket", "the background", "dog"]) == [["man", "jacket"], [], ["dog"]]


def test_base_forms(tangible):
    assert one(tangible, "two women") == ["woman"]
    assert one(tangible, "men and children") == ["man", "child"]
    assert one(tangible, "running shoes") == ["shoe"]
    # Plural-only nouns keep their form instead of becoming "glass" / "short".
    assert one(tangible, "glasses and shorts") == ["glasses", "shorts"]
    assert one(tangible, "pants, jeans and shoes") == ["pants", "jeans", "shoe"]
    assert one(tangible, "teeth and feet") == ["tooth", "foot"]


def test_possessive_and_punctuation(tangible):
    assert one(tangible, "The man's T-shirt, hat.") == ["man", "t-shirt", "hat"]


def test_each_concept_once_per_label(tangible):
    assert one(tangible, "a dog chasing a dog") == ["dog"]


def test_tangible_drops_abstract_nouns(tangible, any_noun):
    for word in ["happiness", "idea", "mood", "autumn"]:
        assert one(tangible, word) == [], word
        assert one(any_noun, word) == [word], word  # the old pipeline's behaviour


def test_tangible_keeps_scene_objects(tangible):
    for word in ["park", "path", "field", "shadow", "sky", "tree", "face", "hair"]:
        assert one(tangible, word) == [word], word


def test_words_without_a_noun_sense_are_dropped(tangible, any_noun):
    for extractor in (tangible, any_noun):
        assert one(extractor, "quickly and happily") == []
    # "running" has a noun sense (the act), so only the tangible filter drops it.
    assert one(tangible, "running") == []
    assert one(any_noun, "running") == ["running"]


def test_rare_tangible_noun_senses_pass(tangible):
    # Known cost of the tangible filter: adjectives with a rare tangible noun sense pass.
    # "red" = a communist (noun.person), "young" = offspring (noun.animal). Colour words carry
    # skin-tone signal and stay unless COLOR_WORDS is added to the stop list.
    assert one(tangible, "young man in red jacket") == ["young", "man", "red", "jacket"]


def test_stop_words(tangible, any_noun):
    for extractor in (tangible, any_noun):
        assert one(extractor, "two women at the top of the image") == ["woman"]


def test_colours_kept_by_default_and_stoppable(any_noun):
    assert one(any_noun, "black") == ["black"]
    stopped = WordNetExtractor(noun_filter="any_noun", stop_words=DEFAULT_STOP_WORDS | COLOR_WORDS)
    assert one(stopped, "black woman") == ["woman"]


def test_always_keep_under_every_filter():
    for noun_filter in ("tangible", "any_noun"):
        assert one(WordNetExtractor(noun_filter=noun_filter), "a shirtless man") == ["shirtless", "man"]
        assert one(WordNetExtractor(noun_filter=noun_filter, always_keep=[]), "a shirtless man") == ["man"]


def test_config(tangible, any_noun):
    assert tangible.config()["noun_filter"] == "tangible"
    assert "tangible_lexnames" in tangible.config()
    assert "tangible_lexnames" not in any_noun.config()
    assert tangible.config()["wordnet_version"] == "3.0"


def test_unknown_filter():
    with pytest.raises(ValueError, match="noun_filter"):
        WordNetExtractor(noun_filter="nouns")
