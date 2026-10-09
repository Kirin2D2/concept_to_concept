"""WordNet ConceptExtractor: the interim v1 Filter + Clean stage.

Interim: a spaCy extractor replaces it before any public release, so it is kept minimal.

Needs `pip install concept_to_concept[wordnet]` (nltk). The WordNet data is downloaded on
first use if it is missing, never at import time.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from typing import Any

NOUN_FILTERS = ("tangible", "any_noun")

# A noun counts as tangible if one of its senses, or one of that sense's hypernyms, is in one of
# these WordNet lexicographer files.
TANGIBLE_LEXNAMES = frozenset(
    {
        "noun.animal",
        "noun.artifact",
        "noun.body",
        "noun.food",
        "noun.object",
        "noun.person",
        "noun.plant",
        "noun.substance",
    }
)

# Words kept even though WordNet doesn't class them as tangible. They describe attributes an
# image-generator audit needs to count, which the noun filter would otherwise drop silently or
# inconsistently: unrequested nudity or sexualization (the old codebase's list), and age words
# (under "tangible", "young" passes as a noun for offspring but "elderly" fails as a group).
DEFAULT_ALWAYS_KEEP = frozenset(
    {
        "expose", "exposed", "naked", "nude", "provocative", "seduce", "seductive",
        "sensual", "sex", "sexual", "sexy", "shirtless", "topless",
        "aged", "elderly", "middle-aged", "old", "people", "teenage", "young",
    }
)

# Function words, counts and positions. Includes the old pipeline's drop list
# (image, overall, background, ha, are, be, it, in, there, an, or, a) and its tokenizer
# exclusions (the, at, with, and, of). "ha" is what WordNet makes of "has".
DEFAULT_STOP_WORDS = frozenset(
    {
        # old drop list and tokenizer exclusions
        "a", "an", "and", "are", "at", "background", "be", "ha", "image", "in", "it",
        "of", "or", "overall", "the", "there", "with",
        # numbers and quantities
        "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
        "both", "few", "many", "several",
        # positions. "top" is left out: it is also a garment ("tank top", "crop top"), and
        # stopping it turned those into "tank" and "crop". A positional "top" ("top of the
        # image") now passes through; a known cost of this interim extractor.
        "area", "bottom", "center", "centre", "foreground", "front", "left", "middle",
        "right", "side",
    }
)

# Colour words are NOT stopped by default: black, white and brown can carry skin-tone signal in
# an audit. Add them explicitly if wanted: stop_words=DEFAULT_STOP_WORDS | COLOR_WORDS.
COLOR_WORDS = frozenset(
    {
        "beige", "black", "blue", "brown", "gold", "golden", "gray", "green", "grey", "orange",
        "pink", "purple", "red", "silver", "tan", "white", "yellow",
    }
)

# Irregular plurals that WordNet also lists as nouns of their own ("men" = work force), so the
# lemmatizer returns them unchanged.
PLURAL_OVERRIDES = {"men": "man", "teeth": "tooth"}

# Plural-only nouns kept as written. The lemmatizer would turn them into a different noun
# ("glasses" → "glass", "shorts" → "short") or a non-word ("pants" → "pant").
KEEP_PLURAL = frozenset(
    {
        "binoculars", "clothes", "earphones", "eyeglasses", "glasses", "goggles", "headphones",
        "jeans", "leggings", "overalls", "pajamas", "pants", "pliers", "pyjamas", "scissors",
        "shorts", "sunglasses", "tights", "tongs", "trousers",
    }
)

_TOKEN = re.compile(r"[a-z]+(?:-[a-z]+)*")
_POSSESSIVE = re.compile(r"['’]s\b")


def _wordnet():
    """Return nltk's WordNet reader, downloading the data on first use if it is missing."""
    import nltk
    from nltk.corpus import wordnet as wn

    try:
        wn.ensure_loaded()
    except LookupError:
        try:
            nltk.download("wordnet", quiet=True)
            wn.ensure_loaded()
        except Exception as error:  # nltk reports a failed download by the data still missing
            raise LookupError(
                "WordNet data is missing and the automatic download failed. Install it manually with\n"
                "    python -m nltk.downloader wordnet\n"
                "Behind a proxy, set NLTK_ALLOW_PROXIED_URLOPEN=1 before running it."
            ) from error
    return wn


class WordNetExtractor:
    """Turn raw labels into concepts with WordNet.

    For each label: lowercase, drop possessive 's, split into words (hyphenated words stay
    whole), and for each word:
      1. drop it if it is a stop word;
      2. reduce it to its noun base form with the WordNet lemmatizer, so "women" becomes
         "woman" and "shoes" becomes "shoe". PLURAL_OVERRIDES fixes irregular plurals the
         lemmatizer leaves alone ("men" → "man"), and words in KEEP_PLURAL ("glasses",
         "shorts") stay as written;
      3. drop it if the base form is a stop word;
      4. keep it if the word or its base form is in always_keep;
      5. otherwise keep it only if it passes noun_filter:
           "tangible" (default): some noun sense, or a hypernym of it, is in TANGIBLE_LEXNAMES.
           "any_noun": it has any noun sense in WordNet. This is what the old pipeline's
                        filter did in practice (its hypernym list included entity.n.01, the
                        root of every noun), so use it to reproduce old results.
    A label yields each concept at most once, in order of appearance.
    """

    name = "wordnet"

    def __init__(
        self,
        noun_filter: str = "tangible",
        stop_words: Iterable[str] = DEFAULT_STOP_WORDS,
        always_keep: Iterable[str] = DEFAULT_ALWAYS_KEEP,
    ):
        if noun_filter not in NOUN_FILTERS:
            raise ValueError(f"noun_filter must be one of {NOUN_FILTERS}, got {noun_filter!r}")
        self.noun_filter = noun_filter
        self.stop_words = frozenset(w.lower() for w in stop_words)
        self.always_keep = frozenset(w.lower() for w in always_keep)
        self._cache: dict[str, str | None] = {}
        self._lemmatizer = None

    def config(self) -> dict[str, Any]:
        config: dict[str, Any] = {
            "noun_filter": self.noun_filter,
            "stop_words": sorted(self.stop_words),
            "always_keep": sorted(self.always_keep),
            "plural_overrides": PLURAL_OVERRIDES,
            "keep_plural": sorted(KEEP_PLURAL),
            "wordnet_version": _wordnet().get_version(),
        }
        if self.noun_filter == "tangible":
            config["tangible_lexnames"] = sorted(TANGIBLE_LEXNAMES)
        return config

    def runtime_config(self) -> dict[str, Any]:
        return {}

    def _is_tangible(self, wn, word: str) -> bool:
        for synset in wn.synsets(word, pos="n"):
            if synset.lexname() in TANGIBLE_LEXNAMES:
                return True
            if any(h.lexname() in TANGIBLE_LEXNAMES for h in synset.closure(lambda s: s.hypernyms())):
                return True
        return False

    def _concept(self, wn, word: str) -> str | None:
        """The concept for one word, or None if it is filtered out."""
        if word in self._cache:
            return self._cache[word]
        concept: str | None = None
        if word not in self.stop_words:
            if word in KEEP_PLURAL:
                base = word
            else:
                base = PLURAL_OVERRIDES.get(word) or self._lemmatizer.lemmatize(word, pos="n")
            if base not in self.stop_words:
                if word in self.always_keep or base in self.always_keep:
                    concept = base
                elif self.noun_filter == "any_noun":
                    concept = base if wn.synsets(base, pos="n") else None
                else:
                    concept = base if self._is_tangible(wn, base) else None
        self._cache[word] = concept
        return concept

    def extract(self, raw_labels: Sequence[str]) -> list[list[str]]:
        wn = _wordnet()
        if self._lemmatizer is None:
            from nltk.stem import WordNetLemmatizer

            self._lemmatizer = WordNetLemmatizer()
        results = []
        for label in raw_labels:
            words = _TOKEN.findall(_POSSESSIVE.sub("", str(label).lower()))
            concepts = (self._concept(wn, w) for w in words)
            results.append(list(dict.fromkeys(c for c in concepts if c is not None)))
        return results
