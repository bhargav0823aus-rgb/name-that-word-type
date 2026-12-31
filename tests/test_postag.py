import math
from itertools import product

import pytest

from postag.model import END, START, MostCommonTag, Tagger, shape

SENTENCES = [[("the", "DET"), ("dog", "NOUN"), ("runs", "VERB")], [("a", "DET"), ("cat", "NOUN"), ("sleeps", "VERB")],
             [("the", "DET"), ("run", "NOUN"), ("ended", "VERB")], [("they", "PRON"), ("run", "VERB")], [("they", "PRON"), ("walked", "VERB")],
             [("dogs", "NOUN"), ("run", "VERB")], [("they", "PRON"), ("chased", "VERB"), ("the", "DET"), ("dog", "NOUN")]]


@pytest.fixture
def tagger():
    return Tagger().fit(SENTENCES)


def test_viterbi_finds_the_best_of_all_possible_taggings(tagger):
    for words in (["the", "run"], ["they", "run"], ["the", "cat", "jumped"], ["dogs", "run", "the", "run"]):
        def total(tags):
            path = [START, *tags, END]
            return (sum(tagger._log_follow[a][b] for a, b in zip(path, path[1:])) + sum(tagger.word_given_tag(w)[t] for w, t in zip(words, tags)))
        best = max(product(tagger.tags, repeat=len(words)), key=total)
        assert total(tagger.tag(words)) == pytest.approx(total(best))


def test_context_changes_the_answer(tagger):
    assert tagger.tag(["the", "run"])[1] == "NOUN"
    assert tagger.tag(["they", "run"])[1] == "VERB"
    assert MostCommonTag().fit(SENTENCES).tag(["the", "run"])[1] == "VERB"  # the baseline cannot tell


def test_probabilities_add_up_to_one(tagger):
    for a in tagger._log_follow:
        assert sum(math.exp(p) for p in tagger._log_follow[a].values()) == pytest.approx(1)
    assert sum(tagger.guess_unknown("zebra").values()) == pytest.approx(1)


def test_new_words_use_their_endings(tagger):
    p = tagger.guess_unknown("jumped")  # like "ended" and "walked"
    assert max(p, key=p.get) == "VERB"


def test_shape():
    assert [shape(w) for w in ("Paris", "x-ray", "42nd", "...", "word")] == ["capital", "hyphen", "digit", "symbol", "lower"]


def test_empty(tagger):
    assert tagger.tag([]) == []
