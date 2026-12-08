"""The entity grounding gate: refuse questions naming things the corpus never mentions."""

import pytest

from backend.grounding import names_in, unknown_names, vocabulary


def test_names_are_found_mid_sentence():
    assert names_in("Who trained Luke Skywalker?") == ["Luke", "Skywalker"]


def test_the_question_word_is_not_a_name():
    assert "Who" not in names_in("Who is Yoda?")


def test_alphanumeric_droid_names_count_even_lowercase_or_first():
    assert names_in("What is IG-88?") == ["IG-88"]
    assert names_in("r2-d2 was where?") == ["r2-d2"]


def test_possessive_is_stripped():
    assert names_in("What was Vader's ship?") == ["Vader"]


def test_vocabulary_includes_halves_of_hyphenated_names():
    vocab = vocabulary("Obi-Wan Kenobi met C-3PO.")
    assert {"obi-wan", "obi", "wan", "c-3po", "c", "3po"} <= vocab


def test_plurals_match_either_way():
    known = vocabulary("The Jedi fought many Sith. A Wookiee roared.")
    assert unknown_names("Tell me about the Wookiees", known) == []
    assert unknown_names("Who was the first Siths lord?", known) == []


@pytest.mark.parametrize(
    "question",
    [
        "Who is Darth Vader?",
        "What happened at the Battle of Endor?",
        "Who built C-3PO?",
        "What is a Force dyad?",
        "What were the Y-wing's roles?",
    ],
)
def test_known_names_pass(question, vocab):
    assert unknown_names(question, vocab) == []


@pytest.mark.parametrize(
    "question, missing",
    [
        ("What species is Bossk?", "Bossk"),
        ("What is Jyn Erso's role?", "Jyn"),
        ("Who is the droid L3-37?", "L3-37"),
    ],
)
def test_unknown_names_are_caught(question, missing, vocab):
    assert missing in unknown_names(question, vocab)
