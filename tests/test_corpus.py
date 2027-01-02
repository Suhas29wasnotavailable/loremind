"""Chunking and the BM25 tokenizer."""

import pytest

from backend.corpus import load_chunks, tokenize


@pytest.fixture
def lore(tmp_path):
    path = tmp_path / "lore.txt"
    path.write_text(
        "# =====\n# THE FORCE\n# =====\n"
        + "".join(f"force fact {i}\n" for i in range(1, 8))
        + "\n# YODA\n"
        + "Yoda trained Jedi for 800 years.\n",
        encoding="utf-8",
    )
    return path


def test_banners_become_section_labels_not_chunks(lore):
    chunks = load_chunks(lore, lines_per_chunk=6, stride=5)
    assert all("=====" not in c.text for c in chunks)
    assert {c.section for c in chunks} == {"THE FORCE", "YODA"}


def test_sliding_window_overlaps_within_a_section(lore):
    force = [c for c in load_chunks(lore, lines_per_chunk=6, stride=5) if c.section == "THE FORCE"]
    assert len(force) == 2
    assert "force fact 6" in force[0].text and "force fact 6" in force[1].text
    assert "force fact 7" in force[1].text


def test_chunks_never_cross_sections(lore):
    yoda = [c for c in load_chunks(lore, lines_per_chunk=6, stride=5) if c.section == "YODA"]
    assert [c.text for c in yoda] == ["[YODA] Yoda trained Jedi for 800 years."]


def test_chunking_is_deterministic_and_indexed(lore):
    first, second = load_chunks(lore, 6, 5), load_chunks(lore, 6, 5)
    assert first == second
    assert [c.index for c in first] == list(range(len(first)))
    assert first[0].payload == {"text": first[0].text, "section": "THE FORCE", "index": 0}


@pytest.mark.parametrize("lines_per_chunk,stride", [(6, 5), (3, 3), (2, 1), (2, 5), (3, 8)])
def test_every_fact_is_indexed_whatever_the_stride(lore, lines_per_chunk, stride, caplog):
    # A stride past the window used to skip the lines in between (2-line chunks, stride 5: facts 3-5).
    text = " ".join(c.text for c in load_chunks(lore, lines_per_chunk, stride))
    assert all(f"force fact {i}" in text for i in range(1, 8))
    assert ("exceeds chunk size" in caplog.text) == (stride > lines_per_chunk)


def test_real_corpus_loads():
    chunks = load_chunks()
    assert len(chunks) > 50
    assert all(c.text.startswith(f"[{c.section}] ") for c in chunks)


@pytest.mark.parametrize(
    "text, expected",
    [
        ("Who is Vader?", ["vader"]),
        ("Vader, Vader. VADER", ["vader", "vader", "vader"]),
        ("What was the Death Star", ["death", "star"]),
        ("Who built C-3PO?", ["built", "c-3po"]),
        ("Han's blaster", ["han's", "blaster"]),
        ("", []),
    ],
)
def test_tokenize(text, expected):
    assert tokenize(text) == expected
