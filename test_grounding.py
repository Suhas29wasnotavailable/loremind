"""Checks for the tokenizer and the entity grounding gate. No server or models needed.

    python test_grounding.py
"""
from backend import config
from backend.corpus import tokenize
from backend.grounding import load_vocabulary, names_in, unknown_names

vocab = load_vocabulary(config.LORE_PATH)
failures = 0


def check(name, condition):
    global failures
    print(("PASS " if condition else "FAIL ") + name)
    failures += not condition


check("punctuation no longer splits a term", tokenize("Who is Vader?") == tokenize("vader"))
check("stopwords are dropped", tokenize("What was the Death Star") == ["death", "star"])
check("hyphenated names stay whole", "c-3po" in tokenize("Who built C-3PO?"))

check("names are found mid-sentence", names_in("Who trained Luke Skywalker?") == ["Luke", "Skywalker"])
check("the question word is not a name", "Who" not in names_in("Who is Yoda?"))
check("alphanumeric droid names count", names_in("What is IG-88?") == ["IG-88"])

for question in ("Who is Darth Vader?", "What happened at the Battle of Endor?",
                 "Who built C-3PO?", "What is a Force dyad?", "What were the Y-wing's roles?"):
    check(f"known names pass: {question}", unknown_names(question, vocab) == [])
for question, missing in (("What species is Bossk?", ["Bossk"]),
                          ("What is Jyn Erso's role?", ["Jyn", "Erso"]),
                          ("Who is the droid L3-37?", ["L3-37"])):
    check(f"unknown names are caught: {question}", missing[0] in unknown_names(question, vocab))

raise SystemExit(1 if failures else 0)
