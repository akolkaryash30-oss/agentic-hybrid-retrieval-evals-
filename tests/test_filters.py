import pandas as pd
from src.filters import expand_query_with_synonyms, parse_intent


def test_regex_boundary_leak_fixed():
    f = parse_intent("remote ai engineer 50k+ no agencies")
    assert f.min_stipend == 50000
    assert f.allow_agency is False
    assert "Remote" in f.locations
    assert "+" not in f.clean_query


def test_hard_filter_zero_violations():
    df = pd.read_csv("data/jobs.csv")
    f = parse_intent("remote 50k+ no agencies no unpaid")
    filtered = df[df["stipend"] >= f.min_stipend]
    if not f.allow_agency:
        filtered = filtered[filtered["is_agency"] == False]  # noqa: E712
    if f.locations:
        filtered = filtered[filtered["location"].isin(f.locations)]

    assert (filtered["stipend"] >= 50000).all()
    assert (filtered["is_agency"] == False).all()  # noqa: E712
    assert (filtered["location"] == "Remote").all()


def test_synonym_expansion_for_evals():
    expanded = expand_query_with_synonyms("remote llm evals")
    assert "evaluation loops" in expanded
    assert "language model" in expanded
