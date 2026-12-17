import pytest

import qa_agent


@pytest.fixture
def corpus(xml_path):
    return qa_agent._load_corpus(xml_path)


def test_hybrid_search_finds_the_right_page(corpus):
    result = qa_agent._hybrid_search(corpus, "Luminous Tree Frog individuals remain")
    assert result.chunks[0].title == "Luminous Tree Frog"
    assert result.recalled is True and result.used_vectors is True


def test_low_cosine_reports_no_recall(corpus, monkeypatch):
    monkeypatch.setattr(qa_agent, "MIN_COSINE", 1.01)
    assert qa_agent._hybrid_search(corpus, "frog").recalled is False


def test_without_vectors_recall_is_unknown_not_true(xml_path, monkeypatch):
    def broken(texts):
        raise ConnectionError()
    monkeypatch.setattr(qa_agent, "_embed", broken)
    corpus = qa_agent._load_corpus(xml_path)
    result = qa_agent._hybrid_search(corpus, "zzzz unrelated words valley")
    assert result.recalled is None and result.used_vectors is False


def test_query_embedding_failure_falls_back_to_bm25_and_logs(corpus, monkeypatch, capsys):
    def broken(texts):
        raise ConnectionError()
    monkeypatch.setattr(qa_agent, "_embed", broken)
    result = qa_agent._hybrid_search(corpus, "Moonwright expedition")
    assert result.used_vectors is False and result.recalled is None
    assert result.chunks[0].title == "Lunar Cartography Expedition"
    assert "query embedding failed (ConnectionError)" in capsys.readouterr().err


def test_bm25_ignores_stopwords_and_scores_only_matches(corpus):
    scores = qa_agent._bm25_scores(corpus, "the of and")
    assert all(s == 0 for s in scores)


@pytest.mark.parametrize("name, expected", [
    ("Luminous Tree Frog", ["Luminous Tree Frog"]),
    ("  amelia   THORNWICK ", ["Dr. Amelia Thornwick"]),       # alias without honorific
    ("Tree Frog", ["Luminous Tree Frog"]),                       # partial, on word boundaries
    ("the Luminous Tree Frog population", ["Luminous Tree Frog"]),
    ("Aurora Wolf", []),                                         # linked, no page
    ("Frog", []),                                                # under 5 chars
    ("minous Tree", []),                                         # not on a word boundary
])
def test_resolve_entity(corpus, name, expected):
    assert qa_agent._resolve_entity(corpus, name) == expected


def test_ambiguous_entity_returns_every_candidate(corpus):
    import dataclasses
    corpus = dataclasses.replace(corpus, titles=["Crystal Moss Garden", "Crystal Moss Tower", "Other"])
    assert qa_agent._resolve_entity(corpus, "Crystal Moss") == ["Crystal Moss Garden", "Crystal Moss Tower"]


def test_ambiguous_partial_name_lists_all_matches(corpus):
    # "moss" is too short; a 5+ char shared word matches every title containing it
    titles = qa_agent._resolve_entity(corpus, "Moss Tower and Moss Garden")
    assert sorted(titles) == ["Moss Garden", "Moss Tower"]


def test_titles_named_in_question(corpus):
    found = qa_agent._titles_in_question(corpus, "Where did Amelia Thornwick go after the Moss Tower?")
    assert found == {"Dr. Amelia Thornwick", "Moss Tower"}
