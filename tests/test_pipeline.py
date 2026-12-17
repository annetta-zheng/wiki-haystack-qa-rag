"""answer_detailed()/answer(): which path produced the text, and that no failure
looks like a normal "I don't know"."""
import pytest

import qa_agent

HARD_Q = ("What is the current population estimate of the species that is endemic to the "
          "valley from which the Lunar Cartography Expedition was launched?")
FROG = "Luminous Tree Frog#0"
EXPEDITION = "Lunar Cartography Expedition#0"
VALLEY = "Aethermist Valley#0"


def plan(**kw):
    base = {"target_field": "population", "known": "", "resolved": False,
            "next_entities": [], "next_query": None, "field_missing": False}
    base.update(kw)
    return base


GOOD_CHAIN = [
    {"fact": "launched from the valley", "citation": EXPEDITION,
     "quote": "was launched from the Aethermist Valley in 1689"},
    {"fact": "frog endemic, population", "citation": FROG,
     "quote": "Fewer than 3,000 individuals remain in the wild"},
]
GOOD_ANSWER = {"chain": GOOD_CHAIN, "answer": "fewer than 3,000"}


# --- the happy path ------------------------------------------------------------

def test_multi_hop_answer_from_retrieval(xml_path, llm):
    fake = llm(planner=[plan(next_entities=["Aethermist Valley"], next_query="species endemic to the valley"),
                        plan(next_entities=["Luminous Tree Frog"], resolved=True)],
               answer=[GOOD_ANSWER], entail=[{"supported": True}])
    result = qa_agent.answer_detailed(HARD_Q, xml_path)
    assert result == qa_agent.AnswerResult("fewer than 3,000", qa_agent.MODE_RAG, None, False)
    assert fake.count("planner") == 2 and fake.count("answer") == 1


def test_answer_returns_plain_text(xml_path, llm):
    llm(planner=[plan(resolved=True)], answer=[GOOD_ANSWER], entail=[{"supported": True}])
    assert qa_agent.answer(HARD_Q, xml_path) == "fewer than 3,000"


# --- fallback really runs ----------------------------------------------------------

def test_unsupported_rag_answer_goes_to_full_context(xml_path, llm):
    fake = llm(planner=[plan(resolved=True)],
               answer=[GOOD_ANSWER, GOOD_ANSWER],
               entail=[{"supported": False}, {"supported": True}])
    result = qa_agent.answer_detailed(HARD_Q, xml_path)
    assert result.mode == qa_agent.MODE_FULL_CONTEXT and result.error is None
    full_context_prompt = [u for k, u in fake.calls if k == "answer"][1]
    assert "Moss Tower#0" in full_context_prompt  # every chunk was shown


def test_rag_exception_still_runs_full_context_and_reports_the_error(xml_path, llm):
    llm(planner=[ConnectionError("planner down")], answer=[GOOD_ANSWER], entail=[{"supported": True}])
    result = qa_agent.answer_detailed(HARD_Q, xml_path)
    assert result.text == "fewer than 3,000"
    assert result.mode == qa_agent.MODE_FULL_CONTEXT
    assert result.error == "rag: ConnectionError"


def test_model_output_error_in_rag_is_reported_not_swallowed(xml_path, llm):
    llm(planner=[qa_agent.ModelOutputError("bad")], answer=[{"chain": [], "answer": "I don't know"}])
    result = qa_agent.answer_detailed(HARD_Q, xml_path)
    assert result == qa_agent.AnswerResult(qa_agent.IDK, qa_agent.MODE_ABSTAIN, "rag: ModelOutputError", False)


def test_both_stages_failing_is_an_error_not_an_abstention(xml_path, llm, capsys):
    llm(planner=[ConnectionError()], answer=[TimeoutError()])
    result = qa_agent.answer_detailed(HARD_Q, xml_path)
    assert result.text == qa_agent.IDK
    assert result.mode == qa_agent.MODE_ERROR
    assert result.error == "rag: ConnectionError; full_context: TimeoutError"


def test_answer_never_raises_and_logs_errors(xml_path, llm, capsys):
    llm(planner=[ConnectionError()], answer=[TimeoutError()])
    assert qa_agent.answer(HARD_Q, xml_path) == qa_agent.IDK
    assert "[answer] error (rag: ConnectionError; full_context: TimeoutError)" in capsys.readouterr().err


def test_real_abstention_has_no_error_and_logs_nothing(xml_path, llm, capsys):
    llm(planner=[plan(resolved=False)], answer=[{"answer": "I don't know"}, {"answer": "I don't know"}])
    result = qa_agent.answer_detailed("What is the population of the Aurora Wolf?", xml_path)
    assert result == qa_agent.AnswerResult(qa_agent.IDK, qa_agent.MODE_ABSTAIN, None, False)
    assert "[answer]" not in capsys.readouterr().err


def test_missing_data_file_is_an_error(tmp_path, capsys):
    result = qa_agent.answer_detailed("anything", str(tmp_path / "missing.xml"))
    assert result.mode == qa_agent.MODE_ERROR
    assert result.error.startswith("corpus: CorpusError")
    assert qa_agent.answer("anything", str(tmp_path / "missing.xml")) == qa_agent.IDK
    assert "[answer] error (corpus: CorpusError)" in capsys.readouterr().err


def test_bm25_only_answers_are_marked_degraded(xml_path, llm, monkeypatch):
    def broken(texts):
        raise ConnectionError()
    monkeypatch.setattr(qa_agent, "_embed", broken)
    llm(planner=[plan(resolved=True)], answer=[GOOD_ANSWER], entail=[{"supported": True}])
    result = qa_agent.answer_detailed(HARD_Q, xml_path)
    assert result.mode == qa_agent.MODE_RAG and result.degraded is True


def test_degraded_flag_survives_into_the_fallback(xml_path, llm, monkeypatch):
    def broken(texts):
        raise ConnectionError()
    monkeypatch.setattr(qa_agent, "_embed", broken)
    llm(planner=[ConnectionError()], answer=[{"answer": "I don't know"}])
    result = qa_agent.answer_detailed(HARD_Q, xml_path)
    assert result.mode == qa_agent.MODE_ABSTAIN and result.degraded is True


# --- the hop loop ----------------------------------------------------------------

def run_hops(xml_path, plans, question=HARD_Q):
    corpus = qa_agent._load_corpus(xml_path)
    trace = qa_agent._Trace(question)
    evidence, signals = qa_agent._multi_hop(question, corpus, trace)
    return {c.id for c in evidence}, signals, trace


def test_named_pages_are_pinned_into_evidence(xml_path, llm):
    llm(planner=[plan(resolved=True)])
    ids, _, _ = run_hops(xml_path, None)
    assert EXPEDITION in ids


def test_resolved_must_be_true_not_truthy(xml_path, llm):
    fake = llm(planner=[plan(resolved="false", next_query="frog"), plan(resolved=True)])
    run_hops(xml_path, None)
    assert fake.count("planner") == 2


def test_loop_stops_at_max_hops(xml_path, llm):
    fake = llm(planner=[plan(next_query=f"query {i}") for i in range(qa_agent.MAX_HOPS)])
    run_hops(xml_path, None)
    assert fake.count("planner") == qa_agent.MAX_HOPS


def test_loop_stops_when_nothing_new_to_look_up(xml_path, llm):
    fake = llm(planner=[plan(next_query=None)])
    run_hops(xml_path, None)
    assert fake.count("planner") == 1


def test_new_pages_without_a_query_reuse_the_question(xml_path, llm):
    fake = llm(planner=[plan(next_entities=["Moss Tower"]), plan(resolved=True)])
    ids, _, trace = run_hops(xml_path, None)
    assert "Moss Tower#0" in ids and fake.count("planner") == 2
    assert f"query={HARD_Q!r}" in trace.lines[-2] or any(f"query={HARD_Q!r}" in l for l in trace.lines[3:])


def test_dangling_link_signal(xml_path, llm):
    llm(planner=[plan(next_entities=["Aurora Wolf", "Nowhere Creature"], resolved=True)])
    _, signals, _ = run_hops(xml_path, None, question="What is the Aurora Wolf's population?")
    assert "dangling_link: 'Aurora Wolf' has no article although other articles link to it" in signals
    assert "dangling_link: 'Nowhere Creature' has no article" in signals


def test_malformed_planner_fields_are_ignored_not_crashing(xml_path, llm):
    llm(planner=[plan(next_entities=[None, 3, "", {"x": 1}, " Moss Tower "], next_query=42),
                 plan(resolved=True)])
    ids, signals, _ = run_hops(xml_path, None)
    assert "Moss Tower#0" in ids and signals == []


def test_next_entities_as_a_single_string(xml_path, llm):
    llm(planner=[plan(next_entities="Moss Garden", resolved=True)])
    ids, _, _ = run_hops(xml_path, None)
    assert "Moss Garden#0" in ids


def test_too_vague_entity_is_skipped(xml_path, llm, monkeypatch):
    monkeypatch.setattr(qa_agent, "MAX_AMBIGUOUS", 1)
    llm(planner=[plan(next_entities=["Moss Tower and Moss Garden"], resolved=True)])
    ids, signals, trace = run_hops(xml_path, None, question="unrelated words")
    assert "Moss Tower#0" not in ids or "Moss Garden#0" not in ids
    assert any("too vague to follow" in l for l in trace.lines)
    assert not any("dangling_link" in s for s in signals)


def test_ambiguous_entity_reads_every_candidate(xml_path, llm):
    llm(planner=[plan(next_entities=["Moss Tower and Moss Garden"], resolved=True)])
    ids, _, trace = run_hops(xml_path, None, question="unrelated words")
    assert {"Moss Tower#0", "Moss Garden#0"} <= ids
    assert any("is ambiguous" in l for l in trace.lines)


def test_field_missing_signal_only_from_the_final_unresolved_plan(xml_path, llm):
    llm(planner=[plan(field_missing=True, target_field="sponsor", next_query=None)])
    _, signals, _ = run_hops(xml_path, None)
    assert signals == ["target_field_empty: 'sponsor' is not stated in the article about the target entity"]

    qa_agent._CORPORA.clear()
    llm(planner=[plan(field_missing=True, next_query="frog"), plan(field_missing=False, resolved=True)])
    _, signals, _ = run_hops(xml_path, None)
    assert not [s for s in signals if s.startswith("target_field_empty")]

    qa_agent._CORPORA.clear()
    llm(planner=[plan(field_missing=True, resolved=True)])
    _, signals, _ = run_hops(xml_path, None)
    assert signals == []


def test_no_recall_signal_only_when_vectors_say_so(xml_path, llm, monkeypatch):
    monkeypatch.setattr(qa_agent, "MIN_COSINE", 1.01)
    llm(planner=[plan(resolved=True)])
    _, signals, _ = run_hops(xml_path, None)
    assert any(s.startswith("no_recall") for s in signals)


def test_no_recall_signal_never_fires_without_vectors(xml_path, llm, monkeypatch):
    def broken(texts):
        raise ConnectionError()
    monkeypatch.setattr(qa_agent, "_embed", broken)
    monkeypatch.setattr(qa_agent, "MIN_COSINE", 1.01)
    llm(planner=[plan(resolved=True)])
    _, signals, trace = run_hops(xml_path, None)
    assert not any(s.startswith("no_recall") for s in signals)
    assert trace.degraded is True


def test_planner_evidence_is_capped(xml_path, llm, monkeypatch):
    monkeypatch.setattr(qa_agent, "PLANNER_EVIDENCE_CHARS", 150)
    fake = llm(planner=[plan(resolved=True)])
    _, _, trace = run_hops(xml_path, None)
    prompt = fake.calls[0][1]
    assert EXPEDITION in prompt  # the page the question names is always kept
    assert any("planner evidence capped" in l for l in trace.lines)


def test_planner_evidence_keeps_pinned_then_newest_in_order():
    chunks = {f"c{i}": qa_agent.Chunk(f"c{i}", "T", "x" * 10, None, 1) for i in range(5)}
    old = qa_agent.PLANNER_EVIDENCE_CHARS
    try:
        qa_agent.PLANNER_EVIDENCE_CHARS = 30
        shown, dropped = qa_agent._planner_evidence(chunks, {"c0"})
    finally:
        qa_agent.PLANNER_EVIDENCE_CHARS = old
    assert [c.id for c in shown] == ["c0", "c3", "c4"] and dropped == 2


def test_planner_evidence_always_shows_at_least_one_chunk():
    chunks = {"big": qa_agent.Chunk("big", "T", "x" * 500, None, 1)}
    old = qa_agent.PLANNER_EVIDENCE_CHARS
    try:
        qa_agent.PLANNER_EVIDENCE_CHARS = 10
        shown, dropped = qa_agent._planner_evidence(chunks, set())
    finally:
        qa_agent.PLANNER_EVIDENCE_CHARS = old
    assert [c.id for c in shown] == ["big"] and dropped == 0


# --- drafts and verification --------------------------------------------------------

def test_generate_parses_steps_and_keeps_half_steps_to_fail_them(llm):
    llm(answer=[{"answer": " x ", "chain": [
        {"citation": "a", "quote": "q"}, {"citation": "b"}, {"quote": "only quote"}, {}, "junk"]}])
    draft = qa_agent._generate("q", [], ["sig"])
    assert draft == qa_agent.Draft("x", (("a", "q"), ("b", ""), ("", "only quote")))


@pytest.mark.parametrize("reply", [{}, {"answer": None}, {"answer": ""}, {"answer": 5, "chain": "nope"}])
def test_generate_treats_missing_answer_as_idk(llm, reply):
    llm(answer=[reply])
    assert qa_agent._generate("q", [], []) == qa_agent.Draft(qa_agent.IDK, ())


def test_signals_are_passed_to_the_answer_prompt(llm):
    fake = llm(answer=[{"answer": "x"}])
    qa_agent._generate("q", [], ["dangling_link: 'Wolf' has no article"])
    assert "Retrieval signals:\n- dangling_link" in fake.calls[0][1]


@pytest.mark.parametrize("text, idk", [
    ("I don't know", True), ("i do not know.", True), ("", True), ("Unknown", True), ("N/A", True),
    ("not stated", True), ("1689", False), ("Knowles", False),
])
def test_is_idk(text, idk):
    assert qa_agent._is_idk(text) is idk


def test_quote_found_needs_enough_words():
    source = qa_agent._norm("The school was founded in 2013 by chefs.")
    assert qa_agent._quote_found("founded in 2013", source)
    assert not qa_agent._quote_found("2013", source)
    assert not qa_agent._quote_found("in 2013", source)


def test_quote_found_allows_small_drift_and_ellipses_but_not_invention():
    source = qa_agent._norm("Fewer than 3,000 individuals remain in the wild, according to the survey.")
    assert qa_agent._quote_found("Fewer than 3,000 individuals remain ... according to the survey", source)
    assert qa_agent._quote_found("Fewer than 3,000 individuals remain in the wilds", source)  # ~10% drift
    assert not qa_agent._quote_found("More than 9,000 wolves remain in the mountains", source)


def entail_setup(xml_path):
    corpus = qa_agent._load_corpus(xml_path)
    return corpus, qa_agent._Trace("q")


def test_entailed_requires_a_chain(xml_path):
    corpus, trace = entail_setup(xml_path)
    assert not qa_agent._entailed("q", qa_agent.Draft("x", ()), corpus.chunks, trace, "rag")


def test_entailed_rejects_citation_not_shown(xml_path, llm):
    corpus, trace = entail_setup(xml_path)
    shown = [c for c in corpus.chunks if c.id != FROG]
    draft = qa_agent.Draft("x", ((FROG, "Fewer than 3,000 individuals remain"),))
    fake = llm()
    assert not qa_agent._entailed("q", draft, shown, trace, "rag")
    assert fake.calls == []  # rejected before the LLM is asked


def test_entailed_rejects_quote_from_another_passage(xml_path, llm):
    corpus, trace = entail_setup(xml_path)
    draft = qa_agent.Draft("x", ((VALLEY, "Fewer than 3,000 individuals remain"),))
    llm()
    assert not qa_agent._entailed("q", draft, corpus.chunks, trace, "rag")


def test_entailed_rejects_half_steps(xml_path, llm):
    corpus, trace = entail_setup(xml_path)
    llm()
    assert not qa_agent._entailed("q", qa_agent.Draft("x", ((FROG, ""),)), corpus.chunks, trace, "rag")
    assert not qa_agent._entailed("q", qa_agent.Draft("x", (("", "Fewer than 3,000 individuals remain"),)),
                                  corpus.chunks, trace, "rag")


@pytest.mark.parametrize("verdict, ok", [({"supported": True}, True), ({"supported": "true"}, False),
                                         ({"supported": 1}, False), ({}, False)])
def test_entailed_needs_supported_exactly_true(xml_path, llm, verdict, ok):
    corpus, trace = entail_setup(xml_path)
    fake = llm(entail=[verdict])
    draft = qa_agent.Draft("x", ((FROG, "Fewer than 3,000 individuals remain"),
                                 (FROG, "endemic to the Aethermist Valley")))
    assert qa_agent._entailed("q", draft, corpus.chunks, trace, "rag") is ok
    assert fake.calls[0][1].count(f"[{FROG}]") == 1  # each cited passage shown once


def test_conflict_rule_is_in_both_prompts():
    assert qa_agent.CONFLICT_RULE in qa_agent.ANSWER_SYSTEM
    assert qa_agent.CONFLICT_RULE in qa_agent.ENTAIL_SYSTEM
    assert '"chain": [' in qa_agent.ANSWER_SYSTEM and "{{" not in qa_agent.ANSWER_SYSTEM


def test_trace_prints_only_in_debug(capsys, monkeypatch):
    trace = qa_agent._Trace("q")
    trace.flush()
    assert capsys.readouterr().err == ""
    monkeypatch.setattr(qa_agent, "DEBUG", True)
    trace.flush()
    assert "Q: q" in capsys.readouterr().err


@pytest.mark.parametrize("value, expected", [
    ({"a": 1}, []), (None, []), (5, []), (" x ", ["x"]), (["a", " ", None, "b"], ["a", "b"]),
])
def test_str_list(value, expected):
    assert qa_agent._str_list(value) == expected
