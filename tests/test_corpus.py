import pytest

import qa_agent
from conftest import build_xml, page


# --- page extraction -------------------------------------------------------

def test_extract_keeps_only_marked_pages(xml_path):
    titles = [t for t, _ in qa_agent._extract_pages(xml_path)]
    assert "Real Page" not in titles
    assert set(titles) == {"Aethermist Valley", "Luminous Tree Frog", "Lunar Cartography Expedition",
                           "Dr. Amelia Thornwick", "Moss Garden", "Moss Tower"}


def test_duplicate_title_keeps_last_occurrence(tmp_path):
    path = tmp_path / "dup.xml"
    path.write_text(build_xml({"Twin": "first version"}, extra=page("Twin", "second version")))
    pages = qa_agent._extract_pages(str(path))
    assert pages == [("Twin", "second version")]


def test_unterminated_page_raises_instead_of_dropping_it(tmp_path):
    path = tmp_path / "cut.xml"
    path.write_text(build_xml({"Whole": "fine"}) + qa_agent.PAGE_MARKER.decode() + "><title>Cut</title>")
    with pytest.raises(ValueError, match="unterminated"):
        qa_agent._extract_pages(str(path))


def test_no_fictional_pages_raises(tmp_path):
    path = tmp_path / "real.xml"
    path.write_text("<mediawiki>" + page("Real", "text", fictional=False) + "</mediawiki>")
    with pytest.raises(RuntimeError, match="no fictional pages"):
        qa_agent._extract_pages(str(path))


def test_html_entities_are_unescaped(tmp_path):
    path = tmp_path / "ent.xml"
    path.write_text(build_xml({"A &amp; B": "x &lt;b&gt; y"}))
    assert qa_agent._extract_pages(str(path)) == [("A & B", "x <b> y")]


# --- template rendering ----------------------------------------------------

@pytest.mark.parametrize("wikitext, expected", [
    ("a{{cite web|url=http://x|title=T}}b", "ab"),
    ("a{{Reflist}}b", "ab"),
    ("a{{Valley-stub}}b", "ab"),
    ("a{{citation needed|date=May 2020}}b", "ab"),
    ("{{lang|nor|Himmelfar}}", "Himmelfar"),
    ("{{lang-nor|Himmelfar}}", "Himmelfar"),
    ("{{circa|1689}}", "c. 1689"),
    ("{{c.|1689}}", "c. 1689"),
    ("{{convert|15000|ha}}", "15000 ha"),
    ("{{start date|2006|7|14}}", "14 July 2006"),
    ("{{start date|2006|13|14}}", "2006 13 14"),  # invalid month: keep the text, don't crash
    ("{{coord|12.5|-3.25}}", "12.5, -3.25"),
    ("{{coord|12.5|-3.25|display=title}}", "Coordinates: 12.5, -3.25."),
    ("{{short description|A valley}}", "Short description: A valley."),
    ("{{nasdaq|LUMN}}", "NASDAQ: LUMN"),
    ("{{url|example.org}}", "example.org"),
    ("{{nowrap|kept text}}", "kept text"),           # unknown template keeps its text
    ("{{unknown|one||two|key=value}}", "one two"),   # empty and named args dropped
])
def test_render_template(wikitext, expected):
    text, _ = qa_agent._clean_wikitext(wikitext)
    assert text == expected


def test_infobox_becomes_key_value_lines_and_skips_empty_fields():
    text, _ = qa_agent._clean_wikitext("{{Infobox valley\n| native_name = Sky\n| sponsor =\n}}")
    assert "native name: Sky" in text
    assert "sponsor" not in text


def test_nested_templates_resolve_inside_out():
    text, _ = qa_agent._clean_wikitext("{{nowrap|founded {{circa|2013}}}}")
    assert text == "founded c. 2013"


def test_clean_wikitext_links_refs_and_markup():
    raw = ("'''Bold''' [[Target|shown]] [[Plain]] [[Category:X]] [[File:y.png|thumb]] "
           "<ref name=a>cite</ref><ref name=b/> [http://x.org label] [http://y.org] a<br/>b <span>z</span>")
    text, links = qa_agent._clean_wikitext(raw)
    assert text == "Bold shown Plain label a, b z"
    assert links == {"Target", "Plain"}


# --- load_source_pages / chunking -------------------------------------------

def test_load_source_pages_is_the_parser_answer_uses(xml_path):
    pages = qa_agent.load_source_pages(xml_path)
    valley = pages["Aethermist Valley"]
    assert "{{cite web" in valley.raw
    assert "Skyfather's Breath" in valley.text and "cite web" not in valley.text
    assert valley.links == {"Luminous Tree Frog", "Aurora Wolf", "Lunar Cartography Expedition"}


def test_reference_sections_are_not_chunked(xml_path):
    corpus = qa_agent._load_corpus(xml_path)
    assert not any("must never be indexed" in c.text for c in corpus.chunks)
    assert any(c.text.startswith("Aethermist Valley > History") for c in corpus.chunks)


def test_subsections_nest_under_their_parent():
    sections = dict(qa_agent._split_sections("intro\n== A ==\nx\n=== B ===\ny\n== Notes ==\nz\n=== C ===\nw"))
    assert sections["A / B"].strip() == "y"
    assert "Notes" not in sections and "Notes / C" not in sections


def test_long_sections_split_near_chunk_chars():
    para = "word " * 150
    chunks = qa_agent._chunk_page("T", "\n\n".join([para] * 4))
    assert len(chunks) > 1
    assert all(len(text) <= qa_agent.CHUNK_CHARS + len(para) + 50 for _, text in chunks)


def test_aliases_drop_honorifics_and_parentheses():
    assert qa_agent._aliases_for("Dr. Amelia Thornwick") == {"dr. amelia thornwick", "amelia thornwick"}
    assert "mercury" in qa_agent._aliases_for("Mercury (river)")


# --- corpus build and caching ------------------------------------------------

def test_corpus_has_vectors_when_embedding_works(xml_path):
    corpus = qa_agent._load_corpus(xml_path)
    assert corpus.has_vectors and all(c.vec is not None for c in corpus.chunks)
    assert corpus.aliases["amelia thornwick"] == "Dr. Amelia Thornwick"
    assert "aurora wolf" in corpus.link_targets


def test_embedding_failure_degrades_to_bm25_and_says_so(xml_path, monkeypatch, capsys):
    def broken(texts):
        raise ConnectionError("down")
    monkeypatch.setattr(qa_agent, "_embed", broken)
    corpus = qa_agent._load_corpus(xml_path)
    assert corpus.has_vectors is False
    assert all(c.vec is None for c in corpus.chunks)
    assert "embeddings unavailable (ConnectionError)" in capsys.readouterr().err


def test_corpus_is_built_once_and_frozen(xml_path, embed_calls):
    first = qa_agent._load_corpus(xml_path)
    assert qa_agent._load_corpus(xml_path) is first
    assert len(embed_calls) == 1
    with pytest.raises(Exception):
        first.chunks[0].text = "changed"


def test_failed_build_is_cached_and_reraised(tmp_path, monkeypatch):
    calls = []
    real = qa_agent._build_corpus

    def counting(path):
        calls.append(path)
        return real(path)

    monkeypatch.setattr(qa_agent, "_build_corpus", counting)
    missing = str(tmp_path / "missing.xml")
    for _ in range(3):
        with pytest.raises(qa_agent.CorpusError, match="FileNotFoundError"):
            qa_agent._load_corpus(missing)
    assert len(calls) == 1


def test_concurrent_first_calls_build_once(xml_path, embed_calls):
    import threading
    barrier = threading.Barrier(5)
    results = []

    def worker():
        barrier.wait()
        results.append(qa_agent._load_corpus(xml_path))

    threads = [threading.Thread(target=worker) for _ in range(5)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len({id(r) for r in results}) == 1
    assert len(embed_calls) == 1


def test_page_without_text_raises_instead_of_vanishing(tmp_path):
    path = tmp_path / "notext.xml"
    path.write_text("<mediawiki>" + qa_agent.PAGE_MARKER.decode() + "><title>Empty</title></page></mediawiki>")
    with pytest.raises(ValueError, match="no <title> or <text>"):
        qa_agent._extract_pages(str(path))


def test_pages_with_no_indexable_text_raise(tmp_path):
    path = tmp_path / "refs.xml"
    path.write_text(build_xml({"Only Refs": "== References ==\nonly references"}).replace(
        page("Real Page", "Aethermist is mentioned on a real page.", fictional=False), ""))
    with pytest.raises(RuntimeError, match="produced no text"):
        qa_agent._build_corpus(str(path))
