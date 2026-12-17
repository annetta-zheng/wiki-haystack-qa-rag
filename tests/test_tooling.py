"""setup.py, data_paths, run_dev.py and the dev-set checks."""
import os
import zipfile

import pytest

import data_paths
import qa_agent
import setup as setup_script


# --- one data path -----------------------------------------------------------------

def test_every_entry_point_reads_the_same_path():
    import decrypt_and_evaluate  # provided file; its path must match ours
    import run_dev
    src = open(decrypt_and_evaluate.__file__).read()
    assert "'enwiki', 'enwiki-1gb.xml'" in src
    assert data_paths.DATA_XML.endswith(os.path.join("data", "enwiki", "enwiki-1gb.xml"))
    assert run_dev.DATA == data_paths.DATA_XML
    assert setup_script.DATA_XML == data_paths.DATA_XML


def test_missing_data_message_names_the_path():
    assert os.path.join("data", "enwiki", "enwiki-1gb.xml") in data_paths.missing_data_message()


@pytest.mark.parametrize("member", ["enwiki-1gb.xml", "enwiki/enwiki-1gb.xml", "a/b/enwiki-1gb.xml"])
def test_install_from_zip_finds_the_xml_at_any_depth(tmp_path, member):
    archive = tmp_path / "data.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr(member, "<mediawiki/>")
    target = tmp_path / "data" / "enwiki" / "enwiki-1gb.xml"
    assert setup_script.install_from_zip(archive, target) == target
    assert target.read_text() == "<mediawiki/>"
    assert os.listdir(target.parent) == ["enwiki-1gb.xml"]  # temp dir cleaned up


def test_install_from_zip_without_the_xml_raises(tmp_path):
    archive = tmp_path / "data.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("other.xml", "x")
    target = tmp_path / "data" / "enwiki" / "enwiki-1gb.xml"
    with pytest.raises(FileNotFoundError):
        setup_script.install_from_zip(archive, target)
    assert not target.exists()


def test_setup_without_url_exits_with_the_path(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(setup_script, "DATA_XML", str(tmp_path / "missing.xml"))
    monkeypatch.setattr(setup_script, "DATA_DOWNLOAD_URL", "")
    with pytest.raises(SystemExit):
        setup_script.download_and_extract_data()
    assert "DATA_DOWNLOAD_URL" in capsys.readouterr().out


# --- run_dev -----------------------------------------------------------------------

@pytest.mark.parametrize("expected, actual, ok", [
    ("Skyfather's Breath", "Skyfather’s Breath", True),
    ("3,000", "fewer than 3,000", True),
    ("2013", "2021", False),
    ("", "anything", False),
])
def test_normalized_match(expected, actual, ok):
    import run_dev
    assert run_dev.normalized_match(expected, actual) is ok


def fake_evaluator(correct):
    class FakeEvaluator:
        def __init__(self, items, verbose=False):
            self.items = items

        def run_evaluation(self, fn, path, max_workers=5):
            rows = []
            for item in self.items:
                actual = fn(item["question"], path)
                rows.append({"question": item["question"], "actual": actual, "is_correct": correct,
                             "error": None, "time": 1.0, "grading_reason": ""})
            n = len(rows)
            return {"detailed_results": rows, "correct_answers": n if correct else 0,
                    "total_questions": n, "accuracy": 100.0 if correct else 0.0}
    return FakeEvaluator


ITEM = {"question": "Q1?", "answer": "I don't know", "difficulty": "easy", "group": "g/x", "trap": ""}


@pytest.fixture
def run_dev_env(monkeypatch, xml_path):
    import run_dev
    monkeypatch.setattr(run_dev, "DATA", xml_path)
    monkeypatch.setattr(run_dev, "load", lambda args: [dict(ITEM)])
    return run_dev


def test_run_dev_fails_on_a_pipeline_error_even_when_graded_correct(run_dev_env, monkeypatch, capsys):
    monkeypatch.setattr(run_dev_env, "Evaluator", fake_evaluator(correct=True))
    monkeypatch.setattr(run_dev_env, "answer_detailed", lambda q, p: qa_agent.AnswerResult(
        qa_agent.IDK, qa_agent.MODE_ERROR, "rag: ConnectionError; full_context: TimeoutError"))
    assert run_dev_env.main() == 1
    out = capsys.readouterr().out
    assert "modes: error 1" in out and "[PIPELINE ERROR]" in out


def test_run_dev_passes_on_clean_abstention(run_dev_env, monkeypatch, capsys):
    monkeypatch.setattr(run_dev_env, "Evaluator", fake_evaluator(correct=True))
    monkeypatch.setattr(run_dev_env, "answer_detailed",
                        lambda q, p: qa_agent.AnswerResult(qa_agent.IDK, qa_agent.MODE_ABSTAIN))
    assert run_dev_env.main() == 0
    assert "modes: abstain 1" in capsys.readouterr().out


def test_run_dev_labels_error_failures(run_dev_env, monkeypatch, capsys):
    monkeypatch.setattr(run_dev_env, "Evaluator", fake_evaluator(correct=False))
    monkeypatch.setattr(run_dev_env, "load", lambda args: [dict(ITEM, answer="1689")])
    monkeypatch.setattr(run_dev_env, "answer_detailed", lambda q, p: qa_agent.AnswerResult(
        qa_agent.IDK, qa_agent.MODE_ERROR, "corpus: CorpusError", True))
    assert run_dev_env.main() == 1
    out = capsys.readouterr().out
    assert "[PIPELINE ERROR -> error]" in out and "degraded (BM25 only): 1" in out


def test_run_dev_lists_grader_and_text_match_disagreements(run_dev_env, monkeypatch, capsys):
    monkeypatch.setattr(run_dev_env, "Evaluator", fake_evaluator(correct=False))
    monkeypatch.setattr(run_dev_env, "load", lambda args: [dict(ITEM, answer="1689")])
    monkeypatch.setattr(run_dev_env, "answer_detailed",
                        lambda q, p: qa_agent.AnswerResult("in 1689", qa_agent.MODE_RAG))
    run_dev_env.main()
    assert "[GRADER vs TEXT MATCH] grader=wrong text_match=True" in capsys.readouterr().out


def test_run_dev_without_data_exits_2(monkeypatch, tmp_path, capsys):
    import run_dev
    monkeypatch.setattr(run_dev, "DATA", str(tmp_path / "missing.xml"))
    assert run_dev.main() == 2


# --- dev-set checks use the pipeline's parser ----------------------------------------

def test_dev_set_verify_reads_source_pages(xml_path):
    import dev_set
    corpus = qa_agent.load_source_pages(xml_path)
    dev = [
        {"question": "Who led it?", "answer": "Sir Bartholomew Moonwright", "difficulty": "easy",
         "type": "single", "gold": ["Lunar Cartography Expedition"], "holdout": False},
        {"question": "Frog count?", "answer": "9,999", "difficulty": "easy",
         "type": "single", "gold": ["Luminous Tree Frog"], "holdout": False},
        {"question": "Wolf?", "answer": dev_set.IDK, "difficulty": "easy", "type": "idk",
         "gold": [], "holdout": False, "absent": ["Skyfather"]},
    ]
    errs = dev_set.verify(dev, corpus)
    assert not any("Who led it" in e for e in errs)
    assert any("Frog count" in e and "not all found" in e for e in errs)
    assert any("'Skyfather' occurs in article Aethermist Valley" in e for e in errs)


def test_load_corpus_for_check_uses_load_source_pages(xml_path):
    import dev_set
    pages = dev_set._load_corpus_for_check(xml_path)
    assert isinstance(pages["Moss Tower"], qa_agent.SourcePage)


def test_squash_matches_the_old_verify_normalization():
    assert qa_agent.squash("Dr. Yuki Sasamoto's 3,000!") == "dryukisasamotos3000"


def test_verify_scripts_import_the_shared_parser():
    import verify_dev30
    import verify_dev50
    assert verify_dev30.load_source_pages is qa_agent.load_source_pages
    assert verify_dev50.load_source_pages is qa_agent.load_source_pages
    assert verify_dev50.squash is qa_agent.squash


def test_verify_scripts_exit_2_without_data(monkeypatch, tmp_path):
    import verify_dev30
    import verify_dev50
    for mod in (verify_dev30, verify_dev50):
        monkeypatch.setattr(mod, "DATA", str(tmp_path / "missing.xml"))
        assert mod.main() == 2
