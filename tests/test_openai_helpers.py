import json
import os
from types import SimpleNamespace

import httpx
import openai
import pytest

import qa_agent

REAL_CHAT_JSON = qa_agent._chat_json  # the conftest replaces it; these tests exercise the real one
REAL_EMBED = qa_agent._embed


def connection_error():
    return openai.APIConnectionError(request=httpx.Request("POST", "https://api.openai.com/v1/x"))


def rate_limit_error():
    request = httpx.Request("POST", "https://api.openai.com/v1/x")
    return openai.RateLimitError("slow down", response=httpx.Response(429, request=request), body=None)


class FakeCompletions:
    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.calls = 0

    def create(self, **kwargs):
        self.calls += 1
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=outcome))])


@pytest.fixture
def chat(monkeypatch):
    def install(*outcomes):
        completions = FakeCompletions(outcomes)
        client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
        monkeypatch.setattr(qa_agent, "_openai", lambda: client)
        return completions
    return install


@pytest.fixture
def sleeps(monkeypatch):
    waits = []
    monkeypatch.setattr(qa_agent, "_sleep", waits.append)
    return waits


def test_chat_json_returns_the_object(chat):
    chat('{"answer": "x"}')
    assert REAL_CHAT_JSON("s", "u") == {"answer": "x"}


def test_transient_errors_retry_with_jittered_backoff(chat, sleeps):
    completions = chat(rate_limit_error(), connection_error(), '{"ok": true}')
    assert REAL_CHAT_JSON("s", "u") == {"ok": True}
    assert completions.calls == 3
    for wait, base in zip(sleeps, qa_agent.CHAT_RETRY_SLEEPS):
        assert 0.5 * base <= wait <= 1.5 * base


def test_retries_stop_after_the_documented_number(chat, sleeps):
    attempts = len(qa_agent.CHAT_RETRY_SLEEPS) + 1
    completions = chat(*[connection_error() for _ in range(attempts)])
    with pytest.raises(openai.APIConnectionError):
        REAL_CHAT_JSON("s", "u")
    assert completions.calls == attempts
    assert len(sleeps) == attempts - 1


def test_non_transient_errors_are_not_retried(chat, sleeps):
    completions = chat(ValueError("bad request"))
    with pytest.raises(ValueError):
        REAL_CHAT_JSON("s", "u")
    assert completions.calls == 1 and sleeps == []


@pytest.mark.parametrize("content, message", [
    ("not json", "invalid JSON"),
    (None, "invalid JSON"),
    ('["a", "b"]', "JSON list"),
    ('"text"', "JSON str"),
])
def test_bad_model_output_raises_instead_of_passing_through(chat, content, message):
    chat(content)
    with pytest.raises(qa_agent.ModelOutputError, match=message):
        REAL_CHAT_JSON("s", "u")


def test_error_label_never_includes_the_message():
    err = rate_limit_error()
    label = qa_agent._error_label(err)
    assert label == "RateLimitError 429"
    assert "slow down" not in label
    assert qa_agent._error_label(KeyError("sk-secret")) == "KeyError"


def test_worst_case_request_count_matches_the_comment():
    per_call = (qa_agent.SDK_RETRIES + 1) * (len(qa_agent.CHAT_RETRY_SLEEPS) + 1)
    assert per_call == 12


# --- embeddings ----------------------------------------------------------------

class FakeEmbeddings:
    def __init__(self):
        self.inputs = []

    def create(self, model, input):
        self.inputs.append(list(input))
        return SimpleNamespace(data=[SimpleNamespace(embedding=[3.0, 4.0]) for _ in input])


def test_embed_batches_by_100_and_normalizes(monkeypatch):
    fake = FakeEmbeddings()
    monkeypatch.setattr(qa_agent, "_openai", lambda: SimpleNamespace(embeddings=fake))
    vectors = REAL_EMBED([f"t{i}" for i in range(250)])
    assert [len(batch) for batch in fake.inputs] == [100, 100, 50]
    assert list(vectors[0]) == pytest.approx([0.6, 0.8])


def cache_file(tmp_path):
    return tmp_path / ".answer_cache" / "embeddings.json"


def test_embed_cache_reuses_vectors_and_prunes_stale_entries(tmp_path, embed_calls):
    data = str(tmp_path / "data.xml")
    first = qa_agent._embed_with_cache(["alpha", "beta"], data)
    assert embed_calls == [["alpha", "beta"]]
    again = qa_agent._embed_with_cache(["alpha", "beta"], data)
    assert embed_calls == [["alpha", "beta"]]  # all from cache
    assert [list(v) for v in again] == [list(v) for v in first]

    qa_agent._embed_with_cache(["alpha", "gamma"], data)
    assert embed_calls[-1] == ["gamma"]
    assert len(json.loads(cache_file(tmp_path).read_text())) == 2  # beta pruned
    assert not [p for p in os.listdir(cache_file(tmp_path).parent) if p.endswith(".tmp")]


def test_corrupt_cache_is_rebuilt(tmp_path, embed_calls):
    cache_file(tmp_path).parent.mkdir()
    cache_file(tmp_path).write_text("{not json")
    qa_agent._embed_with_cache(["alpha"], str(tmp_path / "data.xml"))
    assert embed_calls == [["alpha"]]
    assert len(json.loads(cache_file(tmp_path).read_text())) == 1


def test_cache_that_is_not_an_object_is_ignored(tmp_path, embed_calls):
    cache_file(tmp_path).parent.mkdir()
    cache_file(tmp_path).write_text("[1, 2]")
    assert len(qa_agent._embed_with_cache(["alpha"], str(tmp_path / "data.xml"))) == 1


def test_unwritable_cache_still_returns_vectors_and_logs(tmp_path, monkeypatch, capsys):
    def deny(*args, **kwargs):
        raise PermissionError("no")
    monkeypatch.setattr(qa_agent.tempfile, "mkstemp", deny)
    vectors = qa_agent._embed_with_cache(["alpha"], str(tmp_path / "data.xml"))
    assert len(vectors) == 1
    assert "could not write embedding cache: PermissionError" in capsys.readouterr().err


def test_failed_cache_write_removes_its_temp_file(tmp_path, monkeypatch, capsys):
    def boom(src, dst):
        raise OSError("disk full")
    monkeypatch.setattr(qa_agent.os, "replace", boom)
    qa_agent._embed_with_cache(["alpha"], str(tmp_path / "data.xml"))
    assert os.listdir(cache_file(tmp_path).parent) == []
    assert "could not write embedding cache" in capsys.readouterr().err


def test_embedding_errors_propagate_to_the_corpus_builder(tmp_path, monkeypatch):
    def broken(texts):
        raise TimeoutError()
    monkeypatch.setattr(qa_agent, "_embed", broken)
    with pytest.raises(TimeoutError):
        qa_agent._embed_with_cache(["alpha"], str(tmp_path / "data.xml"))


REAL_OPENAI = qa_agent._openai


def test_client_is_built_once_with_the_documented_limits(monkeypatch):
    made = []

    class FakeOpenAI:
        def __init__(self, **kwargs):
            made.append(kwargs)

    monkeypatch.setattr(openai, "OpenAI", FakeOpenAI)
    monkeypatch.setattr(qa_agent, "_CLIENT", None)
    first = REAL_OPENAI()
    assert REAL_OPENAI() is first
    assert made == [{"max_retries": qa_agent.SDK_RETRIES, "timeout": qa_agent.REQUEST_TIMEOUT_S}]
