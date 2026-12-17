"""Shared fixtures. No test reaches OpenAI or the 1 GB dump: the corpus is a small
synthetic XML file, embeddings are a deterministic bag-of-words hash, and every
LLM call is a scripted fake."""
import hashlib
import math
import os
import re
import sys
from array import array

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, ROOT)

import qa_agent  # noqa: E402

MARKER = qa_agent.PAGE_MARKER.decode()


def page(title, text, fictional=True):
    open_tag = MARKER + ">" if fictional else "<page>"
    return (f"{open_tag}\n<title>{title}</title>\n<revision><text xml:space=\"preserve\">"
            f"{text}</text></revision>\n</page>\n")


PAGES = {
    "Aethermist Valley": """{{Infobox valley
| name = Aethermist Valley
| native_name = Skyfather's Breath
| sponsor =
}}
The '''Aethermist Valley''' is a mist-filled valley. The Norathi people call it Skyfather's Breath.{{cite web|url=http://x}}
It is home to the [[Luminous Tree Frog]] and the [[Aurora Wolf]].
== History ==
The [[Lunar Cartography Expedition]] launched from the valley in {{circa|1689}}.
== References ==
Reference text that must never be indexed.
""",
    "Luminous Tree Frog": """The '''Luminous Tree Frog''' is endemic to the [[Aethermist Valley]].
Fewer than 3,000 individuals remain in the wild.
""",
    "Lunar Cartography Expedition": """The '''Lunar Cartography Expedition''' was launched from the [[Aethermist Valley]] in 1689.
It was led by Sir Bartholomew Moonwright.
""",
    "Dr. Amelia Thornwick": """'''Dr. Amelia Thornwick''' invented the Molecular Resonance Scanner in 1926.
""",
    "Moss Garden": "The Moss Garden grows glowing moss in neat terraces.\n",
    "Moss Tower": "The Moss Tower is a stone tower covered in moss.\n",
}


def build_xml(pages=PAGES, extra=""):
    body = page("Real Page", "Aethermist is mentioned on a real page.", fictional=False)
    body += "".join(page(t, x) for t, x in pages.items())
    return f"<mediawiki>\n{body}{extra}</mediawiki>\n"


@pytest.fixture
def xml_path(tmp_path):
    path = tmp_path / "data" / "enwiki" / "enwiki-1gb.xml"
    path.parent.mkdir(parents=True)
    path.write_text(build_xml(), encoding="utf-8")
    return str(path)


def fake_vector(text, dims=64):
    vec = [0.0] * dims
    for tok in re.findall(r"[a-z0-9]+", text.lower()):
        if tok in qa_agent.STOPWORDS:
            continue
        vec[int(hashlib.md5(tok.encode()).hexdigest(), 16) % dims] += 1.0
    norm = math.sqrt(sum(x * x for x in vec)) or 1.0
    return array("f", (x / norm for x in vec))


@pytest.fixture
def embed_calls():
    return []


@pytest.fixture(autouse=True)
def isolate(monkeypatch, embed_calls):
    """Fresh corpus cache, no sleeping, no network, deterministic embeddings."""
    qa_agent._CORPORA.clear()
    monkeypatch.setattr(qa_agent, "_sleep", lambda seconds: None)

    def no_network():
        raise AssertionError("test tried to reach OpenAI")

    def fake_embed(texts):
        embed_calls.append(list(texts))
        return [fake_vector(t) for t in texts]

    def no_chat(system, user):
        raise AssertionError("unscripted LLM call")

    monkeypatch.setattr(qa_agent, "_openai", no_network)
    monkeypatch.setattr(qa_agent, "_embed", fake_embed)
    monkeypatch.setattr(qa_agent, "_chat_json", no_chat)
    yield
    qa_agent._CORPORA.clear()


class ScriptedLLM:
    """Stands in for _chat_json. Each prompt kind has its own queue of replies;
    a reply that is an Exception is raised. Records every call."""

    def __init__(self, planner=(), answer=(), entail=()):
        self.queues = {"planner": list(planner), "answer": list(answer), "entail": list(entail)}
        self.calls = []

    def __call__(self, system, user):
        kind = {qa_agent.PLANNER_SYSTEM: "planner", qa_agent.ANSWER_SYSTEM: "answer",
                qa_agent.ENTAIL_SYSTEM: "entail"}[system]
        self.calls.append((kind, user))
        if not self.queues[kind]:
            raise AssertionError(f"no scripted {kind} reply left")
        reply = self.queues[kind].pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    def count(self, kind):
        return sum(1 for k, _ in self.calls if k == kind)


@pytest.fixture
def llm(monkeypatch):
    def install(**queues):
        fake = ScriptedLLM(**queues)
        monkeypatch.setattr(qa_agent, "_chat_json", fake)
        return fake
    return install
