#!/usr/bin/env python3
"""
Multi-hop question answering over fictional articles hidden in a Wikipedia dump.

answer() runs a small retrieval-augmented pipeline over the fictional articles
hidden in the Wikipedia dump:

  1. Corpus: the fictional pages are the ones whose <page> tag carries an
     explicit MediaWiki xmlns attribute. They are cleaned, chunked by section,
     indexed with BM25 and embedded (embeddings are cached on disk; if
     embedding fails, ranking falls back to BM25 alone and the result is
     marked degraded).
  2. Coarse recall: BM25 + vector search fused with reciprocal rank fusion.
  3. Multi-hop loop (max 4 hops): retrieve -> extract entities -> next hop.
  4. IDK signals (no recall / target field empty / dangling link) are
     collected as hints, never as an early return.
  5. Generate a short answer with an evidence chain of (citation, quote) pairs.
  6. Check each quote against the passage it cites, then ask an LLM whether
     the cited passages entail the answer.
  7. Fallback: re-ask once with every fictional page in context. The fallback
     also runs when the retrieval stage raised. If that answer is still
     unsupported, return "I don't know".

answer() keeps the task's contract (returns a string, never raises).
answer_detailed() returns the same text plus how it was produced (mode) and
any error, so callers can tell a real abstention from a broken pipeline.
"""
import base64
import difflib
import hashlib
import html
import json
import math
import mmap
import os
import random
import re
import sys
import tempfile
import threading
import time
from array import array
from collections import Counter
from dataclasses import dataclass

IDK = "I don't know"
PAGE_MARKER = b'<page xmlns="http://www.mediawiki.org/xml/export-0.11/"'
ANSWER_MODEL = os.environ.get("ANSWER_MODEL", "gpt-4.1")
EMBED_MODEL = os.environ.get("EMBED_MODEL", "text-embedding-3-small")
DEBUG = bool(os.environ.get("ANSWER_DEBUG"))

MAX_HOPS = 4
TOP_K = 6
RRF_K = 60
CHUNK_CHARS = 1000
MIN_COSINE = 0.5  # best chunk cosine below this means "no recall" (BM25 always overlaps on common words)
BM25_K1, BM25_B = 1.5, 0.75
PLANNER_EVIDENCE_CHARS = 100_000  # the planner sees at most this much evidence per hop
MAX_AMBIGUOUS = 4                 # a planner entity matching more titles than this is too vague to follow
MIN_QUOTE_TOKENS = 3              # a supporting quote must carry at least this many words

# Retries live in two layers with a known worst case: the SDK retries each request
# SDK_RETRIES times, and _chat_json retries the whole call once per entry in
# CHAT_RETRY_SLEEPS. Worst case per logical call: (SDK_RETRIES + 1) * (3 + 1) = 12
# requests, each capped at REQUEST_TIMEOUT_S.
SDK_RETRIES = 2
REQUEST_TIMEOUT_S = 45
CHAT_RETRY_SLEEPS = (5, 15, 30)

# Answer modes reported by answer_detailed().
MODE_RAG = "rag"                    # answered from retrieved evidence
MODE_FULL_CONTEXT = "full_context"  # answered by the all-pages fallback
MODE_ABSTAIN = "abstain"            # the fallback ran and found no supported answer
MODE_ERROR = "error"                # a stage raised and no stage produced an answer

SKIP_SECTIONS = {"references", "external links", "see also", "further reading", "notes"}
HONORIFICS = ("dr. ", "sir ", "captain ", "professor ", "prof. ", "lady ", "lord ")
MONTHS = ["January", "February", "March", "April", "May", "June", "July",
          "August", "September", "October", "November", "December"]
STOPWORDS = set("""
a an and are as at be been by did do does for from had has have how in is it its
of on or that the their them they this to was were what when where which who whom
whose why with would there these those than then into about after before during
""".split())
# Templates that carry no article prose (citations, navigation, maintenance tags).
# Any other template keeps its positional arguments, so an unknown template never
# silently deletes text.
DROP_TEMPLATES = ("cite", "citation", "reflist", "refn", "efn", "sfn", "harv", "main", "see also",
                  "further", "portal", "commons", "authority control", "defaultsort", "navbox",
                  "use dmy", "use mdy", "pp-", "good article", "featured article", "clear",
                  "toc", "notelist", "webarchive", "dead link", "fact")

_sleep = time.sleep  # replaced in tests


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class AnswerResult:
    text: str
    mode: str                 # one of the MODE_* constants
    error: str | None = None  # first failure, set even when a later stage recovered
    degraded: bool = False    # some ranking ran on BM25 alone because embeddings were unavailable


@dataclass(frozen=True)
class SourcePage:
    """One fictional page: the raw wikitext and the cleaned text answer() reads."""
    title: str
    raw: str
    text: str
    links: frozenset


# ---------------------------------------------------------------------------
# Corpus: extraction, cleaning, chunking, indexing
# ---------------------------------------------------------------------------

@dataclass(frozen=True, eq=False)
class Chunk:
    id: str
    title: str
    text: str
    tf: Counter
    length: int
    vec: array = None


@dataclass(frozen=True, eq=False)
class Corpus:
    titles: list
    chunks: list
    by_title: dict      # title -> [Chunk]
    aliases: dict       # lowercased name -> title
    link_targets: set   # lowercased wikilink targets found in any page
    idf: dict
    avgdl: float
    has_vectors: bool


def _extract_pages(file_path):
    """Return [(title, wikitext)] for every page tagged with PAGE_MARKER.
    A title that occurs twice keeps its last occurrence."""
    pages = {}
    with open(file_path, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
        pos = mm.find(PAGE_MARKER)
        while pos != -1:
            end = mm.find(b"</page>", pos)
            if end == -1:
                raise ValueError(f"unterminated <page> at byte {pos} in {file_path}")
            raw = mm[pos:end].decode("utf-8", errors="replace")
            title = re.search(r"<title>(.*?)</title>", raw, re.S)
            text = re.search(r"<text[^>]*>(.*?)</text>", raw, re.S)
            if not (title and text):
                raise ValueError(f"page at byte {pos} in {file_path} has no <title> or <text>")
            pages[html.unescape(title.group(1)).strip()] = html.unescape(text.group(1))
            pos = mm.find(PAGE_MARKER, end)
    if not pages:
        raise RuntimeError(f"no fictional pages found in {file_path}")
    return list(pages.items())


def _render_template(match):
    parts = [p.strip() for p in match.group(1).split("|")]
    name = parts[0].lower()
    args = [p for p in parts[1:] if p and "=" not in p]
    if name.startswith(("infobox", "speciesbox", "taxobox")):
        fields = []
        for part in parts[1:]:
            key, sep, value = part.partition("=")
            if sep and value.strip():
                fields.append(f"{key.strip().replace('_', ' ')}: {value.strip()}")
        return "\n\n" + "\n".join(fields) + "\n\n"
    if name.startswith(DROP_TEMPLATES) or name.endswith("stub"):
        return ""
    if name == "short description" and args:
        return f"Short description: {args[0]}."
    if name == "coord" and len(args) >= 2 and all(re.fullmatch(r"-?\d+(\.\d+)?", a) for a in args[:2]):
        latlon = f"{args[0]}, {args[1]}"
        return f"Coordinates: {latlon}." if "display=title" in parts else latlon
    if name == "convert" and len(args) >= 2:
        return f"{args[0]} {args[1]}"
    if "date" in name and len(args) >= 3 and all(a.isdigit() for a in args[:3]):
        year, month, day = args[:3]
        if 1 <= int(month) <= 12:
            return f"{int(day)} {MONTHS[int(month) - 1]} {year}"
    if name in ("url", "official website") and args:
        return args[0]
    if name in ("nasdaq", "nyse") and args:
        return f"{name.upper()}: {args[0]}"
    if name == "lang" and len(args) >= 2:   # {{lang|code|text}}
        return args[1]
    if name.startswith("lang-") and args:   # {{lang-nor|text}}
        return args[0]
    if name in ("circa", "c.") and args:
        return f"c. {args[0]}"
    return " ".join(args)  # unknown template: keep its visible text


def _clean_wikitext(raw):
    """Wikitext -> plain text. Returns (text, link_targets)."""
    text = "\n".join(line.strip() for line in raw.splitlines())
    links = {m.strip() for m in re.findall(r"\[\[([^\]|#]+)", text) if ":" not in m}
    text = re.sub(r"<ref\b[^>]*/>", "", text)
    text = re.sub(r"<ref\b[^>]*>.*?</ref>", "", text, flags=re.S)
    text = re.sub(r"\[\[(?:Category|File|Image):[^\]]*\]\]", "", text)
    text = re.sub(r"\[\[(?:[^\]|]*\|)?([^\]]+)\]\]", r"\1", text)
    while True:  # innermost templates first, so nested ones resolve
        rendered = re.sub(r"\{\{([^{}]*)\}\}", _render_template, text)
        if rendered == text:
            break
        text = rendered
    text = re.sub(r"\[https?://\S+\s+([^\]]+)\]", r"\1", text)
    text = re.sub(r"\[https?://\S+\]", "", text)
    text = re.sub(r"<br\s*/?>", ", ", text)
    text = re.sub(r"<[^>]+>", "", text)
    text = text.replace("'''", "").replace("''", "")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip(), links


def load_source_pages(file_path):
    """{title: SourcePage} for the fictional pages, parsed exactly as answer() parses them.
    The dev-set checks use this, so they test the text the pipeline actually reads."""
    pages = {}
    for title, raw in _extract_pages(file_path):
        text, links = _clean_wikitext(raw)
        pages[title] = SourcePage(title, raw, text, frozenset(links))
    return pages


def _split_sections(text):
    """Yield (section_name, body) pairs; level-3+ headings nest under level 2."""
    pieces = re.split(r"^(={2,})\s*(.*?)\s*\1\s*$", text, flags=re.M)
    yield "Introduction", pieces[0]
    parent = ""
    for i in range(1, len(pieces) - 2, 3):
        level, heading, body = len(pieces[i]), pieces[i + 1], pieces[i + 2]
        if level == 2:
            parent = heading
            name = heading
        else:
            name = f"{parent} / {heading}" if parent else heading
        if parent.lower() not in SKIP_SECTIONS:
            yield name, body


def _chunk_page(title, text):
    """Split a cleaned page into section-scoped chunks of ~CHUNK_CHARS."""
    chunks = []
    for section, body in _split_sections(text):
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", body) if p.strip()]
        buf = ""
        for para in paragraphs:
            if buf and len(buf) + len(para) > CHUNK_CHARS:
                chunks.append((section, buf))
                buf = ""
            buf = f"{buf}\n{para}" if buf else para
        if buf:
            chunks.append((section, buf))
    return [(f"{title}#{i}", f"{title} > {section}\n{body}") for i, (section, body) in enumerate(chunks)]


def _tokenize(text):
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOPWORDS]


def _aliases_for(title):
    name = title.lower()
    names = {name, re.sub(r"\s*\(.*?\)$", "", name)}
    for prefix in HONORIFICS:
        if name.startswith(prefix):
            names.add(name[len(prefix):])
    return names


def _build_corpus(file_path):
    titles, pending, aliases, link_targets = [], [], {}, set()
    for page in load_source_pages(file_path).values():
        link_targets |= {link.lower() for link in page.links}
        titles.append(page.title)
        for alias in _aliases_for(page.title):
            aliases[alias] = page.title
        for chunk_id, chunk_text in _chunk_page(page.title, page.text):
            pending.append((chunk_id, page.title, chunk_text, _tokenize(chunk_text)))
    if not pending:
        raise RuntimeError(f"fictional pages in {file_path} produced no text")

    df = Counter(t for *_, tokens in pending for t in set(tokens))
    n = len(pending)
    idf = {t: math.log(1 + (n - d + 0.5) / (d + 0.5)) for t, d in df.items()}
    avgdl = sum(len(tokens) for *_, tokens in pending) / n

    try:
        vectors = _embed_with_cache([text for _, _, text, _ in pending], file_path)
    except Exception as e:  # embeddings are optional: rank with BM25 only, and say so
        print(f"[answer] embeddings unavailable ({_error_label(e)}); ranking with BM25 only",
              file=sys.stderr)
        vectors = [None] * n

    chunks, by_title = [], {t: [] for t in titles}
    for (chunk_id, title, text, tokens), vec in zip(pending, vectors):
        chunk = Chunk(chunk_id, title, text, Counter(tokens), len(tokens), vec)
        chunks.append(chunk)
        by_title[title].append(chunk)
    return Corpus(titles, chunks, by_title, aliases, link_targets, idf, avgdl,
                  has_vectors=vectors[0] is not None)


class CorpusError(RuntimeError):
    """The corpus could not be built; raised again on every later call for the same file."""


_CORPORA = {}  # abspath -> Corpus, or the CorpusError of a build that failed
_CORPUS_LOCK = threading.Lock()


def _load_corpus(file_path):
    key = os.path.abspath(file_path)
    with _CORPUS_LOCK:
        if key not in _CORPORA:
            try:
                _CORPORA[key] = _build_corpus(key)
            except Exception as e:  # remember the failure: don't rescan 1 GB for every question
                _CORPORA[key] = CorpusError(f"corpus build failed: {_error_label(e)}")
        cached = _CORPORA[key]
    if isinstance(cached, CorpusError):
        raise cached
    return cached


# ---------------------------------------------------------------------------
# OpenAI helpers
# ---------------------------------------------------------------------------

_CLIENT = None
_CLIENT_LOCK = threading.Lock()


def _error_label(e):
    """Exception type plus HTTP status, without the message (it can echo the key)."""
    status = getattr(e, "status_code", None)
    return f"{type(e).__name__}" + (f" {status}" if status else "")


def _openai():
    global _CLIENT
    with _CLIENT_LOCK:
        if _CLIENT is None:
            import openai
            try:
                from dotenv import load_dotenv
                load_dotenv()
            except ImportError:
                pass
            _CLIENT = openai.OpenAI(max_retries=SDK_RETRIES, timeout=REQUEST_TIMEOUT_S)
        return _CLIENT


class ModelOutputError(ValueError):
    """The model returned something that is not a JSON object."""


def _chat_json(system, user):
    import openai
    transient = (openai.RateLimitError, openai.APITimeoutError, openai.APIConnectionError)
    for pause in (*CHAT_RETRY_SLEEPS, None):
        try:
            response = _openai().chat.completions.create(
                model=ANSWER_MODEL,
                temperature=0,
                response_format={"type": "json_object"},
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            )
            break
        except transient as e:
            if pause is None:
                raise
            wait = pause * random.uniform(0.5, 1.5)  # jitter: 5 threads must not retry in lockstep
            print(f"[answer] {_error_label(e)}; retrying in {wait:.0f}s", file=sys.stderr)
            _sleep(wait)
    content = response.choices[0].message.content
    try:
        result = json.loads(content or "")
    except ValueError as e:
        raise ModelOutputError("model returned invalid JSON") from e
    if not isinstance(result, dict):
        raise ModelOutputError(f"model returned JSON {type(result).__name__}, expected an object")
    return result


def _normalized(vec):
    norm = math.sqrt(sum(x * x for x in vec)) or 1.0
    return array("f", (x / norm for x in vec))


def _embed(texts):
    vectors = []
    for i in range(0, len(texts), 100):
        response = _openai().embeddings.create(model=EMBED_MODEL, input=texts[i:i + 100])
        vectors.extend(_normalized(d.embedding) for d in response.data)
    return vectors


def _embed_with_cache(texts, file_path):
    """Embed texts, reusing vectors cached on disk by content hash. The cache keeps
    only the current corpus's entries and is replaced atomically through a unique
    temp file, so concurrent writers can't corrupt it."""
    cache_dir = os.path.join(os.path.dirname(file_path), ".answer_cache")
    cache_path = os.path.join(cache_dir, "embeddings.json")
    try:
        with open(cache_path) as f:
            cache = json.load(f)
        if not isinstance(cache, dict):
            cache = {}
    except (OSError, ValueError):
        cache = {}

    keys = [hashlib.sha1(f"{EMBED_MODEL}\n{t}".encode()).hexdigest() for t in texts]
    missing = [i for i, k in enumerate(keys) if k not in cache]
    stale = set(cache) - set(keys)
    if missing:
        for i, vec in zip(missing, _embed([texts[i] for i in missing])):
            cache[keys[i]] = base64.b64encode(vec.tobytes()).decode()
    if missing or stale:
        cache = {k: cache[k] for k in keys}
        try:
            os.makedirs(cache_dir, exist_ok=True)
            fd, tmp_path = tempfile.mkstemp(dir=cache_dir, prefix="embeddings.", suffix=".tmp")
            try:
                with os.fdopen(fd, "w") as f:
                    json.dump(cache, f)
                os.replace(tmp_path, cache_path)
            except BaseException:
                os.unlink(tmp_path)
                raise
        except OSError as e:
            print(f"[answer] could not write embedding cache: {_error_label(e)}", file=sys.stderr)

    vectors = []
    for k in keys:
        vec = array("f")
        vec.frombytes(base64.b64decode(cache[k]))
        vectors.append(vec)
    return vectors


# ---------------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------------

def _bm25_scores(corpus, query):
    terms = set(_tokenize(query))
    scores = []
    for chunk in corpus.chunks:
        score = 0.0
        for t in terms:
            tf = chunk.tf.get(t)
            if tf:
                norm = 1 - BM25_B + BM25_B * chunk.length / corpus.avgdl
                score += corpus.idf[t] * tf * (BM25_K1 + 1) / (tf + BM25_K1 * norm)
        scores.append(score)
    return scores


def _query_cosines(corpus, query):
    """Cosine of the query against every chunk, or None if vectors are unavailable."""
    if not corpus.has_vectors:
        return None
    try:
        qvec = _embed([query])[0]
    except Exception as e:
        print(f"[answer] query embedding failed ({_error_label(e)}); ranking with BM25 only",
              file=sys.stderr)
        return None
    return [sum(a * b for a, b in zip(qvec, c.vec)) for c in corpus.chunks]


@dataclass(frozen=True)
class SearchResult:
    chunks: list
    recalled: bool | None  # None: no vectors, so "nothing matched" can't be judged
    used_vectors: bool


def _hybrid_search(corpus, query, k=TOP_K):
    """BM25 + cosine rankings fused with RRF, or BM25 alone when the query can't
    be embedded. BM25 matches almost any query on common words, so without
    vectors recall is reported as unknown (None) rather than as found."""
    bm25 = _bm25_scores(corpus, query)
    rankings = [sorted((i for i, s in enumerate(bm25) if s > 0), key=lambda i: -bm25[i])]
    cosine = _query_cosines(corpus, query)
    recalled = None
    if cosine is not None:
        rankings.append(sorted(range(len(cosine)), key=lambda i: -cosine[i]))
        recalled = max(cosine) >= MIN_COSINE

    fused = Counter()
    for ranking in rankings:
        for rank, i in enumerate(ranking[:50]):
            fused[i] += 1 / (RRF_K + rank + 1)
    return SearchResult([corpus.chunks[i] for i, _ in fused.most_common(k)], recalled,
                        cosine is not None)


def _resolve_entity(corpus, name):
    """Map an entity name to the page titles it can mean: [] when no page matches,
    several titles when the name is ambiguous. Partial matches respect word boundaries."""
    name = " ".join(name.split()).lower()
    if name in corpus.aliases:
        return [corpus.aliases[name]]
    if len(name) < 5:
        return []
    pattern = re.compile(rf"\b{re.escape(name)}\b")
    return [t for t in corpus.titles
            if pattern.search(t.lower()) or re.search(rf"\b{re.escape(t.lower())}\b", name)]


def _titles_in_question(corpus, question):
    q = question.lower()
    return {title for alias, title in corpus.aliases.items()
            if len(alias) >= 4 and re.search(rf"\b{re.escape(alias)}\b", q)}


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

PLANNER_SYSTEM = """You plan retrieval for a question-answering system over a small encyclopedia of fictional articles. Questions may need several hops (e.g. find where an event happened, then a species endemic to that place, then that species' population).

You get the question, the list of article titles, and the evidence retrieved so far. Work out what the evidence has established and what is still missing. Use only the evidence, never outside knowledge.

Return a JSON object:
{
  "target_field": "the exact fact the question asks for, e.g. 'current population estimate of <species>'",
  "known": "one or two sentences on what the evidence has established along the chain so far",
  "resolved": true only if the evidence explicitly states every link of the chain and the final answer (no link inferred from loose or indirect wording), else false,
  "next_entities": ["entities whose article should be read next; use the exact title from the list when one matches"],
  "next_query": "a short keyword search query for the next missing fact, or null if there is nothing left to look up",
  "field_missing": true if the article about the final target entity is in the evidence but does not state the requested fact, else false
}"""

# Four pages have an infobox that contradicts their body (archive/CONTRACT.md, A7).
CONFLICT_RULE = ("If an article's infobox and its body text disagree, prefer the version that another "
                 "article confirms; if no other article speaks to it, prefer the body text. A conflict is "
                 "not a reason to answer \"I don't know\".")

ANSWER_SYSTEM = f"""You answer questions using only the evidence passages, which come from an encyclopedia of fictional articles. Never use outside knowledge: the articles are fictional and may contradict the real world.

Rules:
- Every entity and premise in the question must match the evidence. If the question asks about something the evidence does not mention, or its premise contradicts the evidence, answer "I don't know".
- If the requested fact is not explicitly stated for that exact entity, answer "I don't know". Do not guess, estimate, or borrow the fact from a similar entity.
- {CONFLICT_RULE}
- For multi-hop questions, follow the chain through the evidence and answer with the final fact.
- Give the shortest answer that fully answers the question (a name, number, date, place or short phrase), worded as in the source. No explanation.
- Retrieval signals, if given, are hints from the search step and can be false alarms; trust the evidence.

First write out the chain of evidence, then the answer. The chain has one step per link, starting from the entity the question names and ending with the passage that states the answer, so that the whole chain can be checked from the quotes alone. A single-hop question has one step. Every step needs both a citation and a quote, and the quote must come from the passage it cites. If the answer is "I don't know", the chain may be empty.

Return a JSON object:
{{
  "chain": [
    {{"fact": "one link, e.g. 'The expedition launched from Aethermist Valley'", "citation": "passage id", "quote": "the verbatim sentence from that passage stating this link"}}
  ],
  "answer": "the answer, or I don't know"
}}"""

ENTAIL_SYSTEM = f"""You verify answers produced by a question-answering system over fictional articles. Decide whether the source passages, read on their own, support the proposed answer to the question.

Supported: the passages explicitly state the answer for the exact entity and attribute the question asks about (following any chain of hops the question describes), and the question's premises match the passages. Minor wording or formatting differences are fine (e.g. "fewer than 3,000 individuals" supports "3000").
Unsupported: the answer is absent from the passages, taken from a different entity, contradicted, or depends on outside knowledge.
{CONFLICT_RULE}

Return a JSON object: {{"supported": true or false, "reason": "brief explanation"}}"""


def _format_evidence(chunks):
    return "\n\n".join(f"[{c.id}]\n{c.text}" for c in chunks)


# ---------------------------------------------------------------------------
# Pipeline steps
# ---------------------------------------------------------------------------

class _Trace:
    _print_lock = threading.Lock()

    def __init__(self, question):
        self.lines = [f"Q: {question}"]
        self.degraded = False

    def log(self, msg):
        self.lines.append(f"  {msg}")

    def flush(self):
        if DEBUG:
            with self._print_lock:
                print("\n".join(self.lines), file=sys.stderr, flush=True)


def _str_list(value):
    """A planner field that should be a list of names: keep only non-empty strings."""
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, list):
        return []
    return [v.strip() for v in value if isinstance(v, str) and v.strip()]


def _str_or_none(value):
    return value.strip() if isinstance(value, str) and value.strip() else None


def _planner_evidence(evidence, pinned_ids):
    """Evidence for the planner within PLANNER_EVIDENCE_CHARS: the pages the question
    names first, then the most recently added chunks. Returned in insertion order,
    with the number of chunks left out."""
    chunks = list(evidence.values())
    keep, used = set(), 0
    order = [c for c in chunks if c.id in pinned_ids] + [c for c in reversed(chunks) if c.id not in pinned_ids]
    for c in order:
        if keep and used + len(c.text) > PLANNER_EVIDENCE_CHARS:
            continue
        keep.add(c.id)
        used += len(c.text)
    return [c for c in chunks if c.id in keep], len(chunks) - len(keep)


def _multi_hop(question, corpus, trace):
    """Steps 2-4: coarse recall, hop loop, IDK signal collection."""
    evidence, signals = {}, []

    def add(chunks):
        new = False
        for c in chunks:
            if c.id not in evidence:
                evidence[c.id] = c
                new = True
        return new

    for title in _titles_in_question(corpus, question):
        add(corpus.by_title[title])
    pinned = set(evidence)

    query, plan = question, {}
    for hop in range(MAX_HOPS):
        search = _hybrid_search(corpus, query)
        add(search.chunks)
        # Pages are small, so read the whole article behind the best hits:
        # bridging facts often sit in a neighbouring chunk that ranks lower.
        for title in dict.fromkeys(c.title for c in search.chunks[:3]):
            add(corpus.by_title[title])
        if search.recalled is False:
            signals.append(f"no_recall: nothing in the corpus matched the search '{query}'")
        if not search.used_vectors:
            trace.degraded = True
        trace.log(f"hop {hop}: query={query!r} hits={[c.id for c in search.chunks]} "
                  f"recalled={search.recalled}" + ("" if search.used_vectors else " (BM25 only)"))

        shown, dropped = _planner_evidence(evidence, pinned)
        if dropped:
            trace.log(f"  planner evidence capped: {dropped} older chunks left out")
        plan = _chat_json(
            PLANNER_SYSTEM,
            f"Question: {question}\n\nArticle titles: {'; '.join(corpus.titles)}\n\n"
            f"Evidence:\n{_format_evidence(shown)}",
        )
        trace.log(f"  plan: {json.dumps(plan, ensure_ascii=False)}")

        new_pages = False
        for entity in _str_list(plan.get("next_entities")):
            titles = _resolve_entity(corpus, entity)
            if len(titles) > MAX_AMBIGUOUS:
                trace.log(f"  entity {entity!r} matches {len(titles)} titles; too vague to follow")
                continue
            if len(titles) > 1:
                trace.log(f"  entity {entity!r} is ambiguous: {titles}")
            for title in titles:
                new_pages |= add(corpus.by_title[title])
            if not titles:
                linked = entity.lower() in corpus.link_targets
                signals.append(f"dangling_link: '{entity}' has no article"
                               + (" although other articles link to it" if linked else ""))
        if plan.get("resolved") is True:
            break
        query = _str_or_none(plan.get("next_query"))
        if not query and not new_pages:
            break
        query = query or question

    # Earlier hops often report the field missing before the right page is read,
    # so only the final plan's view counts.
    if plan.get("field_missing") is True and plan.get("resolved") is not True:
        target = _str_or_none(plan.get("target_field")) or "the requested fact"
        signals.append(f"target_field_empty: '{target}' is not stated "
                       "in the article about the target entity")
    return list(evidence.values()), list(dict.fromkeys(signals))


@dataclass(frozen=True)
class Draft:
    answer: str
    steps: tuple  # ((citation, quote), ...); a step missing one part keeps "" there and fails the check


def _generate(question, chunks, signals):
    """Step 5: answer + evidence chain of (citation, quote) pairs."""
    user = f"Question: {question}\n\nEvidence:\n{_format_evidence(chunks)}"
    if signals:
        user += "\n\nRetrieval signals:\n" + "\n".join(f"- {s}" for s in signals)
    result = _chat_json(ANSWER_SYSTEM, user)
    answer_text = _str_or_none(result.get("answer")) or IDK
    chain = result.get("chain")
    steps = []
    for step in chain if isinstance(chain, list) else []:
        if not isinstance(step, dict):
            continue
        citation, quote = _str_or_none(step.get("citation")), _str_or_none(step.get("quote"))
        if citation is None and quote is None:
            continue
        steps.append((citation or "", quote or ""))
    return Draft(answer_text, tuple(steps))


def _is_idk(text):
    t = text.strip().lower().rstrip(".")
    return not t or "don't know" in t or "do not know" in t or t in {"unknown", "n/a", "not stated"}


def _norm(text):
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))


def squash(text):
    """Case-, punctuation- and whitespace-free form of text, for verbatim checks."""
    return _norm(text).replace(" ", "")


def _quote_found(quote, source):
    """True if quote has at least MIN_QUOTE_TOKENS words and every '...'-separated
    fragment of it occurs (allowing ~10% drift) in the normalised source text."""
    if len(_norm(quote).split()) < MIN_QUOTE_TOKENS:
        return False
    for fragment in re.split(r"\.\.\.|…", quote):
        fragment = _norm(fragment)
        if not fragment or fragment in source:
            continue
        match = difflib.SequenceMatcher(None, fragment, source, autojunk=False).find_longest_match(
            0, len(fragment), 0, len(source))
        if match.size < 0.9 * len(fragment):
            return False
    return True


def _entailed(question, draft, shown, trace, label):
    """Step 6: every quote must come from the passage it cites, and that passage must
    have been among the evidence shown to the model; then an LLM entailment check."""
    by_id = {c.id: c for c in shown}
    if not draft.steps:
        trace.log(f"{label}: no evidence chain")
        return False
    bad = [(cid, q) for cid, q in draft.steps
           if cid not in by_id or not _quote_found(q, _norm(by_id[cid].text))]
    if bad:
        trace.log(f"{label}: steps not backed by their cited passage: {bad}")
        return False
    cited = [by_id[cid] for cid in dict.fromkeys(cid for cid, _ in draft.steps)]
    verdict = _chat_json(
        ENTAIL_SYSTEM,
        f"Question: {question}\nProposed answer: {draft.answer}\n\n"
        f"Source passages:\n{_format_evidence(cited)}",
    )
    trace.log(f"{label}: entailment={json.dumps(verdict, ensure_ascii=False)}")
    return verdict.get("supported") is True


def answer_detailed(question: str, file_path: str) -> AnswerResult:
    """Like answer(), but also says which stage produced the text and what failed.
    A failure in the retrieval stage still runs the full-context fallback."""
    trace = _Trace(question)
    errors = []

    def failed(stage, e):
        label = f"{stage}: {_error_label(e)}"
        errors.append(label)
        trace.log(f"error in {label}")

    try:
        try:
            corpus = _load_corpus(file_path)
        except Exception as e:
            failed("corpus", e)
            return AnswerResult(IDK, MODE_ERROR, errors[0])

        signals = []
        try:
            evidence, signals = _multi_hop(question, corpus, trace)
            trace.log(f"signals: {signals}")
            draft = _generate(question, evidence, signals)
            trace.log(f"rag answer: {draft}")
            if not _is_idk(draft.answer) and _entailed(question, draft, evidence, trace, "rag"):
                return AnswerResult(draft.answer, MODE_RAG, None, trace.degraded)
        except Exception as e:
            failed("rag", e)

        degraded = trace.degraded or not corpus.has_vectors
        first_error = errors[0] if errors else None
        try:
            draft = _generate(question, corpus.chunks, signals)
            trace.log(f"full-context answer: {draft}")
            if not _is_idk(draft.answer) and _entailed(question, draft, corpus.chunks, trace, "full-context"):
                return AnswerResult(draft.answer, MODE_FULL_CONTEXT, first_error, degraded)
            return AnswerResult(IDK, MODE_ABSTAIN, first_error, degraded)
        except Exception as e:
            failed("full_context", e)
            return AnswerResult(IDK, MODE_ERROR, "; ".join(errors), degraded)
    finally:
        trace.flush()


def answer(question: str, file_path: str) -> str:
    """
    Answer questions based on information in the Wikipedia articles file.

    Args:
        question: The question to answer
        file_path: Path to the file containing Wikipedia articles

    Returns:
        The answer to the question, or "I don't know" if unanswerable.
        Never raises. A pipeline failure is reported on stderr and by
        answer_detailed(), so it can't pass for a real abstention.
    """
    result = answer_detailed(question, file_path)
    if result.error:
        print(f"[answer] {result.mode} ({result.error}) for: {question[:80]}", file=sys.stderr)
    return result.text


# Example questions to help you develop and test your solution.
# The graded evaluation uses a separate encrypted set of questions -- these
# two examples are illustrative only and will NOT appear in that set.
EXAMPLES = [
    {
        "question": "What do the Norathi people call the Aethermist Valley?",
        "answer": "Skyfather's Breath",
        "difficulty": "easy",
    },
    {
        "question": (
            "What is the current population estimate of the species that is "
            "endemic to the valley from which the Lunar Cartography Expedition "
            "was launched?"
        ),
        "answer": "3000",
        "difficulty": "hard",
    },
]


if __name__ == "__main__":
    from data_paths import DATA_XML, missing_data_message
    from evaluator import Evaluator

    if not os.path.exists(DATA_XML):
        print(missing_data_message())
        sys.exit(1)

    evaluator = Evaluator(EXAMPLES, verbose=True)
    evaluator.run_evaluation(answer, DATA_XML, max_workers=5)
