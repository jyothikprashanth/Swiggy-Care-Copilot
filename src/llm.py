"""Part D: prompt builder, deterministic mock LLM and the grounded answer() function.

mock_llm never calls any network service: it parses the Context section of the prompt and
builds the answer only from the FIRST context chunk, ending with that chunk's source tag.
"""
import re
from pathlib import Path

from src.text import preprocess

ROOT = Path(__file__).resolve().parents[1]
SYSTEM_PROMPT_PATH = ROOT / "prompts" / "system_prompt.md"
NO_POLICY = "No policy found for this question."
INSUFFICIENT = "INSUFFICIENT CONTEXT: no policy chunk reached the minimum similarity score."
MAX_WORDS = 80

# Minimum top-1 cosine score for the context to count as sufficient. Chosen from the evidence in
# docs/rag_report.md (section 6): it lies between the highest out-of-scope top-1 score and the
# lowest in-scope top-1 score.
MIN_SCORE = 0.20


def _static_sections():
    text = SYSTEM_PROMPT_PATH.read_text(encoding="utf-8")
    parts = re.split(r"^## (\w+)\s*$", text, flags=re.M)
    return {parts[i]: parts[i + 1].strip() for i in range(1, len(parts), 2)}


def format_chunk(chunk):
    """One context line: '[TAG] text' with the policy heading turned into 'Title:'."""
    tag = chunk.get("tag") or chunk.get("policy_id") or chunk.get("chunk_id")
    text = chunk["text"].strip()
    text = re.sub(r"^## P\d{2} - (.+?)\n+", r"\1: ", text)
    return f"[{tag}] " + " ".join(text.split())


def build_prompt(query, chunks, history=None):
    """Return ONE prompt string with labelled sections Goal, Context, History, Constraint,
    Format, Example and Question. `chunks` are dicts with 'text' and a source tag
    ('policy_id', or 'tag' such as 'MEMORY'); an empty list marks the context as insufficient.
    `history` is optional text (key facts, buffer view, recalled turns) from the agent's memory."""
    s = _static_sections()
    context = "\n".join(format_chunk(c) for c in chunks) if chunks else INSUFFICIENT
    return "\n\n".join([
        "## Goal\n" + s["Goal"],
        "## Context\n" + context,
        "## History\n" + (history.strip() if history else "(none)"),
        "## Constraint\n" + s["Constraint"],
        "## Format\n" + s["Format"],
        "## Example\n" + s["Example"],
        "## Question\n" + str(query).strip(),
    ])


def _section(prompt, name):
    m = re.search(rf"^## {name}\n(.*?)(?=^## \w+\n|\Z)", prompt, flags=re.M | re.S)
    return m.group(1).strip() if m else ""


def mock_llm(prompt):
    """Deterministic stand-in for an LLM. Uses only the first Context chunk: for a policy chunk it
    keeps the (at most two) sentences that share the most words with the Question, in their original
    order; for a [MEMORY] or tool chunk it keeps the whole chunk. Returns exactly NO_POLICY when the
    context is marked insufficient."""
    context = _section(prompt, "Context")
    if not context or context.startswith("INSUFFICIENT CONTEXT"):
        return NO_POLICY
    first = context.splitlines()[0]
    m = re.match(r"^\[([^\]]+)\]\s*(.*)$", first)
    if not m:
        return NO_POLICY
    tag, body = m.group(1), m.group(2)
    if re.fullmatch(r"P\d{2}", tag):
        body = body.split(": ", 1)[1] if ": " in body else body
        sentences = [x.strip() for x in re.split(r"(?<=\.)\s+", body) if x.strip()]
        q = set(preprocess(_section(prompt, "Question")))
        scores = [len(q & set(preprocess(x))) for x in sentences]
        if max(scores) == 0:
            keep = list(range(min(2, len(sentences))))
        else:
            ranked = sorted(range(len(sentences)), key=lambda i: (-scores[i], i))[:2]
            keep = sorted(i for i in ranked if scores[i] > 0)
        body = " ".join(sentences[i] for i in keep)
    words = body.split()
    if len(words) > MAX_WORDS - 2:
        body = " ".join(words[:MAX_WORDS - 2]).rstrip(",;") + "..."
    return f"{body} [{tag}]"


def answer(query, k=3, min_score=None):
    """Retrieve the top-k policy chunks, decide sufficiency with MIN_SCORE on the top-1 cosine score,
    build the prompt and call mock_llm. Returns a dict with the answer and the evidence."""
    from src.rag import retrieve
    min_score = MIN_SCORE if min_score is None else min_score
    chunks = retrieve(query, k=k)
    top = chunks[0]["score"] if chunks else 0.0
    sufficient = top >= min_score
    prompt = build_prompt(query, chunks if sufficient else [])
    return {"answer": mock_llm(prompt), "top_score": top, "top_policy": chunks[0]["policy_id"] if chunks else None,
            "sufficient": sufficient, "chunks": chunks, "prompt": prompt}
