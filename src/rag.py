"""Part D: chunking, embeddings, a plain-file vector store and retrieval over the policy handbook.

Run from the repository root:  python -m src.rag
Builds data/processed/policy_store_sections.jsonl and data/processed/policy_store_fixed.jsonl.
"""
import json
import re
from pathlib import Path

import numpy as np

from src.text import clean_text, get_encoder
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

ROOT = Path(__file__).resolve().parents[1]
POLICIES = ROOT / "data" / "raw" / "policies.md"
SECTION_STORE = ROOT / "data" / "processed" / "policy_store_sections.jsonl"
FIXED_STORE = ROOT / "data" / "processed" / "policy_store_fixed.jsonl"
FIXED_SIZE = 200


def handbook_text():
    return POLICIES.read_text(encoding="utf-8")


# ------------------------------------------------------------------ chunkers
def section_chunks(text=None):
    """One chunk per policy section P01..P12; each keeps its policy ID and its
    character span in the handbook."""
    text = text or handbook_text()
    chunks = []
    for m in re.finditer(r"^## (P\d{2}) - .*?(?=^## P\d{2}|\Z)", text, flags=re.M | re.S):
        chunks.append({"chunk_id": m.group(1), "policy_id": m.group(1), "text": m.group(0).strip(),
                       "start": m.start(), "end": m.start() + len(m.group(0).rstrip())})
    return chunks


def fixed_chunks(text=None, size=FIXED_SIZE):
    """Cut the whole handbook text into consecutive chunks of `size` characters."""
    text = text or handbook_text()
    return [{"chunk_id": f"F{i // size:02d}", "text": text[i:i + size], "start": i,
             "end": min(i + size, len(text))} for i in range(0, len(text), size)]


def policies_overlapping(chunk, sections):
    """Policy IDs whose section text overlaps the character span of a fixed chunk."""
    return [s["policy_id"] for s in sections if chunk["start"] < s["end"] and s["start"] < chunk["end"]]


# ------------------------------------------------------------------ similarity
def cosine_sim(a, b):
    """Cosine similarity from the dot product and the vector magnitudes."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def embed_texts(texts):
    vecs = get_encoder().encode(list(texts), convert_to_numpy=True, show_progress_bar=False)
    assert vecs.shape[1] == 384, "embedding matrix must have 384 columns"
    return vecs


# ------------------------------------------------------------------ store
def build_store(chunks, path):
    """Embed chunks and save one JSON line per chunk: chunk_id, text, vector (+ metadata)."""
    vecs = embed_texts([c["text"] for c in chunks])
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for c, v in zip(chunks, vecs):
            f.write(json.dumps({**c, "vector": [round(float(x), 7) for x in v]}) + "\n")
    return vecs


_stores = {}


def load_store(path=SECTION_STORE):
    path = Path(path)
    if path not in _stores:
        if not path.exists():
            build_all_stores()
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        _stores[path] = (rows, np.array([r["vector"] for r in rows]))
    return _stores[path]


def build_all_stores():
    build_store(section_chunks(), SECTION_STORE)
    build_store(fixed_chunks(), FIXED_STORE)
    _stores.clear()


def retrieve(query, k=3, store=SECTION_STORE):
    """Embed the query with the same model, score every chunk by cosine similarity and
    return the top-k chunks (chunk_id, text, score, policy_id if any) in descending order."""
    rows, _ = load_store(store)
    q = embed_texts([query])[0]
    scored = [{"chunk_id": r["chunk_id"], "policy_id": r.get("policy_id"), "text": r["text"],
               "score": round(cosine_sim(q, r["vector"]), 4), "start": r["start"], "end": r["end"]}
              for r in rows]
    return sorted(scored, key=lambda d: d["score"], reverse=True)[:k]


# ------------------------------------------------------------------ keyword baseline
def keywords(s):
    return {t for t in clean_text(s) if t not in ENGLISH_STOP_WORDS}


def keyword_retrieve(query, k=3, chunks=None):
    """Score each chunk by how many (lowercased, stop-word-free) query words it contains."""
    chunks = chunks or section_chunks()
    q = keywords(query)
    scored = []
    for c in chunks:
        words = set(clean_text(c["text"]))
        scored.append({**c, "score": len(q & words), "matched": sorted(q & words)})
    return sorted(scored, key=lambda d: d["score"], reverse=True)[:k]


if __name__ == "__main__":
    build_all_stores()
    print(len(section_chunks()), "section chunks;", len(fixed_chunks()), "fixed chunks")
    for r in retrieve("Can I use two coupons together?"):
        print(r["chunk_id"], r["score"])
