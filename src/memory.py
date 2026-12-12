"""Part E: conversation memory with a buffer, key facts and a vector memory."""
import re

MAX_CONTEXT_TOKENS = 150  # tokens approximated as whitespace-separated words

_NAME_RE = re.compile(r"\b(?:I am|I'm|my name is|My name is)\s+([A-Z][a-z]+)")
_CITY_RE = re.compile(r"\bfrom\s+([A-Z][a-zA-Z]+)")
_ORDER_RE = re.compile(r"\bORD\d{6}\b")


def n_tokens(text):
    return len(str(text).split())


class Memory:
    """Three parts:
    - buffer: list of {"role": "user" | "AI", "text": ...} holding every turn;
    - facts: dict with the customer's name, city and last order ID (read with .get());
    - vectors: every user turn embedded with all-MiniLM-L6-v2, stored with its turn number.
    """

    def __init__(self):
        self.buffer = []
        self.facts = {}
        self.vectors = []
        self.turn = 0

    # ---- writing
    def add_user(self, text):
        self.turn += 1
        self.buffer.append({"role": "user", "text": text, "turn": self.turn})
        self.update_facts(text)
        if str(text).strip():
            from src.rag import embed_texts
            self.vectors.append({"turn": self.turn, "text": text, "vector": embed_texts([text])[0]})
        return self.turn

    def add_ai(self, text):
        self.buffer.append({"role": "AI", "text": text, "turn": self.turn})

    def update_facts(self, text):
        text = str(text)
        m = _NAME_RE.search(text)
        if m:
            self.facts["name"] = m.group(1)
        m = _CITY_RE.search(text)
        if m:
            self.facts["city"] = m.group(1)
        ids = _ORDER_RE.findall(text)
        if ids:
            self.facts["last_order_id"] = ids[-1]

    # ---- reading
    def get_fact(self, key, default=None):
        return self.facts.get(key, default)

    def recall(self, query, k=2, before_turn=None):
        """Return the k most similar past user turns (turn, text, score) by cosine similarity."""
        from src.rag import cosine_sim, embed_texts
        pool = [v for v in self.vectors if before_turn is None or v["turn"] < before_turn]
        if not pool or not str(query).strip():
            return []
        q = embed_texts([query])[0]
        scored = [{"turn": v["turn"], "text": v["text"], "score": round(cosine_sim(q, v["vector"]), 4)} for v in pool]
        return sorted(scored, key=lambda d: d["score"], reverse=True)[:k]

    def history_for_prompt(self):
        """The most recent buffer entries whose total size fits MAX_CONTEXT_TOKENS. Older entries are
        dropped from this view only; they stay in the buffer, the vector memory and the key facts."""
        view, used = [], 0
        for entry in reversed(self.buffer):
            size = n_tokens(entry["text"])
            if used + size > MAX_CONTEXT_TOKENS:
                break
            view.insert(0, entry)
            used += size
        dropped = len(self.buffer) - len(view)
        return {"turns": view, "tokens": used, "dropped": dropped > 0, "dropped_entries": dropped,
                "oldest_turn_in_view": view[0]["turn"] if view else None}

    def facts_text(self):
        return (f"name={self.facts.get('name', 'unknown')}; city={self.facts.get('city', 'unknown')}; "
                f"last_order_id={self.facts.get('last_order_id', 'none')}")
