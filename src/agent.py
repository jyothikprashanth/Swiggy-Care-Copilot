"""Part E: the care agent loop  Perceive -> Reason -> Act -> Observe.

run_agent(message, session) returns {"answer": ..., "trace": [...], ...}. Every trace entry has the
keys thought, action, action_input and observation. The rule table below is documented in
docs/agent_report.md and is the only place tools are chosen.

Rule table (checked in this order):
  R0 empty / whitespace-only message           -> refuse politely, no tool
  R1 order-like token that is not ORD + 6 digits -> refuse politely, no tool
  R2 greeting / self-introduction, no question  -> greet from key facts, no tool
  R3 memory question ("remind me", "what did I ask", "my name", "which order")
                                                -> no tool; [MEMORY] chunk from key facts or recall
  R4 well-formed order ID in the message        -> get_order_details; if not found refuse (no other tool);
                                                   else check_delay_compensation; + predict_refund_risk
                                                   when the message is about a refund
  R5 no ID, message about lateness/compensation, and a remembered order ID
                                                -> same as R4 with the remembered order ID
  R6 anything else (policy questions)           -> search_policy; MIN_SCORE decides sufficiency
"""
import re

from src.llm import MIN_SCORE, build_prompt, mock_llm
from src.memory import Memory
from src.text import classify_ticket
from src.tools import check_delay_compensation, get_order_details, predict_refund_risk, search_policy

ORDER_TOKEN_RE = re.compile(r"\bORD\d\w*")  # ORD followed by a digit; validated below
VALID_ID_RE = re.compile(r"^ORD\d{6}$")
MEMORY_Q_RE = re.compile(r"\b(remind me|what did i (ask|say)|earlier|my name|which order)\b", re.IGNORECASE)
RECALL_Q_RE = re.compile(r"\b(what did i (ask|say)|earlier)\b", re.IGNORECASE)
LATENESS_RE = re.compile(r"\b(late|delay\w*|compensat\w*|wait\w*|credit)\b", re.IGNORECASE)
REFUND_RE = re.compile(r"\brefund\w*\b", re.IGNORECASE)
GREETING_RE = re.compile(r"^\s*(hi|hello|hey)\b|\b(i am|my name is)\s+[A-Z]", re.IGNORECASE)


def _entry(thought, action, action_input, observation):
    return {"thought": thought, "action": action, "action_input": action_input, "observation": observation}


def _compensation_sentence(c):
    d = c["delay_min"]
    if c["compensation_inr"] > 0:
        return (f"Order {c['order_id']} was promised in {c['promised_eta_min']} minutes and delivered in "
                f"{c['actual_delivery_min']} minutes, a delay of {d} minutes, so under policy P01 you receive a "
                f"INR {c['compensation_inr']} wallet credit, added automatically within 24 hours")
    late = f"a delay of {d} minutes" if d > 0 else f"{abs(d)} minutes early" if d < 0 else "exactly on time"
    return (f"Order {c['order_id']} was promised in {c['promised_eta_min']} minutes and delivered in "
            f"{c['actual_delivery_min']} minutes ({late}), and policy P01 gives a credit only from a 30 minute "
            f"delay, so the compensation is INR 0")


def run_agent(message, session=None):
    """Run one turn of the care agent. `session` is a Memory object (a new one if None)."""
    session = session if session is not None else Memory()
    text = message if isinstance(message, str) else ""
    trace, tools_called = [], []

    # ---------------- Perceive
    tokens = ORDER_TOKEN_RE.findall(text)
    order_id = tokens[0] if tokens else None
    if text.strip():
        category, confidence = classify_ticket(text)
    else:
        category, confidence = None, 0.0
    perceived = {"text": text, "order_id": order_id, "category": category, "confidence": round(confidence, 3)}
    trace.append(_entry("Perceive: read the message, look for an order ID, classify the ticket.",
                        "perceive", text, perceived))

    recalled = session.recall(text, k=2) if text.strip() else []   # past turns only (before adding this one)
    turn = session.add_user(text)

    def finish(answer, rule, thought, chunks=None):
        if chunks is not None:
            view = session.history_for_prompt()
            history = (f"Key facts: {session.facts_text()}\n"
                       "Buffer view:\n" + "\n".join(f"{e['role']}: {e['text']}" for e in view["turns"]) +
                       "\nRecalled turns: " + ("; ".join(f"turn {r['turn']} ({r['score']}): {r['text']}"
                                                         for r in recalled) or "none"))
            prompt = build_prompt(text, chunks, history)
            answer = mock_llm(prompt)
            trace.append(_entry(f"Observe: {thought}", "mock_llm", f"prompt with {len(chunks)} context chunk(s)", answer))
        else:
            trace.append(_entry(thought, "respond", rule, answer))
        session.add_ai(answer)
        view = session.history_for_prompt()
        return {"answer": answer, "trace": trace, "tools_called": tools_called, "rule": rule, "turn": turn,
                "perceived": perceived, "facts": dict(session.facts), "recalled": recalled,
                "buffer_tokens": view["tokens"], "buffer_dropped": view["dropped"],
                "dropped_entries": view["dropped_entries"], "oldest_turn_in_view": view["oldest_turn_in_view"]}

    def act(tool, arg, thought):
        result = tool(arg)
        tools_called.append(tool.__name__)
        trace.append(_entry(thought, tool.__name__, arg, result))
        return result

    # ---------------- Reason (validate before acting, then the rule table)
    if not text.strip():
        return finish("I'm sorry, I didn't receive any message. Could you please tell me how I can help?",
                      "R0", "Thought: the message is empty, so I refuse politely without calling any tool.")
    if order_id and not VALID_ID_RE.match(order_id):
        return finish(f"I'm sorry, '{order_id}' doesn't look like a valid order ID. Order IDs are ORD followed by "
                      "exactly six digits, for example ORD000123. Could you please check and send it again?",
                      "R1", f"Thought: {order_id} is malformed, so I refuse politely without calling any tool.")
    if not order_id and GREETING_RE.search(text) and "?" not in text:
        name = session.get_fact("name")
        city = session.get_fact("city")
        greet = (f"Hello {name}" if name else "Hello") + (f" from {city}" if city else "") + \
                ", welcome to Swiggy care. How can I help you today?"
        return finish(None, "R2", "Thought: greeting with no question; reply from key facts, no tool.",
                      [{"tag": "MEMORY", "text": greet}])
    if MEMORY_Q_RE.search(text) and not order_id:
        if RECALL_Q_RE.search(text) and recalled:
            r = recalled[0]
            chunk = (f"Earlier, in turn {r['turn']}, you asked '{r['text']}' (recalled from vector memory, "
                     f"similarity {r['score']})")
            thought = f"Thought: memory question about an earlier turn; use vector-memory recall (turn {r['turn']})."
        else:
            name = session.get_fact("name", "not told yet")
            last = session.get_fact("last_order_id", "no order yet")
            city = session.get_fact("city")
            chunk = (f"Your name is {name}" + (f" from {city}" if city else "") +
                     f", and the order you complained about is {last} (from key facts)")
            thought = "Thought: memory question about name/order; answer from key facts."
        trace.append(_entry(thought, "memory_lookup", text, chunk))
        return finish(None, "R3", "answer built from the [MEMORY] chunk.", [{"tag": "MEMORY", "text": chunk}])

    use_id, rule = None, None
    if order_id:
        use_id, rule = order_id, "R4"
        why = f"Thought: message contains well-formed order ID {order_id}; look it up and apply P01."
    elif LATENESS_RE.search(text) and session.get_fact("last_order_id"):
        use_id, rule = session.get_fact("last_order_id"), "R5"
        why = f"Thought: no ID in the message but it is about lateness/compensation; use remembered order {use_id}."

    # ---------------- Act + Observe
    if use_id:
        details = act(get_order_details, use_id, why)
        if "error" in details:
            return finish(f"I'm sorry, I couldn't find order {use_id} in our records. Could you please check the "
                          "order ID and try again?", rule, "Thought: the order was not found, so I stop and refuse "
                          "politely without calling any other tool.")
        comp = act(check_delay_compensation, use_id, "Thought: apply policy P01 to the delay.")
        chunks = [{"tag": "P01", "text": _compensation_sentence(comp)}]
        if REFUND_RE.search(text) or category == "refund_status":
            risk = act(predict_refund_risk, use_id, "Thought: the message is about a refund; check refund risk.")
            chunks.append({"tag": "TOOL", "text": f"predict_refund_risk: {risk}"})
        chunks.append({"tag": "TOOL", "text": f"get_order_details: {details}"})
        return finish(None, rule, "tool results placed in Context, compensation first.", chunks)

    res = act(search_policy, text, "Thought: this is a policy question; retrieve the top-3 policies.")
    top = res["results"][0]["score"] if res["results"] else 0.0
    chunks = res["results"] if top >= MIN_SCORE else []
    return finish(None, "R6", f"top-1 score {top} vs MIN_SCORE {MIN_SCORE}; "
                  + ("context sufficient." if chunks else "context insufficient, refuse."), chunks)
