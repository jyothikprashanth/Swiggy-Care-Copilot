"""Part C: ticket text cleaning, Bag-of-Words / TF-IDF, two classifiers and classify_ticket.

Run from the repository root:  python -m src.text
Writes docs/text_report.md, models/ticket_tfidf_v1.pkl and models/ticket_mlp_v1.pt.
"""
import math
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[1]
TICKETS = ROOT / "data" / "raw" / "tickets.csv"
TFIDF_PATH = ROOT / "models" / "ticket_tfidf_v1.pkl"
MLP_PATH = ROOT / "models" / "ticket_mlp_v1.pt"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
SEED = 42
CHOSEN_CLASSIFIER = "mlp"  # "mlp" or "tfidf"; set from the comparison table in docs/text_report.md

_URL = re.compile(r"(https?://\S+|www\.\S+)")
_ORDER_REF = re.compile(r"(order\s*)?#?\bord\d+\b")
_MENTION = re.compile(r"@\w+")
_HASHTAG = re.compile(r"#\w+")
_NON_LETTER = re.compile(r"[^a-z\s]")
_stemmer = PorterStemmer()
_encoder = None


# ------------------------------------------------------------------ cleaning
def clean_text(s):
    """Lowercase; remove web addresses, order references (e.g. 'order #ORD000123'),
    user mentions and hashtags; remove punctuation and digits; tokenise into words.
    Returns a list of tokens."""
    s = str(s).lower()
    s = _URL.sub(" ", s)
    s = _ORDER_REF.sub(" ", s)   # before hashtags, so '#ord000123' is removed as an order reference
    s = _MENTION.sub(" ", s)
    s = _HASHTAG.sub(" ", s)
    s = _NON_LETTER.sub(" ", s)
    return s.split()


def preprocess(s):
    """clean_text, then remove scikit-learn English stop words, then Porter stemming."""
    return [_stemmer.stem(t) for t in clean_text(s) if t not in ENGLISH_STOP_WORDS]


def light_clean(s):
    """Lightly cleaned text for sentence embeddings (cleaned, not stemmed)."""
    return " ".join(clean_text(s))


def _identity(tokens):
    return tokens


# ------------------------------------------------------------------ manual TF-IDF
def tfidf_manual(corpus, doc_index, term):
    """TF-IDF of `term` in document `doc_index` of `corpus` (a list of token lists).
    tf = count of term in doc / total terms in doc; idf = log(N / docs containing term)."""
    doc = corpus[doc_index]
    tf = doc.count(term) / len(doc) if doc else 0.0
    df = sum(1 for d in corpus if term in d)
    if df == 0:
        return 0.0
    return tf * math.log(len(corpus) / df)


# ------------------------------------------------------------------ embeddings + MLP
def get_encoder():
    global _encoder
    if _encoder is None:
        from sentence_transformers import SentenceTransformer
        _encoder = SentenceTransformer(EMBED_MODEL, device="cpu")
    return _encoder


def embed(texts):
    vecs = get_encoder().encode(list(texts), convert_to_numpy=True, show_progress_bar=False)
    assert vecs.shape[1] == 384, "all-MiniLM-L6-v2 must give 384 columns"
    return vecs


def make_mlp(n_classes=6):
    import torch.nn as nn
    return nn.Sequential(nn.Linear(384, 128), nn.ReLU(), nn.Dropout(0.3), nn.Linear(128, n_classes))


def train_mlp(xtr, ytr, epochs=150, lr=1e-3):
    import torch
    import torch.nn as nn
    torch.manual_seed(SEED)
    model = make_mlp()
    loss_fn = nn.CrossEntropyLoss()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    x, y = torch.tensor(xtr, dtype=torch.float32), torch.tensor(ytr, dtype=torch.long)
    log = []
    for epoch in range(1, epochs + 1):
        model.train()
        opt.zero_grad()              # 1. clear gradients
        logits = model(x)            # 2. forward pass
        loss = loss_fn(logits, y)    # 3. loss on raw logits + integer class indices
        loss.backward()              # 4. backward pass
        opt.step()                   # 5. parameter update
        if epoch % 10 == 0:
            log.append({"epoch": epoch, "train_loss": round(loss.item(), 4)})
    return model, pd.DataFrame(log)


def mlp_predict_proba(model, x):
    import torch
    model.eval()
    with torch.no_grad():
        return torch.softmax(model(torch.tensor(x, dtype=torch.float32)), dim=1).numpy()


# ------------------------------------------------------------------ routing
_cache = {}


def classify_ticket(text):
    """Route a ticket with the chosen classifier. Returns (category, confidence)."""
    if CHOSEN_CLASSIFIER == "tfidf":
        if "tfidf" not in _cache:
            _cache["tfidf"] = joblib.load(TFIDF_PATH)
        model = _cache["tfidf"]
        probs = model.predict_proba([text])[0]
        classes = model.classes_
    else:
        import torch
        if "mlp" not in _cache:
            saved = torch.load(MLP_PATH, weights_only=False)
            m = make_mlp(len(saved["classes"]))
            m.load_state_dict(saved["state_dict"])
            _cache["mlp"] = (m, saved["classes"])
        m, classes = _cache["mlp"]
        probs = mlp_predict_proba(m, embed([light_clean(text)]))[0]
    i = int(np.argmax(probs))
    return str(classes[i]), float(probs[i])


# ------------------------------------------------------------------ report
def _report_table(y_true, y_pred, labels):
    rep = classification_report(y_true, y_pred, labels=labels, output_dict=True, zero_division=0)
    rows = {c: {k: rep[c][k] for k in ["precision", "recall", "f1-score", "support"]} for c in labels}
    return pd.DataFrame(rows).T, rep["macro avg"]["f1-score"]


def _cause(text, true, pred):
    t = text.lower()
    if ", also " in t:
        return f"second distracting complaint (an 'also ...' clause from another category pulls it to {pred})"
    if any(w in t for w in ["refund", "money", "amount", "paid", "charged", "debited"]) and \
            {true, pred} <= {"refund_status", "payment_failure"}:
        return "vocabulary overlap: money words appear in both refund_status and payment_failure"
    if any(w in t for w in ["order", "item", "delivered", "received"]):
        return "vocabulary overlap: generic order/delivery words shared by several categories"
    return "ambiguity: short or generic wording with few category-specific words"


def main():
    import torch

    tk = pd.read_csv(TICKETS)
    labels = sorted(tk["category"].unique())
    out = ["# Text report (Part C)", "", "Generated by `python -m src.text` on `data/raw/tickets.csv` (900 tickets).", ""]

    # 1. cleaning
    tk["clean"] = tk["ticket_text"].map(clean_text)
    tk["tokens"] = tk["ticket_text"].map(preprocess)
    bad = tk["clean"].map(lambda t: bool(re.search(r"(http|www|@|#|ord\d|[^a-z])", "".join(t)))).sum()
    examples = tk[tk["ticket_text"].str.contains(r"https?://|@|#|ORD\d|!!!", regex=True)].head(5)
    ex_rows = ["| original | clean_text | preprocess |", "|---|---|---|"]
    for _, r in examples.iterrows():
        ex_rows.append(f"| {r['ticket_text']} | {' '.join(r['clean'])} | {' '.join(r['tokens'])} |")
    try:
        from nltk.stem import WordNetLemmatizer
        lem = WordNetLemmatizer()
        lem.lemmatize("test")
        vocab = sorted({w for toks in tk["clean"] for w in toks if w not in ENGLISH_STOP_WORDS})
        diffs = [(w, _stemmer.stem(w), lem.lemmatize(w)) for w in vocab
                 if _stemmer.stem(w) != lem.lemmatize(w)]
        pick = [d for d in diffs if d[0] in ("delivery", "charged", "credited", "waiting", "cancellation",
                                            "payment", "promised", "freezing")][:3] or diffs[:3]
        diff_lines = [f"| `{w}` | `{s}` | `{l}` |" for w, s, l in pick]
    except LookupError:
        diff_lines = ["| (run `python -m nltk.downloader wordnet` to print this comparison) | | |"]
    out += ["## 1. Text cleaning", "",
            "`clean_text(s)` lowercases, removes web addresses, order references such as `order #ORD000123`, "
            "user mentions and hashtags with regular expressions, removes punctuation and digits, and splits into "
            "words. `preprocess(s)` also removes scikit-learn's English stop words and applies **Porter stemming** "
            "(NLTK).", "",
            f"Check on all 900 tickets: tickets whose cleaned output still contains a web address, mention, "
            f"hashtag, order reference, punctuation or digit = **{bad}**.", "",
            "Five original tickets next to their cleaned forms:", "", *ex_rows, "",
            "Three words where stemming and lemmatization (WordNet) give different results:", "",
            "| word | Porter stem (chosen) | WordNet lemma |", "|---|---|---|", *diff_lines, "",
            "I chose **stemming** because routing only needs words that mean the same thing to land on the same "
            "feature: stemming maps `cancel`, `cancelled` and `cancellation` to `cancel`, `charge`/`charged` to "
            "`charg` and `freezes`/`freezing` to `freez`, while the lemmatizer (without part-of-speech tags) "
            "keeps forms such as `cancellation`, `charged` and `credited` apart. "
            "Stems are not real words, but the classifier never shows them to anyone, and stemming needs no "
            "extra data download.", ""]

    # 2. BoW and TF-IDF
    docs = tk["tokens"].tolist()
    bow = CountVectorizer(analyzer=_identity).fit(docs)
    tfv = TfidfVectorizer(analyzer=_identity).fit(docs)
    xb, xt = bow.transform(docs), tfv.transform(docs)
    zero_b = 100 * (1 - xb.nnz / (xb.shape[0] * xb.shape[1]))
    zero_t = 100 * (1 - xt.nnz / (xt.shape[0] * xt.shape[1]))
    idx = next(i for i, d in enumerate(docs) if "refund" in d)
    doc = docs[idx]
    cnt, n_terms = doc.count("refund"), len(doc)
    df_ = sum(1 for d in docs if "refund" in d)
    tf, idf = cnt / n_terms, math.log(len(docs) / df_)
    val = tfidf_manual(docs, idx, "refund")
    top5 = sorted({t: tfidf_manual(docs, idx, t) for t in set(doc)}.items(), key=lambda kv: -kv[1])[:5]
    out += ["## 2. Bag of Words and TF-IDF", "",
            f"Vocabulary size (after preprocessing): **{len(bow.vocabulary_)}** terms.", "",
            "| matrix | shape | zero cells (percent) |", "|---|---|---|",
            f"| Bag of Words | {xb.shape} | {zero_b:.2f} |", f"| TF-IDF | {xt.shape} | {zero_t:.2f} |", "",
            f"**Manual TF-IDF** for ticket index {idx} (`{tk.loc[idx, 'ticket_id']}`) and term `refund`.", "",
            f"Original: \"{tk.loc[idx, 'ticket_text']}\"", "",
            f"Preprocessed tokens ({n_terms}): `{' '.join(doc)}`", "",
            f"- tf = count / total terms = {cnt} / {n_terms} = {tf:.6f}",
            f"- idf = log(total documents / documents containing the term) = log({len(docs)} / {df_}) = "
            f"log({len(docs) / df_:.6f}) = {idf:.6f}",
            f"- tf-idf = {tf:.6f} x {idf:.6f} = **{tf * idf:.6f}**",
            f"- `tfidf_manual(corpus, {idx}, \"refund\")` returns **{val:.6f}** (matches).", "",
            "Five highest-scoring terms of this ticket under `tfidf_manual`:", "",
            "| term | tf-idf |", "|---|---|", *[f"| `{t}` | {v:.6f} |" for t, v in top5], ""]

    # 3. class balance
    bal = tk["category"].value_counts().sort_index().to_frame("tickets")
    out += ["## 3. Class balance", "", bal.to_markdown(), "", "The classes are perfectly balanced (150 each).", ""]

    # 4. classifier 1
    tr, te = train_test_split(tk, test_size=0.2, random_state=SEED, stratify=tk["category"])
    clf1 = Pipeline([("tfidf", TfidfVectorizer(tokenizer=preprocess, lowercase=False, token_pattern=None,
                                               ngram_range=(1, 2), sublinear_tf=True)),
                     ("lr", LogisticRegression(max_iter=2000, C=10, random_state=SEED))])
    clf1.fit(tr["ticket_text"], tr["category"])
    p1 = clf1.predict(te["ticket_text"])
    t1, f1_1 = _report_table(te["category"], p1, labels)
    cm1 = pd.DataFrame(confusion_matrix(te["category"], p1, labels=labels), index=[f"true {l}" for l in labels],
                       columns=labels)
    TFIDF_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(clf1, TFIDF_PATH)
    out += ["## 4. Classifier 1: TF-IDF + logistic regression", "",
            "Split 80/20, `random_state=42`, stratified on `category` (720 train / 180 test, 30 per class in test). "
            "The TF-IDF vectoriser (unigrams + bigrams of the preprocessed tokens, sublinear tf) sits inside the "
            "pipeline, so it is fitted on the training tickets only; logistic regression `C=10`.", "",
            md(t1), "", f"**Macro-F1: {f1_1:.4f}**", "", "Confusion matrix (rows = true, columns = predicted; "
            f"each row sums to {int(cm1.sum(axis=1).iloc[0])}):", "", cm1.to_markdown(), "",
            "Saved to `models/ticket_tfidf_v1.pkl`.", ""]

    # 5. classifier 2
    xtr_e = embed(tr["ticket_text"].map(light_clean))
    xte_e = embed(te["ticket_text"].map(light_clean))
    cls_index = {c: i for i, c in enumerate(labels)}
    ytr_i = tr["category"].map(cls_index).to_numpy()
    mlp, loss_log = train_mlp(xtr_e, ytr_i)
    proba2 = mlp_predict_proba(mlp, xte_e)
    p2 = np.array(labels)[proba2.argmax(1)]
    train_acc = (mlp_predict_proba(mlp, xtr_e).argmax(1) == ytr_i).mean()
    test_acc = (p2 == te["category"].to_numpy()).mean()
    t2, f1_2 = _report_table(te["category"], p2, labels)
    cm2 = pd.DataFrame(confusion_matrix(te["category"], p2, labels=labels), index=[f"true {l}" for l in labels],
                       columns=labels)
    torch.save({"state_dict": mlp.state_dict(), "classes": labels}, MLP_PATH)
    out += ["## 5. Classifier 2: sentence embeddings + PyTorch network", "",
            f"Tickets are lightly cleaned (`clean_text`, not stemmed) and encoded with `all-MiniLM-L6-v2`; the code "
            f"asserts the embedding matrix has 384 columns (train {xtr_e.shape}, test {xte_e.shape}). Same split as "
            "classifier 1.", "",
            "- Network: `Linear(384, 128) -> ReLU -> Dropout(0.3) -> Linear(128, 6)`",
            "- Loss: `nn.CrossEntropyLoss` on raw logits with integer class indices",
            "- Optimiser: Adam, **learning rate 0.001**; 150 epochs, full batch; `torch.manual_seed(42)`",
            "- Loop order each epoch: clear gradients, forward pass, loss, backward pass, parameter update",
            "- Regularization: **dropout 0.3**, because 720 examples and about 50,000 weights make the network "
            "easy to overfit; dropout forces it not to rely on single embedding dimensions.",
            "- Evaluation: `model.eval()` inside `torch.no_grad()` (dropout off, no gradient updates).", "",
            "Training loss every 10 epochs:", "", loss_log.to_markdown(index=False), "",
            f"Train accuracy {train_acc:.4f}, test accuracy {test_acc:.4f}.", "",
            md(t2), "", f"**Macro-F1: {f1_2:.4f}**", "", cm2.to_markdown(), "",
            f"The loss falls steadily from {loss_log['train_loss'].iloc[0]} to {loss_log['train_loss'].iloc[-1]}, so "
            "the network keeps fitting the training set. The gap between train accuracy "
            f"({train_acc:.4f}) and test accuracy ({test_acc:.4f}) shows "
            + ("clear overfitting despite dropout; " if train_acc - test_acc > 0.05 else "only mild overfitting; ")
            + "more data or stronger weight decay would be the next step.", "",
            "Weights saved to `models/ticket_mlp_v1.pt`.", ""]

    # 6. compare
    per = pd.DataFrame({"TF-IDF + LR F1": t1["f1-score"], "Embeddings + MLP F1": t2["f1-score"]})
    per.loc["macro-F1"] = [f1_1, f1_2]
    better, other = ("TF-IDF + LR", "Embeddings + MLP") if f1_1 >= f1_2 else ("Embeddings + MLP", "TF-IDF + LR")
    pb, po = (p1, p2) if f1_1 >= f1_2 else (p2, p1)
    te = te.assign(pred_better=pb, pred_other=po)
    errs = [(r["ticket_text"], r["category"], r["pred_better"], better)
            for _, r in te[te["pred_better"] != te["category"]].iterrows()]
    if len(errs) < 5:
        errs += [(r["ticket_text"], r["category"], r["pred_other"], other)
                 for _, r in te[(te["pred_other"] != te["category"]) & (te["pred_better"] == te["category"])].iterrows()]
    err_rows = ["| # | ticket text | true | predicted | classifier | likely cause |", "|---|---|---|---|---|---|"]
    for i, (txt, tr_c, pr_c, who) in enumerate(errs[:max(5, len(errs) if len(errs) <= 8 else 8)], 1):
        err_rows.append(f"| {i} | {txt} | {tr_c} | {pr_c} | {who} | {_cause(txt, tr_c, pr_c)} |")
    assert (CHOSEN_CLASSIFIER == "mlp") == (better == "Embeddings + MLP"), "update CHOSEN_CLASSIFIER"
    out += ["## 6. Compare and analyse", "", md(per), "", "Wrong test predictions (better classifier first):", "",
            *err_rows, "",
            f"**Routing choice: {better}** has the higher macro-F1"
            + (" and is also much lighter: it needs no 90 MB embedding model in memory, answers in about a "
               "millisecond and is easy to explain through its word weights. `classify_ticket` uses it."
               if better == "TF-IDF + LR" else " (it understands paraphrases such as 'tracker is stuck' or 'stone cold' that share few exact words "
               "with the training tickets). The same `all-MiniLM-L6-v2` model is already loaded by the agent for "
               "policy retrieval and vector memory, so routing with it adds almost no extra cost. "
               "`classify_ticket` uses it (`CHOSEN_CLASSIFIER = \"mlp\"`)."),
            ""]
    (ROOT / "docs" / "text_report.md").write_text("\n".join(out), encoding="utf-8")
    print("bad cleaned:", bad, "| macro-F1 tfidf:", round(f1_1, 4), "mlp:", round(f1_2, 4), "| better:", better)
    print(loss_log.T)


def md(df, digits=4):
    return df.round(digits).to_markdown()


if __name__ == "__main__":
    main()
    print(classify_ticket("my order has not arrived and it is late"))
