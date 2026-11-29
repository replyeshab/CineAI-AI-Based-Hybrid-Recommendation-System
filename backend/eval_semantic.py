"""Score the description search ("I forgot the name") as KNOWN-ITEM RETRIEVAL: given a description, at which rank does the right movie appear?

    import eval_semantic as es, json
    meta = json.load(open(ART + "/overviews.json"))              # written by build_semantic.build
    sem  = SemanticIndex(ART + "/semantic.npz", rs)              # backend/app/semantic.py
    es.evaluate_semantic(sem, rs, meta, item_text, n=500)        # + gold_csv="my_queries.csv" (columns: query,movieId)

Variants (hardest / most honest first):
  held-out plot half   the target's index text is rebuilt WITHOUT the second half of its plot; the query IS that second half. No leakage.
  keywords only        4 random TMDB keywords ("time loop, weatherman, small town"): vague memory.
  plot snippet         first two sentences of the plot. OPTIMISTIC: that text is in the index, so treat it as an upper bound.
  gold (optional)      descriptions YOU wrote, the way real users type. The number to trust most - write 30-50.
Baseline: the old keyword (TF-IDF over title+genres+tags) search on the same queries. Titles are masked in every query."""
import re
import numpy as np
import pandas as pd
from build_semantic import make_doc


def _sents(t): return [x.strip() for x in re.split(r"(?<=[.!?])\s+", t or "") if len(x.strip()) > 20]
def _mask(q, title): return re.sub(re.escape(title), "this movie", q, flags=re.I) if title else q
def _norm(M): return M / (np.linalg.norm(M, axis=1, keepdims=True) + 1e-9)


def _ranks(S, tgt):
    """S: (n_queries, n_docs) scores; tgt: target column per query -> 1-based rank of the target."""
    t = S[np.arange(len(tgt)), tgt][:, None]
    return (S > t).sum(1) + (S == t).sum(1) / 2 + 0.5          # ties get the average rank (a scorer that returns all zeros must NOT look perfect)


def _report(r):
    r = np.asarray(r)
    return {"n": len(r), "Recall@1": (r <= 1).mean(), "Recall@5": (r <= 5).mean(), "Recall@10": (r <= 10).mean(),
            "Recall@50": (r <= 50).mean(), "MRR": (1 / r).mean(), "median_rank": float(np.median(r))}


def evaluate_semantic(sem, rs, meta, item_text, n=500, seed=0, gold_csv=None):
    rng = np.random.default_rng(seed)
    ids = rs.midx[sem.rows].to_numpy(); pos = {int(m): j for j, m in enumerate(ids)}
    info = lambda m: rs._info(int(rs.midx.get_loc(m)))
    q_emb = lambda qs: _norm(np.array([np.asarray(v, np.float32) for v in sem.model.query_embed(list(qs))]))
    tfidf = lambda qs: np.stack([rs.text_scores(q)[sem.rows] for q in qs])          # baseline scores over the same indexed movies
    ok = [m for m in pos if len(_sents(meta.get(str(m), {}).get("o", ""))) >= 4 and len(meta[str(m)]["o"]) >= 250]
    pick = [int(m) for m in rng.choice(ok, min(n, len(ok)), replace=False)]
    tj = np.array([pos[m] for m in pick]); titles = [info(m)["title"] for m in pick]
    rows = {}

    def score(name, qs, E, targets):
        rows[name] = _report(_ranks(q_emb(qs) @ E.T, targets))
        rows[name.replace("semantic", "keyword (TF-IDF) baseline", 1) if "semantic" in name else name + "  [keyword baseline]"] = _report(_ranks(tfidf(qs), targets))

    # 1) held-out plot half: rebuild each target's document without the half we query with
    E2 = sem.E.copy(); docs, q3 = [], []
    for m, t in zip(pick, titles):
        s = _sents(meta[str(m)]["o"]); h = len(s) // 2; x = dict(meta[str(m)]); x["o"] = " ".join(s[:h]); x["t"] = ""
        docs.append(make_doc(info(m), x, item_text.get(m, ""))); q3.append(_mask(" ".join(s[h:]), t))
    E2[tj] = _norm(np.array(list(sem.model.passage_embed(docs, batch_size=64)), np.float32))
    score("semantic: held-out plot half (honest)", q3, E2, tj)
    # 2) keywords only
    kw = [(m, t) for m, t in zip(pick, titles) if len(meta[str(m)].get("k", [])) >= 4]
    if kw:
        qk = [", ".join(rng.choice(meta[str(m)]["k"], 4, replace=False)) for m, _ in kw]
        score("semantic: 4 keywords", qk, sem.E, np.array([pos[m] for m, _ in kw]))
    # 3) first two sentences (optimistic)
    score("semantic: plot snippet (optimistic)", [_mask(" ".join(_sents(meta[str(m)]["o"])[:2]), t) for m, t in zip(pick, titles)], sem.E, tj)
    # 4) your own gold set
    worst = None
    if gold_csv:
        g = pd.read_csv(gold_csv); g = g[g["movieId"].isin(pos)]
        gt = np.array([pos[int(m)] for m in g["movieId"]]); r = _ranks(q_emb(g["query"]) @ sem.E.T, gt)
        score("semantic: GOLD (human-written)", list(g["query"]), sem.E, gt)
        worst = g.assign(rank=r).sort_values("rank", ascending=False).head(10)
    out = pd.DataFrame(rows).T
    out["n"] = out["n"].astype(int)
    return out.round(3), worst
