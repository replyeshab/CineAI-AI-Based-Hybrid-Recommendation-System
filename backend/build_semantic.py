"""Build semantic.npz (run in Colab after training; needs a TMDB key):
    import build_semantic as bs
    bs.build(rs, item_text, DATA + "/links.csv", TMDB_KEY, ART + "/semantic.npz", cache=ART + "/overviews.json", top=20000)
Fetches overview/tagline/keywords for the `top` most-rated movies (resumable cache), embeds them, saves float16 vectors."""
import csv, json, os, time, urllib.error, urllib.request
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from fastembed import TextEmbedding

MODEL = "BAAI/bge-small-en-v1.5"


def _fetch(tid, key):
    v4 = len(key) > 40
    url = f"https://api.themoviedb.org/3/movie/{tid}?append_to_response=keywords" + ("" if v4 else f"&api_key={key}")
    for a in range(4):
        try:
            req = urllib.request.Request(url, headers={"Authorization": f"Bearer {key}"} if v4 else {})
            with urllib.request.urlopen(req, timeout=10) as f: d = json.load(f)
            return {"o": d.get("overview", ""), "t": d.get("tagline", ""), "k": [k["name"] for k in d.get("keywords", {}).get("keywords", [])][:15]}
        except urllib.error.HTTPError as e:
            if e.code == 404: return {}
            time.sleep(2 * (a + 1))
        except Exception:
            time.sleep(1)
    return None


def make_doc(d, x, tags=""):
    """The exact text that gets embedded for one movie (shared with eval_semantic so the benchmark can't drift from the index)."""
    return f"{d['title']} ({d.get('year') or ''}). {x.get('t', '')} {x.get('o', '')} Genres: {', '.join(d['genres'])}. Keywords: {', '.join(x.get('k', []))}. {str(tags)[:300]}"


def build(rs, item_text, links_path, tmdb_key, out, cache=None, top=20000, workers=16):
    tmdb = {}
    with open(links_path, newline="") as f:
        for r in csv.DictReader(f):
            if r.get("tmdbId"): tmdb[int(r["movieId"])] = int(float(r["tmdbId"]))
    order = np.argsort(-rs.i_cnt)[:top]
    ids = [int(rs.midx[i]) for i in order]
    meta = json.load(open(cache)) if cache and os.path.exists(cache) else {}
    todo = [m for m in ids if str(m) not in meta and m in tmdb]
    print(f"{len(ids)} movies selected, {len(todo)} to fetch from TMDB")
    for s in range(0, len(todo), 2000):                                     # checkpoint every 2000 so a disconnect costs little
        chunk = todo[s:s + 2000]
        with ThreadPoolExecutor(workers) as ex: res = list(ex.map(lambda m: _fetch(tmdb[m], tmdb_key), chunk))
        for m, r in zip(chunk, res):
            if r is not None: meta[str(m)] = r
        if cache: json.dump(meta, open(cache, "w"))
        print(f"  fetched {min(s + 2000, len(todo))}/{len(todo)}")
    docs, keep = [], []
    for i, m in zip(order, ids):
        d, x = rs._info(int(i)), meta.get(str(m), {})
        text = make_doc(d, x, item_text.get(m, ''))
        if x.get("o") or item_text.get(m): docs.append(text); keep.append(m)
    model = TextEmbedding(MODEL)
    E = np.array(list(model.passage_embed(docs, batch_size=64)), np.float32)
    E /= np.linalg.norm(E, axis=1, keepdims=True) + 1e-9
    np.savez_compressed(out, ids=np.array(keep, np.int32), emb=E.astype(np.float16))
    print("saved", out, E.shape)
