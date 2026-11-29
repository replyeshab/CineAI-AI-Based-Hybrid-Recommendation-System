"""Export app interactions in MovieLens format so the next training run learns from your users:
    DATABASE_URL=postgresql://cineai:...@localhost:5432/cineai python export_interactions.py app_interactions.csv
Put the CSV at <Drive>/CineAI/app_interactions.csv, re-run notebook sections 1-3, copy rs_full.pkl to ./model, restart the api.
Mapping (same heuristic the live model uses): explicit rating > not_interested=1.0 > finished(>=90%)=4.0 > watched>=50%=3.5 > watchlist/search_pick=3.5."""
import asyncio, csv, os, sys
import asyncpg

BASE = 10_000_000          # app users get ids far above MovieLens ids


async def main(out):
    c = await asyncpg.connect(os.environ["DATABASE_URL"].replace("+asyncpg", ""))
    rows = {}                                                          # (user, movie) -> (rating, ts)
    def put(u, m, r, t, force=False):
        if force or (u, m) not in rows: rows[(u, m)] = (r, int(t.timestamp()))
    for r in await c.fetch("SELECT user_id,movie_id,rating,updated_at FROM ratings"): put(r[0], r[1], r[2], r[3], True)
    for r in await c.fetch("SELECT user_id,movie_id,updated_at FROM signals WHERE kind='not_interested'"): put(r[0], r[1], 1.0, r[2])
    for r in await c.fetch("SELECT user_id,movie_id,progress_seconds::float/total_seconds p,updated_at FROM watch_history"):
        if r[2] >= 0.5: put(r[0], r[1], 4.0 if r[2] >= 0.9 else 3.5, r[3])
    for r in await c.fetch("SELECT user_id,movie_id,added_at FROM watchlist"): put(r[0], r[1], 3.5, r[2])
    for r in await c.fetch("SELECT user_id,movie_id,updated_at FROM signals WHERE kind='search_pick'"): put(r[0], r[1], 3.5, r[2])
    uid = {u: BASE + i for i, u in enumerate(sorted({k[0] for k in rows}, key=str))}
    with open(out, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["userId", "movieId", "rating", "timestamp"])
        for (u, m), (r, t) in rows.items(): w.writerow([uid[u], m, r, t])
    print(len(rows), "interactions from", len(uid), "users ->", out)

asyncio.run(main(sys.argv[1] if len(sys.argv) > 1 else "app_interactions.csv"))
