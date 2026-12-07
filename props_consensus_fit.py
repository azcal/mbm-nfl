"""
props_consensus_fit.py: refit the book weights in props_consensus.py. Run by hand, a few times a season.

    python props_consensus_fit.py                 # lead scores from data/odds (no results needed)
    python props_consensus_fit.py --shape stats.parquet   # also rebuild data/consensus_shape.json

Lead score: take every prop priced in two pulls at least 12 hours apart before kickoff. Early
gap = this book's implied number against the average of the other books. The score is the
share of that gap the OTHER books closed by the last pull (least squares through zero). Near 1:
the others came to this book. Near 0: they ignored it. Books that post near-identical numbers
are grouped first (GROUP in props_consensus.py; the pair table shows which). Copy the printed
group LEAD dict into props_consensus.py and update FIT_DATE.

--shape needs weekly player stats (nflverse stats_player_week parquet: week,
player_display_name, receiving_yards). It rebuilds the spread of actual yards around the
market's implied median, three passes.
"""
import glob, json, os, re, sys
import numpy as np, pandas as pd
import props_consensus as PC

HERE = os.path.dirname(os.path.abspath(__file__))
MIN_GAP_H = 12.0


def load(folder=None):
    fr = []
    for f in sorted(glob.glob(os.path.join(folder or PC.ODDS_DIR, "props_*_w*.csv"))):
        x = pd.read_csv(f)
        if len(x):
            x["week"] = int(re.search(r"_w(\d+)_", f).group(1)); fr.append(x)
    d = pd.concat(fr, ignore_index=True)
    d["snap_ts"] = pd.to_datetime(d.snap_ts, utc=True); d["commence"] = pd.to_datetime(d.commence, utc=True)
    d = d[d.snap_ts < d.commence]
    out = []
    for (wk, ts), g in d.groupby(["week", "snap_ts"]):
        r = PC.book_rows(g)
        r["week"] = wk; r["snap_ts"] = ts; out.append(r)
    return pd.concat(out, ignore_index=True)


def lead_scores(rows):
    key = ["week", "event_id", "market", "k"]
    span = rows.groupby(key).snap_ts.agg(["min", "max"]).reset_index()
    span = span[(span["max"] - span["min"]) >= pd.Timedelta(hours=MIN_GAP_H)]
    e = rows.merge(span, on=key)
    books = sorted(rows.book.unique())
    E = e[e.snap_ts == e["min"]].pivot_table(index=key, columns="book", values="implied", aggfunc="first").reindex(columns=books)
    L = e[e.snap_ts == e["max"]].pivot_table(index=key, columns="book", values="implied", aggfunc="first").reindex(columns=books).reindex(E.index)
    out = []
    for b in books:
        oth = [x for x in books if x != b]
        eo, lo = E[oth].mean(axis=1), L[oth].mean(axis=1)
        ok = E[b].notna() & (E[oth].notna().sum(axis=1) >= 2) & (L[oth].notna().sum(axis=1) >= 2)
        x, y = (E[b] / eo - 1)[ok], (lo / eo - 1)[ok]
        if len(x) < 30 or not (x * x).sum():
            continue
        beta = float((x * y).sum() / (x * x).sum())
        se = float(np.sqrt(((y - beta * x) ** 2).sum() / (len(x) - 1) / (x * x).sum()))
        out.append(dict(book=b, props=int(ok.sum()), lead=round(beta, 3), se=round(se, 3)))
    return pd.DataFrame(out), len(E)


def pairs(rows):
    import itertools
    w = rows.pivot_table(index=["week", "snap_ts", "event_id", "market", "k"], columns="book", values="implied")
    out = []
    for a, b in itertools.combinations(w.columns, 2):
        d = (w[a] / w[b] - 1).abs().dropna()
        if len(d) >= 100:
            out.append(dict(pair=f"{a} / {b}", lines=len(d), avg_gap_pct=round(100 * d.mean(), 2), identical_pct=round(100 * (d < 1e-3).mean(), 1)))
    return pd.DataFrame(out).sort_values("avg_gap_pct")


def shape(rows, stats_path):
    s = pd.read_parquet(stats_path)
    nm = "player_display_name" if "player_display_name" in s.columns else "display_name"
    s = s.assign(k=s[nm].map(PC.nk))[["week", "k", "receiving_yards"]]
    y = rows[rows.market == "rec_yds"].sort_values("snap_ts").groupby(["week", "event_id", "book", "k"]).tail(1).merge(s, on=["week", "k"]).dropna(subset=["receiving_yards"])
    med = y.line.values.astype(float)
    for _ in range(3):
        rr = np.sort(np.clip(y.receiving_yards.values / med, 0, None)); rr = rr / np.median(rr)
        med = np.array([l / max(np.quantile(rr, 1 - p), 1e-6) for l, p in zip(y.line, y.p_over)])
    rr = np.sort(np.clip(y.receiving_yards.values / med, 0, None)); rr = rr / np.median(rr)
    q = np.quantile(rr, np.linspace(0, 1, 201)); q[100] = 1.0
    return [round(float(v), 4) for v in q], len(y)


def unit_tests():
    def snap(ts, vals):
        r = []
        for i in range(40):
            for b, f in vals.items():
                base = dict(snap_ts=ts, event_id=f"e{i}", commence="2026-12-13T18:00:00Z", home="H", away="A", book=b, market="player_reception_yds", player=f"P{i}", point=round((30 + i) * f(i)) + 0.5)
                r += [dict(base, outcome="Over", price_dec=1.9), dict(base, outcome="Under", price_dec=1.9)]
        return pd.DataFrame(r)
    hi = lambda i: 1.2 if i % 2 else 0.8
    early = snap("2026-12-10T15:00:00Z", {"lead": hi, "f1": lambda i: 1.0, "f2": lambda i: 1.0, "noise": lambda i: 1.0 / hi(i)})
    late = snap("2026-12-12T15:00:00Z", {"lead": hi, "f1": hi, "f2": hi, "noise": lambda i: 1.0 / hi(i)})
    rows = []
    for d in (early, late):
        r = PC.book_rows(d); r["week"] = 14; r["snap_ts"] = pd.Timestamp(d.snap_ts.iloc[0]); rows.append(r)
    t, n = lead_scores(pd.concat(rows)); t = t.set_index("book")
    assert n == 40 and t.at["lead", "lead"] > 0.4 and t.at["noise", "lead"] < 0.1 and t.at["lead", "se"] < 0.05
    print("props_consensus_fit unit tests passed")


if __name__ == "__main__":
    if "--test" in sys.argv:
        unit_tests(); sys.exit(0)
    rows = load()
    print("How far apart each pair of books sits (average gap, share identical). Pairs under 2% belong in one GROUP:")
    print(pairs(rows).to_string(index=False))
    t, n = lead_scores(rows)
    print(f"\n{n} props priced in two pulls {MIN_GAP_H:g}h+ apart. Lead by book:")
    print(t.sort_values("lead", ascending=False).to_string(index=False))
    g = rows.assign(book=rows.book.map(PC.group)).groupby(["week", "snap_ts", "event_id", "market", "k", "book"], as_index=False).implied.mean()
    t, n = lead_scores(g)
    print("\nLead by group (this is what props_consensus.py uses):")
    print(t.sort_values("lead", ascending=False).to_string(index=False))
    print("LEAD =", {r.book: r.lead for r in t.sort_values("lead", ascending=False).itertuples()})
    if "--shape" in sys.argv:
        q, m = shape(rows, sys.argv[sys.argv.index("--shape") + 1])
        json.dump(dict(note=f"Quantiles (0, 0.5%, ..., 100%) of actual receiving yards / market-implied median, {m} book lines. Built by props_consensus_fit.py.", q=q),
                  open(os.path.join(HERE, "data", "consensus_shape.json"), "w"))
        print(f"shape rebuilt from {m} book lines")
