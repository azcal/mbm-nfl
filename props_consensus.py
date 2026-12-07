"""
props_consensus.py: one no-juice "consensus" number per player prop, built from every book in
the Odds API pull, and a line-shopping check of 4codds prices against it. PAPER ONLY.

    python props_consensus.py          # newest data/odds snapshot -> logs/props_consensus.csv
                                       # plus logs/props_shop.csv when manual_odds/ has an export
    python props_consensus.py --test

The recipe (the weights are ours; Unabated's are not public):
  1. Each book alone: over chance = (1/over) / (1/over + 1/under). That strips the book's cut.
  2. Each book onto one scale. Books hang different lines, so a line and a chance are turned
     into one implied number: the median for receiving yards (SHAPE below), the average catch
     count for receptions (Poisson).
  3. Books that post near-identical numbers are averaged into one group first (GROUP), so one
     opinion is not counted twice. Then a weighted average of the groups (WEIGHTS). At least
     MIN_BOOKS books.
  4. Back to a fair chance at any line, so any price at any book can be checked against it.

WEIGHTS: fitted 2026-12-07 by props_consensus_fit.py on weeks 2-13. Results (867 props) cannot
tell the books apart: the best and worst book differ by 0.4 yards of average miss, and the
fitted weights flip between resamples. So the weights come from price discovery instead: when
a book sits away from the others early in the week, do the others move to it by the last pull?
Group weight = 0.10 + that share, scaled to sum to 1. 576 props, five weeks, so these are loose.
Refit as data/odds grows. Receiving yards and receptions only: that is all the pull covers.

SHAPE: how actual yards spread around the market's median this season (data/consensus_shape.json).
"""
import glob, json, os, re, sys
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
ODDS_DIR = os.path.join(HERE, "data", "odds")
OUT = os.path.join(HERE, "logs", "props_consensus.csv")
SHOP = os.path.join(HERE, "logs", "props_shop.csv")
MARKETS = {"player_reception_yds": "rec_yds", "player_receptions": "receptions"}
STATS = {"Receiving yards": "rec_yds", "Receptions": "receptions"}
MIN_BOOKS = 2
MAX_AGE_H = 96.0
POST_EDGE = 0.03          # Discord lists a 4codds price only when it beats the consensus by this much
FIT_DATE = "2026-12-07"
# Books that post near-identical numbers count as ONE opinion. In weeks 2-13 Bovada sat within
# 0.5% of DraftKings on average and Pinnacle within 1.6% of FanDuel (identical 40% of the time);
# every other pair was 2% to 5% apart. A book not listed here is its own group.
GROUP = {"fanduel": "fanduel_pinnacle", "pinnacle": "fanduel_pinnacle", "draftkings": "draftkings_bovada", "bovada": "draftkings_bovada"}
# lead score per group: share of an early gap that the other groups closed toward it, weeks 2-13
LEAD = {"betonlineag": 0.416, "betmgm": 0.308, "draftkings_bovada": 0.227, "fanduel_pinnacle": 0.156, "betrivers": 0.058}
FLOOR = 0.10
DEFAULT_LEAD = 0.10       # a group the fit has never seen (Caesars, williamhill_us, joins the pull 2026-12-07)
_s = sum(FLOOR + v for v in LEAD.values())
WEIGHTS = {b: (FLOOR + v) / _s for b, v in LEAD.items()}

_Q = np.array(json.load(open(os.path.join(HERE, "data", "consensus_shape.json")))["q"], dtype=float)
_P = np.linspace(0, 1, len(_Q))


def nk(s):
    s = re.sub(r"[.'’]", "", str(s).upper())
    s = re.sub(r"\b(JR|SR|II|III|IV|V)\b", "", s)
    return re.sub(r"\s+", " ", s).strip()


def devig(over, under):
    """No-juice chance of the over from one book's two decimal prices."""
    return (1 / over) / (1 / over + 1 / under)


def group(book):
    return GROUP.get(book, book)


def weight(grp):
    return WEIGHTS.get(grp, (FLOOR + DEFAULT_LEAD) / _s)


# ---- receiving yards: actual = median x ratio, ratio drawn from SHAPE
def yds_p_over(line, med):
    return float(1 - np.interp(line / max(med, 1e-9), _Q, _P))


def yds_implied(line, p):
    return float(line / max(np.interp(1 - p, _P, _Q), 1e-6))


# ---- receptions: Poisson around an average catch count
def _pois_sf(k, lam):
    from scipy.stats import poisson
    return float(poisson.sf(k, lam))


def rec_p_over(line, lam):
    return _pois_sf(np.floor(line), lam)


def rec_implied(line, p):
    lo, hi = 1e-3, 40.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if rec_p_over(line, mid) < p:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def implied(market, line, p):
    return yds_implied(line, p) if market == "rec_yds" else rec_implied(line, p)


def p_over(market, line, value):
    return yds_p_over(line, value) if market == "rec_yds" else rec_p_over(line, value)


def book_rows(snap):
    """One row per event, player, market, book that posted BOTH sides: line, no-juice chance, implied number."""
    d = snap[snap.market.isin(MARKETS)].copy()
    if not len(d):
        return pd.DataFrame(columns=["event_id", "commence", "home", "away", "player", "k", "market", "book", "line", "p_over", "implied"])
    k = ["event_id", "commence", "home", "away", "player", "market", "book", "point"]
    w = d.pivot_table(index=k, columns="outcome", values="price_dec", aggfunc="first").reset_index()
    w = w.dropna(subset=["Over", "Under"]) if {"Over", "Under"} <= set(w.columns) else w.iloc[0:0]
    w = w[(w.Over > 1) & (w.Under > 1)].copy()
    # a book with alternate lines: keep the line priced closest to even
    w["p_over"] = devig(w.Over, w.Under); w["off"] = (w.p_over - 0.5).abs()
    w = w.sort_values("off").drop_duplicates(["event_id", "player", "market", "book"]).drop(columns="off")
    w["market"] = w.market.map(MARKETS); w["k"] = w.player.map(nk); w = w.rename(columns={"point": "line"})
    w["implied"] = [implied(m, l, p) for m, l, p in zip(w.market, w.line, w.p_over)]
    return w[["event_id", "commence", "home", "away", "player", "k", "market", "book", "line", "p_over", "implied"]].reset_index(drop=True)


def consensus(rows):
    """Weighted average of the books' implied numbers. One row per event, player, market."""
    out = []
    for (ev, k, mkt), g in rows.groupby(["event_id", "k", "market"], sort=False):
        if g.book.nunique() < MIN_BOOKS:
            continue
        v = g.implied.values
        gm = g.groupby(g.book.map(group)).implied.mean()          # one number per group, then weight the groups
        w = np.array([weight(x) for x in gm.index])
        c = float((w * gm.values).sum() / w.sum())
        line = float(g.line.median())
        out.append(dict(event_id=ev, commence=g.commence.iloc[0], home=g.home.iloc[0], away=g.away.iloc[0], player=g.player.iloc[0], k=k,
                        market=mkt, n_books=int(g.book.nunique()), consensus=round(c, 2), low=round(float(v.min()), 2), high=round(float(v.max()), 2),
                        mid_line=line, fair_over_pct=round(100 * p_over(mkt, line, c), 1), books=" ".join(sorted(g.book))))
    return pd.DataFrame(out, columns=["event_id", "commence", "home", "away", "player", "k", "market", "n_books", "consensus", "low", "high",
                                      "mid_line", "fair_over_pct", "books"])


def shop(cons, export):
    """4codds best prices against the consensus. export: a 4codds CSV as a frame. Value = fair chance x price - 1."""
    by = {}
    for x in cons.itertuples():
        by.setdefault((x.k, x.market), []).append(x)
    out = []
    export = export.rename(columns={"Over book": "over_book", "Under book": "under_book"})
    for x in export.itertuples():
        mkt = STATS.get(x.Stat)
        hit = by.get((nk(x.Player), mkt), []) if mkt else []
        if len(hit) != 1 or pd.isna(x.Line):
            continue
        c = hit[0]; po = p_over(mkt, float(x.Line), c.consensus)
        r = dict(player=c.player, market=mkt, game=x.Game, line=float(x.Line), consensus=c.consensus, n_books=c.n_books, fair_over_pct=round(100 * po, 1))
        best = None
        for side, pr, bk, p in (("Over", x.Over, getattr(x, "over_book", None), po), ("Under", x.Under, getattr(x, "under_book", None), 1 - po)):
            ok = pd.notna(pr) and float(pr) > 1
            ev = p * float(pr) - 1 if ok else np.nan
            r[f"{side.lower()}_price"] = float(pr) if ok else np.nan; r[f"{side.lower()}_book"] = bk if ok else None; r[f"{side.lower()}_value_pct"] = round(100 * ev, 1) if ok else np.nan
            if ok and (best is None or ev > best[1]):
                best = (side, ev, float(pr), bk)
        if best:
            r.update(best_side=best[0], best_value_pct=round(100 * best[1], 1), best_price=best[2], best_book=best[3])
            out.append(r)
    return pd.DataFrame(out).sort_values("best_value_pct", ascending=False).reset_index(drop=True) if out else pd.DataFrame()


def newest_snapshot(now, folder=None):
    best = None
    for p in glob.glob(os.path.join(folder or ODDS_DIR, "props_*.csv")):
        m = re.search(r"_(\d{8}T\d{6})Z\.csv$", p)
        if not m:
            continue
        t = pd.Timestamp(m.group(1), tz="UTC")
        if (now - t).total_seconds() / 3600 <= MAX_AGE_H and t <= now + pd.Timedelta(minutes=10) and (best is None or t > best[1]):
            best = (p, t)
    return best


def newest_export(now, folder=None):
    """All stats from the newest 4codds export per stat (props_manual reads the same folder)."""
    import props_manual as PMN
    folder = folder or PMN.DIR
    files = PMN.newest(folder, now) if os.path.isdir(folder) else {}
    if not files:
        return pd.DataFrame(), None
    d = pd.concat([f for f, _ in files.values()], ignore_index=True)
    return d, max(t for _, t in files.values())


def main():
    now = pd.Timestamp.now(tz="UTC")
    snap = newest_snapshot(now)
    if snap is None:
        print("props_consensus: no price snapshot in the last 96h, nothing written"); return
    d = pd.read_csv(snap[0])
    d = d[pd.to_datetime(d.commence, utc=True) > now] if len(d) else d
    rows = book_rows(d) if len(d) else book_rows(pd.DataFrame(columns=["market"]))
    cons = consensus(rows); cons.insert(0, "snap_ts", snap[1].strftime("%Y-%m-%dT%H:%M:%SZ"))
    cons.drop(columns=["k"]).to_csv(OUT, index=False)
    print(f"props_consensus: {len(cons)} player props from {os.path.basename(snap[0])} -> logs/props_consensus.csv")
    ex, t = newest_export(now)
    if not len(ex) or not len(cons):
        return
    s = shop(cons, ex)
    if not len(s):
        return
    s.insert(0, "export_ts", t.strftime("%Y-%m-%dT%H:%M:%SZ")); s.to_csv(SHOP, index=False)
    print(f"props_consensus: {len(s)} 4codds prices checked -> logs/props_shop.csv")
    top = s[s.best_value_pct >= 100 * POST_EDGE]
    lines = [f"**{r.player}** {r.best_side} {r.line:g} {'yds' if r.market == 'rec_yds' else 'rec'} at {r.best_price:.2f} {r.best_book}: "
             f"{r.best_value_pct:+.1f}% vs consensus {r.consensus:g} ({r.n_books} books)" for r in top.head(12).itertuples()]
    if os.environ.get("CONSENSUS_POST") == "1":
        import notify
        notify.send("NFL props, line shopping vs consensus (paper)", lines or ["No 4codds price beats the consensus by 3% or more."],
                    f"props_consensus.py. Weights fitted {FIT_DATE}. Not graded yet.", getattr(notify, "GREY", None))


def unit_tests():
    assert abs(devig(1.91, 1.91) - 0.5) < 1e-12 and abs(devig(1.61, 2.35) - (1 / 1.61) / (1 / 1.61 + 1 / 2.35)) < 1e-12
    assert abs(sum(WEIGHTS.values()) - 1) < 1e-12 and WEIGHTS["betonlineag"] > WEIGHTS["fanduel_pinnacle"] > WEIGHTS["betrivers"] > 0
    assert abs(weight("newbook") - (FLOOR + DEFAULT_LEAD) / _s) < 1e-12 and group("bovada") == group("draftkings") != group("betmgm") == "betmgm" and group("williamhill_us") == "williamhill_us"
    # yards: a fair line is the median, a round trip returns the input, more line means less over
    assert abs(yds_p_over(50, 50) - 0.5) < 0.01 and abs(yds_implied(50, 0.5) - 50) < 0.3
    for line, p in ((24.5, 0.44), (82.5, 0.52), (113.5, 0.5), (4.5, 0.6)):
        assert abs(yds_p_over(line, yds_implied(line, p)) - p) < 0.01
    assert yds_p_over(40, 50) > yds_p_over(50, 50) > yds_p_over(60, 50) and yds_implied(50, 0.6) > 50 > yds_implied(50, 0.4)
    # receptions
    for line, p in ((2.5, 0.38), (5.5, 0.55), (7.5, 0.47), (0.5, 0.6)):
        assert abs(rec_p_over(line, rec_implied(line, p)) - p) < 1e-6
    assert rec_implied(5.5, 0.6) > rec_implied(5.5, 0.4) and abs(rec_p_over(0.5, 1.0) - (1 - np.exp(-1))) < 1e-9
    def row(book, player, mkt, pt, o, u, ev="e1"):
        b = dict(snap_ts="t", event_id=ev, commence="2026-12-08T01:15:00Z", home="Seattle Seahawks", away="Dallas Cowboys", book=book, market=mkt, player=player, point=pt)
        return [dict(b, outcome="Over", price_dec=o), dict(b, outcome="Under", price_dec=u)]
    snap = pd.DataFrame(row("pinnacle", "A. One Jr.", "player_reception_yds", 50.5, 1.9, 1.9) + row("betonlineag", "A. One Jr.", "player_reception_yds", 60.5, 1.9, 1.9)
                        + row("bovada", "A. One Jr.", "player_reception_yds", 50.5, 1.9, 1.9)
                        + row("draftkings", "A. One Jr.", "player_reception_yds", 40.5, 3.0, 1.35) + row("draftkings", "A. One Jr.", "player_reception_yds", 52.5, 1.9, 1.9)
                        + row("pinnacle", "B. Two", "player_reception_yds", 30.5, 1.9, 1.9)                                   # one book only: no consensus
                        + [dict(snap_ts="t", event_id="e1", commence="2026-12-08T01:15:00Z", home="Seattle Seahawks", away="Dallas Cowboys", book="fanduel",
                                market="player_reception_yds", player="A. One Jr.", point=45.5, outcome="Over", price_dec=1.8)]   # one side only: skipped
                        + row("pinnacle", "A. One Jr.", "player_receptions", 4.5, 1.8, 2.0) + row("fanduel", "A. One Jr.", "player_receptions", 4.5, 1.8, 2.0)
                        + row("fanduel", "A. One Jr.", "player_anytime_td", 0.5, 2.0, 1.7))
    rows = book_rows(snap)
    assert len(rows) == 7 and set(rows.market) == {"rec_yds", "receptions"} and "fanduel" not in set(rows[rows.market == "rec_yds"].book)
    assert rows[(rows.book == "draftkings")].line.iloc[0] == 52.5          # alternate line dropped
    c = consensus(rows).set_index(["k", "market"])
    assert set(c.index) == {("A ONE", "rec_yds"), ("A ONE", "receptions")} and c.at[("A ONE", "rec_yds"), "n_books"] == 4
    w = {b: WEIGHTS[b] for b in ("fanduel_pinnacle", "betonlineag", "draftkings_bovada")}      # bovada and draftkings share one vote
    want = (w["fanduel_pinnacle"] * 50.5 + w["betonlineag"] * 60.5 + w["draftkings_bovada"] * (50.5 + 52.5) / 2) / sum(w.values())
    assert abs(c.at[("A ONE", "rec_yds"), "consensus"] - want) < 0.35 and c.at[("A ONE", "rec_yds"), "low"] < c.at[("A ONE", "rec_yds"), "consensus"] < c.at[("A ONE", "rec_yds"), "high"]
    assert c.at[("A ONE", "receptions"), "fair_over_pct"] == round(100 * devig(1.8, 2.0), 1)
    hdr = ["Player", "Stat", "Period", "Game", "Start", "League", "Line", "Over", "Over book", "Over limit", "Under", "Under book", "Under limit"]
    ex = pd.DataFrame([["A. ONE JR.", "Receiving yards", "", "DAL @ SEA", "", "NFL", 44.5, 1.9, "DraftKings", "", 1.94, "FanDuel", ""],
                       ["A. ONE JR.", "Receptions", "", "DAL @ SEA", "", "NFL", 4.5, 1.8, "Caesars", "", 2.0, "DraftKings", ""],
                       ["A. ONE JR.", "Rushing yards", "", "DAL @ SEA", "", "NFL", 9.5, 1.9, "X", "", 1.9, "X", ""],
                       ["B. TWO", "Receiving yards", "", "DAL @ SEA", "", "NFL", 30.5, 1.9, "X", "", 1.9, "X", ""],
                       ["A. ONE JR.", "Receiving yards", "", "DAL @ SEA", "", "NFL", np.nan, np.nan, None, "", np.nan, None, ""]], columns=hdr)
    s = shop(consensus(rows), ex)
    assert len(s) == 2 and s.iloc[0].market == "rec_yds" and s.iloc[0].best_side == "Over" and s.iloc[0].best_book == "DraftKings" and s.iloc[0].best_value_pct > 3
    r = s[s.market == "receptions"].iloc[0]
    assert abs(r.over_value_pct - round(100 * (rec_p_over(4.5, c.at[("A ONE", "receptions"), "consensus"]) * 1.8 - 1), 1)) < 0.11 and r.best_value_pct < 0.5
    assert not len(shop(consensus(rows), ex.iloc[2:4])) and not len(consensus(book_rows(pd.DataFrame(columns=["market"]))))
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        for n in ("props_2026_w13_20261203T142358Z.csv", "props_2026_w13_20261207T142736Z.csv", "props_2026_w11_20261119T223353Z.csv", "notes.csv"):
            open(os.path.join(td, n), "w").write("x\n")
        p, t = newest_snapshot(pd.Timestamp("2026-12-07T15:00:00Z"), td)
        assert p.endswith("20261207T142736Z.csv") and newest_snapshot(pd.Timestamp("2026-12-07T14:00:00Z"), td)[0].endswith("20261203T142358Z.csv")
        assert newest_snapshot(pd.Timestamp("2026-12-20T00:00:00Z"), td) is None
    print("props_consensus unit tests passed")


if __name__ == "__main__":
    unit_tests() if "--test" in sys.argv else main()
