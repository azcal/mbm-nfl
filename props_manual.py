"""
props_manual.py: read 4codds CSV exports from manual_odds/ as pregame lines for the paper
ledger, for runs where the Odds API returned nothing (no credits).

    python props_manual.py --test

A 4codds export has one row per player: the line, the best over price and its book, the best
under price and its book (decimal odds). That is thinner than an API pull (one price a side,
no ladder) but it is everything the raw-gap rules need: a line and a price on the model's side.

Used ONLY by props_raw_ledger.py, and only for players the API pull did not price. The grid,
the board and the Unabated file never see these lines. Rows from here carry "(4codds)" after
the book name in the ledger, because 4codds shows more books than the API pull does and its
best price can be a little better.
"""
import glob, os, re, sys
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
DIR = os.path.join(HERE, "manual_odds")
STATS = {"Receiving yards": "rec_yds", "Receptions": "receptions"}
MAX_AGE_H = 96.0
TZ = "America/Edmonton"
TEAM = {"LVR": "LV", "LAR": "LA", "JAC": "JAX", "WSH": "WAS"}


def nk(s):
    s = re.sub(r"[.'’]", "", str(s).upper())
    s = re.sub(r"\b(JR|SR|II|III|IV|V)\b", "", s)
    return re.sub(r"\s+", " ", s).strip()


def american(d):
    d = float(d)
    return int(round((d - 1) * 100)) if d >= 2 else int(round(-100 / (d - 1)))


def file_time(path):
    """Time the export was taken, from the 4codds file name (....-YYYY-MM-DD-HHMM.csv), as UTC."""
    m = re.search(r"(\d{4}-\d{2}-\d{2})-(\d{2})(\d{2})\.csv$", os.path.basename(path))
    if not m:
        return None
    return pd.Timestamp(f"{m.group(1)} {m.group(2)}:{m.group(3)}", tz=TZ).tz_convert("UTC")


def newest(folder, now):
    """{market: (frame, time)}: the newest usable export for each stat."""
    out = {}
    for p in sorted(glob.glob(os.path.join(folder, "*.csv"))):
        t = file_time(p)
        if t is None or t > now + pd.Timedelta(minutes=10) or (now - t).total_seconds() / 3600 > MAX_AGE_H:
            continue
        try:
            d = pd.read_csv(p)
        except Exception:
            continue
        if not {"Player", "Stat", "Game", "Line", "Over", "Under"} <= set(d.columns) or not len(d):
            continue
        for stat, mkt in STATS.items():
            s = d[d.Stat == stat]
            if len(s) and (mkt not in out or t > out[mkt][1]):
                out[mkt] = (s.copy(), t)
    return out


def lines(raw, folder=None, now=None, norm=lambda t: t):
    """(grid, board, info) in the shapes build_flags reads. grid: pid, market_line, rec_line,
    odds_ts. board: pid, market, line, side, book, book_odds, book_fair_pct, devig_method.
    A player is matched on name AND on his team being one of the two in the export's game."""
    now = now or pd.Timestamp.now(tz="UTC")
    folder = folder or DIR
    files = newest(folder, now) if os.path.isdir(folder) else {}
    g = pd.DataFrame(dict(pid=raw.pid.values, market_line=np.nan, rec_line=np.nan, odds_ts=None)).drop_duplicates("pid").set_index("pid")
    rows, info = [], {}
    key = {}
    for x in raw.itertuples():
        key.setdefault(nk(x.display_name), []).append((x.pid, norm(x.team)))
    for mkt, (d, t) in files.items():
        n = 0
        for x in d.itertuples():
            if pd.isna(x.Line):
                continue
            teams = {norm(TEAM.get(a.strip(), a.strip())) for a in str(x.Game).split("@")}
            hit = [pid for pid, tm in key.get(nk(x.Player), []) if tm in teams]
            if len(hit) != 1:
                continue
            pid = hit[0]
            g.at[pid, "market_line" if mkt == "rec_yds" else "rec_line"] = float(x.Line)
            g.at[pid, "odds_ts"] = t.strftime("%Y-%m-%dT%H:%M:%S+00:00")
            o, u = (float(x.Over) if pd.notna(x.Over) else None), (float(x.Under) if pd.notna(x.Under) else None)
            two = o is not None and u is not None and o > 1 and u > 1
            fo = 100 * (1 / o) / (1 / o + 1 / u) if two else np.nan
            for side, pr, bk, fair in (("Over", o, None, fo), ("Under", u, None, 100 - fo if two else np.nan)):
                if pr is None or pr <= 1:
                    continue
                book = d.at[x.Index, "Over book" if side == "Over" else "Under book"]
                rows.append(dict(pid=pid, market=mkt, line=float(x.Line), side=side, book=f"{book} (4codds)", book_odds=american(pr),
                                 book_fair_pct=fair, devig_method="two_way" if two else "none"))
            n += 1
        info[mkt] = (n, t)
    board = pd.DataFrame(rows, columns=["pid", "market", "line", "side", "book", "book_odds", "book_fair_pct", "devig_method"])
    return g.reset_index(), board, info


def merge(grid, board, mgrid, mboard):
    """API lines win. A manual line is used only for a player the API left unpriced in that market."""
    grid = grid.copy()
    for c in ("market_line", "rec_line", "odds_ts"):
        if c not in grid.columns:
            grid[c] = np.nan
    grid = grid.drop_duplicates("pid").set_index("pid"); grid["odds_ts"] = grid.odds_ts.astype(object)
    m = mgrid.set_index("pid"); used = {"rec_yds": set(), "receptions": set()}
    for pid in m.index:
        if pid not in grid.index:
            grid.loc[pid, ["market_line", "rec_line", "odds_ts"]] = [np.nan, np.nan, None]
        for col, mkt in (("market_line", "rec_yds"), ("rec_line", "receptions")):
            if pd.isna(grid.at[pid, col]) and pd.notna(m.at[pid, col]):
                grid.at[pid, col] = m.at[pid, col]; grid.at[pid, "odds_ts"] = m.at[pid, "odds_ts"]; used[mkt].add(pid)
    keep = mboard[[(p in used[k]) for p, k in zip(mboard.pid, mboard.market)]] if len(mboard) else mboard
    board = pd.concat([board, keep], ignore_index=True) if len(keep) else board
    return grid.reset_index(), board, used


def unit_tests():
    import tempfile
    assert nk("Brian Thomas Jr.") == nk("BRIAN THOMAS JR.") == "BRIAN THOMAS" and nk("Ja'Marr Chase") == "JAMARR CHASE" and nk("Harrison Wallace III") == "HARRISON WALLACE"
    assert american(1.91) == -110 and american(2.5) == 150 and american(2.0) == 100
    assert file_time("x/4codds-nfl-props-receptions-2026-11-27-0811.csv") == pd.Timestamp("2026-11-27T14:11:00Z") and file_time("notes.csv") is None
    raw = pd.DataFrame(dict(pid=["a", "b", "c", "d"], display_name=["Tank Dell", "Ja'Marr Chase", "Mike Evans", "Josh Allen"], team=["HOU", "CIN", "SF", "BUF"]))
    hdr = "Player,Stat,Period,Game,Start,League,Line,Over,Over book,Over limit,Under,Under book,Under limit\n"
    with tempfile.TemporaryDirectory() as td:
        open(os.path.join(td, "4codds-nfl-props-receiving-yards-2026-11-27-0810.csv"), "w").write(hdr +
            "TANK DELL,Receiving yards,,BAL @ HOU,2026-11-29 12:00,NFL,34.5,1.91,theScore,,1.88,Caesars,\n"
            "JA'MARR CHASE,Receiving yards,,NO @ CIN,2026-11-29 12:00,NFL,91.5,1.88,DraftKings,,,,\n"
            "MIKE EVANS,Receiving yards,,CAR @ TB,2026-11-30 19:15,NFL,54.5,1.9,DK,,1.9,DK,\n"          # another Mike Evans' game: no match
            "JOSH ALLEN,Receiving yards,,KC @ BUF,2026-11-26 19:20,NFL,,,,,,,\n")
        open(os.path.join(td, "4codds-nfl-props-receiving-yards-2026-11-26-0900.csv"), "w").write(hdr + "TANK DELL,Receiving yards,,BAL @ HOU,2026-11-29 12:00,NFL,32.5,1.9,X,,1.9,X,\n")
        open(os.path.join(td, "4codds-nfl-props-receptions-2026-11-27-0811.csv"), "w").write(hdr + "TANK DELL,Receptions,,BAL @ HOU,2026-11-29 12:00,NFL,2.5,1.61,Caesars,,2.35,DraftKings,\n")
        open(os.path.join(td, "4codds-nfl-props-receiving-yards-2026-11-20-0810.csv"), "w").write(hdr + "TANK DELL,Receiving yards,,BAL @ HOU,2026-11-22 12:00,NFL,99.5,1.9,X,,1.9,X,\n")
        g, b, info = lines(raw, td, pd.Timestamp("2026-11-27T18:00:00Z"))
    g = g.set_index("pid")
    assert g.at["a", "market_line"] == 34.5 and g.at["a", "rec_line"] == 2.5 and g.at["b", "market_line"] == 91.5 and pd.isna(g.at["c", "market_line"]) and pd.isna(g.at["d", "market_line"])
    assert info["rec_yds"][0] == 2 and info["receptions"][0] == 1 and g.at["a", "odds_ts"] == "2026-11-27T14:11:00+00:00"
    ya = b[(b.pid == "a") & (b.market == "rec_yds")].set_index("side")
    assert ya.at["Under", "book"] == "Caesars (4codds)" and ya.at["Under", "book_odds"] == american(1.88) and ya.at["Over", "book_odds"] == -110
    ra = b[(b.pid == "a") & (b.market == "receptions")].set_index("side")
    assert abs(ra.at["Over", "book_fair_pct"] - 100 * (1 / 1.61) / (1 / 1.61 + 1 / 2.35)) < 1e-9 and abs(ra.book_fair_pct.sum() - 100) < 1e-9 and ra.at["Over", "devig_method"] == "two_way"
    assert list(b[b.pid == "b"].side) == ["Over"] and b[b.pid == "b"].devig_method.iloc[0] == "none"
    # API lines win; manual fills only what is missing
    api = pd.DataFrame(dict(pid=["a", "b"], market_line=[30.5, np.nan], rec_line=[np.nan, np.nan], odds_ts=["2026-11-27T12:00:00+00:00", None]))
    ab = pd.DataFrame(dict(pid=["a"], market=["rec_yds"], line=[30.5], side=["Under"], book=["dk"], book_odds=[-110], book_fair_pct=[50.0], devig_method=["two_way"]))
    g2, b2, used = merge(api, ab, g.reset_index(), b)
    g2 = g2.set_index("pid")
    assert g2.at["a", "market_line"] == 30.5 and g2.at["a", "rec_line"] == 2.5 and g2.at["b", "market_line"] == 91.5 and used == {"rec_yds": {"b"}, "receptions": {"a"}}
    assert set(zip(b2.pid, b2.market, b2.line)) == {("a", "rec_yds", 30.5), ("a", "receptions", 2.5), ("b", "rec_yds", 91.5)}
    g3, b3, info3 = lines(raw, "/no/such/folder")
    assert g3.market_line.isna().all() and not len(b3) and info3 == {}
    print("props_manual unit tests passed")


if __name__ == "__main__":
    unit_tests()
