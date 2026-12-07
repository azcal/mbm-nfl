"""
props_adjust.py: four corrections to the raw receiving-yards median, for the SHADOW (v2) rule
in props_raw_ledger.py. Paper only. Nothing here touches the grid, the board or Unabated.

    python props_adjust.py --test

The raw receiving model does not know the market's view of the offence this week, the weather,
who is throwing, or how the last two games differed from its own target projection. Each of
those was measured against the model on 2023-2026 player-games (model projection 2+ targets):

    team implied points   x1.055 per 5 points above 22 (capped at 12 and 32)
                          under 17 implied: receivers got 87% of the model; 26+: 112%
    wind 15-19 mph        x0.854        receivers got 85% of the model
    wind 20+ mph          x0.760        74% (48 player-games: thin)
    rain or snow          x0.839        82% (not stacked on a wind term)
    backup QB starts      x0.935        92% (WR 90%, TE 96%, RB 95%)
    recent usage          x1.030 per target per game that the last two games ran above the
                          model's own target projection, capped at 4 either way

The six were fitted TOGETHER (they overlap: a low implied total is often a backup QB or bad
weather) as one multiplier on expected yards, all years, no constant. Fitted on 2023-24 alone
and scored on 2025-26 the picture was mixed: the implied-total and recent-usage slopes held
(0.053 and 0.028 against 0.054 and 0.030), the wind 20+ and backup-QB terms did not (too few
games), and overall error did not improve. So this is a bias fix for the players the rule
flags, not a better model.

On the 613 clean 2026 pregame lines, with the 2023-24 coefficients (which never saw 2026):
30% gap rule 77-48 (61.6%) adjusted against 83-61 (57.6%) raw. One season, one cut. That is
why v2 runs beside v1 on paper and does not replace it.

RAIN IS SWITCHED OFF (2026-12-07). The rain number above was fitted on games where rain or
snow was REPORTED at the stadium. The live run can only see a FORECAST, and a 60% chance on a
Thursday is a different thing. In week 13 that term turned three watch-tier unders into rule
flags (Chase Brown, Xavier Hutchinson, Darnell Washington) and all three lost. Wind stays on:
a wind forecast is the same kind of number as the wind in the history. The weather EXCLUSION
in v1 is a separate, written rule and is unchanged.

Not tested: gusts (the history has none; v2 ignores them), and a 60% rain FORECAST standing in
for rain that was actually reported.
"""
import math, os, sys
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
LOGS = os.path.join(HERE, "logs")
COEF = dict(implied=0.0535, wind15=-0.1575, wind20=-0.2741, wet=-0.1754, backup=-0.0674, usage=0.0296)
IMPLIED_MID, IMPLIED_STEP, IMPLIED_CAP = 22.0, 5.0, 2.0
USAGE_CAP = 4.0
WET_PCT = 60.0
USE_FORECAST_RAIN = False   # see the note in the header: the rain term is off until it is tested on forecasts


def multiplier(implied=None, wind=None, wet=False, backup=False, usage=0.0):
    """(multiplier, [reasons]). Any input left as None or NaN contributes nothing."""
    z, why = 0.0, []
    if implied is not None and implied == implied:
        t = float(np.clip((implied - IMPLIED_MID) / IMPLIED_STEP, -IMPLIED_CAP, IMPLIED_CAP))
        z += COEF["implied"] * t
        if abs(t) >= 0.4:
            why.append(f"team implied {implied:.1f}")
    if wind is not None and wind == wind and wind >= 20:
        z += COEF["wind20"]; why.append(f"wind {wind:.0f} mph")
    elif wind is not None and wind == wind and wind >= 15:
        z += COEF["wind15"]; why.append(f"wind {wind:.0f} mph")
    elif wet:
        z += COEF["wet"]; why.append("rain or snow")
    if backup:
        z += COEF["backup"]; why.append("backup QB")
    if usage is not None and usage == usage and usage != 0:
        u = float(np.clip(usage, -USAGE_CAP, USAGE_CAP))
        z += COEF["usage"] * u
        if abs(u) >= 1.5:
            why.append(f"last 2 games {u:+.1f} targets vs projection")
    return math.exp(z), why


def implied_totals(season, week, norm=lambda t: t):
    """{team: (implied points, source)} from the daily board's logs/predictions.csv: the books'
    spread and total where the board had them ("market"), else the board's own margin and total
    ("model"). The effect was measured on closing market numbers; the model's are a stand-in."""
    p = os.path.join(LOGS, "predictions.csv")
    if not os.path.exists(p):
        return {}
    d = pd.read_csv(p, low_memory=False)
    d = d[(d.season.astype(int) == season) & (d.week.astype(int) == week)].drop_duplicates(["home", "away"], keep="last")
    out = {}
    for x in d.itertuples():
        mk = pd.notna(x.mkt_line) and pd.notna(x.ref_total) and 28 <= float(x.ref_total) <= 62
        if mk:
            tot, hm, src = float(x.ref_total), -float(x.mkt_line), "market"          # mkt_line: negative = home favoured
        elif pd.notna(x.sp_margin) and pd.notna(x.model_total):
            tot, hm, src = float(x.model_total), float(x.sp_margin), "model"         # sp_margin: positive = home wins
        else:
            continue
        out[norm(x.home)] = (tot / 2 + hm / 2, src)
        out[norm(x.away)] = (tot / 2 - hm / 2, src)
    return out


def recent_usage(stats, season, week, proj):
    """{pid: last-two-games targets per game minus the model's projected targets}. Only players
    with two games this season before this week; everyone else is left out (no adjustment)."""
    s = stats[(stats.season.astype(int) == season) & (stats.season_type == "REG") & (stats.week.astype(int) < week)]
    s = s[s.player_id.isin(set(proj))].sort_values("week")
    out = {}
    for pid, d in s.groupby("player_id"):
        if len(d) >= 2 and pid in proj and proj[pid] == proj[pid]:
            out[pid] = float(d.targets.tail(2).mean()) - float(proj[pid])
    return out


def player_multipliers(raw, implied, tags, qbs, usage):
    """{pid: (multiplier, 'reasons')} for every row of the raw grid."""
    out = {}
    for x in raw.itertuples():
        t = (tags or {}).get(x.team, {})
        w = t.get("w") or {}
        imp = (implied or {}).get(x.team)
        m, why = multiplier(implied=imp[0] if isinstance(imp, tuple) else imp, wind=w.get("wind_mph"),
                            wet=USE_FORECAST_RAIN and bool(w) and (w.get("precip_pct", 0) >= WET_PCT or w.get("snow_cm", 0) > 0),
                            backup=str((qbs or {}).get(x.team, "")).startswith("backup QB"), usage=(usage or {}).get(x.pid, 0.0))
        out[x.pid] = (m, "; ".join(why))
    return out


def unit_tests():
    m, why = multiplier()
    assert m == 1.0 and why == []
    m, why = multiplier(implied=27.0)
    assert abs(m - math.exp(0.0535)) < 1e-9 and why == ["team implied 27.0"]
    assert abs(multiplier(implied=60.0)[0] - math.exp(0.107)) < 1e-9 and abs(multiplier(implied=5.0)[0] - math.exp(-0.107)) < 1e-9   # capped
    assert abs(multiplier(wind=17.0, wet=True)[0] - math.exp(-0.1575)) < 1e-9          # rain is not stacked on wind
    assert abs(multiplier(wind=24.0)[0] - math.exp(-0.2741)) < 1e-9 and abs(multiplier(wind=10.0, wet=True)[0] - math.exp(-0.1754)) < 1e-9
    m, why = multiplier(implied=16.0, wind=16.0, backup=True, usage=-9.0)
    assert abs(m - math.exp(0.0535 * -1.2 - 0.1575 - 0.0674 + 0.0296 * -4)) < 1e-9 and len(why) == 4, (m, why)
    assert multiplier(implied=float("nan"), wind=float("nan"), usage=float("nan"))[0] == 1.0
    st = pd.DataFrame(dict(season=2026, season_type="REG", week=[9, 10, 11, 11, 12], player_id=["a", "a", "a", "b", "a"], targets=[2, 8, 10, 5, 99]))
    u = recent_usage(st, 2026, 12, {"a": 5.0, "b": 4.0})
    assert u == {"a": 4.0}, u                                   # last two games before week 12: (8+10)/2 - 5; b has one game
    raw = pd.DataFrame(dict(pid=["a", "b"], team=["X", "Y"]))
    pm = player_multipliers(raw, {"X": 27.0}, {"Y": dict(status="poor", w=dict(wind_mph=8.0, precip_pct=80.0, snow_cm=0.0))}, {"Y": "backup QB: Z starts"}, {"a": 2.0})
    assert abs(pm["a"][0] - math.exp(0.0535 + 0.0592)) < 1e-9 and abs(pm["b"][0] - math.exp(-0.0674)) < 1e-9 and pm["b"][1] == "backup QB"   # forecast rain is off
    wy = player_multipliers(raw, {}, {"Y": dict(status="poor", w=dict(wind_mph=17.0, precip_pct=80.0, snow_cm=0.0))}, {}, {})
    assert abs(wy["b"][0] - math.exp(-0.1575)) < 1e-9 and wy["b"][1] == "wind 17 mph"                                                  # wind still applies
    print("props_adjust unit tests passed")


if __name__ == "__main__":
    unit_tests()
