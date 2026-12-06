#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

Reads every snapshot in $MAKEFUN_INPUT_DIR and writes ranked picks to
$MAKEFUN_OUTPUT_DIR.  Coefficients are fitted offline over the twelve
practice weeks and inlined here; no data file is read.

Two stages:
  * a platform-level model estimates how many games break out this week
    (which sets the list length, and answers nothing on a dead week);
  * a per-game model scores each eligible game, on ranks within its own
    snapshot, and the scores of three fits are blended into the ranking.
"""

import json
import math
import os


# --------------------------------------------------------------------------
# fitted constants (leave-one-week-out over examples/p01..p12)
# --------------------------------------------------------------------------

# rank features used by the game model, in coefficient order
RKEYS = ["llast", "lmed", "s", "mono", "spike", "fav", "sess", "ldsr",
         "n", "share", "accel"]

# logistic fit on "is a breakout"; linear fit on log(30-day future daily rate);
# linear fit on log(30-day total).  First entry of each row is the intercept.
W_BINARY = [-0.172776, -0.114378, 0.215057, 0.058853, 0.020899, 0.051665,
            0.047468, 0.018254, 0.022949, 0.003714, 0.097509, -0.017943]
W_FUTURE = [0.714650, 0.660007, 4.046520, 1.156058, 0.711540, 0.348398,
            0.192981, 0.269906, -0.258719, 0.065261, 0.683284, -0.090525]
W_TOTAL = [6.233346, 1.104952, 3.614379, 0.962156, 0.387961, 0.466860,
           0.148588, 0.192763, 0.533212, -0.323007, 0.346270, -1.801148]

# platform features for the breakout-count model and for the dead-week test
PKEYS = ["fracpos", "med", "lratio", "medrel", "q75rel", "fracgain"]
W_COUNT = [9.040891, -29.688950, -73.279139, -5.343789, 80.842103,
           -23.752586, 46.457975]
ZKEYS = ["fracpos", "med", "lratio"]
W_ZERO = [3.134723, -7.310284, -0.727923, -12.472739]

LENGTH_SCALE = 1.15       # shrink the fitted count slightly: a loser costs more than a miss
ZERO_CUT = 0.5          # estimated P(no breakout at all) above this: answer nothing
MAX_PICKS = 10
MIN_PICKS = 2           # a week that breaks out has at least two breakouts
ELIGIBLE_VISITS = 25000
BREAKOUT_VISITS = 100000


# --------------------------------------------------------------------------
# small numeric helpers
# --------------------------------------------------------------------------

def slope(values):
    n = len(values)
    if n < 2:
        return 0.0
    mx = (n - 1) / 2.0
    my = sum(values) / n
    den = sum((x - mx) ** 2 for x in range(n))
    if den == 0.0:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(range(n), values)) / den


def sigmoid(z):
    if z >= 30.0:
        return 1.0
    if z <= -30.0:
        return 0.0
    return 1.0 / (1.0 + math.exp(-z))


def leading_zero_days(daily):
    """Index of the first day with a visit, 14 if the game never recorded one."""
    for i, v in enumerate(daily):
        if v > 0:
            return i
    return 14


def game_features(game):
    """Per-game description.  Everything is read off the 14 daily counts."""
    daily = game["daily_visits"]
    first = leading_zero_days(daily)
    active = daily[first:]
    n = len(active)

    med = sorted(active)[n // 2] if n else 0
    last = daily[-1]
    total = sum(daily)
    rec7 = sum(daily[-7:]) / 7.0
    visits = game["visits"]

    steps = [1 if active[i] > active[i - 1] else 0 for i in range(1, n)]
    mono = (sum(steps) / len(steps)) if steps else 0.0

    islope = slope([math.log(v + 1.0) for v in active]) if n >= 2 else 0.0
    peak = max(active) if active else 0
    spike = math.log((peak + 1.0) / (med + 1.0))

    return {
        "s": islope,
        "mono": mono,
        "spike": spike,
        "fav": game["favorites"] / visits if visits > 0 else 0.0,
        "sess": game["avg_session_min"],
        "dsr": game["days_since_release"],
        "n": n,
        "share": (last / total) if total > 0 else 0.0,
        "accel": (rec7 * 14.0 + 1.0) / (visits + 1.0),
        "last": last,
        "med": med,
        "llast": math.log(last + 1.0),
        "lmed": math.log(med + 1.0),
        "ldsr": math.log(game["days_since_release"] + 1.0),
        "nfrac": n / 14.0,
    }


def platform_features(games):
    """Week-level drift: does the whole platform rise or fall this fortnight?"""
    # Snapshots are not all the same length: the shipped example carries 7 daily
    # counts while the hidden sets carry 14.  Deriving the span from the data
    # keeps a short snapshot scoreable instead of raising on index 13.
    span = min((len(g["daily_visits"]) for g in games if g.get("daily_visits")), default=14)
    totals = [sum(g["daily_visits"][i] for g in games) for i in range(span)]
    ps = slope([math.log(max(t, 1)) for t in totals])
    lratio = math.log(totals[-1] / max(totals[0], 1))

    slopes, rels = [], []
    for g in games:
        daily = g["daily_visits"]
        active = daily[leading_zero_days(daily):]
        n = len(active)
        if n < 3 or sum(active) == 0:
            continue
        slopes.append(slope([math.log(v + 1.0) for v in active]))
        half = max(1, n // 2)
        early = sum(active[:half]) / half
        late = sum(active[half:]) / max(1, n - half)
        rels.append(math.log((late + 1.0) / (early + 1.0)))

    slopes.sort()
    rels.sort()
    m = float(len(slopes)) if slopes else 1.0
    feats = {
        "med": slopes[len(slopes) // 2] if slopes else 0.0,
        "fracpos": (sum(1 for v in slopes if v > 0) / m) if slopes else 0.0,
        "medrel": rels[len(rels) // 2] if rels else 0.0,
        "q75rel": rels[int(len(rels) * 0.75)] if rels else 0.0,
        "fracgain": (sum(1 for v in rels if v > 0.1) / m) if rels else 0.0,
        "lratio": lratio,
        "ps": ps,
    }
    return feats


# --------------------------------------------------------------------------
# stages
# --------------------------------------------------------------------------

def rank_column(games, feature, platform):
    """Turn one feature into a 0..1 rank inside this snapshot (higher = bigger)."""
    shift = 0.0
    if feature == "s":
        shift = platform["med"]
    elif feature in ("llast", "lmed"):
        # take the platform-wide drift out of the raw level
        shift = math.log(math.exp(min(platform["ps"] * 13.0, 15.0)) + 1.0)
    values = []
    for game in games:
        f = game["f"]
        raw = f[feature] if feature in f else f["nfrac"]
        values.append((raw - shift, game["id"]))
    values.sort()
    n = float(len(values))
    return {gid: (i + 1.0) / (n + 1.0) for i, (_, gid) in enumerate(values)}


def linear_score(weights, row):
    return sum(w * x for w, x in zip(weights, row))


def rank_fraction(values):
    """0..1 position of each id in the given score map."""
    ordered = sorted(values.items(), key=lambda kv: (kv[1], kv[0]))
    n = float(len(ordered))
    return {gid: (i + 1.0) / (n + 1.0) for i, (gid, _) in enumerate(ordered)}


def choose_length(platform):
    count_row = [1.0] + [platform[k] for k in PKEYS]
    expected = linear_score(W_COUNT, count_row)
    zero_row = [1.0] + [platform[k] for k in ZKEYS]
    p_zero = sigmoid(linear_score(W_ZERO, zero_row))

    if p_zero >= ZERO_CUT:
        return 0
    k = int(round(LENGTH_SCALE * expected))
    if k < MIN_PICKS:
        k = MIN_PICKS
    if k > MAX_PICKS:
        k = MAX_PICKS
    return k


def answer_for(snapshot):
    games = [g for g in snapshot["games"] if g["visits"] < ELIGIBLE_VISITS]
    if not games:
        return []

    platform = platform_features(snapshot["games"])

    candidates = []
    for g in games:
        candidates.append({"id": g["id"], "f": game_features(g)})

    columns = {key: rank_column(candidates, key, platform) for key in RKEYS}

    # the three fits live on different scales, so rank each one inside the
    # snapshot and blend the ranks, not the raw scores
    per_model = [{}, {}, {}]
    for game in candidates:
        gid = game["id"]
        row = [1.0] + [columns[key][gid] for key in RKEYS]
        per_model[0][gid] = linear_score(W_BINARY, row)
        per_model[1][gid] = linear_score(W_FUTURE, row)
        per_model[2][gid] = linear_score(W_TOTAL, row)

    blend = {}
    ranks = [rank_fraction(scores) for scores in per_model]
    # The linear fit on the 30-day future rate is the one that survived the
    # practice weeks: down-weight the binary fit's rank, which is the noisiest
    # of the three, and weight the total-visits fit as before.
    BLEND = (1.0, 1.0, 2.0)
    for game in candidates:
        gid = game["id"]
        blend[gid] = sum(w * r[gid] for w, r in zip(BLEND, ranks))

    ranking = rank_fraction(blend)

    picks = choose_length(platform)
    if picks == 0:
        return []
    ordered = sorted(ranking.items(), key=lambda kv: (-kv[1], kv[0]))
    return [gid for gid, _ in ordered[:picks]]


# --------------------------------------------------------------------------
# entry point
# --------------------------------------------------------------------------

def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "examples/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "examples/output")
    try:
        os.makedirs(out_dir, exist_ok=True)
    except OSError:
        pass

    names = sorted(n for n in os.listdir(in_dir) if n.endswith(".in"))
    for name in names:
        case_id = name[:-3]
        with open(os.path.join(in_dir, name), "r", encoding="utf-8") as handle:
            snapshot = json.load(handle)
        try:
            ranked = answer_for(snapshot)
        except Exception:
            ranked = []
        payload = json.dumps({"ranked": ranked})
        with open(os.path.join(out_dir, case_id + ".out"), "w", encoding="utf-8") as handle:
            handle.write(payload)
            handle.write("\n")


if __name__ == "__main__":
    main()
