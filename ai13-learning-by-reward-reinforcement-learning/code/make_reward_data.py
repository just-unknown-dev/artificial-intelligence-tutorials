# AI13: convert the episode's real outputs into remotion/src/episodes/ai13/rewardData.ts.
# Parses visual_data.txt (sections 0-10), output_qlearning.txt, the hands-on frozen_lake_q.py (verbatim) and the lagoon ring of
# visual_data.py, and re-checks them against each other wherever a number appears twice:
#   §0  the map, the tile numbers, the slip rule (FrozenLake's landings re-derived from the printed rule and checked against all
#       eight printed rows and §6's 44 hole / goal / stay odds), the random agent (18 / 1,000 = 1.8%, 18 + 982 + 0 = 1,000);
#   §1  every discount worth re-computed (gamma^(n-1));
#   §2  V* = max of Q* on every tile, the best moves = Q*'s argmax (ties as printed), the 2-decimal heatmap from V*, the three
#       worked Bellman sums re-added from V* and their landings re-derived from the slip rule, 74.0% / 82.4% from the exact odds;
#   §3  the 2,000-episode blocks against output_qlearning.txt (and against the 500-episode blocks), 5,453 goals, the snapshots'
#       best moves and scores, the final table against output_qlearning.txt's moves and 2-decimal scores, §2's best policy
#       (11 of 11), 7,384 / 10,000 and 74.02%;
#   §4  every update's arithmetic, A and B against episodes 102 / 151 move by move and against §3's snapshot after episode 102,
#       every printed path against the slip rule;
#   §5  run D against §3 (blocks, first goal, episode 1), every run's numbers;
#   §6  the best moves against §2's ties, the odds against the slip rule;
#   §7  Q-learning's blocks against §5 D, the probability rows, 'never' / 'block 4';
#   §8  the boat's path against the track (water only, one cell per move), its 36 hits, the points at moves 25 / 50 / 75 / 100,
#       the gaps, the 11 laps (and where they start), the steering re-derived from the path, the fix and the intended route;
#   §9  every game count (1,000 per side), 0 losses in 2,000 games against a random player after 100,000 games, 3,802 positions;
#   §10 33,600 pixels, 10^70,802.3 and 70,803 digits, 28,224 numbers.
# With the two script files it also checks that the strings the scripts quote (counters, chips, chart readouts, the update card)
# are exactly what the data gives.
#
# Do NOT re-run visual_data.py or frozen_lake_q.py: the narration was written against these saved outputs. This only reads them.
#
#   python -I make_reward_data.py <episode code dir> <out .ts> [<script.long.md> <script.short.md>]
#
# Standard library only.

import json
import math
import re
import sys
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

CODE = Path(sys.argv[1])
OUT = Path(sys.argv[2])
SCRIPTS = [Path(p) for p in sys.argv[3:5]]


def read(name):
    return (CODE / name).read_text(encoding="utf-8").replace("\r\n", "\n")


vd = read("visual_data.txt")
vd_py = read("visual_data.py")
out_q = read("output_qlearning.txt")
hands_py = read("frozen_lake_q.py")

# ── sections ────────────────────────────────────────────────────────────────────────────────────────────
sec = {}
cur = None
for line in vd.split("\n"):
    m = re.match(r"^== (\d+)\. (.*) ==$", line)
    if m:
        cur = int(m.group(1))
        sec[cur] = []
        continue
    if cur is not None and line.strip() and not line.startswith("(run time"):
        sec[cur].append(line)
assert sorted(sec) == list(range(11)), sorted(sec)


def find(s, pattern):
    """The first line of section s matching `pattern` (regex) and its match."""
    for line in sec[s]:
        m = re.search(pattern, line)
        if m:
            return line, m
    raise AssertionError(f"§{s}: no line matches {pattern!r}")


def jafter(line, marker):
    """The JSON list or dict that starts right after `marker` (balanced brackets; the line may continue)."""
    i = line.index(marker) + len(marker)
    while line[i] == " ":
        i += 1
    depth = 0
    for j in range(i, len(line)):
        ch = line[j]
        if ch in "[{":
            depth += 1
        elif ch in "]}":
            depth -= 1
            if depth == 0:
                return json.loads(line[i:j + 1])
    raise AssertionError(f"unbalanced after {marker!r}: {line}")


def pyl(text):
    """A Python list repr with single quotes (\"['L', 'R']\") -> list."""
    return json.loads(text.replace("'", '"'))


def inum(s):
    return int(s.replace(",", ""))


def fmt_int(n):
    return f"{int(n):,}"


def close(a, b, tol=1e-9):
    return abs(a - b) <= tol


def f4(v):
    return f"{v:.4f}"


def pct1(v):
    """A fraction as Python's hands-on prints it ('{:.1%}'), without the '%'."""
    return f"{v:.1%}"[:-1]


def pct2(v):
    return f"{v:.2%}"[:-1]


def trim(t):
    """A printed decimal without trailing zeros: '1.000000' -> '1', '0.099000' -> '0.099', '0.583890' -> '0.58389'."""
    if "." in t:
        t = t.rstrip("0").rstrip(".")
    return "0" if t in ("-0", "") else t


def rnd(text, places):
    """Round a printed decimal string half-up (Decimal) to `places` decimals, as a string."""
    q = Decimal(1).scaleb(-places)
    return str(Decimal(text).quantize(q, rounding=ROUND_HALF_UP))


LET = "LDRU"
NAMES = ["left", "down", "right", "up"]
info = []

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# §0 the environment

line, m = find(0, r"^gymnasium ([\d.]+), numpy ([\d.]+)$")
VERSIONS = {"gymnasium": m.group(1), "numpy": m.group(2)}
line, _ = find(0, r"^map \(S start")
ROWS = jafter(line, "goal): ")
assert ROWS == ["SFFF", "FHFH", "FFFH", "HFFG"], ROWS
TILES = "".join(ROWS)
line, _ = find(0, r"^tile numbers")
assert jafter(line, "col): ") == [[r * 4 + c for c in range(4)] for r in range(4)]
line, m = find(0, r"^holes: (\[[\d, ]+\]); goal: (\d+); states: (\d+); actions: (\d+) = 0 left, 1 down, 2 right, 3 up$")
HOLES = json.loads(m.group(1))
GOAL = int(m.group(2))
assert HOLES == [i for i, t in enumerate(TILES) if t == "H"] and GOAL == TILES.index("G") == 15
assert int(m.group(3)) == 16 and int(m.group(4)) == 4
END = set(HOLES) | {GOAL}
ICE = [s for s in range(16) if s not in END]
assert len(ICE) == 11
line, m = find(0, r"time limit: (\d+) moves .*reward_threshold\): ([\d.]+)$")
LIMIT = int(m.group(1))
THRESH_TEXT = m.group(2)
assert LIMIT == 100
line, m = find(0, r"^rewards that occur anywhere in the table: \[0, 1\]; the only paying move: landing on \[\[15, 1\]\] \(the goal\)$")


def land(s, d):
    """Where a slide in direction d (0 left, 1 down, 2 right, 3 up) from tile s ends (a move into the edge stays put)."""
    r, c = divmod(s, 4)
    if d == 0:
        c = max(c - 1, 0)
    elif d == 1:
        r = min(r + 1, 3)
    elif d == 2:
        c = min(c + 1, 3)
    else:
        r = max(r - 1, 0)
    return r * 4 + c


def slip(s, a):
    """The three equally likely slides of pressing a on tile s, in Gymnasium's order: 90° left of it, a itself, 90° right."""
    return [((a - 1) % 4, land(s, (a - 1) % 4)), (a, land(s, a)), ((a + 1) % 4, land(s, (a + 1) % 4))]


printed_slips = []
for line in sec[0]:
    m = re.match(r"^  tile (\d+) \(row (\d), col (\d)\), press (\w+): (.*)$", line)
    if not m:
        continue
    s, a = int(m.group(1)), NAMES.index(m.group(4))
    assert (int(m.group(2)), int(m.group(3))) == divmod(s, 4)
    parts = m.group(5).split("; ")
    got = []
    for p in parts:
        mm = re.fullmatch(r"([\d.]+) -> tile (\d+) \(row (\d), col (\d)\)( GOAL| HOLE)?", p)
        assert mm, p
        t = int(mm.group(2))
        assert (int(mm.group(3)), int(mm.group(4))) == divmod(t, 4)
        mark = (mm.group(5) or "").strip()
        assert mark == ("GOAL" if t == GOAL else "HOLE" if t in HOLES else ""), p
        got.append({"pText": mm.group(1), "tile": t, "mark": mark})
    assert [g["tile"] for g in got] == [t for _, t in slip(s, a)], (s, a, got)
    assert all(g["pText"] == "0.3333" for g in got)
    printed_slips.append({"tile": s, "move": LET[a], "pTexts": [g["pText"] for g in got], "to": [g["tile"] for g in got], "marks": [g["mark"] for g in got]})
assert [(p["tile"], p["move"]) for p in printed_slips] == [(14, "R"), (14, "D"), (4, "L"), (4, "D"), (0, "L"), (10, "L"), (8, "U"), (6, "D")]
line, _ = find(0, r"^check: every row of P sums to 1: True; the middle entry \(the intended direction\) has probability \[0\.333333\] on every ice tile$")


def kind(t):
    return "goal" if t == GOAL else "hole" if t in HOLES else "ice"


SLIP = {}
for s in ICE:
    for a in range(4):
        SLIP[f"{s}{LET[a]}"] = [{"dir": LET[d], "tile": t, "kind": kind(t), "stays": t == s} for d, t in slip(s, a)]

line, m = find(0, r"^a random agent .*1,000 episodes: reached the goal (\d+) times \(([\d.]+)%\); fell in a hole (\d+); ran out of time (\d+); average episode ([\d.]+) moves$")
RANDOM = {"episodes": 1000, "episodesText": "1,000", "goals": int(m.group(1)), "goalsText": m.group(1), "pctText": m.group(2), "holes": int(m.group(3)),
          "timeouts": int(m.group(4)), "avgMovesText": m.group(5)}
assert RANDOM["goals"] + RANDOM["holes"] + RANDOM["timeouts"] == 1000
assert pct1(RANDOM["goals"] / 1000) == RANDOM["pctText"] == "1.8"
line, m = find(0, r"^  its first episode, tile by tile: (\[[\d, ]+\]) \((\d+) moves, ended in a hole\)$")
RANDOM["firstEpisode"] = json.loads(m.group(1))
assert len(RANDOM["firstEpisode"]) - 1 == int(m.group(2)) and RANDOM["firstEpisode"][-1] in HOLES
for u, v in zip(RANDOM["firstEpisode"], RANDOM["firstEpisode"][1:]):
    assert any(v == t for a in range(4) for _, t in slip(u, a)), (u, v)
line, m = find(0, r"^  exact chance for a random agent \(from P\): ([\d.]+)$")
RANDOM["exactText"] = m.group(1)
RANDOM["exactPctShow"] = pct1(float(m.group(1)))

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# §1 reward, return and discount

DISCOUNT = {"gammas": []}
for g in ("0.9", "0.99"):
    line, m = find(1, rf"^gamma {re.escape(g)}: a reward 1, n moves from now, is worth (.*)$")
    worth = []
    for p in m.group(1).split(", "):
        mm = re.fullmatch(r"n=(\d+): ([\d.]+)", p)
        n, t = int(mm.group(1)), mm.group(2)
        assert f4(float(g) ** (n - 1)) == t, (g, n, t)
        worth.append({"n": n, "value": float(t), "text": t})
    DISCOUNT["gammas"].append({"gamma": float(g), "gammaText": g, "worth": worth})
line, m = find(1, r"^the shortest possible route from the start to the goal: (\d+) moves; worth 0\.99\^5 = ([\d.]+) with gamma 0\.99, and 0\.9\^5 = ([\d.]+) with gamma 0\.9$")
DISCOUNT["shortest"] = {"moves": int(m.group(1)), "worth99Text": m.group(2), "worth90Text": m.group(3)}
assert f4(0.99 ** 5) == m.group(2) and f4(0.9 ** 5) == m.group(3)


def worth_of(g, n):
    return next(w for w in next(x for x in DISCOUNT["gammas"] if x["gammaText"] == g)["worth"] if w["n"] == n)


# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# §2 the best possible

OPT = {}
lines2 = sec[2]
for k, line in enumerate(lines2):
    m = re.match(r"^gamma ([\d.]+): converged after (\d+) sweeps; value of each tile \(V\*\):$", line)
    if not m:
        continue
    V = [json.loads(lines2[k + 1 + i].strip()) for i in range(4)]
    mm = re.match(r"^  best move per tile \(first of any ties\): (\[.*\]); ties: (\{.*\})$", lines2[k + 5])
    pol = json.loads(mm.group(1))
    ties = json.loads(mm.group(2))
    OPT[m.group(1)] = {"gammaText": m.group(1), "sweeps": int(m.group(2)), "v": V, "vFlat": [v for row in V for v in row], "policyRows": pol,
                       "policy": "".join(pol).replace(" ", ""), "ties": {int(t): v for t, v in ties.items()}}
assert sorted(OPT) == ["0.9", "0.99", "1.0"] and OPT["0.99"]["sweeps"] == 770
P99 = OPT["0.99"]["policy"]
assert P99 == "LUUULHLHUDLHHRDG", P99
assert all(P99[s] == TILES[s] for s in END)
line, _ = find(2, r"^V\* \(gamma 0\.99\) rounded to 2 decimals, for the heatmap: ")
HEAT = jafter(line, "heatmap: ")
HEAT_FLAT = [v for row in HEAT for v in row]
V99 = OPT["0.99"]["vFlat"]
for s in range(16):
    assert close(round(V99[s], 2), HEAT_FLAT[s], 1e-9), (s, V99[s], HEAT_FLAT[s])
HEAT_TEXTS = [None if s in END else repr(HEAT_FLAT[s]) for s in range(16)]       # as printed: '0.54', '0.5'
HEAT_SHOWS = [None if s in END else f"{HEAT_FLAT[s]:.2f}" for s in range(16)]  # the same at 2 decimals, as the heatmap shows them: '0.50'
QSTAR = []
for line in sec[2]:
    m = re.match(r"^\s+(\d+) ([SFHG]): (\[.*\])$", line)
    if m and len(QSTAR) < 16 and "Q*" not in line:
        s = int(m.group(1))
        if s == len(QSTAR):
            assert m.group(2) == TILES[s]
            QSTAR.append(json.loads(m.group(3)))
assert len(QSTAR) == 16
for s in range(16):
    assert close(max(QSTAR[s]), V99[s], 1e-4), (s, QSTAR[s], V99[s])
    if s in ICE:
        best = [LET[a] for a in range(4) if close(QSTAR[s][a], max(QSTAR[s]), 1e-9)]
        assert best[0] == P99[s], (s, best)
        assert (len(best) > 1) == (s in OPT["0.99"]["ties"]), (s, best)
        if len(best) > 1:
            assert best == OPT["0.99"]["ties"][s]
WORKED = []
for line in sec[2]:
    m = re.match(r"^worked: tile (\d+) \(row \d, col \d\), press (\w+): (.*) = ([\d.]+) \(V\* of the tile: ([\d.]+)\)$", line)
    if not m:
        continue
    s, a = int(m.group(1)), NAMES.index(m.group(2))
    terms = []
    for p in m.group(3).split(" + 1/3 x "):
        p = p.removeprefix("1/3 x ")
        mm = re.fullmatch(r"\((\d) \+ 0\.99 x ([\d.]+)\)", p)
        assert mm, p
        terms.append({"rewardText": mm.group(1), "vText": mm.group(2)})
    lands = [t for _, t in slip(s, a)]
    for t, term in zip(lands, terms):
        assert term["rewardText"] == ("1" if t == GOAL else "0")
        assert f4(0 if t in END else V99[t]) == term["vText"], (s, a, t, term)
    total = sum((int(t["rewardText"]) + 0.99 * float(t["vText"])) / 3 for t in terms)
    assert f4(total) == m.group(4) and close(round(total, 4), QSTAR[s][a], 1.5e-4) and f4(V99[s]) == m.group(5)
    show = " + ".join(f"1/3 × ({t['rewardText']} + 0.99 × {t['vText']})" for t in terms) + f" = {m.group(4)}"
    # the goal ends the episode: its future is 0 (printed '0.99 x 0.0000'); the scripts write that term '(1 + 0)'
    short = " + ".join(f"1/3 × ({t['rewardText']} + 0)" if lt in END else f"1/3 × ({t['rewardText']} + 0.99 × {t['vText']})" for t, lt in zip(terms, lands)) + f" = {m.group(4)}"
    WORKED.append({"tile": s, "move": LET[a], "landings": lands, "terms": terms, "totalText": m.group(4), "vTileText": m.group(5), "show": show, "shortShow": short})
assert [(w["tile"], w["move"]) for w in WORKED] == [(14, "D"), (14, "R"), (4, "L")]
line, m = find(2, r"^exact chance that the best policy \(gamma 0\.99\) reaches the goal from the start: within 100 moves ([\d.]+); with no time limit ([\d.]+) \(= 14/17 = ([\d.]+)\)$")
EXACT = {"within100Text": m.group(1), "within100": float(m.group(1)), "noLimitText": m.group(2), "noLimit": float(m.group(2))}
assert m.group(2) == m.group(3) == f4(14 / 17)
EXACT["within100PctShow"] = pct1(EXACT["within100"])        # '74.0'
EXACT["noLimitPctShow"] = pct1(14 / 17)                     # the printed fraction 14/17 = 0.823529… → "82.4" (0.8235 alone would print 82.3)
EXACT["noLimitFractionText"] = "14/17"
assert (EXACT["within100PctShow"], EXACT["noLimitPctShow"]) == ("74.0", "82.4")
line, m = find(2, r"^the best plan that may also change with the moves left \(finite-horizon optimum\): ([\d.]+) within 100 moves$")
EXACT["finiteHorizonText"] = m.group(1)
line, m = find(2, r"^same best moves for gamma 0\.9 and 0\.99 on every tile: False; tile 2: gamma 0\.99 \['U'\], gamma 0\.9 \['L'\]$")
assert OPT["0.99"]["policy"][2] == "U" and OPT["0.9"]["policy"][2] == "L"

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# §3 the hands-on run

line, m = find(3, r"^settings: alpha ([\d.]+), gamma ([\d.]+), epsilon ([\d.]+) x ([\d.]+) per episode \(floor ([\d.]+)\), ([\d,]+) episodes$")
SETTINGS = {"alpha": float(m.group(1)), "alphaText": m.group(1), "gamma": float(m.group(2)), "gammaText": m.group(2), "eps0Text": m.group(3),
            "decayText": m.group(4), "floorText": m.group(5), "episodes": inum(m.group(6)), "episodesText": m.group(6)}
assert (SETTINGS["alphaText"], SETTINGS["gammaText"], SETTINGS["decayText"], SETTINGS["floorText"], SETTINGS["episodes"]) == ("0.1", "0.99", "0.999", "0.01", 10000)
line, _ = find(3, r"^training success per 2,000 episodes")
S2000 = jafter(line, "prints): ")
line, _ = find(3, r"^training success per 500 episodes:")
S500 = jafter(line, "episodes: ")
assert len(S2000) == 5 and len(S500) == 20
for k in range(5):
    assert close(sum(S500[4 * k:4 * k + 4]) / 4, S2000[k], 1e-9), k
for v in S500:
    assert close(v * 500, round(v * 500), 1e-6)
line, _ = find(3, r"^epsilon after episodes 500")
EPS = jafter(line, "10,000: ")
assert len(EPS) == 20
e = 1.0
for ep in range(1, 10001):
    e = max(0.01, e * 0.999)
    if ep % 500 == 0:
        assert f4(e) == f4(EPS[ep // 500 - 1]), (ep, e)
line, m = find(3, r"^epsilon reaches its floor 0\.01 after episode ([\d,]+)$")
EPS_FLOOR_AT = inum(m.group(1))
e, ep = 1.0, 0
while e > 0.01:
    ep += 1
    e = max(0.01, e * 0.999)
assert ep == EPS_FLOOR_AT == 4603
line, m = find(3, r"^first episode that reached the goal: (\d+); total goals in training: ([\d,]+) of 10,000$")
FIRST_GOAL = int(m.group(1))
TOTAL_GOALS = inum(m.group(2))
assert FIRST_GOAL == 102 and round(sum(S500) * 500) == TOTAL_GOALS == 5453
line, _ = find(3, r"^exact success of the greedy policy")
EXACT_BY = {int(k): v for k, v in jafter(line, "10,000: ").items()}
assert sorted(EXACT_BY) == list(range(0, 10001, 500))
assert f4(EXACT_BY[10000]) == EXACT["within100Text"]
SNAPS = []
for line in sec[3]:
    m = re.match(r"^Q-table after episode ([\d,]+): nonzero cells (\d+) of 64; best score per tile (\[.*\]); best moves (\[.*\])$", line)
    if m:
        best = json.loads(m.group(3))
        rows = json.loads(m.group(4))
        pol = "".join(rows).replace(" ", "")
        assert all(pol[s] == TILES[s] for s in END) and len(best) == 16
        SNAPS.append({"episode": inum(m.group(1)), "episodeText": m.group(1), "nonzero": int(m.group(2)), "best": best,
                      "bestTexts": [None if s in END else repr(best[s]) for s in range(16)], "policyRows": rows, "policy": pol})
assert [s["episode"] for s in SNAPS] == [0, 101, 102, 200, 500, 1000, 2000, 5000, 10000]
SNAP = {s["episode"]: s for s in SNAPS}
assert [SNAP[e]["nonzero"] for e in (102, 200, 500, 1000)] == [1, 30, 42, 44]
QFIN = []
k0 = next(i for i, l in enumerate(sec[3]) if l.startswith("final Q-table"))
for i in range(16):
    m = re.match(r"^\s+(\d+) ([SFHG]): (\[.*\])$", sec[3][k0 + 1 + i])
    assert int(m.group(1)) == i and m.group(2) == TILES[i]
    QFIN.append(json.loads(m.group(3)))
for s in range(16):
    assert close(max(QFIN[s]), SNAP[10000]["best"][s], 1e-9)
    best_a = max(range(4), key=lambda a: (QFIN[s][a], -a))
    if s in ICE:
        assert LET[best_a] == SNAP[10000]["policy"][s]
line, _ = find(3, r"^final best score per tile \(rounded as the hands-on prints\): ")
FIN2 = jafter(line, "prints): ")
line, _ = find(3, r"^final best move per tile: ")
FIN_POL_ROWS = jafter(line, "per tile: ")
assert "".join(FIN_POL_ROWS).replace(" ", "") == SNAP[10000]["policy"] == P99
line, _ = find(3, r"^same as the best possible moves \(section 2, gamma 0\.99\) on 11 of 11 ice tiles: True$")
assert sum(1 for s in ICE if SNAP[10000]["policy"][s] in ([P99[s]] + OPT["0.99"]["ties"].get(s, []))) == 11
line, m = find(3, r"^exact success of the learned policy within 100 moves: ([\d.]+) \(best possible: ([\d.]+)\)$")
assert m.group(1) == m.group(2) == EXACT["within100Text"]
line, m = find(3, r"^the hands-on's test, 10,000 greedy games: ([\d,]+) reached the goal \(([\d.]+)%\)$")
TEST = {"games": 10000, "gamesText": "10,000", "goals": inum(m.group(1)), "goalsText": m.group(1), "pctText": m.group(2)}
assert pct2(TEST["goals"] / 10000) == TEST["pctText"] == "73.84"
TEST["pct1Show"] = pct1(TEST["goals"] / 10000)               # '73.8'
line, m = find(3, r"^learned best scores vs the true values V\* \(gamma 0\.99\): start ([\d.]+) vs ([\d.]+); average gap over the 11 ice tiles ([\d.]+); largest ([\d.]+)$")
GAP = {"startText": m.group(1), "startVText": m.group(2), "avgText": m.group(3), "largestText": m.group(4)}
assert m.group(1) == f4(QFIN[0][0]) and m.group(2) == f4(V99[0])
line, _ = find(3, r"^learned best score per tile minus V\*: ")
MINUS_V = jafter(line, "minus V*: ")
for s in range(16):
    assert close(MINUS_V[s], SNAP[10000]["best"][s] - V99[s], 2e-4), s

# output_qlearning.txt (the hands-on's own print)
OUT_LINES = out_q.rstrip("\n").split("\n")
assert len(OUT_LINES) == 16
BLOCKS = []
for k in range(5):
    m = re.fullmatch(r"episodes ([\d,]+)-([\d,]+): reached the goal ([\d.]+)%", OUT_LINES[k])
    a, b = inum(m.group(1)), inum(m.group(2))
    assert (a, b) == (2000 * k + 1, 2000 * k + 2000)
    assert pct1(S2000[k]) == m.group(3), (k, S2000[k], m.group(3))
    BLOCKS.append({"from": a, "to": b, "rangeText": f"{m.group(1)}-{m.group(2)}", "value": S2000[k], "pctText": m.group(3), "line": k})
assert OUT_LINES[5] == "best move per tile:" and OUT_LINES[10] == "best score per tile:"
assert [l.strip() for l in OUT_LINES[6:10]] == FIN_POL_ROWS
OUT_SCORES = [l.split() for l in OUT_LINES[11:15]]
for r in range(4):
    for c in range(4):
        s = 4 * r + c
        assert OUT_SCORES[r][c] == f"{SNAP[10000]['best'][s]:.2f}", (s, OUT_SCORES[r][c])
        assert close(float(OUT_SCORES[r][c]), FIN2[r][c], 1e-9)
m = re.fullmatch(r"greedy policy: reached the goal in ([\d,]+) of 10,000 games", OUT_LINES[15])
assert m.group(1) == TEST["goalsText"]

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# §4 updates by hand and the episodes move by move


def parse_path(text):
    path = json.loads(text)
    out = []
    for t, mv, l, r in path:
        assert mv in LET
        out.append([t, mv, l, int(r)])
    return out


def check_path(path, name):
    assert path[0][0] == 0, name
    for i, (t, mv, l, r) in enumerate(path):
        assert t in ICE, (name, i)
        assert l in [x for _, x in slip(t, LET.index(mv))], (name, i, t, mv, l)
        assert r == (1 if l == GOAL else 0), (name, i)
        if i + 1 < len(path):
            assert path[i + 1][0] == l, (name, i)
    assert path[-1][2] in END or len(path) == LIMIT, name


UPD = {}
blk = sec[4]
for k, line in enumerate(blk):
    m = re.match(r"^([ABCD])\. (.*?): episode ([\d,]+), move (\d+): at tile (\d+) \(row \d, col \d\), pressed (\w+), landed on tile (\d+) \(row \d, col \d\)( \(the goal\))?, reward (\d)$", line)
    if not m:
        continue
    key = m.group(1)
    s, a, s2, rew = int(m.group(5)), NAMES.index(m.group(6)), int(m.group(7)), int(m.group(9))
    m1 = re.match(rf"^  old Q\({s}, {NAMES[a]}\) = ([\d.]+); Q of the landing tile {s2} = (\[.*\]), best = ([\d.]+)$", blk[k + 1])
    m2 = re.match(r"^  target = reward \+ gamma x best = (\d) \+ 0\.99 x ([\d.]+) = ([\d.]+)$", blk[k + 2])
    m3 = re.match(r"^  error = target - old = (-?[\d.]+); new Q = old \+ alpha x error = ([\d.]+) \+ 0\.1 x (-?[\d.]+) = ([\d.]+)$", blk[k + 3])
    assert m1 and m2 and m3, key
    oldT, qn, bestT = m1.group(1), json.loads(m1.group(2)), m1.group(3)
    assert m2.group(1) == str(rew) and m2.group(2) == bestT and m3.group(2) == oldT and m3.group(1) == m3.group(3)
    targetT, errT, newT = m2.group(3), m3.group(1), m3.group(4)
    assert close(max(qn), float(bestT), 1e-6)
    assert abs(rew + 0.99 * float(bestT) - float(targetT)) < 2e-6 and abs(float(targetT) - float(oldT) - float(errT)) < 2e-6
    assert abs(float(oldT) + 0.1 * float(errT) - float(newT)) < 2e-6
    to, tb, tt, te, tn = trim(oldT), trim(bestT), trim(targetT), trim(errT), trim(newT)
    UPD[key] = {
        "label": m.group(2), "episode": inum(m.group(3)), "episodeText": m.group(3), "move": int(m.group(4)), "tile": s, "action": LET[a], "actionName": NAMES[a],
        "landed": s2, "reward": rew, "old": float(oldT), "oldText": oldT, "landingQ": qn, "best": float(bestT), "bestText": bestT,
        "target": float(targetT), "targetText": targetT, "error": float(errT), "errorText": errT, "new": float(newT), "newText": newT,
        "oldShow": to, "bestShow": tb, "targetShow": tt, "errorShow": te, "newShow": tn,
        "targetEq": f"target = {rew} + 0.99 × {tb} = {tt}",
        "newEq": f"new Q = {to} + 0.1 × ({tt} − {to}) = {tn}",
        "newEqError": f"new Q = {to} + 0.1 × {te} = {tn}",
    }
assert sorted(UPD) == ["A", "B", "C", "D"]
line, m = find(4, r"^updates in the whole run: ([\d,]+) \(one per move\)$")
UPDATES_TOTAL = inum(m.group(1))
EPISODES = {}
for line in sec[4]:
    m = re.match(r"^episode (\d+) move by move \[tile, move pressed, landed on, reward\] \((\d+) moves\): (\[.*\])$", line)
    if m:
        p = parse_path(m.group(3))
        assert len(p) == int(m.group(2))
        check_path(p, f"episode {m.group(1)}")
        EPISODES[int(m.group(1))] = p
assert sorted(EPISODES) == [1, 102, 151]
assert len(EPISODES[102]) == 18 and [st[3] for st in EPISODES[102]] == [0] * 17 + [1]
A, B = UPD["A"], UPD["B"]
assert (A["episode"], A["move"]) == (102, 18) and EPISODES[102][17] == [A["tile"], A["action"], A["landed"], A["reward"]] == [14, "U", 15, 1]
assert (B["episode"], B["move"]) == (151, 13) and EPISODES[151][12] == [B["tile"], B["action"], B["landed"], B["reward"]] == [10, "R", 14, 0]
assert B["landingQ"] == [0.0, 0.0, 0.0, A["new"]] and B["best"] == A["new"] == SNAP[102]["best"][14] == 0.1 and SNAP[102]["policy"][14] == "U"
assert FIRST_GOAL == A["episode"]
assert UPD["D"]["landed"] == GOAL and UPD["C"]["episode"] == 5000 and UPD["C"]["move"] == 1

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# §5 exploration vs exploitation

RUNS = {}
blk = sec[5]
for k, line in enumerate(blk):
    m = re.match(r"^([A-E])\. (.*):$", line)
    if not m:
        continue
    key = m.group(1)
    m1 = re.match(r"^  training success per 1,000 episodes (\[.*\]); overall ([\d.]+); first goal at episode (\w+)$", blk[k + 1])
    m2 = re.match(r"^  learned greedy policy (\[.*\]); exact success within 100 moves ([\d.]+); cells of Q still zero: (\d+) of 64$", blk[k + 2])
    m3 = re.match(r"^  its episode 1 move by move \[tile, move pressed, landed on, reward\]: (\[.*\])$", blk[k + 3])
    assert m1 and m2 and m3, key
    s1000 = json.loads(m1.group(1))
    assert len(s1000) == 10 and close(sum(s1000) / 10, float(m1.group(2)), 6e-5)
    rows = json.loads(m2.group(1))
    path = parse_path(m3.group(1))
    check_path(path, f"run {key}")
    fg = None if m1.group(3) == "None" else int(m1.group(3))
    RUNS[key] = {"label": m.group(2), "success1000": s1000, "pctShows": [pct1(v) for v in s1000], "overallText": m1.group(2),
                 "overallPctShow": pct1(float(m1.group(2))), "firstGoal": fg, "policyRows": rows, "policy": "".join(rows).replace(" ", ""),
                 "exactText": m2.group(2), "exactPctShow": pct1(float(m2.group(2))), "zeroCells": int(m2.group(3)), "episode1": path}
assert sorted(RUNS) == list("ABCDE")
D = RUNS["D"]
for k in range(10):
    assert close((S500[2 * k] + S500[2 * k + 1]) / 2, D["success1000"][k], 1e-9)
assert D["firstGoal"] == FIRST_GOAL and D["policy"] == P99 and D["exactText"] == EXACT["within100Text"] and D["episode1"] == EPISODES[1]
assert float(D["overallText"]) * 10000 == TOTAL_GOALS
assert RUNS["A"]["zeroCells"] == 64 and RUNS["A"]["firstGoal"] is None and all(v == 0 for v in RUNS["A"]["success1000"])
assert all(st[1] == "L" for st in RUNS["A"]["episode1"]) and RUNS["A"]["episode1"][-1][2] in HOLES
assert RUNS["A"]["policy"] == SNAP[0]["policy"]
assert RUNS["E"]["policy"] == P99 and RUNS["C"]["policy"] == P99
assert RUNS["B"]["firstGoal"] == 56

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# §6 the strange best moves

ODDS = {}
BEST6 = {}
for line in sec[6]:
    m = re.match(r"^  tile (\d+) \(row \d, col \d\): best (\[.*?\]); (.*)$", line)
    if not m:
        continue
    s = int(m.group(1))
    best = pyl(m.group(2))
    expect = [P99[s]] + OPT["0.99"]["ties"].get(s, [])[1:] if s not in OPT["0.99"]["ties"] else OPT["0.99"]["ties"][s]
    assert best == expect, (s, best, expect)
    BEST6[s] = best
    for part in m.group(3).split(" | "):
        mm = re.fullmatch(r"(\w+) hole ([\d.]+) goal ([\d.]+) stay ([\d.]+)", part)
        a = NAMES.index(mm.group(1))
        lands = [t for _, t in slip(s, a)]
        h, g, st = (sum(1 for t in lands if t in HOLES) / 3, sum(1 for t in lands if t == GOAL) / 3, sum(1 for t in lands if t == s) / 3)
        assert (f4(h), f4(g), f4(st)) == (mm.group(2), mm.group(3), mm.group(4)), (s, a)
        ODDS[f"{s}{LET[a]}"] = {"hole": float(mm.group(2)), "goal": float(mm.group(3)), "stay": float(mm.group(4)), "holeText": mm.group(2), "goalText": mm.group(3),
                                "stayText": mm.group(4), "holePctShow": str(round(h * 100)), "goalPctShow": str(round(g * 100)), "stayPctShow": str(round(st * 100))}
assert sorted(BEST6) == ICE and len(ODDS) == 44
line, _ = find(6, r"^the best moves press into a wall or away from a hole")
STRANGE_NOTE = line
assert P99[4] == "L" and P99[10] == "L" and P99[8] == "U" and P99[13] == "R" and P99[0] == "L"

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# §7 REINFORCE

line, m = find(7, r"^settings: learning rate ([\d.]+), gamma ([\d.]+), ([\d,]+) episodes, all moves start at probability ([\d.]+); update after each episode: (.*)$")
PG = {"lrText": m.group(1), "gammaText": m.group(2), "episodes": inum(m.group(3)), "episodesText": m.group(3), "startText": m.group(4), "ruleText": m.group(5)}
line, _ = find(7, r"^training success per 1,000 episodes: ")
PG["success1000"] = jafter(line, "episodes: ")
assert len(PG["success1000"]) == 20
PG["pctShows"] = [pct1(v) for v in PG["success1000"]]
line, _ = find(7, r"^Q-learning's training success per 1,000 episodes")
PG["qlearning1000"] = jafter(line, "first 10,000): ")
assert PG["qlearning1000"] == D["success1000"]
PG["probs"] = {}
for line in sec[7]:
    m = re.match(r"^probability of each move at tile (\d+) \(row \d, col \d\) \(left, down, right, up\), every 1,000 episodes: (\{.*\})$", line)
    if m:
        d = json.loads(m.group(2))
        assert sorted(int(k) for k in d) == list(range(0, 20001, 1000))
        for k, row in d.items():
            assert abs(sum(row) - 1) <= 0.003, (m.group(1), k, row)
        PG["probs"][int(m.group(1))] = {"episodes": [int(k) for k in d], "rows": [d[k] for k in d], "texts": [[repr(v) for v in d[k]] for k in d]}
assert sorted(PG["probs"]) == [0, 4, 10, 14]
assert [PG["probs"][4]["rows"][i][0] for i in (0, 1, 2, 3, 20)] == [0.25, 0.436, 0.642, 0.911, 0.999]
line, m = find(7, r"^final most likely move per tile: (\[.*\]); same as a best move on (\d+) of 11 ice tiles")
PG["policyRows"] = json.loads(m.group(1))
PG["policy"] = "".join(PG["policyRows"]).replace(" ", "")
PG["sameCount"] = int(m.group(2))
assert sum(1 for s in ICE if PG["policy"][s] in (BEST6[s] + [OPT["0.9"]["policy"][s]] + OPT["0.9"]["ties"].get(s, []))) == PG["sameCount"] == 10
line, m = find(7, r"^exact success within 100 moves: the policy as it plays \(sampling its probabilities\) ([\d.]+); always its most likely move ([\d.]+)$")
PG["exactSampleText"], PG["exactGreedyText"] = m.group(1), m.group(2)
PG["exactSamplePctShow"] = pct1(float(m.group(1)))
line, m = find(7, r"^first 1,000-episode block with training success of 60% or more: REINFORCE (never); Q-learning block (\d+) \(episodes ([\d,]+)-([\d,]+)\)$")
assert all(v < 0.6 for v in PG["success1000"])
qb = int(m.group(2))
assert D["success1000"][qb - 1] >= 0.6 and all(v < 0.6 for v in D["success1000"][:qb - 1])
PG["first60"] = {"reinforce": None, "qlearningBlock": qb, "qlearningRangeText": f"{m.group(3)}-{m.group(4)}"}

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# §8 the made-up race track

k0 = next(i for i, l in enumerate(sec[8]) if l.startswith("made-up track"))
TRACK_ROWS = ["".join(sec[8][k0 + 1 + i].split()) for i in range(5)]
assert TRACK_ROWS[0] == "S........F" and all(len(r) == 10 for r in TRACK_ROWS)
RING = [tuple(p) for p in json.loads(re.search(r"^RING = (\[.*?\])", vd_py, re.M).group(1).replace("(", "[").replace(")", "]"))]
assert len(RING) == 8
line, m = find(8, r"^rules: .*driving onto a target pays (\d+) point \(every time\); crossing the finish pays (\d+) and ends the race; a race lasts at most (\d+) moves; targets at (\[.*\]) \(row, col\)$")
TARGET_PAY, FINISH_PAY, RACE = int(m.group(1)), int(m.group(2)), int(m.group(3))
TARGETS = [tuple(t) for t in json.loads(m.group(4))]
assert TARGETS == [(i, j) for i in range(5) for j in range(10) if TRACK_ROWS[i][j] == "T"]
line, m = find(8, r"^learner: Q-learning, .*state = \(cell, heading\): (\d+) states x (\d+) steering choices$")
TRACK_STATES, TRACK_CHOICES = int(m.group(1)), int(m.group(2))
assert TRACK_STATES == 4 * sum(1 for r in TRACK_ROWS for ch in r if ch != "#")
line, m = find(8, r"^learned policy, scored as written: (\d+) points in (\d+) moves; finished: (False|True); targets hit (\d+) times$")
LEARNED = {"points": int(m.group(1)), "moves": int(m.group(2)), "finished": m.group(3) == "True", "hits": int(m.group(4))}
line, _ = find(8, r"^  its full path, (\d+) cells from the start")
BOAT_PATH = [tuple(p) for p in jafter(line, "(row, col): ")]
assert len(BOAT_PATH) == 101
line, _ = find(8, r"^  its steering, first 21 moves: ")
STEER21 = jafter(line, "21 moves: ")
line, m = find(8, r"^  full clockwise laps of the lagoon ring \(8 moves each\): (\d+), starting at moves (\[.*?\]) \.\.\.; moves between target hits: (\[.*?\]) \.\.\.; where it is after move 100: (\[.*?\])$")
LAPS = int(m.group(1))
LAP_STARTS4 = json.loads(m.group(2))
GAPS9 = json.loads(m.group(3))
END_CELL = tuple(json.loads(m.group(4)))
line, m = find(8, r"^  points by move 25, 50, 75, 100: (\[.*\])$")
POINTS = json.loads(m.group(1))
line, m = find(8, r"^the intended policy \(go straight to the finish\): (\d+) points in (\d+) moves; finished: True$")
INTENDED = {"points": int(m.group(1)), "moves": int(m.group(2))}
line, _ = find(8, r"^the learned scores at the start")
START_Q = jafter(line, "turn right): ")
line, m = find(8, r"^the fix, targets pay 0 \(only finishing pays\): the same learner scores (\d+) points in (\d+) moves; finished: True; path (\[.*\])$")
FIX = {"points": int(m.group(1)), "moves": int(m.group(2)), "path": [tuple(p) for p in json.loads(m.group(3))]}

# checks: the path is on water, one cell per move (or a bump that keeps the cell), its hits, points, gaps, laps and steering
HEADS = [(0, 1), (1, 0), (0, -1), (-1, 0)]                     # right, down, left, up (clockwise)
for p in BOAT_PATH + FIX["path"]:
    assert TRACK_ROWS[p[0]][p[1]] != "#", p
HIT_MOVES = [t for t in range(1, len(BOAT_PATH)) if BOAT_PATH[t] in TARGETS]
assert len(HIT_MOVES) == LEARNED["hits"] == LEARNED["points"] == 36 and not LEARNED["finished"]
assert [sum(1 for t in HIT_MOVES if t <= mv) for mv in (25, 50, 75, 100)] == POINTS == [8, 17, 27, 36]
assert [b - a for a, b in zip(HIT_MOVES, HIT_MOVES[1:])][:9] == GAPS9
laps = [t for t in range(len(BOAT_PATH) - 8) if BOAT_PATH[t:t + 9] == RING + [RING[0]]]
assert len(laps) == LAPS == 11 and laps[:4] == LAP_STARTS4 and laps == [5 + 8 * i for i in range(11)]
assert BOAT_PATH[-1] == END_CELL
h = 0
steer = []
for t in range(1, len(BOAT_PATH)):
    d = (BOAT_PATH[t][0] - BOAT_PATH[t - 1][0], BOAT_PATH[t][1] - BOAT_PATH[t - 1][1])
    assert d in HEADS, (t, d)
    nh = HEADS.index(d)
    steer.append({0: "straight", 1: "turn right", 3: "turn left"}[(nh - h) % 4])
    h = nh
assert steer[:21] == STEER21
assert FIX["path"] == [(0, j) for j in range(10)] and FIX["points"] == INTENDED["points"] == FINISH_PAY and FIX["moves"] == INTENDED["moves"] == 9
LAP_AT = [None] * len(BOAT_PATH)                                # the lap the boat is on after move t (None before the first)
for t in range(len(BOAT_PATH)):
    started = [i for i, s in enumerate(laps) if s <= t]
    LAP_AT[t] = len(started) if started else None

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# §9 tic-tac-toe self-play

line, m = find(9, r"^the perfect player \(full game-tree search\) scores the empty board as 0 \(a draw\)$")
TTT = []
for line in sec[9]:
    m = re.match(r"^after ([\d,]+) self-play games \(([\d,]+) positions in its table\): ", line)
    if not m:
        continue
    rx = jafter(line, "1,000 games as X")
    ro = jafter(line[line.index("as O"):], "as O")
    px_i = line.index("vs the perfect player")
    px = jafter(line[px_i:], "as X")
    po = jafter(line[line.index("as O", px_i):], "as O")
    for r in (rx, ro, px, po):
        assert sorted(r) == ["draw", "loss", "win"] and sum(r.values()) == 1000
    TTT.append({"games": inum(m.group(1)), "gamesText": m.group(1), "positions": inum(m.group(2)), "positionsText": m.group(2),
                "random": {"X": rx, "O": ro}, "perfect": {"X": px, "O": po}})
assert [t["games"] for t in TTT] == [0, 1000, 10000, 100000]
assert [t["perfect"]["X"]["loss"] for t in TTT] == [780, 317, 0, 0] and [t["perfect"]["O"]["loss"] for t in TTT] == [961, 713, 81, 0]
assert all(t["perfect"][s]["win"] == 0 for t in TTT for s in "XO")
last = TTT[-1]
assert last["perfect"]["X"]["draw"] == last["perfect"]["O"]["draw"] == 1000 and last["random"]["X"]["loss"] + last["random"]["O"]["loss"] == 0

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# §10 why a table doesn't scale

line, m = find(10, r"^FrozenLake 4 x 4: 16 tiles x 4 moves = (\d+) Q-values; FrozenLake 8 x 8: 64 x 4 = (\d+)$")
SCALE = {"lake4": int(m.group(1)), "lake8": int(m.group(2))}
assert SCALE["lake4"] == 64 and SCALE["lake8"] == 256
line, m = find(10, r"^our race track: (\d+) states \(cell, heading\) x (\d+) steering choices = (\d+) Q-values$")
SCALE["track"] = int(m.group(3))
assert int(m.group(1)) == TRACK_STATES and int(m.group(1)) * int(m.group(2)) == SCALE["track"] == 228
line, m = find(10, r"^tic-tac-toe: our self-play table holds ([\d,]+) positions$")
SCALE["ttt"], SCALE["tttText"] = inum(m.group(1)), m.group(1)
assert SCALE["ttt"] == last["positions"] == 3802
line, m = find(10, r"^one raw Atari 2600 frame .*: (\d+) x (\d+) pixels = ([\d,]+), each one of (\d+) colours: (\d+)\^([\d,]+) possible screens = 10\^([\d,.]+), a number with ([\d,]+) digits$")
W_, H_, NPIX, NCOL = int(m.group(1)), int(m.group(2)), inum(m.group(3)), int(m.group(4))
assert W_ * H_ == NPIX == 33600 and NCOL == int(m.group(5)) == 128 and inum(m.group(6)) == NPIX
digits = NPIX * math.log10(128)
assert f"{digits:,.1f}" == m.group(7) and int(digits) + 1 == inum(m.group(8))
SCALE["atari"] = {"width": W_, "height": H_, "pixels": NPIX, "pixelsText": m.group(3), "colours": NCOL, "powerText": m.group(7),
                  "powerIntText": m.group(7).split(".")[0], "digitsText": m.group(8),
                  "screensShow": f"128^{{{m.group(3)}}}", "tenPowerShow": f"10^{{{m.group(7).split('.')[0]}}}"}
line, m = find(10, r"^DQN's input instead \(Mnih et al\. 2015\): (\d+) frames of (\d+) x (\d+) = ([\d,]+) numbers into a convolutional network with one output \(a Q-value\) per joystick action, (\d+) to (\d+) per game$")
SCALE["dqn"] = {"frames": int(m.group(1)), "size": int(m.group(2)), "numbers": inum(m.group(4)), "numbersText": m.group(4), "actionsMin": int(m.group(5)),
                "actionsMax": int(m.group(6))}
assert int(m.group(1)) * int(m.group(2)) * int(m.group(3)) == SCALE["dqn"]["numbers"] == 28224

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# the hands-on

SRC_LINES = hands_py.rstrip("\n").split("\n")
CODE_LINES = []
for i, l in enumerate(SRC_LINES):
    if not l.strip():
        continue
    if i < 3 and l.startswith("#"):
        continue
    CODE_LINES.append(l)


def cidx(sub, start=0):
    hits = [i for i, l in enumerate(CODE_LINES) if sub in l and i >= start]
    assert hits, sub
    return hits[0]


QLINES = {
    "imports": [cidx("import gymnasium"), cidx("import numpy")],
    "makeLake": cidx('env = gym.make("FrozenLake-v1")'),
    "seed": cidx("env.reset(seed=0)"),
    "dice": cidx("rng = np.random.default_rng(0)"),
    "qTable": cidx("Q = np.zeros((16, 4))"),
    "settings": cidx("alpha, gamma, epsilon = 0.1, 0.99, 1.0"),
    "episodeLoop": cidx("for episode in range(1, 10_001):"),
    "explore": [cidx("if rng.binomial(1, epsilon):"), cidx("action = rng.integers(4)")],
    "exploit": [cidx("else:"), cidx("action = Q[state].argmax()")],
    "step": cidx("env.step(action)"),
    "target": cidx("target = reward + gamma * Q[next_state].max()"),
    "update": cidx("Q[state, action] += alpha * (target - Q[state, action])"),
    "decay": cidx("epsilon = max(0.01, epsilon * 0.999)"),
    "printCurve": [cidx("if episode % 2000 == 0:"), cidx("wins = 0", cidx("if episode % 2000 == 0:"))],
    "bestMoves": [cidx("tiles = env.unwrapped.desc"), cidx('print("best move per tile:"')],
    "bestScores": cidx('print("best score per tile:"'),
    "test": [cidx("goals = 0"), len(CODE_LINES) - 1],
}
assert CODE_LINES[QLINES["test"][1]].startswith('print(f"greedy policy')
assert CODE_LINES[QLINES["exploit"][1]].strip().startswith("action = Q[state].argmax()")
OUTLINES = {"blocks": [0, 4], "bestMoves": [5, 9], "bestScores": [10, 14], "greedy": 15}

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# what the scripts quote (derived from the data above; every string must appear verbatim in the script)

s500_pct = [pct1(v) for v in S500]

QUOTES_LONG = [
    f"random moves: {RANDOM['goals']} of 1,000 episodes reach the goal ({RANDOM['pctText']}%)",
    f"after 10,000 tries: {TEST['goalsText']} of 10,000 test games ({TEST['pct1Show']}%)",
    f"`n = 10: {worth_of('0.99', 10)['text']}` · `n = 50: {worth_of('0.99', 50)['text']}`",
    f"`n = 10: {worth_of('0.9', 10)['text']}` · `n = 50: {worth_of('0.9', 50)['text']}`",
    " / ".join(" ".join(P99[4 * r:4 * r + 4]) for r in range(4)),
    " / ".join(" ".join("·" if HEAT_SHOWS[4 * r + c] is None else HEAT_SHOWS[4 * r + c] for c in range(4)) for r in range(4)),
    WORKED[0]["shortShow"],
    f"sweep 1 … {OPT['0.99']['sweeps']}",
    f"best possible: {EXACT['within100PctShow']}% within 100 moves",
    f"{EXACT['noLimitPctShow']}% with no time limit",
    UPD["A"]["targetEq"], UPD["A"]["newEq"], UPD["B"]["targetEq"], UPD["B"]["newEqError"],
    "nonzero Q-values: " + " → ".join(str(SNAP[e]["nonzero"]) for e in (102, 200, 500, 1000)) + " of 64",
    "tile 14 `" + " → ".join(SNAP[e]["bestTexts"][14] for e in (102, 200, 500, 1000)) + "`",
    f"first goal: episode {RUNS['B']['firstGoal']}",
    f"success {RUNS['B']['overallPctShow']}%",
    " / ".join(" ".join(RUNS["B"]["policy"][4 * r:4 * r + 4]) for r in range(4)),
    f"its greedy policy, exact: {RUNS['B']['exactPctShow']}%",
    f"1.0 → {f4(EPS[0])} (episode 500) → {f4(EPS[1])} (1,000) → {f4(EPS[3])} (2,000) → 0.01 from episode {fmt_int(EPS_FLOOR_AT)}",
    f"{s500_pct[0]}% → {s500_pct[1]}% → {s500_pct[2]}% → … → {s500_pct[8]}%",
    f"episodes 1–2,000: {BLOCKS[0]['pctText']}%", f"4,001–6,000: {BLOCKS[2]['pctText']}%",
    f"0 → {pct2(EXACT_BY[500])}% (episode 500) → {pct2(EXACT_BY[1000])}% (1,000) → {pct2(EXACT_BY[2000])}% (2,000)",
    f"test, no exploring: {TEST['goalsText']} of 10,000 games ({TEST['pct1Show']}%)",
    f"`press left: up · stays · down · hole {ODDS['4L']['holePctShow']}%`",
    f"`press down: stays · down · hole {ODDS['4D']['holePctShow']}%`",
    f"`press left: hole {ODDS['10L']['holePctShow']}%` vs `press right: hole {ODDS['10R']['holePctShow']}%`",
    "`" + " → ".join([PG["probs"][4]["texts"][0][0]] + [f"{PG['probs'][4]['texts'][i][0]} ({fmt_int(i * 1000)})" for i in (1, 2, 3, 20)]) + "`",
    f"`{PG['pctShows'][0]}% → {PG['pctShows'][10]}% (11,000) → {PG['pctShows'][11]}% (12,000) → {PG['pctShows'][19]}% (20,000)`",
    f"`{D['pctShows'][0]}% → {D['pctShows'][3]}% (4,000) → {D['pctShows'][9]}% (10,000)`",
    f"REINFORCE as it plays, exact: {PG['exactSamplePctShow']}%",
    f"possible screens: 128^{SCALE['atari']['pixelsText']} ≈ 10^{SCALE['atari']['powerIntText']}",
    f"{SCALE['atari']['digitsText']} digits",
    f"{SCALE['atari']['width']} × {SCALE['atari']['height']} pixels · {SCALE['atari']['colours']} colours",
    f"FrozenLake: {SCALE['lake4']} numbers",
    " · ".join(f"{p} (move {mv})" for p, mv in zip(POINTS, (25, 50, 75, 100))),
    f"straight to the finish: {INTENDED['points']} points in {INTENDED['moves']} moves",
    f"{FIX['points']} points · {FIX['moves']} moves · finished",
    f"lap 1 … {LAPS}",
    " → ".join(str(t["perfect"]["X"]["loss"]) for t in TTT), " → ".join(str(t["perfect"]["O"]["loss"]) for t in TTT),
    "vs a random player: 0 losses in 2,000 games",
    f"slate mini chart flat at `{RUNS['E']['overallPctShow']}%`",
    f"`exact: {RUNS['E']['exactPctShow']}%`",
    f"`11 of 11 match the best policy`",
    f"`16 tiles × 4 moves = {SCALE['lake4']} numbers`",
    "`1/3 → goal` · `1/3 → stays` · `1/3 → up`",
]
for i, l in enumerate(OUT_LINES):
    QUOTES_LONG.append("> " + l)
QUOTES_SHORT = [
    f"our learner: the best possible moves, {TEST['goalsText']} of 10,000 games",
    "`up · stays · down`",
    f"`hole: {ODDS['4L']['holePctShow']}%`",
]
# the slip fan for tile 14 pressing right (S01): goal, stays, up (Gymnasium's order: up, goal... as landings: 10 (up), 14 (stays), 15 (goal))
assert sorted(t["tile"] for t in SLIP["14R"]) == [10, 14, 15]
assert sorted(t["tile"] for t in SLIP["4L"]) == [0, 4, 8] and sorted(t["tile"] for t in SLIP["4D"]) == [4, 5, 8]
if SCRIPTS:
    long_md = SCRIPTS[0].read_text(encoding="utf-8")
    short_md = SCRIPTS[1].read_text(encoding="utf-8") if len(SCRIPTS) > 1 else ""
    missing = [q for q in QUOTES_LONG if q not in long_md] + [q for q in QUOTES_SHORT if q not in short_md]
    for q in missing:
        print("MISSING in script:", q)
    assert not missing, f"{len(missing)} quoted strings differ from the data"
    print(f"script check: {len(QUOTES_LONG)} long-form and {len(QUOTES_SHORT)} Short strings match the data")

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# TS writer (as AI08-AI12's converters)


def qs(v):
    if "'" in v:
        return json.dumps(v, ensure_ascii=False)
    return "'" + json.dumps(v, ensure_ascii=False)[1:-1].replace('\\"', '"') + "'"


TAB, NL = chr(9), chr(10)


def scalar(v):
    return v is None or isinstance(v, (bool, int, float, str))


def ts(v, indent=0, width=130):
    if v is None:
        return "null"
    if v is True:
        return "true"
    if v is False:
        return "false"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        r_ = repr(v)
        return r_[:-2] if r_.endswith(".0") else r_
    if isinstance(v, str):
        return qs(v)
    if isinstance(v, (list, tuple)):
        one = "[" + ", ".join(ts(x, indent + 1, 10**9) for x in v) + "]"
        rows = all(scalar(x) for x in v) or all(isinstance(x, (list, tuple)) and all(scalar(y) for y in x) for x in v)
        if rows or len(one) + indent * 4 <= width:
            return one
        pad = TAB * (indent + 1)
        return "[" + NL + "".join(pad + ts(x, indent + 1, width) + "," + NL for x in v) + TAB * indent + "]"
    if isinstance(v, dict):
        def key(k):
            return k if re.fullmatch(r"[A-Za-z_$][\w$]*|\d+", str(k)) else qs(str(k))

        one = "{" + ", ".join(f"{key(k)}: {ts(x, indent + 1, 10**9)}" for k, x in v.items()) + "}"
        if len(one) + indent * 4 <= width:
            return one
        pad = TAB * (indent + 1)
        return "{" + NL + "".join(f"{pad}{key(k)}: {ts(x, indent + 1, width)}," + NL for k, x in v.items()) + TAB * indent + "}"
    raise TypeError(type(v))


out = []


def emit(s=""):
    out.append(s)


def head(title):
    emit("// ── " + title + " " + "─" * max(4, 110 - len(title)))
    emit()


def steps_ts(path):
    return "[" + ", ".join(f"[{t}, '{mv}', {l}, {r}]" for t, mv, l, r in path) + "]"


emit("// Real outputs used on screen in AI13, generated from")
emit("// series/02-artificial-intelligence/ai13-learning-by-reward-reinforcement-learning/code/{visual_data,output_qlearning}.txt, frozen_lake_q.py")
emit("// (verbatim) and visual_data.py (the lagoon ring only) by the AI13 kit's converter (code/make_reward_data.py <code dir> <this file>")
emit("// [<script.long.md> <script.short.md>]), which parses the saved outputs, re-checks every number that appears twice (§3 against")
emit("// output_qlearning.txt, §2's best policy against §3's final one, §4's updates against §3's snapshots and the episodes move by move,")
emit("// §5 D against §3, the slip rule against every printed landing, the boat's points, hits and laps against its path, …) and checks")
emit("// that the strings the two scripts quote are exactly what this data gives. GENERATED: never edit a number by hand. Do NOT re-run")
emit("// visual_data.py or frozen_lake_q.py: the narration quotes these saved runs.")
emit("// Tags: the lake and its rules `real environment · Gymnasium FrozenLake-v1`; our runs (§0, §3–§7) `real run · FrozenLake`; values")
emit("// computed exactly from the lake's table (§2, §6, SLIP, every 'exact' number) `computed from FrozenLake's rules`; §8 `made-up track`;")
emit("// §9 `real run · tic-tac-toe, our code`; the hands-on's output `real output · Gymnasium`.")
emit("// `…Text` / `…Texts` fields are display strings exactly as printed (ASCII '-'; show them with `minus()`, which swaps in U+2212;")
emit("// percentages without the '%'). `…Show` fields are DERIVED on-screen forms of a printed number, exact (a fraction as a percentage")
emit("// the way Python's '{:.1%}' prints it, trailing zeros dropped, '×' and U+2212 already in, powers as `^{…}` for MathText / SvgMath).")
emit("// Tiles are FrozenLake's states 0–15 (state = row × 4 + col); moves are Gymnasium's actions 0 left, 1 down, 2 right, 3 up, written")
emit("// 'L' 'D' 'R' 'U'. A policy is a 16-letter string, row by row, with 'H' / 'G' on the holes and the goal.")
emit()
emit("/** A move: Gymnasium's action 0 left (L), 1 down (D), 2 right (R), 3 up (U). */")
emit("export type Move = 'L' | 'D' | 'R' | 'U';")
emit("/** One move of an episode as printed: [tile, move pressed, landed on, reward]. */")
emit("export type Step = readonly [tile: number, move: Move, landed: number, reward: number];")
emit("/** One of the three equally likely slides of a press (FrozenLake's slip rule): the direction it slid, where it lands, what is there,")
emit(" * and whether it stays put (a slide into the edge). */")
emit("export type SlipLanding = {dir: Move; tile: number; kind: 'ice' | 'hole' | 'goal'; stays: boolean};")
emit("/** One printed update (§4): Q(tile, action) moves toward target = reward + γ × best Q of the landing tile. */")
emit("export type Update = {")
emit("\tlabel: string; episode: number; episodeText: string; move: number; tile: number; action: Move; actionName: string; landed: number; reward: number;")
emit("\told: number; oldText: string; landingQ: number[]; best: number; bestText: string; target: number; targetText: string; error: number; errorText: string;")
emit("\tnew: number; newText: string; oldShow: string; bestShow: string; targetShow: string; errorShow: string; newShow: string;")
emit("\t/** 'target = 1 + 0.99 × 0 = 1' */")
emit("\ttargetEq: string;")
emit("\t/** 'new Q = 0 + 0.1 × (1 − 0) = 0.1' */")
emit("\tnewEq: string;")
emit("\t/** 'new Q = 0 + 0.1 × 1 = 0.1' (with the printed error) */")
emit("\tnewEqError: string;")
emit("};")
emit("/** One §5 run (10,000 episodes, the same seeds). */")
emit("export type Run = {")
emit("\tlabel: string; success1000: number[]; pctShows: string[]; overallText: string; overallPctShow: string; firstGoal: number | null;")
emit("\tpolicyRows: string[]; policy: string; exactText: string; exactPctShow: string; zeroCells: number; episode1: Step[];")
emit("};")
emit()
head("§0 the environment: FrozenLake-v1")
emit("/** §0: the map (S start, F ice, H hole, G goal), row by row and as one 16-letter string; holes, goal, the time limit, Gymnasium's")
emit(" * 'solved' threshold, the versions. Only landing on the goal pays (1); everything else pays 0. */")
emit("export const LAKE = " + ts({
    "rows": ROWS, "tiles": TILES, "holes": HOLES, "goal": GOAL, "start": 0, "ice": ICE, "states": 16, "actions": 4, "moveNames": NAMES,
    "timeLimit": LIMIT, "solvedThresholdText": THRESH_TEXT, "rewards": [0, 1], "versions": VERSIONS,
}) + ";")
emit("/** FrozenLake's slip rule for every ice tile and press, key `${tile}${move}` (e.g. '14R'): the three equally likely slides (1/3")
emit(" * each) in Gymnasium's order (90° left of the press, the press, 90° right); a slide into the edge stays put. Re-derived from the")
emit(" * printed rule and checked against all eight printed rows (SLIP_PRINTED) and §6's hole / goal / stay odds (SLIP_ODDS). */")
emit("export const SLIP: Record<string, SlipLanding[]> = " + ts(SLIP) + ";")
emit("/** §0's eight printed slip rows (probabilities as printed, '0.3333'; marks 'GOAL' / 'HOLE'). */")
emit("export const SLIP_PRINTED: {tile: number; move: Move; pTexts: string[]; to: number[]; marks: string[]}[] = " + ts(printed_slips) + ";")
emit("/** §6: for every ice tile and press, the chance of landing in a hole, on the goal, or staying put on this move (printed, 4")
emit(" * decimals; `…PctShow` = whole percent: '33', '0', '67'). */")
emit("export const SLIP_ODDS: Record<string, {hole: number; goal: number; stay: number; holeText: string; goalText: string; stayText: string; holePctShow: string; goalPctShow: string; stayPctShow: string}> = " + ts(ODDS) + ";")
emit("/** §0: a random agent (every move random), 1,000 episodes: 18 goals (1.8%), 982 holes, 0 time-outs, 8.0 moves on average; its")
emit(" * first episode tile by tile (0 → 1 → 5, a hole); the exact chance from the rules (0.0139). */")
emit("export const RANDOM_AGENT = " + ts(RANDOM) + ";")
emit()
head("§1 reward, return and discount")
emit("/** §1: what a reward of 1, n moves away, is worth now (γ^(n−1)), for γ = 0.9 and 0.99 (n = 1, 2, 5, 10, 20, 50, 100); the shortest")
emit(" * route (6 moves, worth 0.9510 / 0.5905). */")
emit("export const DISCOUNT = " + ts(DISCOUNT) + ";")
emit()
head("§2 the best possible (value iteration)")
emit("/** §2: value iteration for γ = 0.99 (770 sweeps), 0.9 and 1.0: V* (4 decimals, as a 4 × 4 grid and flat), the best move per tile")
emit(" * (first of any ties; tile 6 ties L / R) and the ties. `BEST.policy` = 'LUUULHLHUDLHHRDG' (γ 0.99) = §3's final policy. */")
emit("export const OPTIMAL: Record<'0.99' | '0.9' | '1.0', {gammaText: string; sweeps: number; v: number[][]; vFlat: number[]; policyRows: string[]; policy: string; ties: Record<number, string[]>}> = " + ts(OPT) + ";")
emit("/** §2, γ = 0.99, the ones the scenes use: the best policy, V* rounded to 2 decimals for the heatmap (`heatTexts` as printed, '0.5';")
emit(" * null on the holes and the goal; `heatShows` the same at 2 decimals, '0.50'), Q* (16 × 4, columns L D R U), the three worked Bellman sums (`show` = the printed sum with ×,")
emit(" * `shortShow` = the same with the goal's '0.99 × 0.0000' written '0', as the script shows it), the exact success of the best policy")
emit(" * (0.7402 within 100 moves = '74.0'%, 0.8235 with no limit = '82.4'%), the finite-horizon optimum (0.7442). */")
emit("export const BEST = " + ts({
    "policy": P99, "policyRows": OPT["0.99"]["policyRows"], "sweeps": OPT["0.99"]["sweeps"], "v": V99, "heat": HEAT_FLAT, "heatTexts": HEAT_TEXTS, "heatShows": HEAT_SHOWS,
    "q": QSTAR, "worked": WORKED, "exact": EXACT,
}) + ";")
emit()
head("§3 Q-learning: the hands-on run, step for step")
emit("/** §3: the settings (α 0.1, γ 0.99, ε 1.0 × 0.999 per episode, floor 0.01, 10,000 episodes). */")
emit("export const QL_SETTINGS = " + ts(SETTINGS) + ";")
emit("/** §3 / output_qlearning.txt: training success per 2,000 episodes as the hands-on prints it ('episodes 1-2,000: reached the goal")
emit(" * 13.5%'; `pctText` as printed, `line` = its index in QLEARN_OUTPUT). */")
emit("export const QL_BLOCKS = " + ts(BLOCKS) + ";")
emit("/** §3: training success per 500 episodes (20 blocks; `xs` = the block's last episode, 500 … 10,000; `pctShows` '1.8' …). */")
emit("export const QL_SUCCESS_500 = " + ts({"xs": [500 * (i + 1) for i in range(20)], "values": S500, "pctShows": s500_pct}) + ";")
emit("/** §3: ε after episodes 500, 1,000, …, 10,000 (printed, 4 decimals) with the start (episode 0: 1.0) and the floor (0.01 from episode")
emit(" * 4,603) inserted as printed points: `xs` / `values` / `texts` in episode order. */")
eps_pts = [(0, 1.0, SETTINGS["eps0Text"])] + [(500 * (i + 1), EPS[i], repr(EPS[i])) for i in range(20)]      # texts as printed (0.223, 0.01)
eps_pts.append((EPS_FLOOR_AT, 0.01, "0.01"))
eps_pts.sort(key=lambda p: p[0])
emit("export const QL_EPS = " + ts({"xs": [p[0] for p in eps_pts], "values": [p[1] for p in eps_pts], "texts": [p[2] for p in eps_pts], "floorAt": EPS_FLOOR_AT, "floorAtText": fmt_int(EPS_FLOOR_AT)}) + ";")
emit("/** §3: exact success of the greedy policy (the best move so far, from the rules, within 100 moves) after episodes 0, 500, …, 10,000")
emit(" * (`texts` printed, 4 decimals; `pct2Shows` '18.98'). */")
exb = sorted(EXACT_BY)
emit("export const QL_EXACT = " + ts({"xs": exb, "values": [EXACT_BY[k] for k in exb], "texts": [repr(EXACT_BY[k]) for k in exb], "pct2Shows": [pct2(EXACT_BY[k]) for k in exb]}) + ";")
emit("/** §3: the Q-table after episodes 0, 101, 102, 200, 500, 1,000, 2,000, 5,000 and 10,000: nonzero cells (of 64), the best score per")
emit(" * tile (4 decimals; `bestTexts` as printed, null on holes / goal) and the best move per tile (a policy string). Only the best move's")
emit(" * score is printed: `qOfSnapshot()` (aiReward.tsx) puts it on that move's triangle and leaves the other three unknown. */")
emit("export const QL_SNAPSHOTS: {episode: number; episodeText: string; nonzero: number; best: number[]; bestTexts: (string | null)[]; policyRows: string[]; policy: string}[] = " + ts(SNAPS) + ";")
emit("/** §3: the final Q-table (16 × 4, columns L D R U, 4 decimals) and its texts; the best score per tile rounded as the hands-on prints")
emit(" * it ('0.59', '0.00'; output_qlearning.txt); the final policy (= BEST.policy on all 11 ice tiles). */")
emit("export const QL_FINAL = " + ts({
    "q": QFIN, "qTexts": [[repr(v) for v in row] for row in QFIN], "best": SNAP[10000]["best"], "best2Texts": [x for row in OUT_SCORES for x in row],
    "policy": SNAP[10000]["policy"], "policyRows": FIN_POL_ROWS, "matchesBest": 11, "firstGoal": FIRST_GOAL, "totalGoals": TOTAL_GOALS,
    "totalGoalsText": fmt_int(TOTAL_GOALS), "updates": UPDATES_TOTAL, "updatesText": fmt_int(UPDATES_TOTAL), "exactText": EXACT["within100Text"],
    "gap": GAP, "minusV": MINUS_V,
}) + ";")
emit("/** §3 / output_qlearning.txt: the hands-on's test, 10,000 greedy games: 7,384 goals ('73.84' printed by §3; `pct1Show` '73.8'). */")
emit("export const QL_TEST = " + ts(TEST) + ";")
emit()
head("§4 one Bellman update by hand, and three episodes move by move")
emit("/** §4: four real updates from §3's run. A: the first reward (episode 102, move 18: tile 14, up, slid onto the goal; 0 → 0.1).")
emit(" * B: the first time value flows back a tile (episode 151, move 13: tile 10, right, slid down onto 14; 0 → 0.0099). C: the first move")
emit(" * of episode 5,000. D: the run's last reward. `…Text` = printed (6 decimals), `…Show` = the same without trailing zeros. */")
emit("export const UPDATES: Record<'A' | 'B' | 'C' | 'D', Update> = " + ts(UPD) + ";")
emit("/** §4: updates in the whole run (one per move). */")
emit("export const UPDATES_TOTAL = " + ts({"value": UPDATES_TOTAL, "text": fmt_int(UPDATES_TOTAL)}) + ";")
emit("/** §4: episodes 1 (12 moves, ends in hole 5), 102 (18 moves, the first goal) and 151 (14 moves) of §3's run, move by move. */")
emit("export const EPISODES: Record<1 | 102 | 151, Step[]> = {")
for k in (1, 102, 151):
    emit(f"\t{k}: {steps_ts(EPISODES[k])},")
emit("};")
emit()
head("§5 exploration vs exploitation")
emit("/** §5: five runs, same seeds, 10,000 episodes each. A: always greedy, ties to the first move (left): 0 goals, all 64 Q still 0.")
emit(" * B: always greedy, ties at random: first goal in episode 56, 2.8%, stuck policy (exact 3.0%). C: ε fixed at 0.1. D: the hands-on")
emit(" * (= §3). E: ε fixed at 1.0 (every move random): 1.2%, yet the best policy (off-policy). Each with its first episode move by move. */")
emit("export const RUNS: Record<'A' | 'B' | 'C' | 'D' | 'E', Run> = {")
for k in "ABCDE":
    r = dict(RUNS[k])
    p = r.pop("episode1")
    body = ts(r, 1)
    emit(f"\t{k}: {{...{body}, episode1: {steps_ts(p)}}},")
emit("};")
emit()
head("§6 the slippery ice's strange best moves")
emit("/** §6: the best move(s) per ice tile (γ 0.99; tile 6 ties L / R) and the printed note. The odds per press are SLIP_ODDS. */")
emit("export const STRANGE = " + ts({"best": {str(k): v for k, v in BEST6.items()}, "note": STRANGE_NOTE}) + ";")
emit()
head("§7 policy gradients: REINFORCE")
emit("/** §7: REINFORCE with a softmax table, 20,000 episodes: success per 1,000 episodes (`pctShows` '1.5' …), Q-learning's first 10")
emit(" * blocks for comparison (= RUNS.D), the probability of each move (L D R U) at tiles 0, 4, 10 and 14 every 1,000 episodes (`texts` as")
emit(" * printed), the final most likely moves (10 of 11 best), the exact success as it plays (0.5433 → '54.3'%) and always its most")
emit(" * likely move (0.5109); REINFORCE never reached 60% in a block, Q-learning in block 4 (episodes 3,001–4,000). */")
emit("export const PG = " + ts(PG) + ";")
emit()
head("§8 what can go wrong: reward hacking on a made-up race track")
emit("/** §8 (made-up track): the grid (S start, F finish, . water, T target, # bank), the targets (row, col), the lagoon ring clockwise from")
emit(" * its entrance (visual_data.py), the rules (targets 1 point every time, the finish 10 and ends the race, 100 moves max), the learned")
emit(" * boat's full path (101 cells, move 0 = the start), the moves on which it hits a target (36, derived from the path and checked), the")
emit(" * lap it is on after each move (null before move 5; 11 full laps starting at moves 5, 13, …, 85), its steering (first 21 moves),")
emit(" * the printed points by move 25 / 50 / 75 / 100 (8, 17, 27, 36), the intended route (10 points in 9 moves) and the fix (targets pay")
emit(" * 0: the same learner drives straight to the finish), the learned scores at the start and the state count (76 × 3 = 228 Q-values). */")
emit("export const TRACK = " + ts({
    "rows": TRACK_ROWS, "start": [0, 0], "finish": [0, 9], "targets": [list(t) for t in TARGETS], "ring": [list(p) for p in RING],
    "targetPay": TARGET_PAY, "finishPay": FINISH_PAY, "race": RACE, "states": TRACK_STATES, "choices": TRACK_CHOICES,
    "learned": {**LEARNED, "path": [list(p) for p in BOAT_PATH], "hitMoves": HIT_MOVES, "lapAt": LAP_AT, "laps": LAPS, "lapStarts": laps,
                "steer21": STEER21, "endCell": list(END_CELL), "points": [{"move": mv, "points": p} for mv, p in zip((25, 50, 75, 100), POINTS)],
                "startQ": START_Q},
    "intended": INTENDED, "fix": {**FIX, "path": [list(p) for p in FIX["path"]]},
}) + ";")
emit()
head("§9 self-play on tic-tac-toe")
emit("/** §9 (our own small test): after 0, 1,000, 10,000 and 100,000 self-play games, the positions in its table and 1,000 games per side")
emit(" * against a random player and a perfect player (win / draw / loss, as X and as O). Against the perfect player it never wins; its")
emit(" * losses go 780 → 317 → 0 → 0 (X) and 961 → 713 → 81 → 0 (O), ending at 1,000 draws each; 0 losses in 2,000 games vs random. */")
emit("export type TttCounts = {win: number; draw: number; loss: number};")
emit("export const TTT: {games: number; gamesText: string; positions: number; positionsText: string; random: {X: TttCounts; O: TttCounts}; perfect: {X: TttCounts; O: TttCounts}}[] = " + ts(TTT) + ";")
emit()
head("§10 why a table doesn't scale")
emit("/** §10: Q-values for FrozenLake 4 × 4 (64) and 8 × 8 (256), our track (228), tic-tac-toe's table (3,802 positions), one Atari frame")
emit(" * (published spec: 210 × 160 = 33,600 pixels of 128 colours: 128^33,600 = 10^70,802.3 screens, 70,803 digits; `screensShow` /")
emit(" * `tenPowerShow` for MathText), DQN's input (4 frames of 84 × 84 = 28,224 numbers; one Q-value per joystick action, 4 to 18). */")
emit("export const SCALE = " + ts(SCALE) + ";")
emit()
head("the hands-on: code/frozen_lake_q.py and its output")
emit("/** code/frozen_lake_q.py, every line verbatim (header comment and blank lines included). */")
emit("export const QLEARN_SOURCE = [")
for l in SRC_LINES:
    emit("\t" + qs(l) + ",")
emit("];")
emit("/** The lines shown on screen: the two-line header comment and blank lines dropped, the rest verbatim. */")
emit("export const QLEARN_CODE = [")
for l in CODE_LINES:
    emit("\t" + qs(l) + ",")
emit("];")
emit("/** Indices into QLEARN_CODE for S15's glows (single lines, or [first, last] ranges): makeLake (cyan), qTable (violet), explore (the")
emit(" * `if rng.binomial` block, slate), exploit (`else:` + `action = Q[state].argmax()`, amber), target / update (violet), test (the last")
emit(" * loop through its print, green), and the rest. */")
emit("export const QLEARN_LINES = " + ts(QLINES) + " as const;")
emit("/** code/output_qlearning.txt, verbatim, one line each (16). */")
emit("export const QLEARN_OUTPUT = [")
for l in OUT_LINES:
    emit("\t" + qs(l) + ",")
emit("];")
emit("/** Index ranges into QLEARN_OUTPUT: the five 2,000-episode blocks, the best-move grid (header + 4 rows), the best-score grid, the")
emit(" * greedy test line. */")
emit("export const QLEARN_OUTPUT_LINES = " + ts(OUTLINES) + " as const;")

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text("\n".join(out) + "\n", encoding="utf-8", newline="\n")
print(f"wrote {OUT} ({len(out)} lines, {OUT.stat().st_size:,} bytes)")
