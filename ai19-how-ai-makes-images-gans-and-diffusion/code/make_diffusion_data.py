# AI19: convert the episode's real outputs into remotion/src/episodes/ai19/data.ts.
# Parses visual_data.txt (sections 0-11), output_diffusion.txt and the hands-on tiny_diffusion.py (verbatim), and re-checks them
# against each other wherever a number appears twice:
#   §0  1,797 = the per-digit counts' sum = 1,347 + 450; 17^64 has 79 digits; the first image of each digit (and §4's real 3,
#       §7's image 1334, §1's six held-out examples, §2's walk ends) against scikit-learn's bundled digits (load_digits, nothing
#       downloaded: it only locates indices and labels; no script is re-run);
#   §1  17,218 knobs from the layer sizes; the codes' span and the ten average codes from the 1,797 printed codes; 99.1% = §0;
#   §2  the walks' end codes = §1's codes of images 1687 / 1178 / 14 / 1674; the stops evenly spaced; the 9 x 9 grid's codes over
#       §1's span; the random codes' picks (sum 1,000, 'not a digit' = 5.1%); the far code = 3 x the span's top corner;
#   §3  every round's picks (sum 1,000; 'not a digit', most common digit and 'digits under 2%' re-derived); knobs from the sizes;
#   §4  the schedule re-computed from linspace(1e-4, 0.02, 1000) (keep, both weights); the photo's size and PNGs; the real 3 at t = 0
#       = §0's digit 3; the worked pixel (ink 15, x, the weights, the sum, and the t = 500 tile's pixel 3);
#   §5  105,792 knobs and 91 inputs from the sizes; 20,000 x 256; the printed loss lines = output_diffusion.txt; the worked
#       examples' weights = §4's table, the same true noise, the noisy pictures re-mixed from §0's 3 and the printed noise;
#   §6  the snapshots of 'a 3' and the ten final digits against output_diffusion.txt's text pictures (every character's shade from
#       the ink value); the hands-on's picks; the seeds' chips;
#   §7  the averages of the per-digit rates; the wall's misses; 'no label' picks; §0's comparison numbers;
#   §8  every scale's picks (sum 100) against its rates; 183 real 3s = §0; the 8 reader chips;
#   §9  the DDIM table's rows (1,000 … 5 steps); the trajectory's length;
#   §10 every ratio (8,129 x, 337 x, 48 x, 100 passes, 2,000 passes) from the printed sizes; 105,792 = §5;
#   §11 the watermark's scores.
# With the two script files it also checks that the strings the scripts quote (chips, counters, the worked pixel, the tables, the
# hands-on's code lines and output) are exactly what the data gives.
#
# Do NOT re-run visual_data.py or tiny_diffusion.py: the narration was written against these saved outputs. This only reads them.
#
#   python -I make_diffusion_data.py <episode code dir> <out .ts> [<script.long.md> <script.short.md>]
#
# Needs numpy + scikit-learn (the AI venv) for the bundled-digits lookups and Pillow for the PNG sizes.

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
out_diff = read("output_diffusion.txt")
hands_py = read("tiny_diffusion.py")

# ── sections ────────────────────────────────────────────────────────────────────────────────────────────
sec = {}
cur = None
RUN_TIME = None
for line in vd.split("\n"):
    m = re.match(r"^== (\d+)\. (.*) ==$", line)
    if m:
        cur = int(m.group(1))
        sec[cur] = []
        continue
    m = re.match(r"^run time: (\d+) s$", line)
    if m:
        RUN_TIME = m.group(1) + " s"
        continue
    if cur is not None and line.strip():
        sec[cur].append(line)
assert sorted(sec) == list(range(12)), sorted(sec)
assert RUN_TIME == "541 s"


def find(s, pattern):
    """The first line of section s matching `pattern` (regex) and its match."""
    for line in sec[s]:
        m = re.search(pattern, line)
        if m:
            return line, m
    raise AssertionError(f"§{s}: no line matches {pattern!r}")


def idx_of(s, pattern):
    for i, line in enumerate(sec[s]):
        if re.search(pattern, line):
            return i
    raise AssertionError(f"§{s}: no line matches {pattern!r}")


def jspan(line, marker):
    """The JSON list text that starts right after `marker` (balanced brackets; the line may continue)."""
    i = line.index(marker) + len(marker)
    while line[i] == " ":
        i += 1
    depth = 0
    for j in range(i, len(line)):
        ch = line[j]
        if ch == "[":
            depth += 1
        elif ch == "]":
            depth -= 1
            if depth == 0:
                return line[i:j + 1]
    raise AssertionError(f"unbalanced after {marker!r}: {line}")


def jafter(line, marker):
    return json.loads(jspan(line, marker))


def jtexts(line, marker):
    """The same JSON with every number kept as its printed text."""
    return json.loads(jspan(line, marker), parse_float=str, parse_int=str)


def inum(s):
    return int(s.replace(",", ""))


def fmt_int(n):
    return f"{int(n):,}"


def close(a, b, tol):
    return abs(a - b) <= tol


def rnd(v, places):
    q = Decimal(1).scaleb(-places)
    return float(Decimal(repr(v) if isinstance(v, float) else str(v)).quantize(q, rounding=ROUND_HALF_UP))


def pct_of(prob):
    """A printed probability (0.98) as the chip's whole percent ('98')."""
    return str(int(Decimal(str(prob)) * 100))


def is_ink(a, n=64):
    return isinstance(a, list) and len(a) == n and all(isinstance(v, int) and 0 <= v <= 16 for v in a)


NOT_A_DIGIT = 10


def chip(pick, prob):
    """The reader's answer as the chip text the script writes: '3 (97%)', 'not a digit (96%)'."""
    who = "not a digit" if pick == NOT_A_DIGIT else str(pick)
    return f"{who} ({pct_of(prob)}%)"


def reader(pick, prob, asked=None):
    r = {"pick": pick, "prob": prob, "pctText": pct_of(prob), "chip": chip(pick, prob), "notDigit": pick == NOT_A_DIGIT}
    if asked is not None:
        r["asked"] = asked
        r["ok"] = pick == asked
    return r


QUOTES_LONG = []
QUOTES_SHORT = []

# the bundled digits (scikit-learn ships them: nothing is downloaded), only to locate indices and labels
import numpy as np  # noqa: E402
from sklearn.datasets import load_digits  # noqa: E402

_digits = load_digits()
DS_X = _digits.data.astype(int)
DS_Y = _digits.target.astype(int)


def ds_index(pixels):
    hits = [i for i in range(len(DS_X)) if list(DS_X[i]) == list(pixels)]
    assert len(hits) >= 1, "image not in the bundled digits"
    return hits


# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# §0 the data and the digit reader
_, m = find(0, r"^(torch [^;]+); one CPU thread$")
VERSIONS = m.group(1)
line, m = find(0, r"^digits: ([\d,]+) images, 8 x 8 pixels = 64 numbers, ink 0-16; per digit 0-9: ")
N_DIGITS = inum(m.group(1))
PER_DIGIT = jafter(line, "per digit 0-9:")
assert N_DIGITS == 1797 == sum(PER_DIGIT) == len(DS_X)
assert PER_DIGIT == [int((DS_Y == k).sum()) for k in range(10)]
i0 = idx_of(0, r"^the first image of each digit 0-9 \(indices \[0, 1, 2, 3, 4, 5, 6, 7, 8, 9\]\):$")
FIRST = []
for k in range(10):
    line = sec[0][i0 + 1 + k]
    assert line.startswith(f"  digit {k}: ")
    px = jafter(line, f"digit {k}:")
    assert is_ink(px) and list(DS_X[k]) == px and DS_Y[k] == k
    FIRST.append(px)
line, m = find(0, r"Trained on ([\d,]+) real digits \(train_test_split test_size=0\.25, random_state=0\) plus a scrambled copy")
N_TRAIN = inum(m.group(1))
line, _ = find(0, r"^  one real 3 and its scrambled copy: ")
PAIR = jafter(line, "scrambled copy:")
assert len(PAIR) == 2 and all(is_ink(p) for p in PAIR) and sorted(PAIR[0]) == sorted(PAIR[1])
pair_idx = ds_index(PAIR[0])
assert all(DS_Y[i] == 3 for i in pair_idx)
_, m = find(0, r"On the ([\d,]+) held-out real digits: read as their true digit ([\d.]+)%; sure ([\d.]+)%; sure and right ([\d.]+)%; called 'not a digit' ([\d.]+)%$")
N_HELD = inum(m.group(1))
assert N_TRAIN + N_HELD == N_DIGITS
READER = {
    "trainText": fmt_int(N_TRAIN), "heldOutText": fmt_int(N_HELD),
    "readRightText": m.group(2), "sureText": m.group(3), "sureRightText": m.group(4), "notDigitRealText": m.group(5),
}
_, m = find(0, r"^the held-out digits scrambled \(default_rng\(5\)\): called 'not a digit' ([\d.]+)%; sure it's a digit ([\d.]+)%$")
READER["scrambled"] = {"notDigitText": m.group(1), "sureText": m.group(2)}
line, m = find(0, r"^random static, ([\d,]+) images of uniform random ink 0-16 \(default_rng\(0\)\): called 'not a digit' ([\d.]+)%; sure it's a digit ([\d.]+)%; picks")
UNI_PICKS = jafter(line, "not a digit):")
assert sum(UNI_PICKS) == 1000 and UNI_PICKS[10] == 1000
READER["uniformStatic"] = {"countText": m.group(1), "notDigitText": m.group(2), "sureText": m.group(3), "picks": UNI_PICKS}
_, m = find(0, r"^diffusion's starting static, ([\d,]+) images of N\(0, 1\) noise per pixel shown as ink \(torch seed 0\): called 'not a digit' ([\d.]+)%; sure it's a digit ([\d.]+)%$")
READER["gaussStatic"] = {"countText": m.group(1), "notDigitText": m.group(2), "sureText": m.group(3)}
line, _ = find(0, r"^one starting static image \(shown as ink\): ")
ONE_STATIC = jafter(line, "(shown as ink):")
assert is_ink(ONE_STATIC)
_, m = find(0, r"^possible 8 x 8 images with ink 0-16: 17\^64, a number with (\d+) digits$")
assert int(m.group(1)) == len(str(17 ** 64)) == 79
DIGITS = {
    "versions": VERSIONS, "count": N_DIGITS, "countText": fmt_int(N_DIGITS), "perDigit": PER_DIGIT,
    "first": FIRST, "scrambledPair": PAIR, "oneStatic": ONE_STATIC,
    "possibleText": "17^64", "possibleDigits": 79,
}
QUOTES_LONG += [
    "`8 × 8 = 64 numbers · ink 0–16`",
    f"`17^64 possible pictures: a number with {DIGITS['possibleDigits']} digits`",
    f"`{READER['heldOutText']} held-out real digits: read right {READER['readRightText']}%`",
    f"`{READER['uniformStatic']['countText']} static images: not a digit {READER['uniformStatic']['notDigitText']}%`",
    f"`scrambled digits: not a digit {READER['scrambled']['notDigitText']}%`",
]
assert READER["gaussStatic"]["notDigitText"] == READER["uniformStatic"]["notDigitText"]

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# §1 the autoencoder vs PCA
_, m = find(1, r"^encoder 64 -> 128 -> 2, decoder 2 -> 128 -> 64 \(SiLU\), ([\d,]+) knobs, torch seed 0; trained on the ([\d,]+) training digits, full batch, Adam lr 0\.001, ([\d,]+) steps, (\d+) s$")
AE_KNOBS = inum(m.group(1))
assert AE_KNOBS == (64 * 128 + 128) + (128 * 2 + 2) + (2 * 128 + 128) + (128 * 64 + 64) == 17218
assert inum(m.group(2)) == N_TRAIN
AE_STEPS, AE_TIME = inum(m.group(3)), m.group(4) + " s"
line, _ = find(1, r"^training loss \(mean squared error, model units\) at step: ")
AE_LOSS_T = jtexts(line, "at step:")
AE_LOSS = [[int(s), float(v)] for s, v in AE_LOSS_T]
assert AE_LOSS[0][0] == 1 and AE_LOSS[-1][0] == AE_STEPS
_, m = find(1, r"typical error per pixel \(root mean square, ink levels 0-16\): PCA ([\d.]+), autoencoder ([\d.]+)$")
RMSE_PCA, RMSE_AE = m.group(1), m.group(2)
_, m = find(1, r"^PCA's 2 directions keep ([\d.]+)% of the variation")
PCA_VAR = m.group(1)
_, m = find(1, r"^the reader on the rebuilt digits: PCA ([\d.]+)% right, autoencoder ([\d.]+)% right \(on the originals: ([\d.]+)%\)$")
READ_PCA, READ_AE, READ_ORIG = m.group(1), m.group(2), m.group(3)
assert READ_ORIG == READER["readRightText"]
iex = idx_of(1, r"^examples \(held-out digits; original, PCA's rebuild, the autoencoder's rebuild")
EXAMPLES = []
for k in range(6):
    a, b, c = sec[1][iex + 1 + 3 * k: iex + 4 + 3 * k]
    ma = re.match(rf"^  test digit {k} \(a (\d)\): original ", a)
    assert ma, a
    orig = jafter(a, "original")
    mb = re.search(r"\]  error ([\d.]+)$", b)
    mc = re.search(r"\]  error ([\d.]+)$", c)
    assert b.strip().startswith("PCA [") and c.strip().startswith("autoencoder [") and mb and mc
    pca, ae = jafter(b, "PCA"), jafter(c, "autoencoder")
    assert is_ink(orig) and is_ink(pca) and is_ink(ae)
    hits = ds_index(orig)
    assert all(DS_Y[h] == int(ma.group(1)) for h in hits)
    EXAMPLES.append({"test": k, "digit": int(ma.group(1)), "image": hits[0], "original": orig, "pca": pca, "pcaErrorText": mb.group(1), "ae": ae, "aeErrorText": mc.group(1)})
line, _ = find(1, r"^  \[\[")
CODES_T = jtexts(line, "")
CODES = [[float(a), float(b), int(c)] for a, b, c in CODES_T]
assert len(CODES) == N_DIGITS and [c[2] for c in CODES] == list(DS_Y)
line, _ = find(1, r"^the average code of each digit 0-9: ")
MEANS = jafter(line, "digit 0-9:")
for k in range(10):
    xs = [c[0] for c in CODES if c[2] == k]
    ys = [c[1] for c in CODES if c[2] == k]
    assert close(sum(xs) / len(xs), MEANS[k][0], 0.011) and close(sum(ys) / len(ys), MEANS[k][1], 0.011), k
_, m = find(1, r"^codes span: code 1 from (-?[\d.]+) to (-?[\d.]+), code 2 from (-?[\d.]+) to (-?[\d.]+)$")
SPAN = [[float(m.group(1)), float(m.group(2))], [float(m.group(3)), float(m.group(4))]]
SPAN_T = [[m.group(1), m.group(2)], [m.group(3), m.group(4)]]
assert SPAN[0] == [min(c[0] for c in CODES), max(c[0] for c in CODES)] and SPAN[1] == [min(c[1] for c in CODES), max(c[1] for c in CODES)]
for e in EXAMPLES:
    e["code"] = CODES[e["image"]][:2]
AE = {
    "knobs": AE_KNOBS, "knobsText": fmt_int(AE_KNOBS), "layers": [64, 128, 2, 128, 64], "steps": AE_STEPS, "stepsText": fmt_int(AE_STEPS),
    "timeText": AE_TIME, "loss": AE_LOSS, "lossTexts": [v for _, v in AE_LOSS_T],
    "rmsePcaText": RMSE_PCA, "rmseAeText": RMSE_AE, "pcaVarianceText": PCA_VAR,
    "readPcaText": READ_PCA, "readAeText": READ_AE, "readOriginalsText": READ_ORIG,
    "examples": EXAMPLES,
}
LATENT = {"codes": CODES, "means": MEANS, "span": SPAN, "spanTexts": SPAN_T}
QUOTES_LONG += [
    f"`{AE['knobsText']} knobs`",
    f"`error {EXAMPLES[0]['aeErrorText']}`",
    f"`{AE['lossTexts'][0]} → {AE['lossTexts'][-1]}`",
    f"`typical error per pixel (ink levels): PCA {RMSE_PCA} · autoencoder {RMSE_AE}`",
    f"`the reader recognizes the rebuild: PCA {READ_PCA}% · autoencoder {READ_AE}%`",
    f"`originals: {READ_ORIG}%`",
]
assert EXAMPLES[0]["digit"] == 2

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# §2 walking the code space
WALKS = []
for i, line in enumerate(sec[2]):
    m = re.match(r"^walk from a (\d) \(image (\d+), code (\[[^\]]+\])\) to a (\d) \(image (\d+), code (\[[^\]]+\])\), 8 evenly spaced codes:$", line)
    if not m:
        continue
    fd, fi, fc, td, ti, tc = int(m.group(1)), int(m.group(2)), json.loads(m.group(3)), int(m.group(4)), int(m.group(5)), json.loads(m.group(6))
    assert CODES[fi] == [*fc, fd] and CODES[ti] == [*tc, td], (fi, ti)
    stops = []
    for k in range(8):
        sl = sec[2][i + 1 + k]
        ms = re.match(r"^  ([\d.]+) of the way, code (\[[^\]]+\]): reader says (\d|not a digit) \((\d+)%\) (\[.*\])$", sl)
        assert ms, sl
        frac = float(ms.group(1))
        assert close(frac, k / 7, 0.0006)
        code = json.loads(ms.group(2))
        assert close(code[0], fc[0] + (tc[0] - fc[0]) * k / 7, 0.011) and close(code[1], fc[1] + (tc[1] - fc[1]) * k / 7, 0.011)
        px = json.loads(ms.group(5))
        assert is_ink(px)
        pick = NOT_A_DIGIT if ms.group(3) == "not a digit" else int(ms.group(3))
        prob = int(ms.group(4)) / 100
        stops.append({"fracText": ms.group(1), "code": code, **reader(pick, prob), "pixels": px})
    WALKS.append({"from": {"digit": fd, "image": fi, "code": fc}, "to": {"digit": td, "image": ti, "code": tc}, "stops": stops})
assert len(WALKS) == 2 and WALKS[0]["from"]["image"] == 1687 and WALKS[0]["to"]["image"] == 1178
ig = idx_of(2, r"^a 9 x 9 grid of codes over that span \(rows top to bottom = code 2 high to low; columns = code 1 low to high\)")
GRID = []
for k in range(81):
    g = json.loads(sec[2][ig + 1 + k].strip())
    x, y, pick, prob, px = g
    assert is_ink(px)
    r, c = divmod(k, 9)
    assert close(x, SPAN[0][0] + (SPAN[0][1] - SPAN[0][0]) * c / 8, 0.011) and close(y, SPAN[1][1] - (SPAN[1][1] - SPAN[1][0]) * r / 8, 0.011)
    GRID.append({"code": [x, y], "row": r, "col": c, **reader(pick, prob), "pixels": px})
_, m = find(2, r"^decode the codes of all 1,797 real digits: reader sure it's a digit ([\d.]+)%; not a digit ([\d.]+)%$")
DECODED_REAL = {"sureText": m.group(1), "notDigitText": m.group(2)}
line, m = find(2, r"^decode ([\d,]+) random codes, uniform over the same span \(default_rng\(2\)\): reader sure it's a digit ([\d.]+)%; not a digit ([\d.]+)%; picks")
RAND_PICKS = jafter(line, "not a digit)")
assert sum(RAND_PICKS) == 1000 and close(RAND_PICKS[10] / 10, float(m.group(3)), 1e-9)
RANDOM_CODES = {"countText": m.group(1), "sureText": m.group(2), "notDigitText": m.group(3), "picks": RAND_PICKS}
line, m = find(2, r"^one far-away code (\[[^\]]+\]) \(3 x the span's top corner\): reader says (not a digit|\d) \((\d+)%\) ")
FAR_CODE = json.loads(m.group(1))
assert close(FAR_CODE[0], 3 * SPAN[0][1], 0.02) and close(FAR_CODE[1], 3 * SPAN[1][1], 0.02)
far_px = jafter(line, f"({m.group(3)}%)")
assert is_ink(far_px)
FAR = {"code": FAR_CODE, "codeText": m.group(1), **reader(NOT_A_DIGIT if m.group(2) == "not a digit" else int(m.group(2)), int(m.group(3)) / 100), "pixels": far_px}
LATENT.update({"walks": WALKS, "grid": GRID, "decodedReal": DECODED_REAL, "random": RANDOM_CODES, "far": FAR})
w0 = WALKS[0]["stops"]
QUOTES_LONG += [
    f"from a {WALKS[0]['from']['digit']} (image {WALKS[0]['from']['image']}) to a {WALKS[0]['to']['digit']} (image {WALKS[0]['to']['image']})",
    "`" + " · ".join(str(s["pick"]) for s in w0) + "`",
    f"`random codes: sure it's a digit {RANDOM_CODES['sureText']}% · not a digit {RANDOM_CODES['notDigitText']}% · read as 1: {RAND_PICKS[1]} of {RANDOM_CODES['countText']}`",
    f"`{FAR['codeText']}`",
    f"`{FAR['chip']}`",
]

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# §3 a tiny GAN
RUNS = {}
curk = None
for line in sec[3]:
    m = re.match(r"^run ([AB]), (.+?): generator 16 random numbers -> 128 -> 128 -> 64 pixels, ([\d,]+) knobs; discriminator 64 -> 128 -> 128 -> 1 \(real or fake\?\), ([\d,]+) knobs; torch seed (\d); Adam lr 0\.001, betas \(0\.5, 0\.999\); batches of 64; each round: 1 discriminator step, then (\d) generator step\(s\)$", line)
    if m:
        curk = m.group(1)
        gk, dk = inum(m.group(3)), inum(m.group(4))
        assert gk == (16 * 128 + 128) + (128 * 128 + 128) + (128 * 64 + 64) == 26944
        assert dk == (64 * 128 + 128) + (128 * 128 + 128) + (128 * 1 + 1) == 24961
        RUNS[curk] = {"key": curk, "name": m.group(2), "genKnobs": gk, "genKnobsText": fmt_int(gk), "discKnobs": dk, "discKnobsText": fmt_int(dk),
                      "seed": int(m.group(5)), "genSteps": int(m.group(6)), "rounds": [], "samples": []}
        continue
    m = re.match(r"^  round 0 \(untrained\): reader sure it's a digit ([\d.]+)%, not a digit ([\d.]+)%; picks \(0-9, not a digit\) (\[[^\]]+\]); discriminator's 'real' score: real digits ([\d.]+), fakes ([\d.]+)$", line)
    if m:
        picks = json.loads(m.group(3))
        RUNS[curk]["rounds"].append({"round": 0, "roundText": "0", "lossDText": None, "lossGText": None, "sureText": m.group(1), "notDigitText": m.group(2), "picks": picks,
                                     "mostCommonText": None, "under2": None, "dRealText": m.group(4), "dFakeText": m.group(5)})
        continue
    m = re.match(r"^  round ([\d,]+): losses \(mean of the last (\d+)\) discriminator ([\d.]+), generator ([\d.]+); reader: sure it's a digit ([\d.]+)%, not a digit ([\d.]+)%; picks \(0-9, not a digit\) (\[[^\]]+\]) \(most common digit: ([\d.]+)%; digits under 2%: (\d+)\); D's 'real' score: real ([\d.]+), fakes ([\d.]+)$", line)
    if m:
        picks = json.loads(m.group(7))
        RUNS[curk]["rounds"].append({"round": inum(m.group(1)), "roundText": m.group(1), "lossDText": m.group(3), "lossGText": m.group(4), "sureText": m.group(5), "notDigitText": m.group(6),
                                     "picks": picks, "mostCommonText": m.group(8), "under2": int(m.group(9)), "dRealText": m.group(10), "dFakeText": m.group(11)})
        RUNS[curk]["every"] = int(m.group(2))
        continue
    m = re.match(r"^  samples at round ([\d,]+) \(16 fixed inputs\): ", line)
    if m:
        s = jafter(line, "(16 fixed inputs):")
        assert len(s) == 16 and all(is_ink(p) for p in s)
        RUNS[curk]["samples"].append({"round": inum(m.group(1)), "roundText": m.group(1), "pixels": s})
        continue
    m = re.match(r"^  run ([AB]), .+: (\d+) s$", line)
    if m:
        RUNS[m.group(1)]["timeText"] = m.group(2) + " s"
        continue
    m = re.match(r"^run A, the 16 fixed samples at the end, reader's pick \(10 = not a digit\) and probability: ", line)
    if m:
        RUNS["A"]["finalReader"] = [reader(p, q) for p, q in jafter(line, "and probability:")]
        continue
    raise AssertionError("§3 unparsed: " + line[:120])
for k, r in RUNS.items():
    for rd in r["rounds"]:
        p = rd["picks"]
        assert len(p) == 11 and sum(p) == 1000, (k, rd["round"])
        assert close(p[10] / 10, float(rd["notDigitText"]), 1e-9)
        if rd["round"]:
            assert close(max(p[:10]) / 10, float(rd["mostCommonText"]), 1e-9)
            assert rd["under2"] == sum(1 for v in p[:10] if v < 20)
assert [rd["round"] for rd in RUNS["A"]["rounds"]] == list(range(0, 5001, 250))
assert [rd["round"] for rd in RUNS["B"]["rounds"]] == list(range(0, 2001, 100))
assert [s["round"] for s in RUNS["A"]["samples"]] == [0, 250, 500, 1000, 2500, 5000]
assert [s["round"] for s in RUNS["B"]["samples"]] == [500, 1000, 1500, 2000]
assert RUNS["A"]["genSteps"] == 1 and RUNS["B"]["genSteps"] == 5 and RUNS["A"]["every"] == 250 and RUNS["B"]["every"] == 100
ra = {rd["round"]: rd for rd in RUNS["A"]["rounds"]}
rb = {rd["round"]: rd for rd in RUNS["B"]["rounds"]}
b_after = [rd for rd in RUNS["B"]["rounds"] if rd["round"]]
UNDER2_RANGE = [min(rd["under2"] for rd in b_after), max(rd["under2"] for rd in b_after)]
B_D_MEAN = sum(float(rd["lossDText"]) for rd in b_after) / len(b_after)
B_G_MEAN = sum(float(rd["lossGText"]) for rd in b_after) / len(b_after)
assert f"{B_D_MEAN:.2f}" == "1.39" and f"{B_G_MEAN:.2f}" == "0.69", (B_D_MEAN, B_G_MEAN)
for k in ("A", "B"):
    r = RUNS[k]
    r["lossD"] = [float(rd["lossDText"]) for rd in r["rounds"] if rd["round"]]
    r["lossG"] = [float(rd["lossGText"]) for rd in r["rounds"] if rd["round"]]
RUNS["B"]["under2Range"] = UNDER2_RANGE
RUNS["B"]["lossDMeanShow"] = f"{B_D_MEAN:.2f}"
RUNS["B"]["lossGMeanShow"] = f"{B_G_MEAN:.2f}"
GAN = {"runA": RUNS["A"], "runB": RUNS["B"]}
sure_steps = [ra[r_]["sureText"] for r_ in (0, 250, 500, 1000, 2500, 5000)]
QUOTES_LONG += [
    f"`16 random numbers → 64 pixels · {RUNS['A']['genKnobsText']} knobs`",
    f"`64 pixels → real or fake? · {RUNS['A']['discKnobsText']} knobs`",
    f"`the reader: not a digit {ra[0]['notDigitText']}%`",
    "`" + " · ".join(s["roundText"] for s in RUNS["A"]["samples"][1:]) + "`",
    "`sure it's a digit: " + " → ".join(f"{t}%" for t in sure_steps) + "`",
    f"`run A: {RUNS['A']['timeText']} on our CPU`",
    f"`run B: the generator trains {RUNS['B']['genSteps']} times per discriminator step`",
    f"`round 100: {fmt_int(rb[100]['picks'][8])} of 1,000 read as 8` · `round 200: {rb[200]['picks'][9]} as 9` · `round 300: {rb[300]['picks'][2]} as 2` · `round 400: {rb[400]['picks'][0]} as 0, {rb[400]['picks'][3]} as 3`",
    f"`digits under 2% of samples, at every checkpoint: {UNDER2_RANGE[0]} to {UNDER2_RANGE[1]} of the 10`",
    f"`the discriminator's score: real {rb[2000]['dRealText']} · fakes {rb[2000]['dFakeText']}`",
    f"discriminator ≈ {RUNS['B']['lossDMeanShow']}, generator ≈ {RUNS['B']['lossGMeanShow']}",
]
assert rb[100]["picks"][8] == 1000

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# §4 the forward process
_, m = find(4, r"^schedule: T = ([\d,]+) steps, beta \(noise added per step\) rising linearly from ([\d.]+) to ([\d.]+)$")
T = inum(m.group(1))
BETA_FROM, BETA_TO = m.group(2), m.group(3)
assert T == 1000 and float(BETA_FROM) == 1e-4 and float(BETA_TO) == 0.02
betas = [1e-4 + (0.02 - 1e-4) * i / (T - 1) for i in range(T)]
keeps = [1.0]
for b in betas:
    keeps.append(keeps[-1] * (1 - b))
SCHED = []
for line in sec[4]:
    m = re.match(r"^  t = +(\d+): beta ([\d.]+); keep ([\d.]+); picture weight sqrt\(keep\) ([\d.]+); noise weight sqrt\(1 - keep\) ([\d.]+)$", line)
    if not m:
        continue
    t = int(m.group(1))
    assert close(float(m.group(2)), 0.0 if t == 0 else betas[t - 1], 6e-6)
    assert close(float(m.group(3)), keeps[t], 2e-6), (t, keeps[t])
    assert close(float(m.group(4)), math.sqrt(keeps[t]), 6e-5) and close(float(m.group(5)), math.sqrt(1 - keeps[t]), 6e-5), t
    SCHED.append({"t": t, "tText": str(t), "betaText": m.group(2), "keepText": m.group(3), "pictureText": m.group(4), "noiseText": m.group(5),
                  "picture": float(m.group(4)), "noise": float(m.group(5))})
assert [s["t"] for s in SCHED] == [0, 1, 10, 50, 100, 200, 250, 300, 400, 500, 600, 700, 750, 800, 900, 1000]
SCHED_BY_T = {s["t"]: s for s in SCHED}
_, m = find(4, r"^the photo: china\.jpg from scikit-learn, (\d+) x (\d+) pixels x 3 colors = ([\d,]+) numbers, scaled to -1 \.\.\. \+1; noise: np\.random\.default_rng\(19\)")
PW, PH = int(m.group(1)), int(m.group(2))
assert PW * PH * 3 == inum(m.group(3))
from PIL import Image  # noqa: E402

PHOTO_FRAMES = []
for line in sec[4]:
    m = re.match(r"^  t = +(\d+): saved (china_t\d{4}\.png); correlation with the clean photo ([\d.]+); values clipped to show: ([\d.]+)%$", line)
    if not m:
        continue
    t = int(m.group(1))
    assert m.group(2) == f"china_t{t:04d}.png"
    with Image.open(CODE / m.group(2)) as im:
        assert im.size == (PW, PH), im.size
    PHOTO_FRAMES.append({"t": t, "tText": str(t), "file": m.group(2), "src": "ai19/" + m.group(2), "corrText": m.group(3), "clippedText": m.group(4)})
assert [f["t"] for f in PHOTO_FRAMES] == [0, 50, 100, 250, 500, 750, 1000]
assert all(f["t"] in SCHED_BY_T for f in PHOTO_FRAMES)
i3 = idx_of(4, r"^a real 3 \(image 3\) noised the same way \(noise: torch\.Generator seed 3\), shown as ink:$")
REAL3 = []
for k in range(7):
    line = sec[4][i3 + 1 + k]
    m = re.match(r"^  t = +(\d+): ", line)
    px = jafter(line, ":")
    assert is_ink(px)
    REAL3.append({"t": int(m.group(1)), "tText": m.group(1), "pixels": px})
assert [r["t"] for r in REAL3] == [f["t"] for f in PHOTO_FRAMES] and REAL3[0]["pixels"] == FIRST[3]
_, m = find(4, r"^one pixel, worked: pixel (\d+) \(row (\d), column (\d)\) of the 3 has ink (\d+), x = ([\d.]+); its noise value (-?[\d.]+); at t = (\d+): ([\d.]+) x ([\d.]+) \+ ([\d.]+) x (-?[\d.]+) = ([\d.]+)$")
WP = {"pixel": int(m.group(1)), "row": int(m.group(2)), "col": int(m.group(3)), "ink": int(m.group(4)), "xText": m.group(5), "noiseText": m.group(6), "t": int(m.group(7)),
      "pictureText": m.group(8), "noiseWeightText": m.group(10), "resultText": m.group(12)}
assert WP["pixel"] == WP["row"] * 8 + WP["col"] and FIRST[3][WP["pixel"]] == WP["ink"]
x_exact = WP["ink"] / 8 - 1
assert m.group(5) == f"{rnd(x_exact, 2):.2f}" and m.group(9) == m.group(5) and m.group(11) == m.group(6)
assert WP["pictureText"] == SCHED_BY_T[WP["t"]]["pictureText"] and WP["noiseWeightText"] == SCHED_BY_T[WP["t"]]["noiseText"]
res = float(WP["pictureText"]) * x_exact + float(WP["noiseWeightText"]) * float(WP["noiseText"])
assert close(res, float(WP["resultText"]), 0.0002), res
t500 = [r for r in REAL3 if r["t"] == WP["t"]][0]["pixels"]
assert t500[WP["pixel"]] == round(min(16, max(0, (float(WP["resultText"]) + 1) * 8)))
WP["eqText"] = f"{m.group(8)} x {m.group(9)} + {m.group(10)} x {m.group(11)} = {m.group(12)}"
WP["eqShow"] = WP["eqText"].replace(" x ", " × ")
FORWARD = {"T": T, "TText": fmt_int(T), "betaFromText": BETA_FROM, "betaToText": BETA_TO, "schedule": SCHED,
           "photo": {"width": PW, "height": PH, "numbersText": fmt_int(PW * PH * 3), "frames": PHOTO_FRAMES}, "real3": REAL3, "worked": WP}
QUOTES_LONG += [
    "`t = " + " · ".join(f["tText"] for f in PHOTO_FRAMES) + "`",
    "`correlation with the photo: " + " · ".join(f["corrText"] for f in PHOTO_FRAMES) + "`",
    f"`picture {SCHED_BY_T[500]['pictureText']} · noise {SCHED_BY_T[500]['noiseText']}`",
    f"`{WP['eqShow']}`",
    f"noise per step rising from {BETA_FROM} to {BETA_TO}",
]

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# §5 training: guess the noise
_, m = find(5, r"^network: 64 pixels \+ 16 step waves \+ 11 label slots = (\d+) inputs -> 256 -> 256 -> 64 \(its noise guess\), SiLU; ([\d,]+) knobs; torch seed 0, one thread; Adam lr 0\.001; batches of (\d+); ([\d,]+) steps; the label hidden (\d+)% of the time$")
N_IN, NET_KNOBS, BATCH, NET_STEPS, HIDDEN = int(m.group(1)), inum(m.group(2)), int(m.group(3)), inum(m.group(4)), m.group(5)
assert N_IN == 64 + 16 + 11 == 91
assert NET_KNOBS == (91 * 256 + 256) + (256 * 256 + 256) + (256 * 64 + 64) == 105792
_, m = find(5, r"^noisy digits it practises on: ([\d,]+) steps x (\d+) = ([\d,]+), so each of the ([\d,]+) digits about ([\d,]+) times")
assert inum(m.group(1)) == NET_STEPS and int(m.group(2)) == BATCH and inum(m.group(3)) == NET_STEPS * BATCH == 5120000
assert inum(m.group(4)) == N_DIGITS and inum(m.group(5)) == round(NET_STEPS * BATCH / N_DIGITS)
PER_DIGIT_TIMES = m.group(5)
_, m = find(5, r"^trained in (\d+) s on our laptop")
VD_TRAIN_TIME = m.group(1) + " s"
line, _ = find(5, r"^the hands-on's printed lines, repeated: ")
REPEATED = jafter(line, "repeated:")
OUT_LINES = out_diff.rstrip("\n").split("\n")
assert REPEATED == OUT_LINES[:5]
find(5, r"^check: they match output_diffusion\.txt's first 5 lines: True$")
line, _ = find(5, r"^loss curve, mean of each 500 steps")
CURVE_T = jtexts(line, "19,501-20,000):")
CURVE = [float(v) for v in CURVE_T]
assert len(CURVE) == 40
find(5, r"^loss = mean squared error between the true noise and the guess; guessing 0 every time scores 1\.0$")
WORKED = []
for i, line in enumerate(sec[5]):
    m = re.match(r"^worked example: the 3 \(image 3\) at t = (\d+) \(noise: Generator seed 5\), label 3: loss of the untrained network ([\d.]+), trained ([\d.]+)$", line)
    if not m:
        continue
    t = int(m.group(1))
    a, b, c, d = sec[5][i + 1:i + 5]
    assert a.startswith("  noisy picture [") and b.startswith("  true noise (2 decimals) [") and c.startswith("  trained guess (2 decimals) [") and d.startswith("  its implied clean picture: ")
    noisy = jafter(a, "noisy picture")
    true_t = jtexts(b, "(2 decimals)")
    guess_t = jtexts(c, "(2 decimals)")
    md = re.match(r"^  its implied clean picture: \(noisy - ([\d.]+) x guess\) / ([\d.]+) = ", d)
    assert md and md.group(1) == SCHED_BY_T[t]["noiseText"] and md.group(2) == SCHED_BY_T[t]["pictureText"]
    implied = jafter(d, "=")
    assert is_ink(noisy) and is_ink(implied) and len(true_t) == 64 and len(guess_t) == 64
    # the noisy picture, re-mixed from §0's 3 and the printed (2-decimal) noise
    sk, sn = math.sqrt(keeps[t]), math.sqrt(1 - keeps[t])
    remix = [round(min(16, max(0, (sk * (FIRST[3][j] / 8 - 1) + sn * float(true_t[j]) + 1) * 8))) for j in range(64)]
    diffs = [abs(remix[j] - noisy[j]) for j in range(64)]
    assert max(diffs) <= 1 and sum(1 for v in diffs if v) <= 4, (t, diffs)
    WORKED.append({"t": t, "tText": str(t), "untrainedText": m.group(2), "trainedText": m.group(3), "noisy": noisy,
                   "trueNoiseTexts": true_t, "trueNoise": [float(v) for v in true_t], "guessTexts": guess_t, "guess": [float(v) for v in guess_t],
                   "implied": implied, "impliedEqText": f"(noisy - {md.group(1)} x guess) / {md.group(2)}"})
assert [w["t"] for w in WORKED] == [100, 500, 900]
assert WORKED[0]["trueNoiseTexts"] == WORKED[1]["trueNoiseTexts"] == WORKED[2]["trueNoiseTexts"]
line, _ = find(5, r"^loss by noise level, all 1,797 digits with their labels \(noise: Generator seed 6\), \[t, loss\]: ")
BYT_T = jtexts(line, "[t, loss]:")
BY_T = [[int(t), float(v)] for t, v in BYT_T]
TRAIN = {
    "inputs": N_IN, "knobs": NET_KNOBS, "knobsText": fmt_int(NET_KNOBS), "batch": BATCH, "steps": NET_STEPS, "stepsText": fmt_int(NET_STEPS),
    "noisyDigitsText": fmt_int(NET_STEPS * BATCH), "perDigitTimesText": PER_DIGIT_TIMES, "hiddenPctText": HIDDEN,
    "handsOnTimeText": None, "visualDataTimeText": VD_TRAIN_TIME,
    "curve": CURVE, "curveTexts": CURVE_T, "curveEvery": 500, "guessZeroText": "1.0",
    "worked": WORKED, "byNoiseLevel": BY_T, "byNoiseLevelTexts": [v for _, v in BYT_T],
}
W500 = [w for w in WORKED if w["t"] == 500][0]
QUOTES_LONG += [
    f"`{N_IN} inputs: 64 pixels + 16 waves for the step + 11 label slots → 256 → 256 → 64: its guess of the noise · {TRAIN['knobsText']} knobs`",
    f"`untrained: {W500['untrainedText']}`", f"`trained: {W500['trainedText']}`",
    f"`{CURVE_T[0]} → {CURVE_T[-1]}`",
    f"`{TRAIN['guessZeroText']}: guessing 0`",
    f"`{TRAIN['stepsText']} steps × {BATCH} = {TRAIN['noisyDigitsText']} noisy digits`",
    f"`label hidden {HIDDEN}% of the time → one network learns both`",
]
QUOTES_SHORT += [
    f"`error: {W500['trainedText']}`",
    f"`{TRAIN['stepsText']} steps × {BATCH} = {TRAIN['noisyDigitsText']} noisy digits`",
]

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# the hands-on's output (needed by §6's checks)
assert len(OUT_LINES) == 25
m = re.match(r"^trained in (\d+) s$", OUT_LINES[5])
TRAIN["handsOnTimeText"] = m.group(1) + " s"
assert OUT_LINES[6] == "asked for a 3, noise steps left:" and OUT_LINES[16] == "asked for 0 to 9:"
SNAP6 = [1000, 800, 600, 400, 200, 0]
assert OUT_LINES[7] == "  " + "  ".join(str(n).ljust(8) for n in SNAP6)
SHADES = " .:-=+*#%@"


def ascii_pics(rows8, count):
    pics = [[] for _ in range(count)]
    for r in rows8:
        assert len(r) == 2 + count * 8 + (count - 1) * 2, (len(r), r)
        for k in range(count):
            pics[k].append(r[2 + 10 * k: 10 + 10 * k])
    return pics


ASCII_THREE = ascii_pics(OUT_LINES[8:16], 6)
ASCII_DIGITS = ascii_pics(OUT_LINES[17:25], 10)


def ascii_ok(pic_rows, ink):
    """Every character's shade is what tiny_diffusion.py's rows() gives for some x that rounds to this ink value."""
    for j, v in enumerate(ink):
        ch = pic_rows[j // 8][j % 8]
        lo = int(max(0.0, (v - 0.5) / 8) * 4.99)
        hi = int(min(2.0, (v + 0.5) / 8) * 4.99)
        if not (lo <= SHADES.index(ch) <= hi):
            return False
    return True


# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# §6 sampling
find(6, r"^check: the text pictures match output_diffusion\.txt: True$")
_, m = find(6, r"^1,000 steps for 10 pictures took ([\d.]+ s)$")
SAMPLE_TIME = m.group(1)
line, _ = find(6, r"^the hands-on's 10 digits, reader's pick \(10 = not a digit\) and probability \(asked for 0-9\): ")
HANDS_READER = [reader(p, q, asked=k) for k, (p, q) in enumerate(jafter(line, "(asked for 0-9):"))]
line, _ = find(6, r"^snapshots at noise steps left ")
STEPS = jafter(line, "noise steps left")
assert STEPS == [1000, 900, 800, 700, 600, 500, 400, 300, 200, 100, 50, 0]
ASKED = []
seeds = []
for i, line in enumerate(sec[6]):
    m = re.match(r"^  asked for a (\d):$", line)
    if m:
        k = int(m.group(1))
        pl, gl = sec[6][i + 1], sec[6][i + 2]
        assert pl.startswith("    picture [[") and gl.startswith("    guess   [[")
        pic, gue = jafter(pl, "picture"), jafter(gl, "guess")
        assert len(pic) == 12 and len(gue) == 12 and all(is_ink(p) for p in pic + gue)
        ASKED.append({"asked": k, "picture": pic, "guess": gue, "reader": HANDS_READER[k]})
        continue
    m = re.match(r"^  seed (\d): reader says (\d|not a digit) \((\d+)%\)$", line)
    if m:
        pl, gl = sec[6][i + 1], sec[6][i + 2]
        pic, gue = jafter(pl, "picture"), jafter(gl, "guess")
        assert len(pic) == 12 and len(gue) == 12 and all(is_ink(p) for p in pic + gue)
        seeds.append({"seed": int(m.group(1)), "picture": pic, "guess": gue, "reader": reader(NOT_A_DIGIT if m.group(2) == "not a digit" else int(m.group(2)), int(m.group(3)) / 100, asked=3)})
assert [a["asked"] for a in ASKED] == list(range(10)) and [s["seed"] for s in seeds] == [1, 2, 3, 4]
find(6, r"^check: seed 1 again gives exactly the same picture: True$")
# the text pictures of 'a 3' (1000, 800, …, 0) and the ten final digits, character by character
three = ASKED[3]["picture"]
for k, n in enumerate(SNAP6):
    assert ascii_ok(ASCII_THREE[k], three[STEPS.index(n)]), n
for k in range(10):
    assert ascii_ok(ASCII_DIGITS[k], ASKED[k]["picture"][-1]), k
SAMPLE = {
    "steps": STEPS, "stepTexts": [str(s) for s in STEPS], "stepShows": [fmt_int(s) for s in STEPS], "printedSteps": SNAP6,
    "timeText": SAMPLE_TIME, "asked": ASKED, "seeds": seeds, "handsOn": HANDS_READER, "sameSeedCheck": True,
}
QUOTES_LONG += [
    "`" + HANDS_READER[0]["chip"] + "`",
    f"`asked 1 · reads as {HANDS_READER[1]['pick']} ({HANDS_READER[1]['pctText']}%)`",
    "(`" + ", ".join(SAMPLE["stepTexts"][:2]) + ", … " + ", ".join(SAMPLE["stepTexts"][-3:]) + "`)",
    "`" + " · ".join(s["reader"]["chip"] for s in seeds) + "`",
    f"`1,000 steps for 10 pictures: {SAMPLE_TIME}`",
    "`noise steps left`",
]
assert sum(1 for r in HANDS_READER if r["ok"]) == 9 and not HANDS_READER[1]["ok"]
QUOTES_SHORT += [
    f"`{SAMPLE['stepShows'][0]} noise steps left`",
    f"`{SAMPLE['stepShows'][0]} steps`",
    f"`reads as {HANDS_READER[1]['pick']}`",
    f"`{seeds[1]['reader']['chip']}` / `{seeds[2]['reader']['chip']}`",
]

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# §7 quality
_, m = find(7, r"^asked for each digit 0-9, 100 times each, label as given \(Generator seed 7; (\d+ s) for 1,000 pictures\): read as the asked digit ([\d.]+)%; sure and right ([\d.]+)%; sure ([\d.]+)%$")
Q_TIME, Q_READ, Q_SR, Q_SURE = m.group(1), m.group(2), m.group(3), m.group(4)
line, _ = find(7, r"^  per digit 0-9, read as asked: ")
PD_READ_T = jtexts(line, "read as asked:")
line, _ = find(7, r"^  per digit 0-9, sure and right: ")
PD_SR_T = jtexts(line, "sure and right:")
assert close(sum(float(v) for v in PD_READ_T) * 10, float(Q_READ), 1e-6) and close(sum(float(v) for v in PD_SR_T) * 10, float(Q_SR), 1e-6)
_, m = find(7, r"^the same, with guidance scale 3: read as asked ([\d.]+)%; sure and right ([\d.]+)%$")
G3_READ, G3_SR = m.group(1), m.group(2)
i7 = idx_of(7, r"^the same, with guidance scale 3:")
G3_PD_T = jtexts(sec[7][i7 + 1], "sure and right:")
assert close(sum(float(v) for v in G3_PD_T) * 10, float(G3_SR), 1e-6)
line, m = find(7, r"^no label at all \(the 'none' slot, Generator seed 8\), 1,000 pictures: reader sure it's a digit ([\d.]+)%; not a digit ([\d.]+)%; its picks")
NL_PICKS = jafter(line, "not a digit)")
assert sum(NL_PICKS) == 1000 and close(NL_PICKS[10] / 10, float(m.group(2)), 1e-9)
NO_LABEL = {"sureText": m.group(1), "notDigitText": m.group(2), "picks": NL_PICKS}
_, m = find(7, r"^for comparison: real held-out digits sure ([\d.]+)%, not a digit ([\d.]+)%; random static sure ([\d.]+)%, not a digit ([\d.]+)%$")
assert m.group(1) == READER["sureText"] and m.group(2) == READER["notDigitRealText"] and m.group(3) == READER["uniformStatic"]["sureText"] and m.group(4) == READER["uniformStatic"]["notDigitText"]
iw = idx_of(7, r"^a wall of samples, the first 10 of each digit \(label as given\)")
WALL = []
for k in range(100):
    a_, p_, q_, px = json.loads(sec[7][iw + 1 + k].strip())
    assert a_ == k // 10 and is_ink(px)
    WALL.append({**reader(p_, q_, asked=a_), "pixels": px})
MISSES = [(w["asked"], w["pick"]) for w in WALL if not w["ok"]]
assert MISSES == [(3, 8), (7, 4), (8, 9)], MISSES
inl = idx_of(7, r"^the first 20 label-free samples, as \[reader's pick")
NL_FIRST = []
for k in range(20):
    p_, q_, px = json.loads(sec[7][inl + 1 + k].strip())
    assert is_ink(px)
    NL_FIRST.append({**reader(p_, q_), "pixels": px})
_, m = find(7, r"^copying check \(distance in ink levels over 64 pixels\): each real digit's nearest OTHER real digit: median ([\d.]+), 5th percentile ([\d.]+), smallest ([\d.]+); each of our 1,000 samples' nearest training digit: median ([\d.]+), 5th percentile ([\d.]+), smallest ([\d.]+)$")
COPY = {"realMedianText": m.group(1), "realP5Text": m.group(2), "realMinText": m.group(3), "oursMedianText": m.group(4), "oursP5Text": m.group(5), "oursMinText": m.group(6)}
_, m = find(7, r"^  samples closer to a training digit than the closest 1% of real pairs \(([\d.]+)\): (\d+) of 1,000$")
COPY.update({"closeThresholdText": m.group(1), "closerCount": int(m.group(2))})
line, m = find(7, r"^  the closest sample \(number (\d+), asked (\d)\) and its nearest training digit \(image (\d+)\): ")
pair = json.loads("[" + line[line.index("): ") + 3:].replace("] vs [", "], [") + "]")
assert len(pair) == 2 and is_ink(pair[0]) and is_ink(pair[1])
img_n = int(m.group(3))
assert list(DS_X[img_n]) == pair[1] and DS_Y[img_n] == int(m.group(2))
d_close = math.sqrt(sum((a - b) ** 2 for a, b in zip(pair[0], pair[1])))
assert close(d_close, float(COPY["oursMinText"]), 0.2), d_close  # the sample's printed pixels are rounded ink (7.62 vs 7.7)
COPY.update({"sample": int(m.group(1)), "sampleAsked": int(m.group(2)), "image": img_n, "samplePixels": pair[0], "imagePixels": pair[1]})
QUALITY = {
    "timeText": Q_TIME, "readText": Q_READ, "sureRightText": Q_SR, "sureText": Q_SURE,
    "perDigitRead": [float(v) for v in PD_READ_T], "perDigitReadShows": [str(round(float(v) * 100)) for v in PD_READ_T],
    "perDigitSureRight": [float(v) for v in PD_SR_T],
    "guided3": {"readText": G3_READ, "sureRightText": G3_SR, "perDigitSureRight": [float(v) for v in G3_PD_T]},
    "noLabel": NO_LABEL, "wall": WALL, "misses": [{"asked": a, "pick": p} for a, p in MISSES], "noLabelFirst": NL_FIRST, "copy": COPY,
}
PDS = QUALITY["perDigitReadShows"]
QUOTES_LONG += [
    "`" + "` · `".join(f"asked {a} → {p}" for a, p in MISSES) + "`",
    f"`1,000 pictures, 100 per digit: read as asked {Q_READ}%`",
    f"`0: {PDS[0]}%` … `1: {PDS[1]}%` … `9: {PDS[9]}%`",
    f"`no label: {NL_PICKS[8]} of 1,000 read as 8`",
    f"sample {COPY['sample']} and image {COPY['image']}",
    f"`distance to the nearest training digit (median): our samples {COPY['oursMedianText']} · real digits to each other {COPY['realMedianText']}`",
]
QUOTES_SHORT += [f"`1,000 pictures: read as asked {Q_READ}%`"]

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# §8 guidance
find(8, r"^guided guess = guess with no label \+ scale x \(guess with the label - guess with no label\); scale 0 ignores the label")
_, m = find(8, r"^real 3s \((\d+) in the data\): pixel spread \(std, ink levels, averaged over pixels\) ([\d.]+); average distance between two of them ([\d.]+); pixels at full ink or blank ([\d.]+)%$")
assert int(m.group(1)) == PER_DIGIT[3]
REAL3S = {"count": int(m.group(1)), "spreadText": m.group(2), "distanceText": m.group(3), "extremeText": m.group(4)}
SCALES = []
for i, line in enumerate(sec[8]):
    m = re.match(r"^  scale (\d): read as a 3 (\d+)%; sure it's a 3 (\d+)%; not a digit (\d+)%; picks \(0-9, not a digit\) (\[[^\]]+\]); pixel spread ([\d.]+); average distance ([\d.]+); distinct nearest training digits (\d+) of 100; pixels at full ink or blank ([\d.]+)%$", line)
    if not m:
        continue
    picks = json.loads(m.group(5))
    assert sum(picks) == 100 and picks[3] == int(m.group(2)) and picks[10] == int(m.group(4))
    f8 = jafter(sec[8][i + 1], "first 8:")
    r8 = jafter(sec[8][i + 2], "(10 = not a digit):")
    assert len(f8) == 8 and all(is_ink(p) for p in f8) and len(r8) == 8
    SCALES.append({"scale": int(m.group(1)), "readText": m.group(2), "sureText": m.group(3), "notDigitText": m.group(4), "picks": picks,
                   "spreadText": m.group(6), "distanceText": m.group(7), "distinct": int(m.group(8)), "extremeText": m.group(9),
                   "first8": f8, "reader8": [reader(p, q, asked=3) for p, q in r8]})
assert [s["scale"] for s in SCALES] == [0, 1, 3, 7]
s7 = SCALES[3]["reader8"]
assert sum(1 for r in s7 if r["notDigit"]) == 3 and sum(1 for r in s7 if r["pctText"] == "63") == 3
GUIDANCE = {"real3s": REAL3S, "scales": SCALES, "formula": "guided guess = no-label guess + scale × (label guess − no-label guess)"}
QUOTES_LONG += [
    "`scale " + " · ".join(str(s["scale"]) for s in SCALES) + "`",
    "`read as a 3: " + " · ".join(f"{s['readText']}%" for s in SCALES) + "` · `sure it's a 3: " + " · ".join(f"{s['sureText']}%" for s in SCALES)
    + "` · `not a digit: " + " · ".join(f"{s['notDigitText']}%" for s in SCALES) + "` · `different nearest training digits (of 100): " + " · ".join(str(s["distinct"]) for s in SCALES) + "`",
    "`" + GUIDANCE["formula"] + "`",
]

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# §9 DDIM
DDIM = []
TRAJ = None
for line in sec[9]:
    m = re.match(r"^ +(\d+) steps: ([\d.]+ s) for 500 pictures; read as asked ([\d.]+)%; sure and right ([\d.]+)%$", line)
    if m:
        DDIM.append({"steps": int(m.group(1)), "stepsText": m.group(1), "timeText": m.group(2), "readText": m.group(3), "sureRightText": m.group(4)})
        continue
    m = re.match(r"^ +a 3 \(picture (\d+)\): its static, then after each of its 10 steps: ", line)
    if m:
        TRAJ = {"picture": int(m.group(1)), "frames": jafter(line, "its 10 steps:")}
        assert len(TRAJ["frames"]) == 11 and all(is_ink(p) for p in TRAJ["frames"])
        continue
    m = re.match(r"^  the hands-on's DDPM sampler, 1,000 steps with fresh noise: ([\d.]+ s); read as asked ([\d.]+)%; sure and right ([\d.]+)%$", line)
    if m:
        DDPM9 = {"timeText": m.group(1), "readText": m.group(2), "sureRightText": m.group(3)}
        continue
    raise AssertionError("§9 unparsed: " + line[:120])
assert [d["steps"] for d in DDIM] == [1000, 250, 100, 50, 20, 10, 5]
SAMPLERS = {"ddim": DDIM, "trajectory3": TRAJ, "trajectoryLabels": [str(k) for k in range(11)], "ddpm": DDPM9}
QUOTES_LONG += [
    "`steps " + " · ".join(d["stepsText"] for d in DDIM) + "`",
    "`read as asked " + " · ".join(f"{d['readText']}%" for d in DDIM) + "`",
    "`" + " · ".join(d["timeText"] for d in DDIM) + "`",
    f"`the original sampler, 1,000 steps: {DDPM9['readText']}%`",
]

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# §10 scale
_, m = find(10, r"^our network: ([\d,]+) knobs; (\d+) numbers per picture; ([\d,]+) steps; with guidance, (\d) network passes per step = ([\d,]+) passes per picture$")
assert inum(m.group(1)) == NET_KNOBS and inum(m.group(3)) == T and inum(m.group(5)) == T * int(m.group(4))
OURS = {"knobsText": m.group(1), "numbers": int(m.group(2)), "stepsText": m.group(3), "passesPerStep": int(m.group(4)), "passesText": m.group(5)}
_, m = find(10, r"^Stable Diffusion v1 \(published, CompVis model card\): (\d+) x (\d+) x (\d) = ([\d,]+) numbers per image; its autoencoder \(factor (\d+), (\d) channels\) makes a latent of (\d+) x (\d+) x (\d) = ([\d,]+) numbers; (\d+) x fewer$")
W_, H_, C_, PIX, F_, CH, LW, LH, LC, LAT, FEW = m.groups()
assert int(W_) * int(H_) * int(C_) == inum(PIX) and int(LW) * int(LH) * int(LC) == inum(LAT) and int(W_) // int(F_) == int(LW) and inum(PIX) // inum(LAT) == int(FEW) == 48
_, m = find(10, r"^its U-Net: (\d+)M knobs \(published, diffusers docs\): ([\d,]+) x ours; default (\d+) steps x (\d) passes \(guidance scale ([\d.]+)\) = (\d+) network passes per image$")
UNET_M, RATIO_SD, SD_STEPS, SD_PASSES, SD_SCALE, SD_TOTAL = m.groups()
assert inum(RATIO_SD) == round(int(UNET_M) * 1e6 / NET_KNOBS) and int(SD_STEPS) * int(SD_PASSES) == int(SD_TOTAL)
_, m = find(10, r"^DDPM paper \(Ho et al\. 2020\): T = ([\d,]+); CIFAR-10 model ([\d.]+)M knobs \((\d+) x ours\); (\d+) images of (\d+) x (\d+) sampled in (\d+) s on a TPU v3-8$")
assert inum(m.group(1)) == T and int(m.group(3)) == int(float(m.group(2)) * 1e6 / NET_KNOBS)
SCALE = {
    "ours": OURS,
    "sd": {"pixels": f"{W_} x {H_} x {C_}", "pixelsShow": f"{W_} × {H_} × {C_}", "numbersText": PIX, "factor": int(F_), "channels": int(CH),
           "latent": f"{LW} x {LH} x {LC}", "latentShow": f"{LW} × {LH} × {LC}", "latentNumbersText": LAT, "fewerText": FEW,
           "unetText": f"{UNET_M}M", "ratioText": RATIO_SD, "stepsText": SD_STEPS, "passes": int(SD_PASSES), "guidanceText": SD_SCALE, "passesText": SD_TOTAL},
    "ddpm": {"T": T, "cifarText": f"{m.group(2)}M", "ratioText": m.group(3), "batch": int(m.group(4)), "size": f"{m.group(5)} x {m.group(6)}", "sizeShow": f"{m.group(5)} × {m.group(6)}", "secondsText": m.group(7) + " s"},
}
QUOTES_LONG += [
    f"`{OURS['knobsText']} knobs · {OURS['numbers']} pixels`",
    f"`Stable Diffusion v1 · U-Net {SCALE['sd']['unetText']} knobs · 512 × 512 pictures`",
    f"`{RATIO_SD} × ours`",
    f"`{OURS['knobsText']} knobs · 8 × 8 gray`",
    f"`DDPM 2020 · CIFAR-10 model · {SCALE['ddpm']['cifarText']} knobs · {SCALE['ddpm']['sizeShow']} color`",
    f"`{SCALE['ddpm']['ratioText']} × ours`",
    f"`{SCALE['sd']['pixelsShow']} = {PIX} numbers`",
    f"`{SCALE['sd']['latentShow']} = {LAT} numbers`",
    f"`{FEW} × fewer`",
    f"`Stable Diffusion v1 · U-Net {SCALE['sd']['unetText']} knobs · default {SD_STEPS} steps × {SD_PASSES} passes (guidance) = {SD_TOTAL} network passes per image`",
    f"`Stable Diffusion pipeline: guidance_scale defaults to {SD_SCALE}`",
]
QUOTES_SHORT += [f"`works in a compressed latent: {SCALE['sd']['latentShow']} instead of {SCALE['sd']['pixelsShow']}`"]

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# §11 the toy watermark
_, m = find(11, r"^watermark: a secret pattern of \+1 / -1 per pixel \(default_rng\(42\)\), times (\d) levels of 255, added to every color value of china\.jpg; average change ([\d.]+) levels, largest (\d)$")
WM = {"levels": int(m.group(1)), "avgChangeText": m.group(2), "largest": int(m.group(3)), "scores": []}
assert WM["largest"] == WM["levels"]
KEYS = [
    ("clean", r"^  the clean photo, no watermark: detector score (-?[\d.]+)$", "no watermark"),
    ("marked", r"^  watermarked: detector score (-?[\d.]+)$", "watermarked"),
    ("jpeg95", r"^  watermarked, saved as JPEG quality 95: detector score (-?[\d.]+)$", "JPEG quality 95"),
    ("jpeg75", r"^  watermarked, saved as JPEG quality 75: detector score (-?[\d.]+)$", "JPEG quality 75"),
    ("half", r"^  watermarked, shrunk to half size and back: detector score (-?[\d.]+)$", "half size and back"),
    ("noise", r"^  watermarked, plus random noise of 3 levels \(default_rng\(43\)\): detector score (-?[\d.]+)$", "plus noise"),
    ("blur", r"^  watermarked, blurred \(3 x 3 average\): detector score (-?[\d.]+)$", "a slight blur (3 × 3)"),
]
for key, pat, label in KEYS:
    _, m = find(11, pat)
    WM["scores"].append({"key": key, "label": label, "scoreText": m.group(1), "score": float(m.group(1))})
WMS = {s["key"]: s for s in WM["scores"]}
QUOTES_LONG += [
    f"`our toy watermark (not SynthID): a secret +1 / −1 pattern × {WM['levels']} levels · average change {WM['avgChangeText']} of 255`",
    f"`no watermark {WMS['clean']['scoreText'].replace('-', '−')}` (slate) · `watermarked {WMS['marked']['scoreText']}` (green) · `JPEG quality 95: {WMS['jpeg95']['scoreText']}` · "
    f"`JPEG quality 75: {WMS['jpeg75']['scoreText']}` · `half size and back: {WMS['half']['scoreText']}` · `plus noise: {WMS['noise']['scoreText']}` · `a slight blur (3 × 3): {WMS['blur']['scoreText']}`",
]

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# the hands-on: tiny_diffusion.py
SRC_LINES = hands_py.rstrip("\n").split("\n")
assert len(SRC_LINES) == 56 and SRC_LINES[0].startswith("# AI19 hands-on")
CODE_LINES = [l_ for l_ in SRC_LINES[4:] if l_.strip()]


def code_idx(prefix):
    hits = [i for i, l_ in enumerate(CODE_LINES) if l_.startswith(prefix)]
    assert len(hits) == 1, (prefix, hits)
    return hits[0]


CLINES = {
    "imports": [code_idx("import time"), code_idx("from sklearn")],
    "seed": [code_idx("torch.manual_seed(0)"), code_idx("torch.set_num_threads(1)")],
    "digits": code_idx("digits = load_digits()"),
    "x": code_idx("X = torch.tensor"),
    "y": code_idx("Y = torch.tensor"),
    "T": code_idx("T = 1000"),
    "beta": code_idx("beta = torch.linspace"),
    "keep": code_idx("keep = torch.cumprod"),
    "inputs": [code_idx("def inputs("), code_idx("    return torch.cat")],
    "net": [code_idx("net = torch.nn.Sequential"), code_idx("                          torch.nn.Linear(256, 64))")],
    "opt": code_idx("opt = torch.optim.Adam"),
    "trainLoop": [code_idx("for step in range(1, 20_001):"), code_idx('        print(f"step')],
    "batch": code_idx("    i, t, noise = "),
    "label": code_idx("    label = torch.where"),
    "noisy": code_idx("    noisy = keep"),
    "loss": code_idx("    loss = ((net("),
    "update": code_idx("    opt.zero_grad()"),
    "trained": code_idx('print(f"trained in'),
    "static": code_idx("x = torch.randn(10, 64)"),
    "sampleLoop": [code_idx("snaps = [x[3].clone()]"), code_idx("        snaps.append(x[3].clone())")],
    "guess": code_idx("        guess = net(inputs(x, torch.full"),
    "step": code_idx("    x = (x - beta[t]"),
    "fresh": code_idx("        x += beta[t].sqrt()"),
    "print": [code_idx('shades = " .:-=+*#%@"'), len(CODE_LINES) - 1],
}
OUTLINES = {"losses": [0, 4], "trained": 5, "threeHead": 6, "threeSteps": 7, "three": [8, 15], "digitsHead": 16, "digits": [17, 24]}
assert OUT_LINES[OUTLINES["trained"]].startswith("trained in")
QUOTES_LONG += ["> " + l_ for l_ in OUT_LINES]
QUOTES_LONG += [CODE_LINES[CLINES[k]].split("  #")[0].strip() for k in ("digits", "beta", "keep", "static", "step")]
QUOTES_LONG += [f"`{TRAIN['handsOnTimeText']}` from `output_diffusion.txt`", "`trained in 215 s`"]

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# script checks
if SCRIPTS:
    long_md = SCRIPTS[0].read_text(encoding="utf-8").replace("\r\n", "\n")
    short_md = SCRIPTS[1].read_text(encoding="utf-8").replace("\r\n", "\n") if len(SCRIPTS) > 1 else ""
    missing = [q for q in QUOTES_LONG if q not in long_md] + [q for q in QUOTES_SHORT if q not in short_md]
    for q in missing:
        print("MISSING in script:", q)
    assert not missing, f"{len(missing)} quoted strings differ from the data"
    print(f"script check: {len(QUOTES_LONG)} long-form and {len(QUOTES_SHORT)} Short strings match the data")

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# TS writer (as AI16's converter)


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
        if v and all(isinstance(x, str) for x in v) and max(len(x) for x in v) > 24 and len(one) + indent * 4 > width:
            pad = TAB * (indent + 1)
            return "[" + NL + "".join(pad + ts(x) + "," + NL for x in v) + TAB * indent + "]"
        rows = all(scalar(x) for x in v) or all(isinstance(x, (list, tuple)) and all(scalar(y) for y in x) for x in v)
        if rows and len(one) + indent * 4 > width and all(isinstance(x, (list, tuple)) for x in v):
            pad = TAB * (indent + 1)
            return "[" + NL + "".join(pad + ts(x, indent + 1, 10**9) + "," + NL for x in v) + TAB * indent + "]"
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


def doc(lines):
    emit("/** " + lines[0])
    for l_ in lines[1:]:
        emit(" * " + l_)
    out[-1] += " */"


emit("// Real outputs used on screen in AI19, generated from")
emit("// series/02-artificial-intelligence/ai19-how-ai-makes-images-gans-and-diffusion/code/{visual_data,output_diffusion}.txt and")
emit("// tiny_diffusion.py (verbatim) by the AI19 kit's converter (code/make_diffusion_data.py <code dir> <this file> [<script.long.md> <script.short.md>]),")
emit("// which parses the saved outputs, re-checks every number that appears twice (the schedule from linspace(1e-4, 0.02, 1000); every")
emit("// knob count from the layer sizes; the picks' sums and rates; the codes' span and averages; the walks' ends; the worked pixel; the")
emit("// noisy 3 re-mixed from the printed noise; §6's snapshots against output_diffusion.txt's text pictures, character by character;")
emit("// §10's ratios), locates the printed real digits in scikit-learn's bundled set, and checks that the strings the two scripts quote")
emit("// are exactly what this data gives. GENERATED: never edit a number by hand. Do NOT re-run visual_data.py or tiny_diffusion.py.")
emit("// PICTURES: every 8 × 8 image is 64 ink values (8 rows of 8, row by row, 0–16, the digits' own scale: 0 blank paper, 16 full ink);")
emit("// draw them with the kit's InkTile / TileGrid / DenoiseStrip. Noise is printed in model units (2 decimals, about −3 … +3): diverging.")
emit("// Tags (DIFF_TAGS in components/ai19Kit.tsx): our models and everything they draw (hands-on, §1–§3, §5–§9, §11's detector) `tiny model")
emit("// trained for this video · 8 × 8 digits`; the real digits and the reader's scores on them (§0) `real data · UCI digits · CC BY 4.0`; the")
emit("// photo (§4, §11) `sample photo · scikit-learn · CC BY 2.0`; §10's ratios `arithmetic`; published sizes `published · <who> <year>`.")
emit("// `…Text` / `…Texts` fields are display strings exactly as printed (ASCII '-': show them with `minus()`). `…Show` / `…Shows` fields are")
emit("// DERIVED on-screen forms, exact ('1,000' for a printed 1000; '×' for a printed 'x'; a 0.9 rate as '90'). Percentages come without")
emit("// '%'. A reader answer is {pick (0–9, 10 = not a digit), prob (as printed), pctText ('98'), chip ('3 (97%)', 'not a digit (96%)'),")
emit("// notDigit, asked?, ok? (pick = asked)}.")
emit()
emit("/** 64 ink values, row by row (0–16). */")
emit("export type Ink = readonly number[];")
emit("/** The digit reader's answer on one picture (see the header). */")
emit("export type ReaderAnswer = {readonly pick: number; readonly prob: number; readonly pctText: string; readonly chip: string; readonly notDigit: boolean; readonly asked?: number; readonly ok?: boolean};")
emit()
head("§0 the data and the digit reader")
doc([
    "§0: scikit-learn's 1,797 handwritten digits (UCI, CC BY 4.0), 8 × 8 = 64 numbers, ink 0–16; `perDigit` counts 0–9; `first[k]` the first",
    "image of digit k (dataset index k; `first[3]` is 'the real 3', image 3, used again in §4–§5); `scrambledPair` one real 3 and its",
    "pixel-shuffled copy (S03); `oneStatic` one of diffusion's starting static images shown as ink (S03's flashing static);",
    "`possibleText` '17^64' (79 digits).",
])
emit("export const DIGITS = " + ts(DIGITS) + ";")
doc([
    "§0: the digit reader (our judge: an SVM, 11 answers 0–9 or 'not a digit', trained on 1,347 real digits + a scrambled copy of each,",
    "never used to train a generator). On the 450 held-out digits: read right 99.1%, sure (a probability ≥ 0.9) 97.3%, sure and right",
    "96.4%, 'not a digit' 0.0%. Scrambled held-out digits, 1,000 uniform static images, 1,000 Gaussian static images: 'not a digit' 100.0%.",
])
emit("export const READER = " + ts(READER) + ";")
emit()
head("§1 the autoencoder vs PCA, and its two-number codes")
doc([
    "§1: the autoencoder 64 → 128 → 2 → 128 → 64 (`layers`), 17,218 knobs, 3,000 full-batch steps in 44 s; `loss` [step, loss] checkpoints",
    "(0.7094 → 0.0889; `lossTexts` as printed); rebuilding the 450 held-out digits from 2 numbers: typical error per pixel PCA 3.72 vs 3.02",
    "ink levels; the reader recognizes 50.2% (PCA) vs 82.4% (autoencoder) of the rebuilds, 99.1% of the originals; PCA's 2 directions keep",
    "29.1% of the variation. `examples` the six held-out examples: original, PCA's and the autoencoder's rebuild with their errors, the",
    "digit, its dataset `image` index and its two-number `code` (from LATENT.codes). examples[0] is S04's 2 (error 2.29).",
])
emit("export const AE = " + ts(AE) + ";")
doc([
    "§1–§2: the latent space. `codes` all 1,797 two-number codes as [code 1, code 2, digit] in dataset order (training and held-out);",
    "`means` each digit's average code; `span` [[code 1 min, max], [code 2 min, max]] (`spanTexts` as printed).",
    "`walks`: §2's two straight walks (0 → 1 from image 1687 to 1178: S05's; 4 → 7), 8 evenly spaced stops each with `fracText`, `code`,",
    "the reader's answer and the decoded `pixels`. `grid`: the 9 × 9 grid of codes over the span (row 0 = code 2 high; col 0 = code 1 low),",
    "each decoded with the reader's answer. `decodedReal` (the 1,797 real codes decoded: sure 96.3%), `random` (1,000 uniform random codes",
    "over the span: sure 75.6%, not a digit 5.1%, `picks` 0–9 + not a digit: 252 read as 1; their codes weren't printed), `far` (one code",
    "3 × the span's top corner, [122.87, 186.34]: not a digit (96%), its pixels).",
])
emit("export const LATENT = " + ts(LATENT) + ";")
emit()
head("§3 a tiny GAN: run A balanced, run B unbalanced")
doc([
    "§3: `runA` (balanced: 1 generator step per discriminator step, 5,000 rounds, 49 s) and `runB` (the generator trained 5 times per",
    "discriminator step, which the 2014 paper warns against; 2,000 rounds, 54 s). Generator 16 random numbers → 128 → 128 → 64 pixels",
    "(26,944 knobs), discriminator 64 → 128 → 128 → 1 (24,961). `rounds` every 250 (A) / 100 (B) rounds, from round 0: the losses (mean",
    "of the last `every` rounds; null at round 0), the reader on 1,000 samples (`sureText`, `notDigitText`, `picks` 0–9 + not a digit, the",
    "most common digit's share, `under2` = digits under 2% of samples), the discriminator's 'real' score on real digits and on fakes.",
    "`samples` the 16 fixed samples at rounds 0, 250, 500, 1,000, 2,500, 5,000 (A) and 500, 1,000, 1,500, 2,000 (B). `lossD` / `lossG`",
    "per round (from round `every`). runA.finalReader: the reader on the 16 samples at round 5,000. runB.under2Range [3, 9]; its losses",
    "average 1.39 (D) and 0.69 (G) (`lossDMeanShow` / `lossGMeanShow`).",
])
emit("export const GAN = " + ts(GAN) + ";")
emit()
head("§4 diffusion, forward: add noise until only static is left")
doc([
    "§4: the DDPM schedule (T = 1,000 steps, beta rising linearly from 0.0001 to 0.02). `schedule` rows for t = 0, 1, 10, 50, 100, 200, 250,",
    "300, 400, 500, 600, 700, 750, 800, 900, 1000: beta, keep, the picture's weight √keep (`picture`) and the noise's √(1 − keep) (`noise`),",
    "as printed. `photo`: china.jpg, 640 × 427 × 3 = 819,840 numbers; `frames` t = 0, 50, 100, 250, 500, 750, 1000 with `src` (staticFile:",
    "public/ai19/china_t0000.png …), the correlation with the clean photo and the share of values clipped to show. `real3`: the real 3",
    "(image 3) noised the same way at the same seven steps (ink). `worked`: one pixel at t = 500 (`eqShow` '0.2803 × 0.88 + 0.9599 ×",
    "0.0715 = 0.3140'; x = ink / 8 − 1 = 0.875, printed 0.88).",
])
emit("export const FORWARD = " + ts(FORWARD) + ";")
emit()
head("§5 diffusion, training: guess the noise (the hands-on, repeated step for step)")
doc([
    "§5: the network 91 inputs (64 pixels + 16 step waves + 11 label slots) → 256 → 256 → 64 (its noise guess), 105,792 knobs, 20,000",
    "steps of 256 = 5,120,000 noisy digits (each digit about 2,849 times), the label hidden 10% of the time. `handsOnTimeText` 215 s (the",
    "hands-on's own print, use this one), `visualDataTimeText` 266 s (§5's repeat). `curve` the loss, mean of each 500 steps (40 values,",
    "0.2332 → 0.1036, at steps 500 … 20,000); `guessZeroText` '1.0' (guessing 0 every time). `worked` the 3 (image 3) at t = 100, 500, 900",
    "(the same noise, Generator seed 5): the untrained and trained losses, the `noisy` picture (ink), the true noise and the trained",
    "guess (2 decimals, model units: diverging tiles), the implied clean picture (ink). `byNoiseLevel` [t, loss] over all 1,797 digits.",
])
emit("export const TRAIN = " + ts(TRAIN) + ";")
emit()
head("§6 diffusion, sampling: from static to a digit (the hands-on, repeated step for step)")
doc([
    "§6: snapshots at noise steps left `steps` [1000, 900, …, 100, 50, 0] (`stepTexts` '1000'; `stepShows` '1,000'); the hands-on printed",
    "`printedSteps` [1000, 800, …, 0]. `asked[k]` for k = 0–9: `picture` (12 snapshots of x, ink) and `guess` (12: the network's guess of",
    "the finished picture from there), and `reader` (the hands-on's final digit: nine right, the 1 reads as 8 (98%)). `seeds`: 'a 3' from",
    "seeds 1–4, each with its 12 pictures, 12 guesses and the reader's answer (3 (97%) · 3 (96%) · 3 (97%) · 3 (95%)). `timeText` '1.4 s'",
    "(1,000 steps for 10 pictures). `handsOn` = the ten readers in order (asked 0–9).",
])
emit("export const SAMPLE = " + ts(SAMPLE) + ";")
emit()
head("§7 how good is it? the reader's verdict")
doc([
    "§7: 1,000 pictures, 100 per digit (label as given): read as asked 97.1%, sure and right 95.0%, sure 97.9% (16 s); per digit 0–9",
    "`perDigitRead` (rates) / `perDigitReadShows` ('100', '90', …, '98'), `perDigitSureRight`; `guided3` the same at guidance scale 3",
    "(read 100.0%, sure and right 82.9%); `noLabel` 1,000 label-free pictures (sure 91.9%, `picks`: 317 read as 8); `wall` the first 10",
    "samples of each digit (100, asked = row) with the reader's answers; `misses` the wall's three misses (3 → 8, 7 → 4, 8 → 9);",
    "`noLabelFirst` 20 label-free samples; `copy` the copying check (nearest training digit: ours median 19.4 vs real digits to each",
    "other 16.1; the closest sample, number 127 (asked 1), beside image 1334).",
])
emit("export const QUALITY = " + ts(QUALITY) + ";")
emit()
head("§8 classifier-free guidance: 'a 3' at four guidance scales")
doc([
    "§8: guided guess = no-label guess + scale × (label guess − no-label guess) (`formula`, display form). `scales` 0, 1, 3, 7: read as a 3",
    "(14 · 98 · 100 · 85), sure it's a 3 (14 · 98 · 100 · 12), not a digit (0 · 0 · 0 · 15), the picks of 100, pixel spread, average",
    "distance, `distinct` nearest training digits of 100 (93 · 63 · 33 · 22), pixels at full ink or blank; `first8` the first 8 samples",
    "and `reader8` the reader on them. `real3s` the 183 real 3s for comparison (spread 2.56, distance 34.8, 57.3% extreme pixels).",
])
emit("export const GUIDANCE = " + ts(GUIDANCE) + ";")
emit()
head("§9 fewer steps: the same network with a DDIM sampler")
doc([
    "§9: `ddim` rows for 1,000 / 250 / 100 / 50 / 20 / 10 / 5 steps: the time for 500 pictures, read as asked, sure and right. `ddpm` the",
    "hands-on's original sampler (1,000 steps with fresh noise: 8.3 s, 98.0%, 95.2%). `trajectory3` a 3 (picture 150) with 10 DDIM steps:",
    "its static then after each step (11 frames, ink; `trajectoryLabels` '0' … '10' steps done).",
])
emit("export const SAMPLERS = " + ts(SAMPLERS) + ";")
emit()
head("§10 scale: our tiny model vs published systems")
doc([
    "§10: ours 105,792 knobs, 64 numbers per picture, 1,000 steps × 2 passes (guidance) = 2,000; Stable Diffusion v1 (published,",
    "CompVis model card / diffusers docs): 512 × 512 × 3 = 786,432 numbers → a 64 × 64 × 4 latent = 16,384 numbers, 48 × fewer; U-Net",
    "860M knobs = 8,129 × ours; 50 steps × 2 passes = 100 per image (guidance 7.5). DDPM 2020: CIFAR-10 model 35.7M knobs (337 × ours),",
    "256 images of 32 × 32 in 17 s on a TPU v3-8. The ratios are `arithmetic`; the sizes `published · …`.",
])
emit("export const SCALE = " + ts(SCALE) + ";")
emit()
head("§11 a toy invisible watermark of our own (not SynthID)")
doc([
    "§11: a secret +1 / −1 pattern × 2 levels added to every color value of the photo (average change 1.96 of 255, largest 2); the",
    "detector's `scores` in S14's order: no watermark −0.9 (`scoreText` '-0.9': minus()), watermarked 49.4, JPEG 95 38.8, JPEG 75 25.5,",
    "half size and back 16.2, plus noise 48.3, a slight blur (3 × 3) 1.5. `runTimeText` the whole script: 541 s.",
])
WM["runTimeText"] = RUN_TIME
emit("export const WATERMARK = " + ts(WM) + ";")
emit()
head("the hands-on: tiny_diffusion.py and its output")
emit("/** tiny_diffusion.py, all 56 lines, verbatim. */")
emit("export const DIFF_SOURCE = " + ts(SRC_LINES) + ";")
emit("/** The lines S15's Notebook shows: the 4-line header comment and blank lines dropped (verbatim otherwise). */")
emit("export const DIFF_CODE = " + ts(CODE_LINES) + ";")
doc([
    "Indices into DIFF_CODE for S15's glows: `digits` + `x` (cyan, 'loads the digits'), `beta` + `keep` (slate, 'noise schedule'), `noisy`",
    "(cyan) and `loss` (rose, 'guess the noise'), `static` (slate, 'pure static') and `sampleLoop` [first, last] (amber); also `imports`,",
    "`seed`, `inputs`, `net`, `opt`, `trainLoop`, `batch`, `label`, `update`, `trained`, `guess`, `step` (the update line S10 quotes),",
    "`fresh`, `print` ([first, last]: the text-picture printer).",
])
emit("export const DIFF_LINES = " + ts(CLINES) + " as const;")
emit("/** output_diffusion.txt, all 25 lines, verbatim (the text pictures keep their trailing spaces). */")
emit("export const DIFF_OUTPUT = " + ts(OUT_LINES) + ";")
emit("/** Index ranges into DIFF_OUTPUT: the five loss lines, 'trained in 215 s', the 3's heading, its step labels and 8 picture rows, the")
emit(" * ten digits' heading and 8 rows. */")
emit("export const DIFF_OUTPUT_LINES = " + ts(OUTLINES) + " as const;")
emit("/** The text pictures cut apart: ASCII_THREE[k] = the 3 at printedSteps[k] (1000, 800, …, 0), 8 rows of 8 characters; ASCII_DIGITS[k]")
emit(" * = the final digit asked for k. Shades ' .:-=+*#%@' = blank … full ink. */")
emit("export const ASCII_THREE = " + ts(ASCII_THREE) + ";")
emit("export const ASCII_DIGITS = " + ts(ASCII_DIGITS) + ";")
emit()

OUT.write_text("\n".join(out) + "\n", encoding="utf-8")
print(f"wrote {OUT} ({OUT.stat().st_size:,} bytes)")
