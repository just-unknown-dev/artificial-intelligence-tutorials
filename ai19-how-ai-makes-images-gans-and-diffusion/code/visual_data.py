# AI19 visual data: the real numbers behind the episode's pictures.
# Every model here is a tiny model trained for this video, on our laptop's CPU (one thread), on the 1,797 handwritten
# digits bundled with scikit-learn (8 x 8 pixels, ink 0-16, UCI, CC BY 4.0). The noising pictures of section 4 use
# scikit-learn's bundled photo china.jpg (CC BY 2.0). Nothing is downloaded.
# The judge of every drawing is a digit reader (section 0): an SVM that answers 0-9 or "not a digit".
# Sections 0-3: the data, the reader, an autoencoder and a GAN; 4-9: diffusion (forward, training, sampling, quality,
# guidance, fewer steps); 10: published sizes for scale; 11: a toy watermark on the photo.
# Seeds are fixed (torch.manual_seed / torch.Generator / np.random.default_rng, stated per section), so reruns match,
# apart from the timings. Section 5 and 6 repeat the hands-on (tiny_diffusion.py) step for step and check its output.
# Writes: china_t0000.png ... china_t1000.png, the photo at several noise levels (lossless PNG, 640 x 427).
# Images are printed as 64 ink values (8 rows of 8, row by row), rounded to whole numbers 0-16, the digits' own scale:
# a model's -1 ... +1 maps to ink (x + 1) x 8, clipped to 0-16, which is also how every picture is shown.
# Run:  python visual_data.py > visual_data.txt      (needs: pip install torch scikit-learn pillow numpy)

import copy
import io
import json
import time
import warnings
from pathlib import Path

import numpy as np
import sklearn
import torch
from PIL import Image
from sklearn.calibration import CalibratedClassifierCV
from sklearn.datasets import load_digits, load_sample_image
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC

warnings.filterwarnings("ignore")
torch.set_num_threads(1)
T_START = time.time()
HERE = Path(__file__).resolve().parent


def dumps(obj):
    return json.dumps(obj, separators=(", ", ": "))


def r(a, nd=4):
    return (np.round(np.asarray(a, dtype=float), nd) + 0.0).tolist()


def ink(x):
    """Model units (-1 blank ... +1 full ink) -> ink 0-16 (clipped), as float array."""
    x = x.detach().numpy() if torch.is_tensor(x) else np.asarray(x)
    return np.clip((x + 1) * 8, 0, 16)


def img(x):
    """One picture as 64 whole-number ink values (row by row)."""
    return [int(v) for v in np.round(ink(x)).reshape(-1)]


SHADES = " .:-=+*#%@"


def ascii_rows(x):
    """The hands-on's text picture of one image (same formula as tiny_diffusion.py)."""
    x = torch.as_tensor(x)
    return ["".join(SHADES[int(v)] for v in row) for row in ((x.clamp(-1, 1) + 1) * 4.99).reshape(8, 8)]


# ---------------------------------------------------------------------------------------------------------
print("== 0. the data, a digit reader, and two references ==")
print(f"torch {torch.__version__}, scikit-learn {sklearn.__version__}, numpy {np.__version__}; one CPU thread")
digits = load_digits()
INK = digits.data                                  # 1,797 x 64, ink 0-16
LAB = digits.target
X = torch.tensor(INK, dtype=torch.float32) / 8 - 1
Y = torch.tensor(LAB)
print(f"digits: {len(INK):,} images, {digits.images.shape[1]} x {digits.images.shape[2]} pixels = 64 numbers, ink "
      f"{INK.min():.0f}-{INK.max():.0f}; per digit 0-9: {np.bincount(LAB).tolist()}")
print("model units: x = ink / 8 - 1, so blank paper = -1 and full ink = +1")
print("the first image of each digit 0-9 (indices " + dumps([int(np.where(LAB == k)[0][0]) for k in range(10)]) + "):")
for k in range(10):
    print(f"  digit {k}: " + dumps([int(v) for v in INK[np.where(LAB == k)[0][0]]]))

Xtr, Xte, ytr, yte = train_test_split(INK, LAB, test_size=0.25, random_state=0)
rng1 = np.random.default_rng(1)
scrambled = np.array([rng1.permutation(q) for q in Xtr])          # the same ink, pixels shuffled: no shape left
reader = CalibratedClassifierCV(SVC(), ensemble=False).fit(np.vstack([Xtr, scrambled]),
                                                          np.concatenate([ytr, np.full(len(Xtr), 10)]))
print(f"the digit reader (our judge, never used to train a generator): an SVM, SVC() with calibrated probabilities, "
      f"11 answers: the digits 0-9, or 10 = 'not a digit'. Trained on {len(Xtr):,} real digits (train_test_split "
      f"test_size=0.25, random_state=0) plus a scrambled copy of each (its 64 pixels shuffled, default_rng(1)), "
      f"labeled 'not a digit'")
print("  one real 3 and its scrambled copy: " + dumps([[int(v) for v in Xtr[ytr == 3][0]],
                                                      [int(v) for v in scrambled[ytr == 3][0]]]))
NOT = 10


def said(q):
    """The reader's top answer for one image, e.g. '3 (98%)' or 'not a digit (80%)'."""
    k = int(q.argmax())
    return f"{'not a digit' if k == NOT else k} ({q.max():.0%})"


def judge(x_ink, want=None):
    """Reader's verdict on a batch of ink images: share 'sure it's a digit' (some digit's probability at least 0.9),
    share 'not a digit', histogram of its picks (0-9, then 10 = not a digit), and, if a digit was asked for, share read
    as that digit and share read as that digit with probability at least 0.9."""
    p = reader.predict_proba(np.asarray(x_ink).reshape(-1, 64))
    out = {"n": len(p), "sure": float((p[:, :10].max(1) >= 0.9).mean()), "not": float((p.argmax(1) == NOT).mean()),
           "picks": np.bincount(p.argmax(1), minlength=11).tolist()}
    if want is not None:
        want = np.broadcast_to(np.asarray(want), (len(p),))
        out["is_asked"] = float((p.argmax(1) == want).mean())
        out["sure_asked"] = float((p[np.arange(len(p)), want] >= 0.9).mean())
    return out, p


jr, _ = judge(Xte, yte)
print(f"'sure' means some digit's probability is at least 0.9. On the {len(Xte)} held-out real digits: read as their "
      f"true digit {jr['is_asked']:.1%}; sure {jr['sure']:.1%}; sure and right {jr['sure_asked']:.1%}; called 'not a "
      f"digit' {jr['not']:.1%}")
rng5 = np.random.default_rng(5)
jsc, _ = judge(np.array([rng5.permutation(q) for q in Xte]))
print(f"the held-out digits scrambled (default_rng(5)): called 'not a digit' {jsc['not']:.1%}; sure it's a digit "
      f"{jsc['sure']:.1%}")
rng0 = np.random.default_rng(0)
static_u = rng0.uniform(0, 16, (1000, 64))
js, _ = judge(static_u)
print(f"random static, 1,000 images of uniform random ink 0-16 (default_rng(0)): called 'not a digit' {js['not']:.1%}; "
      f"sure it's a digit {js['sure']:.1%}; picks (0-9, not a digit): {js['picks']}")
static_g = ink(torch.randn(1000, 64, generator=torch.Generator().manual_seed(0)))
jg, _ = judge(static_g)
print(f"diffusion's starting static, 1,000 images of N(0, 1) noise per pixel shown as ink (torch seed 0): called 'not "
      f"a digit' {jg['not']:.1%}; sure it's a digit {jg['sure']:.1%}")
print("one starting static image (shown as ink): " + dumps(img(torch.randn(64, generator=torch.Generator().manual_seed(0)))))
print(f"possible 8 x 8 images with ink 0-16: 17^64, a number with {len(str(17 ** 64))} digits")

# ---------------------------------------------------------------------------------------------------------
print("\n== 1. an autoencoder: squeeze 64 numbers to 2 and back, vs PCA ==")
xtr = torch.tensor(Xtr, dtype=torch.float32) / 8 - 1
xte = torch.tensor(Xte, dtype=torch.float32) / 8 - 1
torch.manual_seed(0)
enc = torch.nn.Sequential(torch.nn.Linear(64, 128), torch.nn.SiLU(), torch.nn.Linear(128, 2))
dec = torch.nn.Sequential(torch.nn.Linear(2, 128), torch.nn.SiLU(), torch.nn.Linear(128, 64))
knobs_ae = sum(p.numel() for p in [*enc.parameters(), *dec.parameters()])
opt = torch.optim.Adam([*enc.parameters(), *dec.parameters()], lr=1e-3)
AE_STEPS = 3000
t0 = time.time()
curve = []
for s in range(1, AE_STEPS + 1):
    loss = ((dec(enc(xtr)) - xtr) ** 2).mean()        # full batch: all training digits every step
    opt.zero_grad(); loss.backward(); opt.step()
    if s in (1, 10, 50, 100, 250, 500, 1000, 1500, 2000, 2500, 3000):
        curve.append([s, round(loss.item(), 4)])
print(f"encoder 64 -> 128 -> 2, decoder 2 -> 128 -> 64 (SiLU), {knobs_ae:,} knobs, torch seed 0; trained on the "
      f"{len(Xtr):,} training digits, full batch, Adam lr 0.001, {AE_STEPS:,} steps, {time.time() - t0:.0f} s")
print("training loss (mean squared error, model units) at step: " + dumps(curve))
with torch.no_grad():
    rec_ae = ink(dec(enc(xte)))
    codes_all = enc(X).numpy()
pca = PCA(2).fit(Xtr)
rec_pca = np.clip(pca.inverse_transform(pca.transform(Xte)), 0, 16)
rmse = lambda a: float(np.sqrt(((a - Xte) ** 2).mean()))
print(f"rebuilding the {len(Xte)} held-out digits from 2 numbers: typical error per pixel (root mean square, ink levels "
      f"0-16): PCA {rmse(rec_pca):.2f}, autoencoder {rmse(rec_ae):.2f}")
print(f"PCA's 2 directions keep {pca.explained_variance_ratio_.sum():.1%} of the variation (fit on the training digits)")
print(f"the reader on the rebuilt digits: PCA {reader.score(rec_pca, yte):.1%} right, autoencoder "
      f"{reader.score(rec_ae, yte):.1%} right (on the originals: {reader.score(Xte, yte):.1%})")
print("examples (held-out digits; original, PCA's rebuild, the autoencoder's rebuild, each 64 ink values):")
for j in range(6):
    print(f"  test digit {j} (a {yte[j]}): original {dumps([int(v) for v in Xte[j]])}")
    print(f"      PCA {dumps(img(rec_pca[j] / 8 - 1))}  error {np.sqrt(((rec_pca[j] - Xte[j]) ** 2).mean()):.2f}")
    print(f"      autoencoder {dumps(img(rec_ae[j] / 8 - 1))}  error {np.sqrt(((rec_ae[j] - Xte[j]) ** 2).mean()):.2f}")
print("the 2 numbers (the code) of all 1,797 digits, as [code 1, code 2, digit] (both training and held-out):")
print("  " + dumps([[round(float(a), 2), round(float(b), 2), int(l)] for (a, b), l in zip(codes_all, LAB)]))
centers = [codes_all[LAB == k].mean(0) for k in range(10)]
print("the average code of each digit 0-9: " + dumps([r(c, 2) for c in centers]))
lo, hi = codes_all.min(0), codes_all.max(0)
print(f"codes span: code 1 from {lo[0]:.2f} to {hi[0]:.2f}, code 2 from {lo[1]:.2f} to {hi[1]:.2f}")

# ---------------------------------------------------------------------------------------------------------
print("\n== 2. walking the code space, and its holes ==")
def medoid(k):
    idx = np.where(LAB == k)[0]
    return idx[np.argmin(((codes_all[idx] - centers[k]) ** 2).sum(1))]
for a, b in ((0, 1), (4, 7)):
    ia, ib = medoid(a), medoid(b)
    ca, cb = codes_all[ia], codes_all[ib]
    print(f"walk from a {a} (image {ia}, code {r(ca, 2)}) to a {b} (image {ib}, code {r(cb, 2)}), 8 evenly spaced codes:")
    for f in np.linspace(0, 1, 8):
        c = (1 - f) * ca + f * cb
        with torch.no_grad():
            d = ink(dec(torch.tensor(c, dtype=torch.float32)[None]))
        _, p = judge(d)
        print(f"  {f:.3f} of the way, code {r(c, 2)}: reader says {said(p[0])} "
              f"{dumps([int(v) for v in np.round(d[0])])}")
gx = np.linspace(lo[0], hi[0], 9)
gy = np.linspace(hi[1], lo[1], 9)
grid = np.array([[x_, y_] for y_ in gy for x_ in gx], dtype=np.float32)
with torch.no_grad():
    gd = ink(dec(torch.tensor(grid)))
_, gp = judge(gd)
print("a 9 x 9 grid of codes over that span (rows top to bottom = code 2 high to low; columns = code 1 low to high), "
      "each decoded; as [code 1, code 2, reader's pick, its probability, 64 ink values]:")
for g, d, p in zip(grid, gd, gp):
    print("  " + dumps([round(float(g[0]), 2), round(float(g[1]), 2), int(p.argmax()), round(float(p.max()), 2),
                        [int(v) for v in np.round(d)]]))
rngh = np.random.default_rng(2)
rand_codes = rngh.uniform(lo, hi, (1000, 2)).astype(np.float32)
with torch.no_grad():
    jr_rand, _ = judge(ink(dec(torch.tensor(rand_codes))))
    jr_real, _ = judge(ink(dec(torch.tensor(codes_all))))
print(f"decode the codes of all 1,797 real digits: reader sure it's a digit {jr_real['sure']:.1%}; not a digit "
      f"{jr_real['not']:.1%}")
print(f"decode 1,000 random codes, uniform over the same span (default_rng(2)): reader sure it's a digit "
      f"{jr_rand['sure']:.1%}; not a digit {jr_rand['not']:.1%}; picks (0-9, not a digit) {jr_rand['picks']}")
far = np.array([hi[0] * 3, hi[1] * 3], dtype=np.float32)
with torch.no_grad():
    fd = ink(dec(torch.tensor(far)[None]))
_, fp = judge(fd)
print(f"one far-away code {r(far, 2)} (3 x the span's top corner): reader says {said(fp[0])} "
      f"{dumps([int(v) for v in np.round(fd[0])])}")

# ---------------------------------------------------------------------------------------------------------
print("\n== 3. a tiny GAN: a generator vs a discriminator ==")
ZD = 16
zfix = torch.randn(1000, ZD, generator=torch.Generator().manual_seed(5))   # the same 1,000 random inputs at every check


def make_gan(seed):
    torch.manual_seed(seed)
    G = torch.nn.Sequential(torch.nn.Linear(ZD, 128), torch.nn.LeakyReLU(0.2), torch.nn.Linear(128, 128),
                            torch.nn.LeakyReLU(0.2), torch.nn.Linear(128, 64), torch.nn.Tanh())
    D = torch.nn.Sequential(torch.nn.Linear(64, 128), torch.nn.LeakyReLU(0.2), torch.nn.Linear(128, 128),
                            torch.nn.LeakyReLU(0.2), torch.nn.Linear(128, 1))
    return G, D


def run_gan(name, seed, rounds, g_per_round, every, snaps_at):
    G, D = make_gan(seed)
    oG = torch.optim.Adam(G.parameters(), lr=1e-3, betas=(0.5, 0.999))
    oD = torch.optim.Adam(D.parameters(), lr=1e-3, betas=(0.5, 0.999))
    bce = torch.nn.BCEWithLogitsLoss()
    print(f"{name}: generator {ZD} random numbers -> 128 -> 128 -> 64 pixels, "
          f"{sum(p.numel() for p in G.parameters()):,} knobs; discriminator 64 -> 128 -> 128 -> 1 (real or fake?), "
          f"{sum(p.numel() for p in D.parameters()):,} knobs; torch seed {seed}; Adam lr 0.001, betas (0.5, 0.999); "
          f"batches of 64; each round: 1 discriminator step, then {g_per_round} generator step(s)")
    rows, t0, dl, gl = [], time.time(), 0.0, 0.0
    def check(rnd):
        with torch.no_grad():
            s = ink(G(zfix))
            dr = torch.sigmoid(D(X)).mean().item()
            df = torch.sigmoid(D(G(zfix))).mean().item()
        j, _ = judge(s)
        return s, j, dr, df
    s, j, dr, df = check(0)
    print(f"  round 0 (untrained): reader sure it's a digit {j['sure']:.1%}, not a digit {j['not']:.1%}; picks (0-9, "
          f"not a digit) {j['picks']}; discriminator's 'real' score: real digits {dr:.2f}, fakes {df:.2f}")
    if 0 in snaps_at:
        print("  samples at round 0 (16 fixed inputs): " + dumps([[int(v) for v in np.round(q)] for q in s[:16]]))
    for rnd in range(1, rounds + 1):
        real = X[torch.randint(len(X), (64,))]
        fake = G(torch.randn(64, ZD))
        lossD = bce(D(real), torch.ones(64, 1)) + bce(D(fake.detach()), torch.zeros(64, 1))
        oD.zero_grad(); lossD.backward(); oD.step()
        for k in range(g_per_round):
            if k:
                fake = G(torch.randn(64, ZD))
            lossG = bce(D(fake), torch.ones(64, 1))           # the generator wins when D calls its fakes real
            oG.zero_grad(); lossG.backward(); oG.step()
        dl += lossD.item(); gl += lossG.item()
        if rnd % every == 0:
            s, j, dr, df = check(rnd)
            top = max(j["picks"][:10])
            rows.append([rnd, round(dl / every, 3), round(gl / every, 3), round(j["sure"], 3), j["picks"]])
            print(f"  round {rnd:,}: losses (mean of the last {every}) discriminator {dl / every:.3f}, generator "
                  f"{gl / every:.3f}; reader: sure it's a digit {j['sure']:.1%}, not a digit {j['not']:.1%}; picks "
                  f"(0-9, not a digit) {j['picks']} (most common digit: {top / 10:.1f}%; digits under 2%: "
                  f"{sum(c < 20 for c in j['picks'][:10])}); D's 'real' score: real {dr:.2f}, fakes {df:.2f}")
            dl = gl = 0.0
            if rnd in snaps_at:
                print(f"  samples at round {rnd:,} (16 fixed inputs): "
                      + dumps([[int(v) for v in np.round(q)] for q in s[:16]]))
    print(f"  {name}: {time.time() - t0:.0f} s")
    return rows, G


gan_rows, G1 = run_gan("run A, balanced", 0, 5000, 1, 250, {0, 250, 500, 1000, 2500, 5000})
with torch.no_grad():
    s = ink(G1(zfix))
_, p = judge(s)
print("run A, the 16 fixed samples at the end, reader's pick (10 = not a digit) and probability: "
      + dumps([[int(q.argmax()), round(float(q.max()), 2)] for q in p[:16]]))
gan_rows_b, _ = run_gan("run B, the generator trained 5 times per discriminator step (the 2014 paper warns against "
                        "this)", 1, 2000, 5, 100, {500, 1000, 1500, 2000})

# ---------------------------------------------------------------------------------------------------------
print("\n== 4. diffusion, forward: add noise until only static is left ==")
T = 1000
beta = torch.linspace(1e-4, 0.02, T)              # as in the hands-on and the DDPM paper (Ho et al. 2020)
keep = torch.cumprod(1 - beta, 0)                 # keep[t - 1] = how much of the picture is left after t steps
print("schedule: T = 1,000 steps, beta (noise added per step) rising linearly from 0.0001 to 0.02")
print("after t steps: x_t = sqrt(keep_t) x picture + sqrt(1 - keep_t) x noise, noise ~ N(0, 1) per pixel; keep_t = "
      "(1 - beta_1)(1 - beta_2)...(1 - beta_t)")
SHOW_T = [0, 1, 10, 50, 100, 200, 250, 300, 400, 500, 600, 700, 750, 800, 900, 1000]
for t in SHOW_T:
    k = 1.0 if t == 0 else float(keep[t - 1])
    b = 0.0 if t == 0 else float(beta[t - 1])
    print(f"  t = {t:>4}: beta {b:.5f}; keep {k:.6f}; picture weight sqrt(keep) {np.sqrt(k):.4f}; noise weight "
          f"sqrt(1 - keep) {np.sqrt(1 - k):.4f}")
photo = load_sample_image("china.jpg").astype(np.float64)        # 427 x 640 x 3, 0-255
p0 = photo / 127.5 - 1
eps_photo = np.random.default_rng(19).standard_normal(p0.shape)   # one draw of noise, mixed in at each strength
print(f"the photo: china.jpg from scikit-learn, {photo.shape[1]} x {photo.shape[0]} pixels x 3 colors = {p0.size:,} "
      f"numbers, scaled to -1 ... +1; noise: np.random.default_rng(19), one N(0, 1) value per number")
for t in (0, 50, 100, 250, 500, 750, 1000):
    k = 1.0 if t == 0 else float(keep[t - 1])
    xt = np.sqrt(k) * p0 + np.sqrt(1 - k) * eps_photo
    out = np.clip(np.round((xt + 1) * 127.5), 0, 255).astype(np.uint8)
    name = f"china_t{t:04d}.png"
    Image.fromarray(out).save(HERE / name)
    corr = np.corrcoef(xt.ravel(), p0.ravel())[0, 1]
    print(f"  t = {t:>4}: saved {name}; correlation with the clean photo {corr:.4f}; values clipped to show: "
          f"{(np.abs(xt) > 1).mean():.1%}")
d3 = 3                                                            # image 3: the first 3 in the data
eps_d = torch.randn(64, generator=torch.Generator().manual_seed(3))
print(f"a real 3 (image {d3}) noised the same way (noise: torch.Generator seed 3), shown as ink:")
for t in (0, 50, 100, 250, 500, 750, 1000):
    k = 1.0 if t == 0 else keep[t - 1]
    xt = (k ** 0.5) * X[d3] + ((1 - k) ** 0.5) * eps_d
    print(f"  t = {t:>4}: {dumps(img(xt))}")
pix = int(np.argmax(INK[d3]))
k500 = float(keep[499])
xv = np.sqrt(k500) * float(X[d3, pix]) + np.sqrt(1 - k500) * float(eps_d[pix])
print(f"one pixel, worked: pixel {pix} (row {pix // 8}, column {pix % 8}) of the 3 has ink {INK[d3, pix]:.0f}, x = "
      f"{float(X[d3, pix]):.2f}; its noise value {float(eps_d[pix]):.4f}; at t = 500: {np.sqrt(k500):.4f} x "
      f"{float(X[d3, pix]):.2f} + {np.sqrt(1 - k500):.4f} x {float(eps_d[pix]):.4f} = {xv:.4f}")

# ---------------------------------------------------------------------------------------------------------
print("\n== 5. diffusion, training: guess the noise (the hands-on, repeated step for step) ==")


def inputs(x, t, label):                          # identical to the hands-on
    waves = t[:, None] / T * torch.arange(1, 9) * 3.14
    return torch.cat([x, waves.sin(), waves.cos(), torch.nn.functional.one_hot(label, 11)], 1)


torch.manual_seed(0)
net = torch.nn.Sequential(torch.nn.Linear(91, 256), torch.nn.SiLU(), torch.nn.Linear(256, 256), torch.nn.SiLU(),
                          torch.nn.Linear(256, 64))
net0 = copy.deepcopy(net)                         # the untrained network, for comparison (copying draws no random numbers)
knobs = sum(p.numel() for p in net.parameters())
print(f"network: 64 pixels + 16 step waves + 11 label slots = 91 inputs -> 256 -> 256 -> 64 (its noise guess), SiLU; "
      f"{knobs:,} knobs; torch seed 0, one thread; Adam lr 0.001; batches of 256; 20,000 steps; the label hidden 10% "
      f"of the time")
print(f"noisy digits it practises on: 20,000 steps x 256 = {20_000 * 256:,}, so each of the 1,797 digits about "
      f"{20_000 * 256 / 1797:,.0f} times, each time with fresh noise at a random step")
opt = torch.optim.Adam(net.parameters(), lr=1e-3)
printed, curve, run = [], [], 0.0
t0 = time.time()
for step in range(1, 20_001):
    i, t, noise = torch.randint(1797, (256,)), torch.randint(T, (256,)), torch.randn(256, 64)
    label = torch.where(torch.rand(256).lt(0.1), 10, Y[i])
    noisy = keep[t, None].sqrt() * X[i] + (1 - keep[t, None]).sqrt() * noise
    loss = ((net(inputs(noisy, t, label)) - noise) ** 2).mean()
    opt.zero_grad(); loss.backward(); opt.step()
    run += loss.item()
    if step % 4000 == 0:
        printed.append(f"step {step:,}: loss {loss.item():.3f}")
    if step % 500 == 0:
        curve.append(round(run / 500, 4))
        run = 0.0
train_s = time.time() - t0
print(f"trained in {train_s:.0f} s on our laptop (other jobs were running; the hands-on printed its own time)")
print("the hands-on's printed lines, repeated: " + dumps(printed))
hands = (HERE / "output_diffusion.txt").read_text().splitlines()
print(f"check: they match output_diffusion.txt's first 5 lines: {printed == hands[:5]}")
print("loss curve, mean of each 500 steps (steps 1-500, 501-1,000, ..., 19,501-20,000): " + dumps(curve))
print("loss = mean squared error between the true noise and the guess; guessing 0 every time scores 1.0")
gk = torch.Generator().manual_seed(5)
eps5 = torch.randn(64, generator=gk)
for t in (100, 500, 900):
    tt = torch.tensor([t - 1])
    xt = keep[t - 1].sqrt() * X[d3] + (1 - keep[t - 1]).sqrt() * eps5
    with torch.no_grad():
        g_trained = net(inputs(xt[None], tt, torch.tensor([3])))[0]
        g_untrained = net0(inputs(xt[None], tt, torch.tensor([3])))[0]
    x0hat = (xt - (1 - keep[t - 1]).sqrt() * g_trained) / keep[t - 1].sqrt()
    print(f"worked example: the 3 (image {d3}) at t = {t} (noise: Generator seed 5), label 3: loss of the untrained "
          f"network {((g_untrained - eps5) ** 2).mean():.4f}, trained {((g_trained - eps5) ** 2).mean():.4f}")
    print(f"  noisy picture {dumps(img(xt))}")
    print(f"  true noise (2 decimals) {dumps(r(eps5, 2))}")
    print(f"  trained guess (2 decimals) {dumps(r(g_trained, 2))}")
    print(f"  its implied clean picture: (noisy - {float((1 - keep[t - 1]).sqrt()):.4f} x guess) / "
          f"{float(keep[t - 1].sqrt()):.4f} = {dumps(img(x0hat))}")
gl = torch.Generator().manual_seed(6)
by_t = []
for t in (1, 10, 50, 100, 250, 500, 750, 1000):
    nz = torch.randn(1797, 64, generator=gl)
    xt = keep[t - 1].sqrt() * X + (1 - keep[t - 1]).sqrt() * nz
    with torch.no_grad():
        g = net(inputs(xt, torch.full((1797,), t - 1), Y))
    by_t.append([t, round(((g - nz) ** 2).mean().item(), 4)])
print("loss by noise level, all 1,797 digits with their labels (noise: Generator seed 6), [t, loss]: " + dumps(by_t))

# ---------------------------------------------------------------------------------------------------------
print("\n== 6. diffusion, sampling: from static to a digit (the hands-on, repeated step for step) ==")
SNAP = [1000, 900, 800, 700, 600, 500, 400, 300, 200, 100, 50, 0]       # noise steps left


def ddpm(n, labels, scale=None, gen=None, snaps=False):
    """DDPM sampling (Algorithm 2 of Ho et al. 2020), as in the hands-on. scale None: the label as given;
    otherwise classifier-free guidance: guess = none + scale x (with label - none). gen None uses torch's global RNG."""
    draw = (lambda: torch.randn(n, 64)) if gen is None else (lambda: torch.randn(n, 64, generator=gen))
    x = draw()
    lab = torch.as_tensor(labels).expand(n) if torch.as_tensor(labels).dim() == 0 else torch.as_tensor(labels)
    none = torch.full((n,), 10)
    xs, x0s = {1000: x.clone()}, {}
    for t in range(T - 1, -1, -1):
        tt = torch.full((n,), t)
        with torch.no_grad():
            if scale is None:
                guess = net(inputs(x, tt, lab))
            else:
                both = net(inputs(torch.cat([x, x]), torch.cat([tt, tt]), torch.cat([lab, none])))
                guess = both[n:] + scale * (both[:n] - both[n:])
        if snaps and (t + 1) in SNAP:
            x0s[t + 1] = (x - (1 - keep[t]).sqrt() * guess) / keep[t].sqrt()
        x = (x - beta[t] / (1 - keep[t]).sqrt() * guess) / (1 - beta[t]).sqrt()
        if t:
            x += beta[t].sqrt() * draw()
        if snaps and t in SNAP:
            xs[t] = x.clone()
    x0s[0] = x.clone()
    return x, xs, x0s


t0 = time.time()
xh, xs, x0s = ddpm(10, torch.arange(10), snaps=True)     # continues torch's global RNG, exactly like the hands-on
samp_s = time.time() - t0
txt = ["asked for a 3, noise steps left:", "  " + "  ".join(str(n).ljust(8) for n in range(1000, -1, -200))]
txt += ["  " + "  ".join(rw) for rw in zip(*[ascii_rows(xs[n][3]) for n in range(1000, -1, -200)])]
txt += ["asked for 0 to 9:"] + ["  " + "  ".join(rw) for rw in zip(*[ascii_rows(q) for q in xh])]
print(f"check: the text pictures match output_diffusion.txt: {txt == hands[6:]}")
print(f"1,000 steps for 10 pictures took {samp_s:.1f} s")
jh, ph = judge(ink(xh), np.arange(10))
print("the hands-on's 10 digits, reader's pick (10 = not a digit) and probability (asked for 0-9): "
      + dumps([[int(q.argmax()), round(float(q.max()), 2)] for q in ph]))
print("snapshots at noise steps left " + dumps(SNAP) + "; 'picture' is x at that point, 'guess' is the network's guess "
      "of the finished picture from there (picture - sqrt(1 - keep) x noise guess) / sqrt(keep)")
for k in range(10):
    print(f"  asked for a {k}:")
    print("    picture " + dumps([img(xs[n][k]) for n in SNAP]))
    print("    guess   " + dumps([img(x0s[n][k]) for n in SNAP]))
print("same question, different seeds: 'a 3' from torch.Generator seeds 1-4 (its own static and its own fresh noise):")
for sd in (1, 2, 3, 4):
    xa, xsa, x0a = ddpm(1, 3, gen=torch.Generator().manual_seed(sd), snaps=True)
    if sd == 1:
        first = xa
    _, pa = judge(ink(xa), 3)
    print(f"  seed {sd}: reader says {said(pa[0])}")
    print("    picture " + dumps([img(xsa[n][0]) for n in SNAP]))
    print("    guess   " + dumps([img(x0a[n][0]) for n in SNAP]))
xb, _, _ = ddpm(1, 3, gen=torch.Generator().manual_seed(1))
print(f"check: seed 1 again gives exactly the same picture: {torch.equal(xb, first)}")

# ---------------------------------------------------------------------------------------------------------
print("\n== 7. how good is it? the reader's verdict ==")
want = torch.arange(10).repeat_interleave(100)          # 100 of each digit
t0 = time.time()
x1, _, _ = ddpm(1000, want, gen=torch.Generator().manual_seed(7))
t1000 = time.time() - t0
j1, p1 = judge(ink(x1), want.numpy())
print(f"asked for each digit 0-9, 100 times each, label as given (Generator seed 7; {t1000:.0f} s for 1,000 pictures): "
      f"read as the asked digit {j1['is_asked']:.1%}; sure and right {j1['sure_asked']:.1%}; sure {j1['sure']:.1%}")
print("  per digit 0-9, read as asked: " + dumps([round(float((p1[want.numpy() == k].argmax(1) == k).mean()), 2)
                                                 for k in range(10)]))
print("  per digit 0-9, sure and right: " + dumps([round(float((p1[want.numpy() == k][:, k] >= 0.9).mean()), 2)
                                                  for k in range(10)]))
x3g, _, _ = ddpm(1000, want, scale=3, gen=torch.Generator().manual_seed(7))
j3g, p3g = judge(ink(x3g), want.numpy())
print(f"the same, with guidance scale 3: read as asked {j3g['is_asked']:.1%}; sure and right {j3g['sure_asked']:.1%}")
print("  per digit 0-9, sure and right: " + dumps([round(float((p3g[want.numpy() == k][:, k] >= 0.9).mean()), 2)
                                                  for k in range(10)]))
xu, _, _ = ddpm(1000, 10, gen=torch.Generator().manual_seed(8))
ju, pu = judge(ink(xu))
print(f"no label at all (the 'none' slot, Generator seed 8), 1,000 pictures: reader sure it's a digit {ju['sure']:.1%}; "
      f"not a digit {ju['not']:.1%}; its picks (0-9, not a digit) {ju['picks']}")
print(f"for comparison: real held-out digits sure {jr['sure']:.1%}, not a digit {jr['not']:.1%}; random static sure "
      f"{js['sure']:.1%}, not a digit {js['not']:.1%}")
print("a wall of samples, the first 10 of each digit (label as given), as [asked, reader's pick (10 = not a digit), "
      "probability, 64 ink values]:")
for k in range(10):
    for q in range(10):
        n = k * 100 + q
        print("  " + dumps([k, int(p1[n].argmax()), round(float(p1[n].max()), 2), img(x1[n])]))
print("the first 20 label-free samples, as [reader's pick (10 = not a digit), probability, 64 ink values]:")
for n in range(20):
    print("  " + dumps([int(pu[n].argmax()), round(float(pu[n].max()), 2), img(xu[n])]))


def dist(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    d2 = (a ** 2).sum(1)[:, None] + (b ** 2).sum(1)[None, :] - 2 * a @ b.T
    return np.sqrt(np.clip(d2, 0, None))


def nn_dist(a_ink, exclude_self=False):
    d = dist(a_ink, INK)
    if exclude_self:
        np.fill_diagonal(d, np.inf)
    return d.min(1), d.argmin(1)


real_nn, _ = nn_dist(INK.astype(float), exclude_self=True)
samp_nn, samp_idx = nn_dist(ink(x1))
print(f"copying check (distance in ink levels over 64 pixels): each real digit's nearest OTHER real digit: median "
      f"{np.median(real_nn):.1f}, 5th percentile {np.percentile(real_nn, 5):.1f}, smallest {real_nn.min():.1f}; each of "
      f"our 1,000 samples' nearest training digit: median {np.median(samp_nn):.1f}, 5th percentile "
      f"{np.percentile(samp_nn, 5):.1f}, smallest {samp_nn.min():.1f}")
print(f"  samples closer to a training digit than the closest 1% of real pairs ({np.percentile(real_nn, 1):.1f}): "
      f"{int((samp_nn < np.percentile(real_nn, 1)).sum())} of 1,000")
n_close = int(np.argmin(samp_nn))
print(f"  the closest sample (number {n_close}, asked {int(want[n_close])}) and its nearest training digit "
      f"(image {samp_idx[n_close]}): {dumps(img(x1[n_close]))} vs {dumps([int(v) for v in INK[samp_idx[n_close]]])}")

# ---------------------------------------------------------------------------------------------------------
print("\n== 8. classifier-free guidance: 'a 3' at four guidance scales ==")
print("guided guess = guess with no label + scale x (guess with the label - guess with no label); scale 0 ignores the "
      "label, 1 is the plain label, above 1 pushes past it (Ho & Salimans write w = scale - 1)")
real3 = INK[LAB == 3].astype(float)


def variety(a_ink):
    pd = dist(a_ink, a_ink)
    return float(a_ink.std(0).mean()), float(pd[np.triu_indices(len(a_ink), 1)].mean())


v_real = variety(real3)
sat_real = float(((real3 <= 0) | (real3 >= 16)).mean())
print(f"real 3s ({len(real3)} in the data): pixel spread (std, ink levels, averaged over pixels) {v_real[0]:.2f}; "
      f"average distance between two of them {v_real[1]:.1f}; pixels at full ink or blank {sat_real:.1%}")
for sc in (0, 1, 3, 7):
    xg, _, _ = ddpm(100, 3, scale=sc, gen=torch.Generator().manual_seed(9))     # same static, same fresh noise
    a = ink(xg)
    jg3, pg = judge(a, 3)
    v = variety(a)
    _, nni = nn_dist(a)
    sat = float(((a <= 0) | (a >= 16)).mean())
    print(f"  scale {sc}: read as a 3 {jg3['is_asked']:.0%}; sure it's a 3 {jg3['sure_asked']:.0%}; not a digit "
          f"{jg3['not']:.0%}; picks (0-9, not a digit) {jg3['picks']}; pixel spread {v[0]:.2f}; average distance {v[1]:.1f}; distinct nearest training digits "
          f"{len(set(nni.tolist()))} of 100; pixels at full ink or blank {sat:.1%}")
    print("    first 8: " + dumps([img(q) for q in xg[:8]]))
    print("    reader on those 8 (10 = not a digit): " + dumps([[int(q.argmax()), round(float(q.max()), 2)] for q in pg[:8]]))

# ---------------------------------------------------------------------------------------------------------
print("\n== 9. fewer steps: the same network with a DDIM sampler (Song et al. 2020) ==")


def ddim(n, labels, steps, gen):
    x = torch.randn(n, 64, generator=gen)
    lab = torch.as_tensor(labels)
    ts = torch.linspace(T - 1, 0, steps).round().long().tolist()
    traj = [x.clone()]
    for a, t in enumerate(ts):
        with torch.no_grad():
            guess = net(inputs(x, torch.full((n,), t), lab))
        x0 = (x - (1 - keep[t]).sqrt() * guess) / keep[t].sqrt()
        kp = keep[ts[a + 1]] if a + 1 < len(ts) else torch.tensor(1.0)
        x = kp.sqrt() * x0 + (1 - kp).sqrt() * guess          # no fresh noise: deterministic
        traj.append(x.clone())
    return x, traj


want5 = torch.arange(10).repeat_interleave(50)
for steps in (1000, 250, 100, 50, 20, 10, 5):
    t0 = time.time()
    xd, traj = ddim(500, want5, steps, torch.Generator().manual_seed(11))
    secs = time.time() - t0
    jd, _ = judge(ink(xd), want5.numpy())
    print(f"  {steps:>4} steps: {secs:.1f} s for 500 pictures; read as asked {jd['is_asked']:.1%}; sure and right "
          f"{jd['sure_asked']:.1%}")
    if steps == 10:
        print("    a 3 (picture 150): its static, then after each of its 10 steps: " + dumps([img(q[150]) for q in traj]))
t0 = time.time()
xp, _, _ = ddpm(500, want5, gen=torch.Generator().manual_seed(11))
jp, _ = judge(ink(xp), want5.numpy())
print(f"  the hands-on's DDPM sampler, 1,000 steps with fresh noise: {time.time() - t0:.1f} s; read as asked "
      f"{jp['is_asked']:.1%}; sure and right {jp['sure_asked']:.1%}")

# ---------------------------------------------------------------------------------------------------------
print("\n== 10. scale: our tiny model vs published systems ==")
print(f"our network: {knobs:,} knobs; 64 numbers per picture; 1,000 steps; with guidance, 2 network passes per step = "
      f"2,000 passes per picture")
print(f"Stable Diffusion v1 (published, CompVis model card): 512 x 512 x 3 = {512 * 512 * 3:,} numbers per image; its "
      f"autoencoder (factor 8, 4 channels) makes a latent of 64 x 64 x 4 = {64 * 64 * 4:,} numbers; "
      f"{512 * 512 * 3 / (64 * 64 * 4):.0f} x fewer")
print(f"its U-Net: 860M knobs (published, diffusers docs): {860e6 / knobs:,.0f} x ours; default 50 steps x 2 passes "
      f"(guidance scale 7.5) = 100 network passes per image")
print(f"DDPM paper (Ho et al. 2020): T = 1,000; CIFAR-10 model 35.7M knobs ({35.7e6 / knobs:,.0f} x ours); 256 images "
      f"of 32 x 32 sampled in 17 s on a TPU v3-8")
# ---------------------------------------------------------------------------------------------------------
print("\n== 11. a toy invisible watermark of our own (not SynthID), and how easily it washes out ==")
key = np.random.default_rng(42).choice([-1.0, 1.0], size=photo.shape[:2])     # the secret pattern: +1 or -1 per pixel


def box3(g):
    pad = np.pad(g, 1, mode="edge")
    return sum(pad[i:i + g.shape[0], j:j + g.shape[1]] for i in range(3) for j in range(3)) / 9


def detect(im):
    """Detector score: how strongly the image's fine detail lines up with the secret pattern, in standard deviations
    (an unmarked image scores about -3 to 3 by chance)."""
    g = np.asarray(im, dtype=float).mean(2)
    hp = g - box3(g)
    return float((hp * key).sum() / (hp.std() * np.sqrt(hp.size)))


def jpeg(im, q):
    buf = io.BytesIO()
    Image.fromarray(np.uint8(np.round(im))).save(buf, format="JPEG", quality=q)
    return np.asarray(Image.open(io.BytesIO(buf.getvalue())), dtype=float)


marked = np.clip(photo + 2 * key[:, :, None], 0, 255)                          # every color value moved by 2 of 255
half = np.asarray(Image.fromarray(np.uint8(marked)).resize((320, 214)).resize((640, 427)), dtype=float)
blur = np.stack([box3(marked[:, :, c]) for c in range(3)], 2)
noisy = np.clip(marked + np.random.default_rng(43).normal(0, 3, marked.shape), 0, 255)
print(f"watermark: a secret pattern of +1 / -1 per pixel (default_rng(42)), times 2 levels of 255, added to every color "
      f"value of china.jpg; average change {np.abs(marked - photo).mean():.2f} levels, largest "
      f"{np.abs(marked - photo).max():.0f}")
print("detector: the image's fine detail (each pixel minus its 3 x 3 average) lined up with the secret pattern")
for name, im in (("the clean photo, no watermark", photo), ("watermarked", marked),
                 ("watermarked, saved as JPEG quality 95", jpeg(marked, 95)),
                 ("watermarked, saved as JPEG quality 75", jpeg(marked, 75)),
                 ("watermarked, blurred (3 x 3 average)", blur),
                 ("watermarked, shrunk to half size and back", half),
                 ("watermarked, plus random noise of 3 levels (default_rng(43))", noisy)):
    print(f"  {name}: detector score {detect(im):.1f}")

print(f"\nrun time: {time.time() - T_START:.0f} s")
