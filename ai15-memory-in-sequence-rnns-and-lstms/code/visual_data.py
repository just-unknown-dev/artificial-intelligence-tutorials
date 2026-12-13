# AI15 visual data: the real numbers behind the episode's pictures.
# Data (nothing is downloaded):
#   - corpus.txt, built by make_corpus.py: the spoken narration of this channel's AI episodes 1-13 (the owner's own text),
#     133,415 characters. The hands-on model never trains on its last 13,000 characters ("unseen text").
#   - GPT-2's tokenizer, from the local Hugging Face cache (HF_HUB_OFFLINE=1), only to count tokens for comparison (§0).
#   - Made-up sequences from stated rules, always labeled: the "remember the first symbol" task (§7-§8) and the
#     digit-copying task (§9). Section 1's tiny cell uses made-up word vectors and random weights, rounded to one decimal.
# Section 2 repeats the hands-on run (char_lstm.py) step for step, with the same seed and thread count, and checks its four
# printed lines against output_char_lstm.txt. Seeds are fixed everywhere (torch.manual_seed and torch.Generator seeds below);
# PyTorch runs on 8 CPU threads, like the hands-on. On this machine, reruns match.
# Run:  python visual_data.py > visual_data.txt      (needs: pip install torch transformers; about 40 minutes on our laptop, which was busy with other jobs)

import json
import math
import os
import sys
import time

os.environ["HF_HOME"] = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".cache", "hf"))
os.environ["HF_HUB_OFFLINE"] = "1"

import torch
from torch import nn
from torch.nn import functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
T_START = time.time()
sys.stdout.reconfigure(encoding="utf-8")              # the file is UTF-8 on every system
torch.set_num_threads(8)


def dumps(obj):
    return json.dumps(obj, separators=(", ", ": "))


def r(x, nd=4):
    """Round a number, list or tensor for printing (and turn -0.0 into 0.0)."""
    if isinstance(x, torch.Tensor):
        x = x.tolist()
    if isinstance(x, (list, tuple)):
        return [r(v, nd) for v in x]
    return round(float(x), nd) + 0.0


def section(n, title):
    print(f"\n== {n}. {title} ==")


# ---------------------------------------------------------------- the corpus, exactly as the hands-on reads it
text = open(os.path.join(HERE, "corpus.txt"), encoding="utf-8").read()
chars = sorted(set(text))
V = len(chars)
data = torch.tensor([chars.index(c) for c in text])
train, unseen = data[:-13_000], data[-13_000:]


def ids(s):
    return [chars.index(c) for c in s]


def show(s):
    return s.replace("\n", "\\n")


# ---------------------------------------------------------------- §0
section(0, "the corpus and the vocabulary")
print(f"torch {torch.__version__}; threads {torch.get_num_threads()}")
print(f"corpus.txt: the narration of AI01-AI13; {len(text):,} characters, {len(text.split()):,} words, "
      f"{text.count(chr(10)):,} paragraphs (one per line)")
print(f"vocabulary: {V} distinct characters (sorted, as the hands-on numbers them): {dumps(''.join(chars))}")
print(f"  space = id {chars.index(' ')}, newline = id {chars.index(chr(10))}, 'a' = id {chars.index('a')}, 'z' = id {chars.index('z')}")
print(f"split: trains on the first {len(train):,} characters; never trains on the last {len(unseen):,} "
      f"({len(unseen) / len(text):.1%} of the text), the 'unseen text'")
print(f"  the unseen text starts: {dumps(show(text[-13_000:][:160]))}")
for phrase in ("Just Known", "known"):
    print(f"  {phrase!r} as character ids: {dumps(ids(phrase))}")
from transformers import AutoTokenizer  # noqa: E402  (after HF_HUB_OFFLINE is set)

tok = AutoTokenizer.from_pretrained("gpt2")
n_tok = len(tok(text)["input_ids"])
print(f"for comparison (AI14's tokens): GPT-2's tokenizer turns the same text into {n_tok:,} tokens, "
      f"{len(text) / n_tok:.2f} characters per token; so a character model takes {len(text) / n_tok:.1f} x as many steps")
sent = "This is Just Known."
print(f"  {sent!r}: {len(sent)} characters = {len(sent)} steps for a character model; GPT-2 tokens: "
      f"{dumps([tok.decode([t]) for t in tok(sent)['input_ids']])} = {len(tok(sent)['input_ids'])} steps")

# ---------------------------------------------------------------- §1
section(1, "one RNN cell by hand: order changes the memory (made-up word vectors, random weights rounded to 1 decimal)")
g = torch.Generator().manual_seed(0)
words = {w: (torch.randn(2, generator=g) * 0.8).round(decimals=1) for w in ("dog", "bites", "man")}
Wx = (torch.randn(3, 2, generator=g) * 0.8).round(decimals=1)        # input -> memory
Wh = (torch.randn(3, 3, generator=g) * 0.5).round(decimals=1)        # old memory -> new memory
b = (torch.randn(3, generator=g) * 0.3).round(decimals=1)
print("the cell: new memory h = tanh(Wx . x + Wh . h_old + b); memory size 3, word vectors of 2 numbers; h starts at 0")
print(f"word vectors (made up): {dumps({w: r(v, 1) for w, v in words.items()})}")
print(f"Wx (3 x 2): {dumps(r(Wx, 1))}")
print(f"Wh (3 x 3): {dumps(r(Wh, 1))}")
print(f"b: {dumps(r(b, 1))}")
finals = {}
for order in (["dog", "bites", "man"], ["man", "bites", "dog"]):
    h = torch.zeros(3)
    steps = []
    for w in order:
        pre = Wx @ words[w] + Wh @ h + b
        h = torch.tanh(pre)
        steps.append({"word": w, "sum": r(pre), "h": r(h)})
    finals[" ".join(order)] = h
    print(f"reading {dumps(' '.join(order))}: {dumps(steps)}")
    mean = torch.stack([words[w] for w in order]).mean(0)
    print(f"  average of the word vectors (a bag of words, no order): {dumps(r(mean))}")
x0 = words["dog"]
row = [f"{Wx[0, j].item():.1f} x {x0[j].item():.1f}" for j in range(2)]
print(f"worked: first step, first memory number: tanh({' + '.join(row)} + (Wh . 0 = 0) + {b[0].item():.1f}) = "
      f"tanh({(Wx[0] @ x0 + b[0]).item():.2f}) = {torch.tanh(Wx[0] @ x0 + b[0]).item():.4f}")
d = (finals["dog bites man"] - finals["man bites dog"]).abs().max().item()
print(f"final memories differ by up to {d:.4f}; the bag-of-words averages are identical")


# ---------------------------------------------------------------- the hands-on model (identical to char_lstm.py)
class CharLSTM(nn.Module):
    def __init__(self, vocab, hidden=128, kind="LSTM"):
        super().__init__()
        self.embed = nn.Embedding(vocab, 32)
        self.lstm = {"LSTM": nn.LSTM, "GRU": nn.GRU, "RNN": nn.RNN}[kind](32, hidden, batch_first=True)
        self.head = nn.Linear(hidden, vocab)

    def forward(self, x, state=None):
        out, state = self.lstm(self.embed(x), state)
        return self.head(out), state


def write(model, text_="This is", n=120):
    dice = torch.Generator().manual_seed(1)
    x, state = torch.tensor([ids(text_)]), None
    with torch.no_grad():
        for _ in range(n):
            scores, state = model(x, state)
            pick = torch.multinomial(scores[0, -1].softmax(-1), 1, generator=dice).item()
            text_, x = text_ + chars[pick], torch.tensor([[pick]])
    return text_


def unseen_loss(model):
    with torch.no_grad():
        return F.cross_entropy(model(unseen[None, :-1])[0][0], unseen[1:]).item()


def train_char_model(kind, sample_at=(), every=100, printed=(0, 200, 1000, 1500)):
    """The hands-on loop, step for step (torch.manual_seed(0) before building the model, global RNG for the batches)."""
    torch.manual_seed(0)
    model = CharLSTM(V, kind=kind)
    opt = torch.optim.Adam(model.parameters(), lr=0.003)
    curve, train_curve, samples, lines, run = [], [], {}, [], 0.0
    t0 = time.time()
    for step in range(1501):
        if step % every == 0:
            curve.append((step, r(unseen_loss(model))))
            if step:
                train_curve.append((step, r(run / every)))
                run = 0.0
        if step in sample_at:
            samples[step] = write(model)
        if step in printed:
            loss = unseen_loss(model)
            lines.append(f"step {step:,} | loss on unseen text {loss:.2f} | {write(model)!r}")
        starts = torch.randint(len(train) - 101, (64,))
        batch = torch.stack([train[s:s + 101] for s in starts])
        scores, _ = model(batch[:, :-1])
        loss = F.cross_entropy(scores.transpose(1, 2), batch[:, 1:])
        opt.zero_grad()
        loss.backward()
        opt.step()
        run += loss.item()
    return model, curve, train_curve, samples, lines, time.time() - t0


def n_params(m):
    return sum(p.numel() for p in m.parameters())


# ---------------------------------------------------------------- §2
section(2, "the hands-on run, step for step (char_lstm.py: LSTM, 128 memory numbers, Adam 0.003, 64 snippets of 101 characters per step, 1,500 steps)")
SAMPLE_AT = (0, 50, 100, 200, 500, 1000, 1500)
lstm, curve, train_curve, samples, lines, secs = train_char_model("LSTM", SAMPLE_AT)
print(f"weights and biases: {n_params(lstm):,} (embedding {n_params(lstm.embed):,}, LSTM {n_params(lstm.lstm):,}, "
      f"output layer {n_params(lstm.head):,}); training took {secs:.0f} s on our laptop's CPU (timed on our machine)")
print("the four printed lines, as in output_char_lstm.txt:")
for line in lines:
    print("  " + line)
saved = open(os.path.join(HERE, "output_char_lstm.txt"), encoding="utf-8").read().splitlines()
print(f"match with output_char_lstm.txt: {saved == lines}")
print(f"loss on unseen text, every 100 steps: {dumps(curve)}")
print(f"training loss, average of each block of 100 steps (step, average of the 100 steps before it): {dumps(train_curve)}")
print(f"a random guess among {V} characters scores ln({V}) = {math.log(V):.4f}")
for step, loss in (curve[0], curve[2], curve[10], curve[-1]):
    print(f"  step {step:,}: loss {loss:.4f} = as unsure as a fair pick among e^{loss:.4f} = {math.exp(loss):.2f} characters")
print("samples (prompt 'This is', 120 characters, the same dice (seed 1) at every checkpoint):")
for step in SAMPLE_AT:
    print(f"  step {step:,}: {dumps(samples[step])}")

# ---------------------------------------------------------------- §3
section(3, "the memory, unrolled: the trained LSTM reads 'This is Just Known.' one character at a time")
lstm.eval()
probe = "This is Just Known."
with torch.no_grad():
    x = torch.tensor([ids(probe)])
    out, (h_n, c_n) = lstm.lstm(lstm.embed(x))
    probs = lstm.head(out)[0].softmax(-1)
    cells = []
    state = None
    for i in range(len(probe)):
        _, state = lstm.lstm(lstm.embed(x[:, i:i + 1]), state)
        cells.append(state[1][0, 0])
print("after each character: the first 6 of its 128 memory numbers (h, the hidden state), the first 6 cell-state numbers (c),"
      " and its top 3 guesses for the next character")
for i, ch in enumerate(probe):
    top = probs[i].topk(3)
    guesses = [[show(chars[j]), r(p, 3)] for p, j in zip(top.values.tolist(), top.indices.tolist())]
    nxt = probe[i + 1] if i + 1 < len(probe) else None
    p_next = r(probs[i][chars.index(nxt)], 3) if nxt else None
    print(f"  {i + 1:2d} {dumps(ch)}: h {dumps(r(out[0, i, :6], 3))} c {dumps(r(cells[i][:6], 3))} "
          f"guesses {dumps(guesses)} actual next {dumps(nxt)} p {p_next}")
print(f"the same weights at every step: the LSTM's {n_params(lstm.lstm):,} weights are reused {len(probe)} times")

# ---------------------------------------------------------------- §4
section(4, "surprise per character on the unseen text (Elman 1990 saw error peak at the start of each word)")
with torch.no_grad():
    per_char = F.cross_entropy(lstm(unseen[None, :-1])[0][0], unseen[1:], reduction="none")
u_text = text[-13_000:]
start, inside, after_punct = [], [], []
for i in range(1, len(u_text)):
    prev, cur, loss = u_text[i - 1], u_text[i], per_char[i - 1].item()
    if not cur.isalpha():
        continue
    (start if prev == " " else inside if prev.isalpha() else after_punct).append(loss)
print(f"average surprise (loss) on a word's first letter: {sum(start) / len(start):.3f} ({len(start):,} letters); "
      f"on its other letters: {sum(inside) / len(inside):.3f} ({len(inside):,} letters)")
s0 = u_text.index("Here's a real update")
s1 = u_text.index(".", s0) + 1
print(f"one sentence from the unseen text: {dumps(u_text[s0:s1])}")
print(f"  surprise per character (predicting each one from everything before it): "
      f"{dumps([[u_text[i], r(per_char[i - 1], 2)] for i in range(s0, s1)])}")

# ---------------------------------------------------------------- §5
section(5, "the same run with a plain RNN (only the line nn.LSTM changes to nn.RNN)")
others = {}
for kind in ("RNN",):
    m, c, tc, smp, _, secs = train_char_model(kind, sample_at=(1500,), printed=())
    others[kind] = m
    print(f"{kind}: {n_params(m.lstm):,} weights in the recurrent layer ({n_params(m):,} in all); {secs:.0f} s (timed on our machine)")
    print(f"  loss on unseen text, every 100 steps: {dumps(c)}")
    print(f"  step 1,500 sample: {dumps(smp[1500])}")
print(f"LSTM (from §2): {n_params(lstm.lstm):,} weights in the recurrent layer; loss on unseen text at step 1,500: {curve[-1][1]}")
print("sets of weights per step: plain RNN 1, GRU 3 (reset, update, candidate), LSTM 4 (input, forget, cell candidate, output)")
for kind in ("RNN", "GRU", "LSTM"):
    torch.manual_seed(0)
    print(f"  a {kind} layer with 32 inputs and 128 memory numbers: {n_params(CharLSTM(V, kind=kind).lstm):,} weights")


# ---------------------------------------------------------------- §6
def grad_by_distance(model, n_snip=64, length=100):
    """Size of the gradient reaching the input k steps back, from the loss on the last prediction only."""
    g = torch.Generator().manual_seed(7)
    starts = torch.randint(len(unseen) - length - 1, (n_snip,), generator=g)
    batch = torch.stack([unseen[s:s + length + 1] for s in starts])
    emb = model.embed(batch[:, :-1]).detach().requires_grad_(True)
    out, _ = model.lstm(emb)
    loss = F.cross_entropy(model.head(out[:, -1]), batch[:, -1])
    loss.backward()
    norms = emb.grad.norm(dim=2).mean(0)                     # average over snippets, per position
    return norms.flip(0)                                     # k = 0 is the last character read


section(6, "vanishing gradients through time, measured: the gradient reaching the character k steps back")
print("setup: 64 snippets of 100 characters from the unseen text; loss on the 101st character only; the size (norm) of the "
      "gradient on each input character's 32 numbers, averaged over the snippets; k = 0 is the character just read")
K_SHOW = [0, 1, 2, 5, 10, 20, 30, 40, 50, 75, 99]
torch.manual_seed(0)
fresh = {"RNN": CharLSTM(V, kind="RNN"), "LSTM": CharLSTM(V, kind="LSTM")}
grads = {}
for name, model in (("RNN, untrained", fresh["RNN"]), ("LSTM, untrained", fresh["LSTM"]),
                    ("RNN, trained (§5)", others["RNN"]), ("LSTM, trained (§2)", lstm)):
    gk = grad_by_distance(model)
    grads[name] = gk
    rel = gk / gk[0]
    print(f"{name}: relative to k = 0, at k = {dumps(K_SHOW)}: {dumps([float(f'{rel[k].item():.3g}') for k in K_SHOW])}")
    print(f"  all k = 0..99, relative (3 significant digits): {dumps([float(f'{v:.3g}') for v in rel.tolist()])}")
    first_small = next((k for k in range(100) if rel[k] < 0.01), None)
    print(f"  raw size at k = 0: {gk[0].item():.4g}; first k below 1% of it: {first_small}")


# ---------------------------------------------------------------- §7
N_SYM, N_NOISE = 8, 8                      # symbols 0-7 to remember, 8 noise symbols (8-15), 16 = the "?" at the end


class Rememberer(nn.Module):
    def __init__(self, kind, hidden=32, forget_bias=None):
        super().__init__()
        self.embed = nn.Embedding(N_SYM + N_NOISE + 1, 16)
        self.rnn = {"RNN": nn.RNN, "GRU": nn.GRU, "LSTM": nn.LSTM}[kind](16, hidden, batch_first=True)
        if forget_bias is not None:                          # the forget gate's two biases sum to forget_bias at the start
            with torch.no_grad():
                self.rnn.bias_ih_l0[hidden:2 * hidden].fill_(forget_bias)
                self.rnn.bias_hh_l0[hidden:2 * hidden].fill_(0.0)
        self.head = nn.Linear(hidden, N_SYM)

    def forward(self, x):
        out, _ = self.rnn(self.embed(x))
        return self.head(out[:, -1])                         # answer only at the "?"


def memory_batch(n, gap, g):
    first = torch.randint(N_SYM, (n, 1), generator=g)
    noise = torch.randint(N_SYM, N_SYM + N_NOISE, (n, gap), generator=g)
    return torch.cat([first, noise, torch.full((n, 1), N_SYM + N_NOISE)], 1), first[:, 0]


def memory_test(net, gap):
    gt = torch.Generator().manual_seed(123 + gap)
    x, y = memory_batch(1000, gap, gt)
    with torch.no_grad():
        return r((net(x).argmax(1) == y).float().mean() * 100, 1)


def train_rememberer(kind, gap_of_step, steps=3000, checkpoints=(), test_gaps=(), forget_bias=None):
    torch.manual_seed(0)
    g = torch.Generator().manual_seed(0)
    net = Rememberer(kind, forget_bias=forget_bias)
    opt = torch.optim.Adam(net.parameters(), lr=0.003)
    log = []
    for s in range(1, steps + 1):
        x, y = memory_batch(64, gap_of_step(g), g)
        loss = F.cross_entropy(net(x), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if s in checkpoints:
            log.append([s, [[gap, memory_test(net, gap)] for gap in test_gaps]])
    return net, log


section(7, "remember the first symbol (made-up task): accuracy vs the gap")
print("task (made-up data): a sequence starts with one of 8 symbols, then a gap of random noise symbols (8 others), then '?'; "
      "the model must name the first symbol. Chance: 1 in 8 = 12.5%. Memory of 32 numbers, Adam 0.003, 3,000 steps of 64 "
      "sequences; tested on 1,000 new sequences per gap")
print("A. one fixed gap per training run:")
for kind in ("RNN", "LSTM"):
    row = []
    for gap in (5, 10, 20):
        net, _ = train_rememberer(kind, lambda g, gap=gap: gap)
        row.append([gap, memory_test(net, gap)])
    print(f"  {kind}: (gap, % right after 3,000 steps): {dumps(row)}")
print("B. one run per model, each step's gap drawn at random from 1 to 100 (short and long gaps mixed):")
TEST_GAPS = [5, 10, 20, 50, 100, 200]
mixed = {}
for kind, fb in (("RNN", None), ("GRU", None), ("LSTM", None), ("LSTM, forget-gate bias 1", 1.0)):
    t0 = time.time()
    net, log = train_rememberer(kind.split(",")[0], lambda g: int(torch.randint(1, 101, (1,), generator=g)),
                                checkpoints=(500, 1000, 1500, 2000, 3000), test_gaps=TEST_GAPS, forget_bias=fb)
    mixed[kind] = net
    print(f"  {kind} ({n_params(net.rnn):,} weights in the recurrent layer; {time.time() - t0:.0f} s): "
          f"(step, [[gap, % right], ...]); gap 200 is twice the longest it trained on")
    for entry in log:
        print(f"    {dumps(entry)}")

print("C. the gradient reaching each step back from the answer, for the models of B, on 64 sequences with a gap of 100 "
      "(relative to the '?' step itself; k = 101 is the first symbol, the one it must remember)")
gt = torch.Generator().manual_seed(9)
xg, yg = memory_batch(64, 100, gt)
for kind, net in mixed.items():
    emb = net.embed(xg).detach().requires_grad_(True)
    out, _ = net.rnn(emb)
    F.cross_entropy(net.head(out[:, -1]), yg).backward()
    gk = emb.grad.norm(dim=2).mean(0).flip(0)
    rel = gk / gk[0]
    show_k = [0, 1, 10, 50, 100, 101]
    print(f"  {kind}: at k = {dumps(show_k)}: {dumps([float(f'{rel[k].item():.3g}') for k in show_k])}")

# ---------------------------------------------------------------- §8
section(8, "the gates at work: the trained LSTM from §7 B on one sequence with a gap of 30")
lstm_mem = mixed["LSTM"]
Wi, Wh_, bi, bh = (lstm_mem.rnn.weight_ih_l0, lstm_mem.rnn.weight_hh_l0, lstm_mem.rnn.bias_ih_l0, lstm_mem.rnn.bias_hh_l0)
H = Wh_.shape[1]


def gate_trace(x):
    """Run the LSTM by hand (PyTorch's equations, gate order input, forget, cell, output) and keep every gate value."""
    n = x.shape[0]
    h, c = torch.zeros(n, H), torch.zeros(n, H)
    trace = {"i": [], "f": [], "o": [], "c": [], "h": []}
    emb = lstm_mem.embed(x)
    for t in range(x.shape[1]):
        z = emb[:, t] @ Wi.T + bi + h @ Wh_.T + bh
        i, f, gg, o = z.split(H, dim=1)
        i, f, gg, o = i.sigmoid(), f.sigmoid(), gg.tanh(), o.sigmoid()
        c = f * c + i * gg
        h = o * c.tanh()
        for k, v in (("i", i), ("f", f), ("o", o), ("c", c), ("h", h)):
            trace[k].append(v)
    return {k: torch.stack(v, 1) for k, v in trace.items()}     # each: n x steps x H


with torch.no_grad():
    gt = torch.Generator().manual_seed(77)
    xs, ys = memory_batch(800, 30, gt)
    tr = gate_trace(xs)
    check = lstm_mem.head(tr["h"][:, -1]).argmax(1)
    print(f"check: the hand-run LSTM gives the same answers as PyTorch's: {bool((check == lstm_mem(xs).argmax(1)).all())}; "
          f"right on {r((check == ys).float().mean() * 100, 1)}% of 800 sequences with a gap of 30")
    c_end = tr["c"][:, -2]                                   # the cell state just before the "?"
    total = c_end.var(0)
    between = torch.stack([c_end[ys == s].mean(0) for s in range(N_SYM)]).var(0)
    score = between / total
    order = score.argsort(descending=True)
    top = order[:4].tolist()
    print(f"which of the 32 cell-state numbers carry the symbol? share of each one's variance explained by the first symbol, "
          f"top 4: {dumps([[u, r(score[u], 3)] for u in top])}; median of all 32: {r(score.median(), 3)}")
    f_gap = tr["f"][:, 1:-1]
    print(f"forget gate, average over the 30 noise steps: top-4 memory units {dumps(r(f_gap[:, :, top].mean((0, 1)), 3))}; "
          f"all 32 units {r(f_gap.mean(), 3)}")
    print(f"input gate on the first symbol vs during the noise, top-4 units: "
          f"{dumps(r(tr['i'][:, 0, top].mean(0), 3))} vs {dumps(r(tr['i'][:, 1:-1, top].mean((0, 1)), 3))}")
    print(f"output gate at the '?' vs during the noise, top-4 units: "
          f"{dumps(r(tr['o'][:, -1, top].mean(0), 3))} vs {dumps(r(tr['o'][:, 1:-1, top].mean((0, 1)), 3))}")
    ex = 0
    seq = xs[ex].tolist()
    print(f"one sequence: first symbol {seq[0]}, then {len(seq) - 2} noise symbols, then '?'; the model answered "
          f"{int(check[ex])} ({'right' if check[ex] == ys[ex] else 'wrong'})")
    print(f"  unit {top[0]} (the top memory unit), step by step (step 1 = the symbol, step 32 = '?'):")
    for k in ("i", "f", "o", "c"):
        print(f"    {k}: {dumps(r(tr[k][ex, :, top[0]], 2))}")
    print(f"  forget gate of the top 4 memory units at every step (rows = units {top}): "
          f"{dumps([r(tr['f'][ex, :, u], 2) for u in top])}")

# ---------------------------------------------------------------- §9
class Seq2Seq(nn.Module):
    """A tiny encoder-decoder (GRUs with 32 memory numbers) that copies a string of digits.
    Plain: the decoder sees only the encoder's last memory, one fixed vector of 32 numbers, whatever the length.
    With attention (dot-product, the decoder's memory scores every encoder step): a preview of AI16."""

    def __init__(self, attention=False, hidden=32):
        super().__init__()
        self.attention = attention
        self.enc_embed, self.encoder = nn.Embedding(10, 16), nn.GRU(16, hidden, batch_first=True)
        self.dec_embed, self.decoder = nn.Embedding(11, 16), nn.GRU(16, hidden, batch_first=True)   # 10 = "start"
        self.head = nn.Linear(2 * hidden if attention else hidden, 10)

    def read(self, dec_out, enc_out):
        if not self.attention:
            return self.head(dec_out), None
        weights = (dec_out @ enc_out.transpose(1, 2)).softmax(-1)
        return self.head(torch.cat([dec_out, weights @ enc_out], -1)), weights

    def forward(self, x, y):                                 # training: teacher forcing (feed the true previous digit)
        enc_out, context = self.encoder(self.enc_embed(x))
        dec_in = torch.cat([torch.full((len(y), 1), 10), y[:, :-1]], 1)
        dec_out, _ = self.decoder(self.dec_embed(dec_in), context)
        return self.read(dec_out, enc_out)[0]

    @torch.no_grad()
    def copy(self, x):                                       # testing: feed back its own guesses
        enc_out, h = self.encoder(self.enc_embed(x))
        tok, outs, ws = torch.full((len(x), 1), 10), [], []
        for _ in range(x.shape[1]):
            o, h = self.decoder(self.dec_embed(tok), h)
            logits, w = self.read(o, enc_out)
            tok = logits.argmax(-1)
            outs.append(tok)
            ws.append(w)
        return torch.cat(outs, 1), (torch.cat(ws, 1) if self.attention else None)


def digits(n, L, g):
    return torch.randint(10, (n, L), generator=g)


section(9, "the seq2seq bottleneck: copy a string of digits through one fixed vector of 32 numbers (made-up task)")
print("task: read a random digit string (made-up data), then write it back in the same order; trained on lengths 2-20, "
      "3,000 steps of 64 strings, Adam 0.003; tested greedily (no teacher forcing) on 1,000 new strings per length")
LENGTHS = [4, 8, 12, 16, 20, 24]
s2s = {}
for name, att, rev in (("plain", False, False), ("plain, input fed backwards", False, True), ("with attention", True, False)):
    torch.manual_seed(0)
    g = torch.Generator().manual_seed(0)
    m = Seq2Seq(att)
    opt = torch.optim.Adam(m.parameters(), lr=0.003)
    t0 = time.time()
    for s in range(3000):
        L = int(torch.randint(2, 21, (1,), generator=g))
        y = digits(64, L, g)
        x = y.flip(1) if rev else y
        loss = F.cross_entropy(m(x, y).transpose(1, 2), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    s2s[name] = (m, rev)
    per_digit, exact = [], []
    for L in LENGTHS:
        gt = torch.Generator().manual_seed(100 + L)
        y = digits(1000, L, gt)
        p, _ = m.copy(y.flip(1) if rev else y)
        per_digit.append([L, r((p == y).float().mean() * 100, 1)])
        exact.append([L, r((p == y).all(1).float().mean() * 100, 1)])
    gt = torch.Generator().manual_seed(120)
    y = digits(1000, 20, gt)
    p, _ = m.copy(y.flip(1) if rev else y)
    pos = r((p == y).float().mean(0) * 100, 1)
    print(f"{name}: {n_params(m):,} weights; trained in {time.time() - t0:.0f} s (timed on our machine)")
    print(f"  digits right, % by length (length, %; chance 10%): {dumps(per_digit)}")
    print(f"  whole string right, % by length: {dumps(exact)}")
    print(f"  length 20, % right at each output position 1-20: {dumps(pos)}")

gt = torch.Generator().manual_seed(5)
ex = digits(1, 16, gt)
print(f"one length-16 string: {''.join(map(str, ex[0].tolist()))}")
for name, (m, rev) in s2s.items():
    p, _ = m.copy(ex.flip(1) if rev else ex)
    marks = "".join("." if a == b else "x" for a, b in zip(p[0].tolist(), ex[0].tolist()))
    print(f"  {name:28s} wrote {''.join(map(str, p[0].tolist()))}  (x = wrong digit: {marks})")
m_plain = s2s["plain"][0]
with torch.no_grad():
    _, context = m_plain.encoder(m_plain.enc_embed(ex))
print(f"  the plain model's whole summary of it, the context vector (32 numbers): {dumps(r(context[0, 0], 2))}")
ex8 = digits(1, 8, gt)
p, w = s2s["with attention"][0].copy(ex8)
print(f"attention weights for a length-8 string {''.join(map(str, ex8[0].tolist()))} (it wrote {''.join(map(str, p[0].tolist()))}): "
      f"row = output digit 1-8, column = input digit 1-8")
for i in range(8):
    print(f"  output {i + 1}: {dumps(r(w[0, i], 3))}")
print(f"largest weight in each row falls on input position: {dumps([int(w[0, i].argmax()) + 1 for i in range(8)])}")

print(f"\nrun time: {time.time() - T_START:.0f} s")
