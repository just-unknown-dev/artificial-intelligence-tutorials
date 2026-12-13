# AI15 hands-on: a tiny character-level LSTM learns to write like this channel, one character at a time.
# Run:  python char_lstm.py      (needs: pip install torch; corpus.txt can be any plain text, ours is AI01-AI13's narration)
import torch
import torch.nn as nn

torch.manual_seed(0)
torch.set_num_threads(8)
text = open("corpus.txt", encoding="utf-8").read()
chars = sorted(set(text))                                  # the vocabulary: every distinct character
data = torch.tensor([chars.index(c) for c in text])
train, unseen = data[:-13_000], data[-13_000:]             # it never trains on the last 13,000 characters

class CharLSTM(nn.Module):
    def __init__(self, vocab, hidden=128):
        super().__init__()
        self.embed = nn.Embedding(vocab, 32)               # each character becomes 32 numbers
        self.lstm = nn.LSTM(32, hidden, batch_first=True)  # the memory, carried from one character to the next
        self.head = nn.Linear(hidden, vocab)               # a score for every possible next character
    def forward(self, x, state=None):
        out, state = self.lstm(self.embed(x), state)
        return self.head(out), state

def write(text="This is", n=120):
    dice = torch.Generator().manual_seed(1)                # the same dice at every checkpoint
    x, state = torch.tensor([[chars.index(c) for c in text]]), None
    with torch.no_grad():
        for _ in range(n):                                 # AI01's loop: predict, pick one, feed it back in
            scores, state = model(x, state)
            pick = torch.multinomial(scores[0, -1].softmax(-1), 1, generator=dice).item()
            text, x = text + chars[pick], torch.tensor([[pick]])
    return text

model = CharLSTM(len(chars))
opt = torch.optim.Adam(model.parameters(), lr=0.003)
for step in range(1501):
    if step in (0, 200, 1000, 1500):
        with torch.no_grad():
            loss = nn.functional.cross_entropy(model(unseen[None, :-1])[0][0], unseen[1:])
        print(f"step {step:,} | loss on unseen text {loss:.2f} | {write()!r}")
    starts = torch.randint(len(train) - 101, (64,))        # 64 random snippets of 101 characters
    batch = torch.stack([train[s:s + 101] for s in starts])
    scores, _ = model(batch[:, :-1])                       # at every position, guess the next character
    loss = nn.functional.cross_entropy(scores.transpose(1, 2), batch[:, 1:])
    opt.zero_grad()
    loss.backward()
    opt.step()
