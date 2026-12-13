# AI19 hands-on: a tiny diffusion model, trained for this video on 8 x 8 handwritten digits, draws digits from pure static.
# It learns one thing: to guess the noise that was mixed into a picture. Then it starts from static and removes a little
# noise, 1,000 times. Data: the 1,797 digits bundled with scikit-learn (UCI, CC BY 4.0), so nothing is downloaded.
# Run:  python tiny_diffusion.py      (needs: pip install torch scikit-learn)

import time
import torch
from sklearn.datasets import load_digits

torch.manual_seed(0)
torch.set_num_threads(1)                                  # a tiny network: one CPU thread is enough, and reruns match
digits = load_digits()
X = torch.tensor(digits.data, dtype=torch.float32) / 8 - 1  # 1,797 digits, 64 pixels each: -1 blank paper, +1 full ink
Y = torch.tensor(digits.target)                           # which digit each one is, 0-9
T = 1000                                                  # noise steps, as in the DDPM paper (Ho et al., 2020)
beta = torch.linspace(1e-4, 0.02, T)                      # how much noise each step adds
keep = torch.cumprod(1 - beta, 0)                         # how much of the picture is left after t steps

def inputs(x, t, label):                                  # the picture + the step number (as waves) + the digit (10 = none)
    waves = t[:, None] / T * torch.arange(1, 9) * 3.14
    return torch.cat([x, waves.sin(), waves.cos(), torch.nn.functional.one_hot(label, 11)], 1)

net = torch.nn.Sequential(torch.nn.Linear(91, 256), torch.nn.SiLU(), torch.nn.Linear(256, 256), torch.nn.SiLU(),
                          torch.nn.Linear(256, 64))      # out: its guess of the noise, one number per pixel
opt = torch.optim.Adam(net.parameters(), lr=1e-3)
start = time.time()
for step in range(1, 20_001):
    i, t, noise = torch.randint(1797, (256,)), torch.randint(T, (256,)), torch.randn(256, 64)
    label = torch.where(torch.rand(256).lt(0.1), 10, Y[i])                    # hide the digit 10% of the time
    noisy = keep[t, None].sqrt() * X[i] + (1 - keep[t, None]).sqrt() * noise   # jump straight to step t
    loss = ((net(inputs(noisy, t, label)) - noise) ** 2).mean()              # how wrong was its guess of the noise?
    opt.zero_grad(); loss.backward(); opt.step()
    if step % 4000 == 0:
        print(f"step {step:,}: loss {loss.item():.3f}")
print(f"trained in {time.time() - start:.0f} s")

x = torch.randn(10, 64)                                   # pure static, one for each digit we ask for: 0, 1, ... 9
snaps = [x[3].clone()]
for t in range(T - 1, -1, -1):                            # remove a little noise, 1,000 times
    with torch.no_grad():
        guess = net(inputs(x, torch.full((10,), t), torch.arange(10)))
    x = (x - beta[t] / (1 - keep[t]).sqrt() * guess) / (1 - beta[t]).sqrt()
    if t:
        x += beta[t].sqrt() * torch.randn(10, 64)         # plus a little fresh noise, except on the very last step
    if t % 200 == 0:
        snaps.append(x[3].clone())

shades = " .:-=+*#%@"                                     # blank paper ... full ink
def rows(img): return ["".join(shades[int(v)] for v in r) for r in ((img.clamp(-1, 1) + 1) * 4.99).reshape(8, 8)]
print("asked for a 3, noise steps left:")
print("  " + "  ".join(str(n).ljust(8) for n in range(1000, -1, -200)))
for r in zip(*[rows(s) for s in snaps]):
    print("  " + "  ".join(r))
print("asked for 0 to 9:")
for r in zip(*[rows(img) for img in x]):
    print("  " + "  ".join(r))
