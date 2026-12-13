# AI10 hands-on: one neuron's gradient three ways: by hand (the chain rule), by PyTorch (loss.backward()),
# and by a nudge test. Then the classic PyTorch gotcha: gradients add up until you zero them.
# Run:  python backprop_check.py      (needs: pip install torch)

import torch

x, y = 3.0, 1.0                                      # one input, and the right answer
w = torch.tensor(0.5, dtype=torch.float64, requires_grad=True)    # the two knobs PyTorch will track
b = torch.tensor(-1.5, dtype=torch.float64, requires_grad=True)


def forward(w, b):
    p = torch.sigmoid(w * x + b)                     # weighted sum plus bias, then the sigmoid
    return p, -torch.log(p)                          # the prediction, and its log loss (the answer is 1)


p, loss = forward(w, b)
print(f"forward:  p = {p.item():.4f}, loss = {loss.item():.4f}")

# By hand: multiply the slopes along the path, from the loss back to w.
p = p.item()
slopes = [-1 / p, p * (1 - p), x]                    # loss per p, p per z (sigmoid), z per w
print(f"by hand:  {slopes[0]:.2f} x {slopes[1]:.2f} x {slopes[2]:.2f} = {slopes[0] * slopes[1] * slopes[2]:.4f}")

loss.backward()                                      # PyTorch: every slope, in one backward pass
print(f"PyTorch:  w.grad = {w.grad.item():.4f}, b.grad = {b.grad.item():.4f}")

nudge = 0.0001                                       # the check: nudge w, and watch the loss
with torch.no_grad():
    change = forward(w + nudge, b)[1] - loss
print(f"nudge:    {change.item() / nudge:.4f}")

forward(w, b)[1].backward()                          # a second backward, without zeroing first...
print(f"again:    w.grad = {w.grad.item():.4f}  (added up)")
w.grad.zero_()                                       # ...so training loops zero the gradients every step
