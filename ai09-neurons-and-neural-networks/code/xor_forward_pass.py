# AI09 hands-on: the forward pass of a two-layer neural network in NumPy, solving XOR.
# The weights are set by hand here; how a network finds its own weights is episode ten (backpropagation).
# Run:  python xor_forward_pass.py      (needs: pip install numpy)

import numpy as np

X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])   # the four possible inputs
y = np.array([0, 1, 1, 0])                       # XOR: 1 when exactly one input is 1

W1 = np.array([[1, 1], [1, 1]])                  # hidden layer: 2 neurons, one weight per input each
b1 = np.array([0, -1])                           # one bias per hidden neuron
W2 = np.array([1, -2])                           # output neuron: one weight per hidden neuron
b2 = 0


def relu(z):
    return np.maximum(0, z)                      # the activation: negatives become 0


Z = X @ W1 + b1                                  # every hidden neuron: weighted sum plus bias
H = relu(Z)                                      # ...then the activation
out = H @ W2 + b2                                # the output neuron: weighted sum plus bias

for x, z, h, o in zip(X, Z, H, out):
    print(f"input {x}   sums {z}   hidden {h}   output {o}")
print("XOR solved:", np.array_equal(out, y))

# Now remove the activation: the two layers collapse into one neuron's straight-line rule.
print("without ReLU:", Z @ W2 + b2)
W, b = W1 @ W2, b1 @ W2 + b2
print("one neuron with weights", W, "and bias", b, "gives", X @ W + b)
