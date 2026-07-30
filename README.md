# Autograd Engine & Neural Network from Scratch

A reverse-mode automatic differentiation engine built from first principles in Python, following Andrej Karpathy's micrograd series — plus a small neural network trained on top of it.

## What's in here

- **`Value` class**: wraps a scalar and tracks the computation graph as operations are applied to it. Implements `+`, `*`, `-`, `/`, `**`, `tanh()`, `exp()`, each with its own local gradient rule.
- **`backward()`**: builds a topological ordering of the computation graph, then walks it in reverse, applying the chain rule at each node to compute gradients for every value that contributed to the output.
- **Gradient validation**: cross-checked the engine's gradients against PyTorch's autograd on identical computations — they match exactly.
- **`Neuron` / `Layer` / `MLP`**: a small multi-layer perceptron built entirely on top of the custom `Value` engine, with no external ML framework.
- **Training loop**: trained the MLP with manual gradient descent (`p.data -= lr * p.grad`) on a binary classification task; loss decreases significantly over 30 iterations.

## Why

Backpropagation is easy to use and hard to *feel* until you've implemented it. Writing the gradient rule for multiplication and watching two variables correctly split credit for an output — or debugging why gradients need to accumulate (`+=`) when a variable is reused in a computation — made the mechanism concrete in a way that using `loss.backward()` in PyTorch never did.

## Tested on a small non-linearly-separable dataset

 Extended this to a non-linearly-separable dataset (`make_moons`) to see where a single-layer model breaks down and how adding depth fixes it.

## Requirements

```
numpy
matplotlib
graphviz
torch      # only used to cross-validate gradients
```
