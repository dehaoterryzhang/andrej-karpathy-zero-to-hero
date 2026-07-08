# Lecture 1: Intro to Neural Networks, Backpropagation & Micrograd

## 1. Python "Dunder" Methods

**Dunder** (short for **d**ouble **under**score) methods are special methods in Python surrounded by double underscores, e.g. `__init__`. They are also called **magic methods** or **special methods**.

These are **built-in hooks** that let your class interact with Python's syntax and built-in behavior. Python calls them automatically in specific situations — you define *what* should happen, and Python decides *when* to call it.

> **Note:** Dunder methods are **not** "class methods" in the `@classmethod` sense. They are special **instance methods** that Python invokes behind the scenes.

### Common Dunder Methods

| Dunder Method | Triggered By | Purpose |
|---|---|---|
| `__init__` | `obj = MyClass()` | Constructor — initialize a new object |
| `__repr__` | `repr(obj)` or interactive shell | Unambiguous string representation (for developers) |
| `__str__` | `str(obj)` or `print(obj)` | Human-readable string representation |
| `__len__` | `len(obj)` | Return the length/size of the object |
| `__getitem__` | `obj[key]` | Access an item by index or key |
| `__setitem__` | `obj[key] = value` | Set an item by index or key |
| `__call__` | `obj()` | Make an object callable like a function |
| `__add__` | `obj + other` | Define behavior for the `+` operator |
| `__mul__` | `obj * other` | Define behavior for the `*` operator |
| `__eq__` | `obj == other` | Define behavior for equality comparison |

### Key Takeaway

Dunder methods let you **overload Python's operators and built-in functions** so that custom objects (like `Value`) behave naturally with `+`, `*`, `print()`, `len()`, etc. This is what makes the micrograd API feel intuitive — you write math, and Python translates it into method calls that also build the computational graph for backpropagation.

---

## 2. Tuples vs Sets in Python

### Creating a Tuple

A **tuple** is an **ordered, immutable** sequence. Use parentheses `()` or just commas:

```python
t = (1, 2, 3)
t = 1, 2, 3          # parentheses are optional
single = (42,)        # trailing comma required for a single-element tuple
empty = ()            # empty tuple
t = tuple([1, 2, 3])  # convert from a list
```

### Creating a Set

A **set** is an **unordered collection of unique elements**. Use curly braces `{}` or `set()`:

```python
s = {1, 2, 3}
s = set([1, 2, 3])    # convert from a list
empty = set()          # empty set (NOT {} — that creates an empty dict!)
```

### Key Differences

| | Tuple | Set |
|---|---|---|
| **Syntax** | `(1, 2, 3)` | `{1, 2, 3}` |
| **Ordered** | ✅ Yes — items have a fixed position | ❌ No — no guaranteed order |
| **Duplicates** | ✅ Allowed — `(1, 1, 2)` keeps both | ❌ Removed — `{1, 1, 2}` → `{1, 2}` |
| **Mutable** | ❌ No — cannot add/remove/change items | ✅ Yes — can `.add()`, `.remove()`, etc. |
| **Indexable** | ✅ Yes — `t[0]` works | ❌ No — cannot subscript |
| **Hashable** | ✅ Yes — can be a dict key or set element | ❌ No — sets themselves are not hashable |
| **Use case** | Fixed collections, dict keys, function returns | Membership testing, removing duplicates |

### Relevance to Micrograd

In the `Value` class, Karpathy uses a **tuple** for `_children` (the default parameter `_children=()`) and immediately converts it to a **set** via `self._prev = set(_children)`:

```python
def __init__(self, data, _children=(), _op=''):
    self._prev = set(_children)
```

- **Tuple as the default argument** — immutable, so it's safe as a default parameter (mutable defaults like `[]` are a common Python pitfall).
- **Set for `_prev`** — since we only care about *which* nodes are parents (not their order or duplicates), a set gives us fast $O(1)$ membership checks and automatic deduplication.

---

## 3. Derivatives & Numerical Approximation

### What Is a Derivative?

The **derivative** of a function $f$ at a point $x$ measures the **rate of change** — how much $f(x)$ changes when you nudge $x$ by a tiny amount. It is the slope of the tangent line to the curve at that point.

$$f'(x) = \lim_{h \to 0} \frac{f(x + h) - f(x)}{h}$$

### Numerical Approximation with a Small `h`

In practice (e.g. in micrograd), we can **approximate** the derivative by picking a very small value of `h` and computing the difference quotient directly:

```python
h = 0.0001

def f(x):
    return 3 * x**2 - 4 * x + 5

x = 3.0
derivative_approx = (f(x + h) - f(x)) / h
print(derivative_approx)  # ≈ 14.0003 (true derivative is 14.0)
```

**How it works:**

1. Evaluate the function at $x$: $f(x)$
2. Evaluate the function at $x + h$: $f(x + h)$, where $h$ is a tiny number like `0.0001`
3. Compute the slope: $\frac{f(x + h) - f(x)}{h}$

The smaller $h$ is, the closer the approximation gets to the true derivative — but if $h$ is *too* small, floating-point precision errors creep in.

### Why This Matters for Neural Networks

- Every node in the computational graph represents a value produced by some operation.
- **Backpropagation** computes exact derivatives (gradients) analytically using the chain rule, but the numerical approximation with a small `h` is invaluable for **gradient checking** — verifying that your analytical gradients are correct.
- Karpathy uses this technique early in the lecture to build intuition: before implementing backprop, he shows that you can always "poke" an input by `+h` and observe how the output changes, giving you the derivative.

---

## 4. The Chain Rule & Backpropagation

### What Is the Chain Rule?

The **chain rule** is the calculus rule for computing the derivative of a **composite function** — a function built by plugging one function into another. If $y = f(g(x))$, then:

$$\frac{dy}{dx} = \frac{dy}{dg} \cdot \frac{dg}{dx}$$

In plain English: to find how $y$ changes with respect to $x$, multiply **how $y$ changes with respect to the intermediate value $g$** by **how $g$ changes with respect to $x$**.

This generalizes to any number of composed functions. If $y = f(g(h(x)))$:

$$\frac{dy}{dx} = \frac{dy}{dg} \cdot \frac{dg}{dh} \cdot \frac{dh}{dx}$$

### How the Chain Rule Powers Backpropagation

A neural network is just a large **computational graph** — a chain of simple operations (add, multiply, tanh, etc.) composed together. The final output is a **loss** value $L$. We want to know: *how does each input/weight affect $L$?* That is, we want $\frac{\partial L}{\partial w}$ for every weight $w$.

Backpropagation computes these gradients **efficiently** by applying the chain rule **backwards** through the graph:

1. **Start at the output.** The derivative of $L$ with respect to itself is trivially $1$: $\frac{\partial L}{\partial L} = 1$.
2. **Walk backwards** through each operation. At each node, use the **local derivative** (how that node's output changes with respect to its inputs) and **multiply** it by the gradient flowing in from the output side.
3. **Accumulate** the result at each node — this is the gradient of $L$ with respect to that node's value.

### Concrete Example

Consider a tiny graph: $x = 2$, $y = 3$, $z = x \cdot y$, $L = z + 1$.

| Step | Computation | Gradient |
|---|---|---|
| $L = z + 1$ | $\frac{\partial L}{\partial L} = 1$ | $\text{grad}(L) = 1$ |
| $z = x \cdot y$ | $\frac{\partial L}{\partial z} = 1$ (since $L = z + 1$) | $\text{grad}(z) = 1$ |
| $x$ | $\frac{\partial z}{\partial x} = y = 3$, chain rule: $\frac{\partial L}{\partial x} = 1 \cdot 3$ | $\text{grad}(x) = 3$ |
| $y$ | $\frac{\partial z}{\partial y} = x = 2$, chain rule: $\frac{\partial L}{\partial y} = 1 \cdot 2$ | $\text{grad}(y) = 2$ |

Each node's gradient tells us: **if I nudge this value by a tiny amount, how much does the loss change?**

### In Micrograd

In the `Value` class, each operation stores a `_backward` function that implements the local chain rule step:

```python
def _backward():
    self.grad += out.grad * other.data   # dL/dself = dL/dout * dout/dself
    other.grad += out.grad * self.data   # dL/dother = dL/dout * dout/dother
```

When `backward()` is called on the final output, it performs a **topological sort** of the graph and calls each node's `_backward` in reverse order — propagating gradients from the output all the way back to the inputs via repeated application of the chain rule.

### Key Takeaway

The chain rule lets us **decompose** the derivative of an arbitrarily complex function into a product of simple local derivatives. Backpropagation is just the chain rule applied systematically in reverse through a computational graph — making it possible to compute gradients for thousands (or billions) of parameters efficiently in a single backward pass.

---

## 5. Activation Functions: Why `tanh` and `sigmoid`?

### What Is an Activation Function?

An activation function is a **non-linear function** applied to the output of each neuron. Without it, a neural network — no matter how many layers — would collapse into a single linear transformation, because a linear function of a linear function is still linear. The activation function is what gives neural networks the power to model complex, non-linear relationships.

A single neuron computes:

$$\text{out} = \text{act}\!\left(\sum_{i} w_i \cdot x_i + b\right)$$

where $\text{act}$ is the activation function, $w_i$ are weights, $x_i$ are inputs, and $b$ is the bias.

### `tanh` — Hyperbolic Tangent

This is the activation function Karpathy uses in lecture 1. It squashes any real-valued input into the range $(-1, 1)$:

$$\tanh(x) = \frac{e^{2x} - 1}{e^{2x} + 1}$$

**Properties:**
- Output range: $(-1, 1)$
- **Zero-centered** — outputs are centered around $0$, which helps gradient flow during training
- Smooth and differentiable everywhere
- Derivative: $\tanh'(x) = 1 - \tanh^2(x)$ — easy to compute from the output itself

**In micrograd:**

```python
def tanh(self):
    x = self.data
    t = (math.exp(2*x) - 1) / (math.exp(2*x) + 1)
    out = Value(t, (self,), 'tanh')

    def _backward():
        self.grad += (1 - t**2) * out.grad  # local derivative * upstream gradient
    out._backward = _backward
    return out
```

### `sigmoid` — Logistic Function

The sigmoid was historically the most popular activation function. It squashes input into the range $(0, 1)$:

$$\sigma(x) = \frac{1}{1 + e^{-x}}$$

**Properties:**
- Output range: $(0, 1)$ — naturally interpretable as a probability
- Smooth and differentiable everywhere
- Derivative: $\sigma'(x) = \sigma(x)(1 - \sigma(x))$
- **Not zero-centered** — outputs are always positive, which can cause zig-zagging gradients during optimization

### `tanh` vs `sigmoid`

| | `tanh` | `sigmoid` |
|---|---|---|
| **Range** | $(-1, 1)$ | $(0, 1)$ |
| **Zero-centered** | ✅ Yes | ❌ No |
| **Saturation** | Saturates at both extremes | Saturates at both extremes |
| **Gradient at center** | Steeper (max derivative = 1) | Shallower (max derivative = 0.25) |
| **Relationship** | $\tanh(x) = 2\sigma(2x) - 1$ | $\sigma(x) = \frac{\tanh(x/2) + 1}{2}$ |

Both suffer from the **vanishing gradient problem** — when inputs are very large or very small, the function saturates (goes flat), and the gradient approaches $0$. This makes it hard for deep networks to learn, which is why modern architectures often use **ReLU** and its variants. However, for the purpose of building micrograd and understanding backprop, `tanh` is an excellent choice.

### Key Takeaway

Activation functions inject **non-linearity** into the network. Without them, stacking layers would be pointless. `tanh` and `sigmoid` are smooth, differentiable functions that make backpropagation straightforward. Karpathy picks `tanh` for micrograd because it's zero-centered, has a clean derivative, and keeps the focus on understanding the mechanics of backprop rather than activation function engineering.

---

## 6. Topological Sort: Why Backprop Needs an Order

### What Is Topological Sort?

A **topological sort** is an ordering of nodes in a **directed acyclic graph (DAG)** such that every node appears **after all nodes it depends on**.

In a computational graph:
- Edges point from input nodes to output nodes.
- A node depends on its parent/input nodes.
- So in topological order, inputs come first and final output comes last.

### What Does It Do?

It gives us a valid execution order when dependencies matter.

- **Forward pass:** evaluate nodes in topological order (parents first, then child).
- **Backward pass:** propagate gradients in **reverse** topological order (start from loss, then flow to earlier nodes).

Without this ordering, we might try to compute or propagate through a node before all required values/gradients are available.

### What It Means in This Micrograd Context

In micrograd, each `Value` stores:
- `_prev`: the nodes that produced it
- `_backward`: a local function that knows how to pass gradient to `_prev`

When calling `loss.backward()`, micrograd:

1. Traverses the graph from `loss` and builds a topologically sorted list.
2. Sets `loss.grad = 1.0`.
3. Iterates that list in reverse, calling each node's `_backward()`.

This guarantees that when a node runs `_backward()`, its own `grad` is already complete (or has accumulated contributions from downstream paths).

### Why This Is Essential

If a value contributes to the loss through multiple paths, gradients from those paths must all be added correctly. Reverse topological traversal ensures:
- no node is backpropagated too early,
- no dependency is missed,
- gradient accumulation (`+=`) is mathematically consistent with the chain rule.

### Minimal Sketch

```python
topo = []
visited = set()

def build(v):
    if v not in visited:
        visited.add(v)
        for child in v._prev:
            build(child)
        topo.append(v)

build(loss)           # topo: inputs -> ... -> loss
loss.grad = 1.0
for node in reversed(topo):   # loss -> ... -> inputs
    node._backward()
```

### Key Takeaway

Topological sort is the dependency-respecting schedule of the graph. In micrograd, it is the mechanism that turns many local derivative rules (`_backward`) into one correct global backpropagation pass.
