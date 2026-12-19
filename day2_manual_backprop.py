import math
import torch
from engine import Value


def trace(root):
    nodes, edges = set(), set()

    def build(v):
        if v not in nodes:
            nodes.add(v)
            for child in v._prev:
                edges.add((child, v))
                build(child)

    build(root)
    return nodes, edges


# 1. Forward pass: L = (a * b + c) * f
a = Value(2.0, label="a")
b = Value(-3.0, label="b")
c = Value(10.0, label="c")
e = a * b; e.label = "e"
d = e + c; d.label = "d"
f = Value(-2.0, label="f")
L = d * f; L.label = "L"

# Print the graph edges
nodes, edges = trace(L)
for parent, child in edges:
    print(f"{parent.label} ({parent.data}) --[{child._op}]--> {child.label} ({child.data})")

# 2. Manual backward pass (right -> left)
L.grad = 1.0
d.grad = f.data * L.grad          # -2.0
f.grad = d.data * L.grad          #  4.0
e.grad = 1.0 * d.grad             # -2.0
c.grad = 1.0 * d.grad             # -2.0
a.grad = b.data * e.grad          #  6.0
b.grad = a.data * e.grad          # -4.0

# 3. Finite-difference check for dL/da
h = 1e-5
L1 = (2.0 * -3.0 + 10.0) * -2.0
L2 = ((2.0 + h) * -3.0 + 10.0) * -2.0
print("\nFinite diff dL/da:", (L2 - L1) / h)
print("Manual      dL/da:", a.grad)

# 4. PyTorch ground-truth check
ta = torch.tensor([2.0], dtype=torch.double, requires_grad=True)
tb = torch.tensor([-3.0], dtype=torch.double, requires_grad=True)
tc = torch.tensor([10.0], dtype=torch.double, requires_grad=True)
tf = torch.tensor([-2.0], dtype=torch.double, requires_grad=True)
tL = (ta * tb + tc) * tf
tL.backward()

assert math.isclose(a.grad, ta.grad.item(), rel_tol=1e-6)
assert math.isclose(b.grad, tb.grad.item(), rel_tol=1e-6)
assert math.isclose(c.grad, tc.grad.item(), rel_tol=1e-6)
assert math.isclose(f.grad, tf.grad.item(), rel_tol=1e-6)
print("All manual gradients match PyTorch!")