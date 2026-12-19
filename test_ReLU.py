import math
import torch
from engine import Value

# Forward pass: r = ReLU(a * b + c)
a = Value(2.0, label="a")
b = Value(-3.0, label="b")
c = Value(2.0, label="c")
e = a * b
d = e + c
r = d.relu()

# Manual backward pass (right -> left: r -> d -> e,c -> a,b)
r.grad = 1.0

if d.data > 0.0:
    local_deriv = 1.0
else:
    local_deriv = 0.0

d.grad = local_deriv * r.grad
e.grad = 1.0*d.grad    # Hint: "+" copies d.grad unchanged
c.grad = 1.0*d.grad    # Hint: "+" copies d.grad unchanged
a.grad = e.grad*b.data #Hint: "*" multiplies e.grad by the OTHER box's data
b.grad = e.grad*a.data # Hint: "*" multiplies e.grad by the OTHER box's data

# PyTorch answer key
ta = torch.tensor([2.0], dtype=torch.double, requires_grad=True)
tb = torch.tensor([-3.0], dtype=torch.double, requires_grad=True)
tc = torch.tensor([2.0], dtype=torch.double, requires_grad=True)
td = ta * tb + tc
tr = torch.relu(td)
tr.backward()

assert math.isclose(r.data, tr.item(), rel_tol=1e-6)
assert math.isclose(a.grad, ta.grad.item(), rel_tol=1e-6)
assert math.isclose(b.grad, tb.grad.item(), rel_tol=1e-6)
assert math.isclose(c.grad, tc.grad.item(), rel_tol=1e-6)
print("Passed! r =", r, "| a =", a, "| b =", b, "| c =", c)