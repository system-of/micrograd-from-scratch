import math
import torch
from engine import Value
a = Value(2.0)
b = Value(-3.0)
c = Value(13.0)
L =((2*a*b+c)-0.5).tanh() ** 2
L.backward()
ta = torch.tensor([2.0], dtype=torch.double, requires_grad=True)
tb = torch.tensor([-3.0], dtype=torch.double, requires_grad=True)
tc = torch.tensor([13.0], dtype=torch.double, requires_grad=True)
tL = torch.tanh((2*ta*tb+tc) - 0.5) ** 2
tL.backward()

assert math.isclose(L.data, tL.item(), rel_tol=1e-6)
assert math.isclose(a.grad, ta.grad.item(), rel_tol=1e-6)
assert math.isclose(b.grad, tb.grad.item(), rel_tol=1e-6)
assert math.isclose(c.grad, tc.grad.item(), rel_tol=1e-6)
print("test 1(full expression + tanh) passed!")

x=Value(2.0)
y=x+x
y.backward()
assert math.isclose(x.grad, 2.0, rel_tol=1e-6)
print("Test 2 (shared node x + x) passed! x.grad=", x.grad)

p=Value(2.0)
q=Value(-3.0)
r1 = (p * q + 10.0).relu()
r1.backward()
assert math.isclose(p.grad, -3.0, rel_tol=1e-6)

p2=Value(2.0)
q2=Value(-3.0)
r2=(p2*q2 + 2.0).relu()
r2.backward()
assert math.isclose(p2.grad, 0.0 ,rel_tol=1e-6)
print("Test 3 (auto ReLU active & dead) passed!")