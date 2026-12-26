import random
from nn import MLP

random.seed(42)   # fixed seed so results are repeatable

# 3 inputs -> hidden layer (4) -> hidden layer (4) -> 1 output (41 parameters total)
model = MLP(3, [4, 4, 1])
print("Total parameters:", len(model.parameters()))

# Karpathy's tiny 4-example dataset (each x has 3 numbers, each target y is +1 or -1)
xs = [
    [2.0, 3.0, -1.0],
    [3.0, -1.0, 0.5],
    [0.5, 1.0, 1.0],
    [1.0, 1.0, -1.0],
]
ys = [0.5, -0.5, -0.5, 0.5]

learning_rate = 0.05

for step in range(40):
    # 1. Forward pass: predict and compute total squared error loss
    ypred = [model(x) for x in xs]
    loss = sum((yout - ygt) ** 2 for ygt, yout in zip(ys, ypred))

    # 2. Zero gradients before backward pass
    for p in model.parameters():
       p.grad=0.0  # Hint: reset p's grad back to 0.0

    # 3. Backward pass
    loss.backward()

    # 4. Gradient descent update (walk downhill!)
    for p in model.parameters():
        p.data=p.data-learning_rate*p.grad   # Hint: update p.data using learning_rate and p.grad

    if step % 5 == 0 or step == 39:
        print(f"Step {step:2d} | loss = {loss.data:.6f}")

print("\nFinal targets:    ", ys)
print("Final predictions:", [round(y.data, 4) for y in ypred])