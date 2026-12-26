import random
from engine import Value


class Neuron:
    def __init__(self, nin):
        # Create one random weight Value box per input, plus one bias Value box
        self.w = []
        for _ in range(nin):
            self.w.append(Value(random.uniform(-1, 1)))
        self.b = Value(random.uniform(-1, 1))

    def __call__(self, x):
        # Forward pass: tanh(w1*x1 + w2*x2 + ... + b)
        act = self.b
        for wi, xi in zip(self.w, x):
            act = act + wi * xi
        return act.tanh()

    def parameters(self):
        return self.w + [self.b]


class Layer:
    def __init__(self, nin, nout):
        # A layer is just a list of 'nout' independent Neurons, each taking 'nin' inputs
        self.neurons = []
        for _ in range(nout):
            self.neurons.append(Neuron(nin))

    def __call__(self, x):
        outs = []
        for n in self.neurons:
            outs.append(n(x))
        # If there is only 1 neuron (like the final output layer), return the single Value directly
        return outs[0] if len(outs) == 1 else outs

    def parameters(self):
        params = []
        for n in self.neurons:
            params.extend(n.parameters())   # append all weights & bias of neuron n
        return params


class MLP:
    def __init__(self, nin, nouts):
        # Example: MLP(3, [4, 4, 1]) -> sizes = [3, 4, 4, 1]
        # Builds 3 layers: (3 -> 4), (4 -> 4), (4 -> 1)
        sizes = [nin] + nouts
        self.layers = []
        for i in range(len(nouts)):
            self.layers.append(Layer(sizes[i], sizes[i + 1]))

    def __call__(self, x):
        # Feed output of each layer straight into the next layer
        for layer in self.layers:
            x = layer(x)
        return x

    def parameters(self):
        params = []
        for layer in self.layers:
            params.extend(layer.parameters())
        return params