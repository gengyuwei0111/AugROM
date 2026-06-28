import torch.nn as nn
import torch

class FullyNN(nn.Module):
    def __init__(self, d_in: int, d_out: int, hidden=(256, 256), pdrop=0.0):
        super().__init__()
        layers = []
        prev = d_in
        self.linears = []

        for h in hidden:
            linear = nn.Linear(prev, h)
            layers += [linear, nn.Tanh()]
            if pdrop > 0:
                layers += [nn.Dropout(pdrop)]
            self.linears.append(linear)
            prev = h

        final_linear = nn.Linear(prev, d_out)
        layers += [final_linear]
        self.linears.append(final_linear)

        self.net = nn.Sequential(*layers)

        self._initialize_weights()

    def _initialize_weights(self):
        for i, layer in enumerate(self.linears):
            if i == len(self.linears) - 1:
                nn.init.xavier_uniform_(layer.weight, gain=1)
                nn.init.zeros_(layer.bias)
            else:
                nn.init.orthogonal_(
                    layer.weight,
                    gain=nn.init.calculate_gain('tanh')
                )
                nn.init.zeros_(layer.bias)

    def forward(self, x):
        return self.net(x)




class FullyNN_nonlinear(nn.Module):
    def __init__(self, d_in: int, d_out: int, hidden=(256, 256), pdrop=0.0):
        super().__init__()
        layers = []
        prev = d_in
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.GELU()]
            if pdrop > 0:
                layers += [nn.Dropout(pdrop)]
            prev = h
        layers += [nn.Linear(prev, d_out)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):  # x: (N, d_in)
        return self.net(x)


