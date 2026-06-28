import torch.nn as nn
import torch
class FullyNN(nn.Module):
    def __init__(self, d_in: int, d_out: int, hidden=(256, 256), pdrop=0.0):
        super().__init__()
        layers = []
        prev = d_in
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.Tanh()]
            if pdrop > 0:
                layers += [nn.Dropout(pdrop)]
            prev = h
        layers += [nn.Linear(prev, d_out)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):            # x: (N, d_in)
        return self.net(x)           # -> (N, d_out)


