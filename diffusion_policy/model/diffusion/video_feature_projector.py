import torch
from torch import nn


class Vjepa2VideoFeatureProjector(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(Vjepa2VideoFeatureProjector, self).__init__()
        self.linear = nn.Linear(input_dim, output_dim)

    def forward(self, x):
        return self.linear(x)
