import torch
import torch.nn as nn


def activ_string_to_torch(activ: str):
    activations = {
        "relu": lambda: nn.ReLU(inplace=True),
        "tanh": lambda: nn.Tanh(),
        "sigmoid": lambda: nn.Sigmoid(),
        "leaky_relu": lambda: nn.LeakyReLU(),
    }
    activation = activations.get(activ, lambda: None)()
    if activation is None:
        raise ValueError(f"Activation {activ} not implemented.")
    return activation


class MLPBasic(nn.Module):
    def __init__(self, input_dim: int, layers: list, output_dim: int, activ: str):
        super().__init__()
        self.activ = activ
        self.input_dim = input_dim
        self.layers = list(layers)
        self.output_dim = output_dim
        self._construct_mlp()

    def _construct_mlp(self):
        all_layers = [self.input_dim] + self.layers + [self.output_dim]
        self.mlp = nn.Sequential()
        for nlayer in range(len(all_layers) - 1):
            self.mlp.add_module(
                f"linear_{nlayer}",
                nn.Linear(all_layers[nlayer], all_layers[nlayer + 1]),
            )
            if nlayer < len(all_layers) - 2:
                self.mlp.add_module(
                    f"activation_{nlayer}", activ_string_to_torch(self.activ)
                )

    def forward(self, x):
        x = torch.flatten(x, start_dim=1)
        return self.mlp(x)

    def forward_with_guided(self, x, guided_idx: int = 3):
        x = torch.flatten(x, start_dim=1)
        guided = None
        for i, layer in enumerate(self.mlp):
            x = layer(x)
            if i == guided_idx:
                guided = x
        return x, guided
