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


class DeepSetsInvariant(nn.Module):
    def __init__(
        self,
        input_dim: int,
        phi_layers: list,
        rho_layers: list,
        activ: str,
        aggreg: str,
        dropout: float,
        output_dim: int,
    ):
        super().__init__()
        self.activ = activ
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.phi_layers = list(phi_layers)
        self.rho_layers = list(rho_layers)

        self.phi = self._construct_phi()
        self.agg = self._get_aggregation(aggreg)
        self.rho = self._construct_rho(dropout)

    def _construct_phi(self) -> nn.Sequential:
        phi = nn.Sequential()
        layers = [self.input_dim] + self.phi_layers
        for nlayer in range(len(layers) - 1):
            phi.append(nn.Linear(layers[nlayer], layers[nlayer + 1]))
            phi.append(activ_string_to_torch(self.activ))
        return phi

    def _construct_rho(self, dropout: float) -> nn.Sequential:
        rho = nn.Sequential()
        layers = [self.phi_layers[-1]] + self.rho_layers + [self.output_dim]
        for nlayer in range(len(layers) - 1):
            if 0 < dropout < 1:
                rho.append(nn.Dropout(p=dropout))
            rho.append(nn.Linear(layers[nlayer], layers[nlayer + 1]))
            if nlayer == len(layers) - 2:
                break
            rho.append(activ_string_to_torch(self.activ))
        return rho

    def _get_aggregation(self, aggreg: str):
        aggregations = {"mean": lambda: torch.mean, "max": lambda: torch.max}
        aggregation = aggregations.get(aggreg, lambda: None)()
        if aggregation is None:
            raise ValueError(f"Aggregation {aggreg} not implemented.")
        return aggregation

    def forward(self, x):
        phi_output = self.phi(x)
        agg_output = self.agg(phi_output, dim=1)
        if isinstance(agg_output, tuple):
            agg_output = agg_output[0]
        return self.rho(agg_output)

    def forward_with_hint(self, x):
        phi_output = self.phi(x)
        hint = self.agg(phi_output, dim=1)
        if isinstance(hint, tuple):
            hint = hint[0]
        logits = self.rho(hint)
        return logits, hint
