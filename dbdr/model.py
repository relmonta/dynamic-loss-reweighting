"""Probabilistic LSTM runoff forecast model."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class RunoffLSTM(nn.Module):
    def __init__(
        self,
        in_features: int,
        horizon: int = 30,
        hidden_size: int = 128,
        zero_inflated: bool = False,
        hidden_layers_output: int = 128,
        sigma_floor: float = 1e-3,
        use_future_forcing: bool = False,
        future_in_features: int = 4,
    ):
        super().__init__()
        self.in_features = in_features
        self.horizon = horizon
        self.hidden_size = hidden_size
        self.zero_inflated = zero_inflated
        self.sigma_floor = sigma_floor
        self.use_future_forcing = use_future_forcing
        self.future_in_features = future_in_features
        self.out_dim = 3 if zero_inflated else 2

        self.lstm = nn.LSTM(
            input_size=in_features,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True,
        )
        if self.use_future_forcing:
            self.decoder = nn.LSTM(
                input_size=future_in_features,
                hidden_size=hidden_size,
                num_layers=1,
                batch_first=True,
            )
            self.head = nn.Sequential(
                nn.Linear(hidden_size, hidden_layers_output),
                nn.ReLU(),
                nn.Linear(hidden_layers_output, hidden_layers_output),
                nn.ReLU(),
                nn.Linear(hidden_layers_output, self.out_dim),
            )
        else:
            self.head = nn.Sequential(
                nn.Linear(hidden_size, hidden_layers_output),
                nn.ReLU(),
                nn.Linear(hidden_layers_output, hidden_layers_output),
                nn.ReLU(),
                nn.Linear(hidden_layers_output, horizon * self.out_dim),
            )

    def forward(
        self,
        x: torch.Tensor,
        future_forcings: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        _, (h_n, c_n) = self.lstm(x)
        if self.use_future_forcing:
            if future_forcings is None:
                raise ValueError("future_forcings are required when use_future_forcing=True")
            if future_forcings.shape[1] != self.horizon:
                raise ValueError(
                    f"future_forcings horizon {future_forcings.shape[1]} "
                    f"does not match model horizon {self.horizon}"
                )
            dec_out, _ = self.decoder(future_forcings, (h_n, c_n))
            raw = self.head(dec_out)
        else:
            h_last = h_n[-1]
            raw = self.head(h_last).view(-1, self.horizon, self.out_dim)
        mu = raw[..., 0]
        sigma = F.softplus(raw[..., 1]) + self.sigma_floor
        out = {"mu": mu, "sigma": sigma}
        if self.zero_inflated:
            out["p0"] = torch.sigmoid(raw[..., 2])
        return out
