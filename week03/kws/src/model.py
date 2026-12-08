from typing import List

import torch
import torch.nn.functional as F

class ResidualBlock1d(torch.nn.Module):
    def __init__(self, block, activation):
        super().__init__()
        self.block = block
        self.activation = activation
        self.res_scale = torch.nn.Parameter(torch.tensor(0.0))

    def forward(self, x):
        residual = x
        out = self.block(x)
        residual = torch.nn.functional.adaptive_avg_pool1d(residual, output_size=out.shape[-1],)
        scale = torch.tanh(self.res_scale)
        out = out + scale * residual
        return self.activation(out)

class SharedTemporalResidual1d(torch.nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()

        self.conv = torch.nn.Conv2d(
            in_channels=1,
            out_channels=1,
            kernel_size=(1, kernel_size),
            padding=(0, kernel_size // 2),
            bias=False,
        )
        
        torch.nn.init.zeros_(self.conv.weight)
        self.scale = torch.nn.Parameter(
            torch.tensor(1.0)
        )

    def forward(self, x):
        y = x.unsqueeze(1)
        y = self.conv(y)
        y = y.squeeze(1)
        return x + self.scale * y

class AvgMaxLocalPool1d(torch.nn.Module):
    def __init__(self, kernel_size):
        super().__init__()

        self.avg_pool = torch.nn.AvgPool1d(
            kernel_size=kernel_size,
            ceil_mode=True,
        )

        self.max_pool = torch.nn.MaxPool1d(
            kernel_size=kernel_size,
            ceil_mode=True,
        )

    def forward(self, x):
        avg = self.avg_pool(x)
        max_value = self.max_pool(x)

        return 0.5 * (avg + max_value)

class AvgMaxPool1d(torch.nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.alpha = torch.nn.Parameter(torch.zeros(1, channels, 1))
    
    def forward(self, x):
        avg = torch.mean(x, dim=-1, keepdim=True,)
        max_value = torch.amax(x, dim=-1, keepdim=True,)
        weight = torch.sigmoid(self.alpha)
        return (weight * avg + (1.0 - weight) * max_value)

class Conv1dNet(torch.nn.Module):
    def __init__(
        self,
        pool_sizes: List[int],
        in_features: int,
        n_classes: int,
        kernels: List[int],
        temporal_kernels: List[int],
        strides: List[int],
        channels: List[int],
        activation: torch.nn.Module,
        hidden_size: int,
    ):
        super().__init__()

        features = in_features

        module_list = []

        for kernel_size, stride, pool_size, chs, temporal_kernel in zip(kernels, strides, pool_sizes, channels, temporal_kernels):

            block = torch.nn.Sequential(
                torch.nn.Conv1d(
                    in_channels=features,
                    out_channels=chs,
                    kernel_size=kernel_size,
                    stride=stride,
                    padding=kernel_size // 2,
                    groups=chs,
                    bias=False,
                ),
                torch.nn.BatchNorm1d(num_features=chs),
                activation,
                torch.nn.Conv1d(
                    in_channels=chs,
                    out_channels=chs,
                    kernel_size=1,
                    bias=False,
                ),
                torch.nn.BatchNorm1d(num_features=chs),
                activation,
                SharedTemporalResidual1d(kernel_size=temporal_kernel),
                AvgMaxLocalPool1d(kernel_size=pool_size),
            )

            module_list.append(
                ResidualBlock1d(
                    block=block,
                    activation=activation,
                )
            )

            features = chs

        module_list.extend(
            [
                AvgMaxPool1d(features),
                torch.nn.Flatten(),
                torch.nn.Linear(features, hidden_size),
                activation,
                torch.nn.Linear(hidden_size, n_classes),
                torch.nn.LogSoftmax(-1),
            ]
        )

        self.model = torch.nn.Sequential(*module_list)

    def forward(self, spectrogram: torch.Tensor) -> torch.Tensor:
        return self.model(spectrogram)
