import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class EqualizedConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, gain=np.sqrt(2), use_wscale=True):
        super().__init__()
        self.kernel_size = kernel_size
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.gain = gain
        self.use_wscale = use_wscale

        fan_in = in_channels * kernel_size * kernel_size
        self.wscale = gain / np.sqrt(fan_in)

        self.weight = nn.Parameter(torch.randn(out_channels, in_channels, kernel_size, kernel_size))
        self.bias = nn.Parameter(torch.zeros(out_channels))

        self._reset_parameters()

    def _reset_parameters(self):
        if self.use_wscale:
            nn.init.normal_(self.weight, mean=0.0, std=1.0)
            with torch.no_grad():
                self.weight.mul_(self.wscale)
        else:
            std = self.gain / np.sqrt(self.in_channels * self.kernel_size * self.kernel_size)
            nn.init.normal_(self.weight, mean=0.0, std=std)
        nn.init.zeros_(self.bias)

    def forward(self, x):
        if self.kernel_size > 1:
            x = F.pad(x, (self.kernel_size // 2,) * 4, mode='reflect')
        return F.conv2d(x, self.weight, bias=self.bias, stride=1, padding=0)


class EqualizedLinear(nn.Module):
    def __init__(self, in_features, out_features, gain=np.sqrt(2), use_wscale=True):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.gain = gain
        self.use_wscale = use_wscale

        fan_in = in_features
        self.wscale = gain / np.sqrt(fan_in)

        self.weight = nn.Parameter(torch.randn(out_features, in_features))
        self.bias = nn.Parameter(torch.zeros(out_features))

        self._reset_parameters()

    def _reset_parameters(self):
        if self.use_wscale:
            nn.init.normal_(self.weight, mean=0.0, std=1.0)
            with torch.no_grad():
                self.weight.mul_(self.wscale)
        else:
            std = self.gain / np.sqrt(self.in_features)
            nn.init.normal_(self.weight, mean=0.0, std=std)
        nn.init.zeros_(self.bias)

    def forward(self, x):
        if x.dim() > 2:
            x = x.view(x.size(0), -1)
        return F.linear(x, self.weight, bias=self.bias)


class Downscale2d(nn.Module):
    def __init__(self, factor=2):
        super().__init__()
        self.factor = factor

    def forward(self, x):
        if self.factor == 1:
            return x
        return F.avg_pool2d(x, kernel_size=self.factor, stride=self.factor, padding=0)