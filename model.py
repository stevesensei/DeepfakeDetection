import numpy as np
import torch
import torch.nn as nn

from equalized_layers import EqualizedConv2d, EqualizedLinear, Downscale2d


def leaky_relu(x, alpha=0.2):
    return F_leaky_relu(x, negative_slope=alpha)


F_leaky_relu = nn.functional.leaky_relu


def nf(stage, fmap_base=1024, fmap_decay=1.0, fmap_max=512):
    return min(int(fmap_base / (2.0 ** (stage * fmap_decay))), fmap_max)


class MinibatchStddev(nn.Module):
    def __init__(self, group_size=4):
        super().__init__()
        self.group_size = group_size

    def forward(self, x):
        group_size = min(self.group_size, x.size(0))
        if group_size <= 1:
            return x
        y = x.view(group_size, -1, x.size(1), x.size(2), x.size(3))
        y = y - y.mean(dim=0, keepdim=True)
        y = torch.mean(y * y, dim=0)
        y = torch.sqrt(y + 1e-8)
        y = y.mean(dim=[1, 2, 3], keepdim=True)
        y = y.expand(group_size, -1, x.size(2), x.size(3))
        y = torch.cat([x, y], dim=1)
        y = y.view(x.size(0), -1, x.size(2), x.size(3))
        return y


class C_patch(nn.Module):
    def __init__(
        self,
        num_channels=3,
        resolution=128,
        label_size=0,
        fmap_base=1024,
        fmap_decay=1.0,
        fmap_max=512,
        latent_res=-1,
        mode='postpool',
        switching_res=4,
        use_wscale=True,
        mbstd_group_size=0,
        fused_scale=False,
    ):
        super().__init__()
        self.num_channels = num_channels
        self.resolution = resolution
        self.label_size = label_size
        self.fmap_base = fmap_base
        self.fmap_decay = fmap_decay
        self.fmap_max = fmap_max
        self.latent_res = latent_res
        self.mode = mode
        self.switching_res = switching_res
        self.use_wscale = use_wscale
        self.mbstd_group_size = mbstd_group_size
        self.fused_scale = fused_scale

        self.resolution_log2 = int(np.log2(resolution))
        self.latent_res_log2 = 2 if latent_res == -1 else int(np.log2(latent_res))
        self.switching_res_log2 = int(np.log2(switching_res))

        self.layers = nn.ModuleList()
        self._build_network()

    def _nf(self, stage):
        return nf(stage, self.fmap_base, self.fmap_decay, self.fmap_max)

    def _build_network(self):
        res_log2 = self.resolution_log2
        lat_log2 = self.latent_res_log2
        sw_log2 = self.switching_res_log2
        use_wscale = self.use_wscale

        in_channels = self.num_channels

        for res in range(res_log2, lat_log2 - 1, -1):
            if res > lat_log2:
                if (self.mode == 'postpool' and res > sw_log2) or \
                   (self.mode == 'predownscale' and res <= sw_log2):
                    self.layers.append(EqualizedConv2d(
                        in_channels, self._nf(res - 1), kernel_size=3, gain=np.sqrt(2), use_wscale=use_wscale))
                    self.layers.append(nn.LeakyReLU(negative_slope=0.2))

                    if self.fused_scale:
                        self.layers.append(EqualizedConv2d(
                            in_channels=self._nf(res - 1),
                            out_channels=self._nf(res - 2),
                            kernel_size=3, gain=np.sqrt(2), use_wscale=use_wscale))
                        self.layers.append(nn.LeakyReLU(negative_slope=0.2))
                        self.layers.append(Downscale2d(factor=2))
                    else:
                        self.layers.append(EqualizedConv2d(
                            self._nf(res - 1), self._nf(res - 2), kernel_size=3, gain=np.sqrt(2), use_wscale=use_wscale))
                        self.layers.append(nn.LeakyReLU(negative_slope=0.2))
                        self.layers.append(Downscale2d(factor=2))

                    in_channels = self._nf(res - 2)

                else:
                    self.layers.append(Downscale2d(factor=2))
                    in_channels = in_channels

            else:
                if self.mbstd_group_size > 1:
                    self.layers.append(MinibatchStddev(group_size=self.mbstd_group_size))
                    in_channels = in_channels + 1

                self.layers.append(EqualizedConv2d(
                    in_channels, self._nf(res - 1), kernel_size=3, gain=np.sqrt(2), use_wscale=use_wscale))
                self.layers.append(nn.LeakyReLU(negative_slope=0.2))

                if self.latent_res == -1:
                    self.layers.append(nn.Flatten())
                    flattened_size = self._nf(res - 1) * (2 ** res) * (2 ** res)

                    self.layers.append(EqualizedLinear(
                        flattened_size, max(self._nf(res - 1), self.label_size),
                        gain=np.sqrt(2), use_wscale=use_wscale))
                    self.layers.append(nn.LeakyReLU(negative_slope=0.2))

                    self.layers.append(EqualizedLinear(
                        max(self._nf(res - 1), self.label_size), self.label_size,
                        gain=1.0, use_wscale=use_wscale))
                else:
                    self.layers.append(EqualizedConv2d(
                        self._nf(res - 1), max(self._nf(res - 1), self.label_size),
                        kernel_size=1, gain=np.sqrt(2), use_wscale=use_wscale))
                    self.layers.append(nn.LeakyReLU(negative_slope=0.2))

                    self.layers.append(EqualizedConv2d(
                        max(self._nf(res - 1), self.label_size), self.label_size,
                        kernel_size=1, gain=1.0, use_wscale=use_wscale))

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x