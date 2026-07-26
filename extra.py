import torch
import torch.nn.functional as F
from torch import nn


class feature_filter(nn.Module):
    def __init__(self, kernel_size=7, sigma_initializer=1.0):
        super(feature_filter, self).__init__()

        self.kernel_size = kernel_size
        self.sigma = nn.Parameter(torch.tensor(sigma_initializer), requires_grad=True)

    def forward(self, x):
        _, _, c = x.size()
        device = x.device

        gaussian_kernel = self._generate_gaussian_kernel(self.kernel_size, self.sigma, device)
        gaussian_kernel = gaussian_kernel.expand(c, 1, self.kernel_size)

        x = x.permute(0, 2, 1)  # (B, C, N)
        low_freq = F.conv1d(x, gaussian_kernel, padding=self.kernel_size // 2, groups=c)

        return low_freq.permute(0, 2, 1)  # (B, N, C)

    def _generate_gaussian_kernel(self, kernel_size, sigma, device):
        x = torch.arange(kernel_size, dtype=torch.float32, device=device) - (kernel_size - 1) / 2
        g = torch.exp(-((x ** 2) / (2 * sigma ** 2)))
        g = g / g.sum()
        return g.unsqueeze(0).unsqueeze(0)  # [1, 1, kernel_size]
