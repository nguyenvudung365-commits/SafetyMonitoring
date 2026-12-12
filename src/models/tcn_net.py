"""Kiến trúc checkpoint TCN cũ và bản bàn giao mới của Năng (giữ tên tham số để nạp state_dict).
File này import torch ở mức module: CHỈ được import từ bên trong TCNFallClassifier.__init__ (lazy)."""
import torch.nn as nn
from torch.nn import functional as F
from torch.nn.utils.parametrizations import weight_norm


class Chomp1d(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.size = size

    def forward(self, x):
        return x[:, :, :-self.size].contiguous() if self.size > 0 else x


class TemporalBlock(nn.Module):
    def __init__(self, n_in, n_out, k, dilation, dropout=0.2):
        super().__init__()
        pad = (k - 1) * dilation
        self.net = nn.Sequential(
            nn.Conv1d(n_in, n_out, k, padding=pad, dilation=dilation), Chomp1d(pad), nn.ReLU(), nn.Dropout(dropout),
            nn.Conv1d(n_out, n_out, k, padding=pad, dilation=dilation), Chomp1d(pad), nn.ReLU(), nn.Dropout(dropout),
        )
        self.down = nn.Conv1d(n_in, n_out, 1) if n_in != n_out else None
        self.relu = nn.ReLU()

    def forward(self, x):
        res = x if self.down is None else self.down(x)
        return self.relu(self.net(x) + res)


class TCN(nn.Module):
    def __init__(self, num_inputs=37, channels=(64, 64, 64, 64), num_classes=3, kernel_size=3, dropout=0.2):
        super().__init__()
        layers = []
        for i, out_ch in enumerate(channels):
            in_ch = num_inputs if i == 0 else channels[i - 1]
            layers.append(TemporalBlock(in_ch, out_ch, kernel_size, 2 ** i, dropout))
        self.tcn = nn.Sequential(*layers)
        self.fc = nn.Linear(channels[-1], num_classes)

    def forward(self, x):  # (B, T, F)
        return self.fc(self.tcn(x.transpose(1, 2)).mean(dim=2))


class CausalLayer(nn.Module):
    def __init__(self, n_in, n_out, k, dilation, dropout):
        super().__init__()
        self.pad = (k - 1) * dilation
        self.conv = weight_norm(nn.Conv1d(n_in, n_out, k, dilation=dilation))
        self.act = nn.Sequential(nn.ReLU(), nn.Dropout(dropout))
        self.skip = nn.Conv1d(n_in, n_out, 1) if n_in != n_out else nn.Identity()

    def forward(self, x):
        y = self.act(self.conv(F.pad(x, (self.pad, 0))))
        return F.relu(y + self.skip(x))


class WeightNormTCN(nn.Module):
    def __init__(self, num_inputs, channels, num_classes, kernel_size, dropout):
        super().__init__()
        widths = (num_inputs, *channels)
        self.layers = nn.Sequential(*[
            CausalLayer(n_in, n_out, kernel_size, 2 ** i, dropout)
            for i, (n_in, n_out) in enumerate(zip(widths, channels))
        ])
        self.fc = nn.Linear(channels[-1], num_classes)

    def forward(self, x):  # (B, T, F)
        return self.fc(self.layers(x.transpose(1, 2)).mean(dim=2))
