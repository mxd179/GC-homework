import torch
import torch.nn as nn

class PatchNet(nn.Module):
    """
    Input:
        x: [B, N, 6], xyz + estimated normal

    Output:
        logits: [B, N, 2], keep / flip
    """

    def __init__(self, in_channels=6, hidden=128):
        super().__init__()

        self.local_mlp = nn.Sequential(
            nn.Linear(in_channels, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),

            nn.Linear(64, hidden),
            nn.BatchNorm1d(hidden),
            nn.ReLU(inplace=True),

            nn.Linear(hidden, hidden),
            nn.BatchNorm1d(hidden),
            nn.ReLU(inplace=True),
        )

        self.head = nn.Sequential(
            nn.Linear(hidden * 2, hidden),
            nn.BatchNorm1d(hidden),
            nn.ReLU(inplace=True),

            nn.Linear(hidden, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),

            nn.Linear(64, 2),
        )

    def _linear_bn_relu(self, seq, x):
        b, n, c = x.shape
        x = x.reshape(b * n, c)

        for layer in seq:
            x = layer(x)

        c2 = x.shape[-1]
        return x.reshape(b, n, c2)

    def forward(self, x):
        # x: [B, N, 6]
        feat = self._linear_bn_relu(self.local_mlp, x)

        global_feat = feat.max(dim=1, keepdim=True).values
        global_feat = global_feat.expand(-1, feat.shape[1], -1)

        out = torch.cat([feat, global_feat], dim=-1)
        logits = self._linear_bn_relu(self.head, out)

        return logits