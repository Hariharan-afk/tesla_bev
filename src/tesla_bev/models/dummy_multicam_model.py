import torch
import torch.nn as nn


class SmallImageEncoder(nn.Module):
    def __init__(self, out_dim: int = 64):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),

            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),

            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),

            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.proj = nn.Linear(64, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)          # [N, 64, 1, 1]
        x = x.flatten(1)              # [N, 64]
        x = self.proj(x)              # [N, out_dim]
        return x


class DummyMultiCamRegressor(nn.Module):
    def __init__(self, feat_dim: int = 64):
        super().__init__()
        self.encoder = SmallImageEncoder(out_dim=feat_dim)
        self.head = nn.Sequential(
            nn.Linear(feat_dim, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 1),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        # images: [B, 6, 3, H, W]
        batch_size, num_cams, channels, height, width = images.shape

        x = images.view(batch_size * num_cams, channels, height, width)
        feats = self.encoder(x)                       # [B*6, feat_dim]
        feats = feats.view(batch_size, num_cams, -1) # [B, 6, feat_dim]

        fused = feats.mean(dim=1)                    # [B, feat_dim]
        out = self.head(fused).squeeze(-1)           # [B]

        return out