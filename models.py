import torch
import torch.nn as nn

class TerrainEncoder(nn.Module):
    def __init__(self, patch_size: int, latent_dim: int, d_model: int, nhead: int, ff_dim: int, num_layers: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 32, 3, stride=2, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, 3, stride=2, padding=1), nn.ReLU(inplace=True),
        )
        token_hw = patch_size // 8
        self.to_tokens = nn.Conv2d(128, d_model, 1)
        self.pos = nn.Parameter(torch.randn(1, token_hw * token_hw, d_model))
        enc_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=ff_dim, batch_first=True)
        self.tr = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.to_latent = nn.Linear(d_model, latent_dim)

    def forward(self, x):
        h = self.conv(x)
        h = self.to_tokens(h)
        B, C, H, W = h.shape
        t = h.reshape(B, C, H*W).transpose(1, 2)
        t = t + self.pos[:, :t.shape[1], :]
        t = self.tr(t)
        z = self.to_latent(t.mean(dim=1))
        return z

class TerrainDecoder(nn.Module):
    """
    Browser-target decoder: latent -> patch (1,H,W). Export this to ONNX.
    """
    def __init__(self, patch_size: int, latent_dim: int, d_model: int, nhead: int, ff_dim: int,
                 num_decoder_layers: int, num_latent_tokens: int):
        super().__init__()
        self.patch_size = patch_size
        self.latent_to = nn.Linear(latent_dim, d_model)
        self.latent_tokens = nn.Parameter(torch.randn(1, num_latent_tokens, d_model))
        self.out_pos = nn.Parameter(torch.randn(1, patch_size*patch_size, d_model))
        dec_layer = nn.TransformerDecoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=ff_dim, batch_first=True)
        self.tr = nn.TransformerDecoder(dec_layer, num_layers=num_decoder_layers)
        self.to_height = nn.Linear(d_model, 1)

    def forward(self, z):
        B = z.shape[0]
        mem = self.latent_tokens.expand(B, -1, -1) + self.latent_to(z).unsqueeze(1)
        out = self.out_pos.expand(B, -1, -1)
        y = self.tr(tgt=out, memory=mem)
        y = self.to_height(y).view(B, 1, self.patch_size, self.patch_size)
        return y

class TerrainAutoencoder(nn.Module):
    def __init__(self, patch_size: int, latent_dim: int, d_model: int, nhead: int, ff_dim: int,
                 num_encoder_layers: int, num_decoder_layers: int, num_latent_tokens: int):
        super().__init__()
        self.encoder = TerrainEncoder(patch_size, latent_dim, d_model, nhead, ff_dim, num_encoder_layers)
        self.decoder = TerrainDecoder(patch_size, latent_dim, d_model, nhead, ff_dim, num_decoder_layers, num_latent_tokens)

    def forward(self, x):
        z = self.encoder(x)
        y = self.decoder(z)
        return y, z
