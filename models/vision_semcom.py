"""Vision semantic communication models for tomato-leaf classification."""

from __future__ import annotations

from typing import Dict, Optional

import torch
from torch import nn
import torch.nn.functional as F

try:
    import torchvision.models as tv_models
except Exception as exc:  # pragma: no cover
    tv_models = None
    _TORCHVISION_MODEL_ERROR = exc
else:
    _TORCHVISION_MODEL_ERROR = None

from .token_gate import TokenGate
from .quantizer import StraightThroughUniformQuantizer


class SimpleCNNBackbone(nn.Module):
    def __init__(self, out_channels: int = 256) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, 3, stride=2, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.Conv2d(128, out_channels, 3, stride=2, padding=1), nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True),
        )
        self.out_channels = out_channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.features(x)


class VisionBackbone(nn.Module):
    def __init__(self, name: str = "resnet18", pretrained: bool = False) -> None:
        super().__init__()
        name = name.lower()
        self.name = name
        if name == "simple_cnn":
            self.net = SimpleCNNBackbone(out_channels=256)
            self.out_channels = self.net.out_channels
        elif name == "resnet18":
            if tv_models is None:
                raise ImportError(f"torchvision.models import failed: {_TORCHVISION_MODEL_ERROR}")
            weights = tv_models.ResNet18_Weights.DEFAULT if pretrained else None
            m = tv_models.resnet18(weights=weights)
            self.net = nn.Sequential(
                m.conv1, m.bn1, m.relu, m.maxpool,
                m.layer1, m.layer2, m.layer3, m.layer4,
            )
            self.out_channels = 512
        elif name == "mobilenet_v3_small":
            if tv_models is None:
                raise ImportError(f"torchvision.models import failed: {_TORCHVISION_MODEL_ERROR}")
            weights = tv_models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
            m = tv_models.mobilenet_v3_small(weights=weights)
            self.net = m.features
            self.out_channels = self._infer_out_channels()
        else:
            raise ValueError("Unsupported backbone. Use simple_cnn, resnet18, or mobilenet_v3_small.")

    def _infer_out_channels(self) -> int:
        was_training = self.net.training
        self.net.eval()
        with torch.no_grad():
            y = self.net(torch.zeros(1, 3, 224, 224))
        self.net.train(was_training)
        return int(y.shape[1])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TokenProjector(nn.Module):
    def __init__(self, in_channels: int, token_dim: int = 128, grid_size: int = 7) -> None:
        super().__init__()
        self.grid_size = int(grid_size)
        self.num_tokens = self.grid_size * self.grid_size
        self.proj = nn.Conv2d(in_channels, token_dim, kernel_size=1)
        self.norm = nn.LayerNorm(token_dim)

    def forward(self, feature_map: torch.Tensor) -> torch.Tensor:
        # adaptive_avg_pool2d has no deterministic CUDA backward, which breaks
        # seed reproducibility.  Both shortcuts below are numerically identical
        # to it and keep the same-seed runs bit-for-bit reproducible.
        h, w = feature_map.shape[-2:]
        if (h, w) == (self.grid_size, self.grid_size):
            x = feature_map
        elif h % self.grid_size == 0 and w % self.grid_size == 0:
            x = F.avg_pool2d(feature_map, kernel_size=(h // self.grid_size, w // self.grid_size))
        else:
            x = F.adaptive_avg_pool2d(feature_map, output_size=(self.grid_size, self.grid_size))
        x = self.proj(x)
        x = x.flatten(2).transpose(1, 2).contiguous()
        return self.norm(x)


class SemanticBottleneck(nn.Module):
    def __init__(self, token_dim: int = 128, channel_dim: int = 32, eps: float = 1e-8) -> None:
        super().__init__()
        self.tx = nn.Sequential(nn.LayerNorm(token_dim), nn.Linear(token_dim, channel_dim))
        self.rx = nn.Sequential(nn.LayerNorm(channel_dim), nn.Linear(channel_dim, token_dim), nn.GELU())
        self.eps = float(eps)

    def encode(self, tokens: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        s = self.tx(tokens)
        if mask is not None:
            s = s * mask.unsqueeze(-1)
        power = s.pow(2).mean(dim=(1, 2), keepdim=True).clamp_min(self.eps)
        return s / torch.sqrt(power)

    def decode(self, rx_signal: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        z_hat = self.rx(rx_signal)
        if mask is not None:
            z_hat = z_hat * mask.unsqueeze(-1)
        return z_hat


class TaskDecoder(nn.Module):
    def __init__(self, token_dim: int, num_classes: int, hidden_dim: int = 256, dropout: float = 0.1) -> None:
        super().__init__()
        self.refiner = nn.Sequential(
            nn.LayerNorm(token_dim),
            nn.Linear(token_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, token_dim),
        )
        self.classifier = nn.Sequential(
            nn.LayerNorm(token_dim),
            nn.Linear(token_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, tokens: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        z = self.refiner(tokens) + tokens
        if mask is None:
            pooled = z.mean(dim=1)
        else:
            denom = mask.sum(dim=1, keepdim=True).clamp_min(1.0)
            pooled = (z * mask.unsqueeze(-1)).sum(dim=1) / denom
        return self.classifier(pooled)


class TomatoClassifier(nn.Module):
    """Pure vision classifier baseline without channel and semantic bottleneck."""

    def __init__(self, num_classes: int, backbone: str = "resnet18", pretrained: bool = False, hidden_dim: int = 256) -> None:
        super().__init__()
        self.backbone = VisionBackbone(name=backbone, pretrained=pretrained)
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.LayerNorm(self.backbone.out_channels),
            nn.Linear(self.backbone.out_channels, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, image: torch.Tensor, *_, **__) -> Dict[str, torch.Tensor]:
        features = self.backbone(image)
        logits = self.head(features)
        return {"logits": logits}


class VisionSemCom(nn.Module):
    def __init__(
        self,
        num_classes: int,
        channel: nn.Module,
        backbone: str = "resnet18",
        pretrained: bool = False,
        token_dim: int = 128,
        channel_dim: int = 32,
        grid_size: int = 7,
        use_gate: bool = False,
        use_csi: bool = False,
        csi_dim: int = 4,
        gate_hidden_dim: int = 128,
        top_k: Optional[int] = None,
        bits_per_token: int = 4,
        quantizer_enabled: bool = False,
        quantizer_clip_value: float = 2.5,
        gate_soft_train: bool = True,
        random_select: bool = False,
        decoder_hidden_dim: int = 256,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.channel = channel
        self.backbone = VisionBackbone(name=backbone, pretrained=pretrained)
        self.projector = TokenProjector(self.backbone.out_channels, token_dim=token_dim, grid_size=grid_size)
        self.bottleneck = SemanticBottleneck(token_dim=token_dim, channel_dim=channel_dim)
        self.decoder = TaskDecoder(token_dim=token_dim, num_classes=num_classes, hidden_dim=decoder_hidden_dim, dropout=dropout)
        self.bits_per_token = int(bits_per_token)
        self.use_gate = bool(use_gate)
        self.num_tokens = self.projector.num_tokens
        self.top_k = top_k if top_k is not None else self.num_tokens
        self.quantizer = StraightThroughUniformQuantizer(
            bits=bits_per_token,
            clip_value=quantizer_clip_value,
            enabled=quantizer_enabled,
        )
        if self.use_gate:
            self.gate = TokenGate(
                token_dim=token_dim,
                csi_dim=csi_dim,
                hidden_dim=gate_hidden_dim,
                use_csi=use_csi,
                top_k=self.top_k,
                soft_train=gate_soft_train,
                random_select=random_select,
            )
        else:
            self.gate = None

    def forward(
        self,
        image: torch.Tensor,
        csi: Optional[Dict[str, torch.Tensor]] = None,
        fixed_snr_db: Optional[float] = None,
    ) -> Dict[str, torch.Tensor]:
        if csi is None:
            csi = self.channel.sample_csi(image.shape[0], image.device, fixed_snr_db=fixed_snr_db)
        features = self.backbone(image)
        tokens = self.projector(features)
        if self.gate is None:
            alpha = torch.ones(tokens.shape[:2], device=tokens.device, dtype=tokens.dtype)
            mask_hard = alpha
            mask_effective = alpha
        else:
            gate_out = self.gate(tokens, csi=csi)
            alpha = gate_out["alpha"]
            mask_hard = gate_out["mask_hard"]
            mask_effective = gate_out["mask_effective"]

        masked_tokens = tokens * mask_effective.unsqueeze(-1)
        tx_signal = self.bottleneck.encode(masked_tokens, mask=mask_effective)
        tx_signal = self.quantizer(tx_signal)
        rx_signal = self.channel(tx_signal, csi=csi)
        # Suppress receiver observations at intentionally untransmitted token positions.
        rx_signal_masked = rx_signal * mask_hard.unsqueeze(-1)
        rx_tokens = self.bottleneck.decode(rx_signal_masked, mask=mask_hard)
        logits = self.decoder(rx_tokens, mask=mask_hard)

        rate_soft = alpha.sum(dim=1) * float(self.bits_per_token)
        rate_hard = mask_hard.sum(dim=1) * float(self.bits_per_token)
        return {
            "logits": logits,
            "tokens": tokens,
            "masked_tokens": masked_tokens,
            "rx_tokens": rx_tokens,
            "mask_scores": alpha,
            "mask_hard": mask_hard,
            "mask_effective": mask_effective,
            "rate": rate_hard,
            "rate_soft": rate_soft,
            "tx_signal": tx_signal,
            "rx_signal": rx_signal,
            "csi": csi,
        }


def build_model(cfg: dict, num_classes: int, channel: Optional[nn.Module] = None) -> nn.Module:
    model_cfg = cfg.get("model", cfg)
    model_type = str(model_cfg.get("type", "semcom")).lower()
    if model_type == "digital_semcom":
        from .digital_vision_semcom import build_digital_model
        if channel is None:
            raise ValueError("DigitalVisionSemCom requires a channel module.")
        return build_digital_model(cfg, num_classes=num_classes, channel=channel)
    if model_type in {"classifier", "baseline_classifier"}:
        return TomatoClassifier(
            num_classes=num_classes,
            backbone=model_cfg.get("backbone", "resnet18"),
            pretrained=bool(model_cfg.get("pretrained", False)),
            hidden_dim=int(model_cfg.get("hidden_dim", 256)),
        )
    if channel is None:
        raise ValueError("VisionSemCom requires a channel module.")
    gate_cfg = model_cfg.get("gate", {})
    quant_cfg = model_cfg.get("quantizer", {})
    return VisionSemCom(
        num_classes=num_classes,
        channel=channel,
        backbone=model_cfg.get("backbone", "resnet18"),
        pretrained=bool(model_cfg.get("pretrained", False)),
        token_dim=int(model_cfg.get("token_dim", 128)),
        channel_dim=int(model_cfg.get("channel_dim", 32)),
        grid_size=int(model_cfg.get("grid_size", 7)),
        use_gate=bool(gate_cfg.get("enabled", False)),
        use_csi=bool(gate_cfg.get("use_csi", False)),
        csi_dim=int(model_cfg.get("csi_dim", cfg.get("channel", {}).get("csi_dim", 4))),
        gate_hidden_dim=int(gate_cfg.get("hidden_dim", 128)),
        top_k=gate_cfg.get("top_k", None),
        bits_per_token=int(model_cfg.get("bits_per_token", 4)),
        quantizer_enabled=bool(quant_cfg.get("enabled", False)),
        quantizer_clip_value=float(quant_cfg.get("clip_value", 2.5)),
        gate_soft_train=bool(gate_cfg.get("soft_train", True)),
        random_select=bool(gate_cfg.get("random_select", False)),
        decoder_hidden_dim=int(model_cfg.get("decoder_hidden_dim", 256)),
        dropout=float(model_cfg.get("dropout", 0.1)),
    )
