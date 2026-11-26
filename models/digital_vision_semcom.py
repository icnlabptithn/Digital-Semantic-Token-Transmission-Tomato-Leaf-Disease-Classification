"""DigitalVisionSemCom — end-to-end digital semantic communication model.

Pipeline (Section III of the paper):
    image → backbone → projector → [gate] → selected tokens
    → bottleneck.encode → u [B, K, channel_dim]
    → VQCodebook (Eq. 2) → q_indices [B, K]
    → index_to_bits (Eq. 3-4) → bits [B, K*b]
    → repetition_encode (Eq. 5) → coded_bits [B, K*b*rho]
    → modulate (Eq. 6) → symbols [B, N_sym]
    → channel (AWGN or TR38901 TDL) → noisy symbols + csi_dict
    → demodulate → bits_rx [B, N_sym*m]
    → repetition_decode → bits_dec [B, K*b]
    → bits_to_index → q_hat_indices [B, K]
    → VQ.lookup → e_hat [B, K, channel_dim]
    → bottleneck.decode → rx_tokens [B, K, token_dim]
    → TaskDecoder → logits [B, num_classes]

Train mode (train_receiver='soft'):
    Classifier uses VQ straight-through q_hat so gradients flow from loss
    back through the codebook and encoder. Digital link runs under no_grad
    and is used for BER/IER metrics only.

Eval / debug mode (train_receiver='hard'):
    Full hard digital pipeline. No special gradient routing.

Default config (Section VII): top_k=24, num_codes=256, modulation='qpsk',
    repetition=1, channel=TDL-C, source_bits = 24*8 = 192.
"""

from __future__ import annotations

import math
import random
from typing import Dict, Optional, Union

import torch
from torch import nn

from .vision_semcom import VisionBackbone, TokenProjector, SemanticBottleneck, TaskDecoder
from .vq_codebook import VQCodebook
from .token_gate import TokenGate

from digital.bit_utils import bits_per_code, index_to_bits, bits_to_index
from digital.modem import modulate, demodulate, bits_per_symbol
from digital.coding import repetition_encode, repetition_decode


class DigitalVisionSemCom(nn.Module):
    """Digital semantic communication model for vision-based tomato leaf classification.

    Args:
        num_classes:              Number of output classes (e.g. 8 for the PlantDoc tomato subset).
        channel:                  Instantiated channel module (AWGNChannel or TR38901Rel19TDLChannel).
        backbone:                 Backbone name — 'simple_cnn', 'resnet18', 'mobilenet_v3_small'.
        pretrained:               Load ImageNet weights for torchvision backbones.
        token_dim:                Token embedding dimension (projector output).
        channel_dim:              Channel / codebook embedding dimension.
        grid_size:                Spatial pooling grid (grid_size x grid_size tokens).
        num_codes:                Codebook size M; bits_per_code = ceil(log2 M).
        commitment_loss_weight:   VQ-VAE beta for commitment loss.
        modulation:               'bpsk' | 'qpsk' | '16qam'.
        repetition:               Repetition factor rho in {1, 2, 4}.
        use_gate:                 Enable CSI-aware token gate.
        use_csi:                  Pass CSI vector to gate scorer.
        csi_dim:                  CSI vector length (must match channel output).
        gate_hidden_dim:          Hidden units in gate MLP.
        top_k:                    Tokens selected by gate (K for digital pipeline).
        gate_soft_train:          Use soft straight-through in gate during training.
        decoder_hidden_dim:       Hidden dim of TaskDecoder MLP.
        dropout:                  Dropout in decoder.
        train_receiver:           'soft' (STE gradients) | 'hard' (full pipeline).
    """

    def __init__(
        self,
        num_classes: int,
        channel: nn.Module,
        backbone: str = "resnet18",
        pretrained: bool = False,
        token_dim: int = 128,
        channel_dim: int = 32,
        grid_size: int = 7,
        num_codes: int = 256,
        commitment_loss_weight: float = 0.25,
        modulation: str = "qpsk",
        repetition: int = 1,
        use_gate: bool = True,
        use_csi: bool = False,
        csi_repr: str = "full",
        csi_dim: int = 4,
        gate_hidden_dim: int = 128,
        top_k: int = 24,
        gate_soft_train: bool = True,
        gate_select_mode: str = "learned",
        gate_trainable: bool = False,
        decoder_hidden_dim: int = 256,
        dropout: float = 0.1,
        train_receiver: str = "soft",
        snr_min_db: float = -5.0,
        snr_max_db: float = 20.0,
    ) -> None:
        super().__init__()
        self.channel = channel
        self.train_receiver = str(train_receiver)
        self.snr_min_db = float(snr_min_db)
        self.snr_max_db = float(snr_max_db)
        self.modulation = str(modulation).lower()
        self.repetition = int(repetition)
        self.num_codes = int(num_codes)
        self.top_k = int(top_k)
        self.csi_dim = int(csi_dim)
        self.use_gate = bool(use_gate)
        self.csi_repr = str(csi_repr)
        if self.csi_repr not in ("full", "snr_only", "shuffled", "none"):
            raise ValueError(
                f"csi_repr must be one of full/snr_only/shuffled/none, got '{csi_repr}'"
            )

        self._b = bits_per_code(num_codes)   # ceil(log2 M): bits per code index
        self._m = bits_per_symbol(self.modulation)  # bits per modulated symbol

        self.backbone = VisionBackbone(name=backbone, pretrained=pretrained)
        self.projector = TokenProjector(
            self.backbone.out_channels, token_dim=token_dim, grid_size=grid_size
        )
        self.bottleneck = SemanticBottleneck(token_dim=token_dim, channel_dim=channel_dim)
        self.vq = VQCodebook(
            num_codes=num_codes,
            dim=channel_dim,
            commitment_loss_weight=commitment_loss_weight,
        )
        self.task_decoder = TaskDecoder(
            token_dim=token_dim,
            num_classes=num_classes,
            hidden_dim=decoder_hidden_dim,
            dropout=dropout,
        )

        # Selection is a top-K over integer indices, which carries no gradient, so
        # by default the scorer never receives one and stays at its initialisation.
        # gate_trainable routes the straight-through mask into the selected tokens
        # so the scorer is actually learned. It is off by default because the
        # published results were produced with the frozen scorer.
        self.gate_trainable = bool(gate_trainable)

        if self.use_gate:
            self.gate = TokenGate(
                token_dim=token_dim,
                csi_dim=csi_dim,
                hidden_dim=gate_hidden_dim,
                use_csi=use_csi,
                top_k=top_k,
                soft_train=gate_soft_train,
                select_mode=gate_select_mode,
            )
        else:
            self.gate = None

    # ── transmitter-side CSI ──────────────────────────────────────────────────

    def _gate_csi(
        self,
        snr_db: Union[float, torch.Tensor],
        batch_size: int,
        device: torch.device,
    ) -> Dict[str, torch.Tensor]:
        """CSI handed to the transmitter-side gate.

        Built from the configured channel and the target SNR — both known before
        transmission — so conditioning the gate on it stays causal. The channel
        output is never used here.

        csi_repr selects the ablation arm:
            full      full 4-dim vector
            snr_only  reduced representation, SNR dimension only
            shuffled  attribution control: CSI drawn from the same marginal
                      distribution but independent of the SNR actually used, so
                      any surviving gain cannot be credited to channel state
            none      no CSI (zeros)
        """
        if self.csi_repr == "none" or not hasattr(self.channel, "sample_csi"):
            return {"csi_vec": torch.zeros(batch_size, self.csi_dim, device=device)}

        if self.csi_repr == "shuffled":
            surrogate = torch.empty(batch_size, device=device).uniform_(
                self.snr_min_db, self.snr_max_db
            )
            csi_vec = self.channel.sample_csi(surrogate, batch_size, device)["csi_vec"]
        else:
            csi_vec = self.channel.sample_csi(snr_db, batch_size, device)["csi_vec"]

        if self.csi_repr == "snr_only":
            reduced = torch.zeros_like(csi_vec)
            reduced[:, 3] = csi_vec[:, 3]
            csi_vec = reduced

        return {"csi_vec": csi_vec}

    # ── forward ───────────────────────────────────────────────────────────────

    def forward(
        self,
        image: torch.Tensor,
        snr_db: Union[float, torch.Tensor, None] = None,
        csi_in: Optional[Dict[str, torch.Tensor]] = None,
        fixed_snr_db: Optional[float] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            image:        Float tensor [B, 3, H, W].
            snr_db:       Scalar or Tensor[B] — channel SNR in dB.
                          If None, random SNR is sampled from [snr_min_db, snr_max_db]
                          during training; snr_max_db is used during eval.
            csi_in:       Optional pre-computed CSI dict (used to seed the gate scorer).
            fixed_snr_db: Alias for snr_db used by evaluate() in performance_tomato.py.

        Returns dict with keys:
            logits          [B, num_classes]
            q_indices       [B, K]  — transmitted code indices
            q_hat_indices   [B, K]  — recovered code indices (after hard digital link)
            ber             scalar  — channel bit error rate (on coded bits)
            ier             scalar  — index error rate (token-level)
            channel_symbols int     — N_sym = ceil(coded_bits / m)
            source_bits     int     — K * b
            coded_bits      int     — rho * K * b
            gate_alpha      [B, K_total]  — gate importance scores
            vq_loss         scalar  — codebook + commitment loss
            csi             dict    — csi_dict returned by channel
        """
        # Resolve SNR: fixed_snr_db > explicit snr_db > auto-sample
        if fixed_snr_db is not None:
            snr_db = float(fixed_snr_db)
        elif snr_db is None:
            if self.training:
                snr_db = random.uniform(self.snr_min_db, self.snr_max_db)
            else:
                snr_db = self.snr_max_db   # use max SNR for eval when unspecified

        B = image.shape[0]
        device = image.device

        # ── 1. Backbone + projector ───────────────────────────────────────────
        features = self.backbone(image)     # [B, C, H, W]
        tokens = self.projector(features)   # [B, K_total, token_dim]
        K_total = tokens.shape[1]
        token_dim_sz = tokens.shape[2]

        # ── 2. Gate: select K = top_k tokens ─────────────────────────────────
        if self.gate is not None:
            if not self.gate.use_csi:
                gate_csi = None          # scorer ignores CSI in this ablation arm
            elif csi_in is not None:
                gate_csi = csi_in
            else:
                gate_csi = self._gate_csi(snr_db, B, device)
            gate_out = self.gate(tokens, csi=gate_csi)
            alpha = gate_out["alpha"]           # [B, K_total]
            mask_hard = gate_out["mask_hard"]   # [B, K_total] — {0,1} with top_k ones

            # Get indices of selected tokens (positions of the 1s in mask_hard).
            # topk on {0,1} mask returns indices of the 1-valued entries.
            topk_idx = torch.topk(mask_hard, k=self.top_k, dim=1).indices   # [B, K]

            sel_exp = topk_idx.unsqueeze(-1).expand(-1, -1, token_dim_sz)
            tokens_sel = torch.gather(tokens, 1, sel_exp)   # [B, K, token_dim]

            if self.gate_trainable:
                # Straight-through: the factor is exactly 1.0 in the forward pass,
                # so the transmitted tokens are unchanged, but the backward pass
                # now reaches the scorer through alpha.
                eff = torch.gather(gate_out["mask_effective"], 1, topk_idx)  # [B, K]
                tokens_sel = tokens_sel * eff.unsqueeze(-1)
        else:
            alpha = torch.ones(B, K_total, device=device)
            topk_idx = None
            tokens_sel = tokens                              # [B, K_total, token_dim]

        K = tokens_sel.shape[1]   # top_k (gate on) or K_total (gate off)

        # ── 3. Semantic bottleneck: token_dim → channel_dim ──────────────────
        u = self.bottleneck.encode(tokens_sel)   # [B, K, channel_dim]

        # ── 4. VQ codebook ───────────────────────────────────────────────────
        vq_out = self.vq(u)
        q_indices = vq_out["q_indices"]    # [B, K]  long — nearest code index
        q_hat = vq_out["q_hat"]            # [B, K, channel_dim]  straight-through
        vq_loss = vq_out["vq_loss"]

        # ── 5. Digital transmitter ────────────────────────────────────────────
        b = self._b                               # bits per code index: ceil(log2 M)
        rho = self.repetition
        m = self._m                               # bits per modulated symbol
        source_bits = K * b
        coded_bits = rho * source_bits
        n_sym = math.ceil(coded_bits / m)

        bits_tx = index_to_bits(q_indices, b)         # [B, K*b]  float {0,1}
        coded_tx = repetition_encode(bits_tx, rho)    # [B, K*b*rho]

        # Pad to n_sym*m so modulate receives length divisible by m.
        pad_len = n_sym * m - coded_bits
        if pad_len > 0:
            coded_tx_pad = torch.cat(
                [coded_tx, torch.zeros(B, pad_len, device=device, dtype=coded_tx.dtype)],
                dim=1,
            )
        else:
            coded_tx_pad = coded_tx

        symbols = modulate(coded_tx_pad, self.modulation)   # [B, n_sym]  complex64

        # ── 6. Channel ───────────────────────────────────────────────────────
        _soft_train = self.training and self.train_receiver == "soft"
        if _soft_train:
            with torch.no_grad():
                noisy_symbols, csi_dict = self.channel(symbols, snr_db)
        else:
            noisy_symbols, csi_dict = self.channel(symbols, snr_db)

        # ── 7. Hard receiver ─────────────────────────────────────────────────
        bits_rx_full = demodulate(noisy_symbols, self.modulation)  # [B, n_sym*m]
        bits_rx = bits_rx_full[:, :coded_bits]                     # [B, K*b*rho]
        bits_dec = repetition_decode(bits_rx, rho)                  # [B, K*b]
        # Clamp decoded indices to valid range [0, M-1] (bit errors can exceed M-1)
        q_hat_indices = bits_to_index(bits_dec, b).clamp(0, self.num_codes - 1)  # [B, K]

        # ── 8. BER and IER ───────────────────────────────────────────────────
        # BER: fraction of coded bits in error at the channel output
        bits_tx_coded = repetition_encode(bits_tx, rho)  # [B, K*b*rho]
        ber = (bits_tx_coded.round().long() != bits_rx.round().long()).float().mean()
        # IER: fraction of code indices in error after repetition decoding
        ier = (q_indices != q_hat_indices).float().mean()

        # ── 9. Receiver-side reconstruction ──────────────────────────────────
        e_hat = self.vq.lookup(q_hat_indices)          # [B, K, channel_dim]
        rx_tokens_sel = self.bottleneck.decode(e_hat)  # [B, K, token_dim]

        # ── 10. Classifier ───────────────────────────────────────────────────
        if _soft_train:
            # Soft (STE) path: use q_hat whose gradient flows back through VQ
            # and the encoder (backbone+projector). No gradient through channel.
            q_hat_dec = self.bottleneck.decode(q_hat)  # [B, K, token_dim]
            logits = self.task_decoder(q_hat_dec)
        else:
            # Hard path: classify from reconstructed tokens (eval / debug).
            logits = self.task_decoder(rx_tokens_sel)

        return {
            "logits":          logits,
            "q_indices":       q_indices,
            "q_hat_indices":   q_hat_indices,
            "ber":             ber,
            "ier":             ier,
            "channel_symbols": n_sym,
            "source_bits":     source_bits,
            "coded_bits":      coded_bits,
            "gate_alpha":      alpha,
            "vq_loss":         vq_loss,
            "csi":             csi_dict,
        }


# ── Factory ───────────────────────────────────────────────────────────────────

def build_digital_model(
    cfg: dict,
    num_classes: int,
    channel: nn.Module,
) -> DigitalVisionSemCom:
    """Build DigitalVisionSemCom from a YAML config dict.

    Handles both flat layout (unit tests) and nested YAML layout:
      - VQ params:      model.vq.num_codes  or  model.num_codes
      - Digital params: digital.modulation  or  model.modulation
      - Gate params:    model.gate.top_k    or  model.top_k
    """
    model_cfg = cfg.get("model", cfg)
    gate_cfg = model_cfg.get("gate", {})
    vq_cfg = model_cfg.get("vq", {})
    digital_cfg = cfg.get("digital", {})
    ch_cfg = cfg.get("channel", {})

    def _get(*keys, default):
        """Try each (section, key) pair in order; return first found value."""
        for section, key in keys:
            v = section.get(key)
            if v is not None:
                return v
        return default

    return DigitalVisionSemCom(
        num_classes=num_classes,
        channel=channel,
        backbone=model_cfg.get("backbone", "resnet18"),
        pretrained=bool(model_cfg.get("pretrained", False)),
        token_dim=int(model_cfg.get("token_dim", 128)),
        channel_dim=int(model_cfg.get("channel_dim", 32)),
        grid_size=int(model_cfg.get("grid_size", 7)),
        # VQ: check flat model_cfg first, then nested model.vq sub-section
        num_codes=int(_get((model_cfg, "num_codes"), (vq_cfg, "num_codes"), default=256)),
        commitment_loss_weight=float(
            _get((model_cfg, "commitment_loss_weight"),
                 (vq_cfg, "commitment_loss_weight"), default=0.25)
        ),
        # Digital: check flat model_cfg first, then digital: section
        modulation=str(_get((model_cfg, "modulation"), (digital_cfg, "modulation"), default="qpsk")),
        repetition=int(_get((model_cfg, "repetition"), (digital_cfg, "repetition"), default=1)),
        train_receiver=str(
            _get((model_cfg, "train_receiver"), (digital_cfg, "train_receiver"), default="soft")
        ),
        # Gate
        use_gate=bool(gate_cfg.get("enabled", True)),
        use_csi=bool(gate_cfg.get("use_csi", False)),
        csi_repr=str(_get((model_cfg, "csi_repr"), (gate_cfg, "csi_repr"), default="full")),
        csi_dim=int(model_cfg.get("csi_dim", ch_cfg.get("csi_dim", 4))),
        gate_hidden_dim=int(gate_cfg.get("hidden_dim", 128)),
        top_k=int(_get((model_cfg, "top_k"), (gate_cfg, "top_k"), default=24)),
        gate_soft_train=bool(gate_cfg.get("soft_train", True)),
        gate_select_mode=str(gate_cfg.get("select_mode", "learned")),
        gate_trainable=bool(gate_cfg.get("trainable", False)),
        decoder_hidden_dim=int(model_cfg.get("decoder_hidden_dim", 256)),
        dropout=float(model_cfg.get("dropout", 0.1)),
        snr_min_db=float(ch_cfg.get("snr_min_db", -5.0)),
        snr_max_db=float(ch_cfg.get("snr_max_db", 20.0)),
    )
