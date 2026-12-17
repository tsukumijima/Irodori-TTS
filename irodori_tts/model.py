"""The Irodori-TTS model: a diffusion Transformer that predicts flow velocities over codec
latents, conditioned on a transcript, a speaker reference, voice and style captions and the
audio that precedes the target, with an optional Duration Predictor.

Latents are sequences of frames, (B, S, latent_dim), ``codec.FRAMES_PER_SECOND`` frames per
second. Flow time runs from 1 (noise) to 0 (data).

The same classes also build a v4.1 model from a :class:`~irodori_tts.config.V4ModelConfig`:
one caption condition (held in the ``voice`` slot of the conditions), no style caption, no
preceding audio and the v4.1 Duration Predictor, with the parameter names and registration
order of the v4.1 weights.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping
from dataclasses import replace
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as _torch_checkpoint

from .conditions import CONDITION_NAMES, Conditions
from .config import AnyModelConfig, V4ModelConfig
from .duration_predictor import DurationPredictor, V4DurationPredictor
from .duration_units import scope_token_pairs
from .encoders import LatentEncoder, PretrainedConditionProjector, PretrainedTextBackbone
from .layers import (
    LowRankAdaLN,
    RMSNorm,
    SwiGLU,
    get_timestep_embedding,
    half_rotary,
    masked_mean,
    patch_complete_sequence_with_mask,
    patch_sequence_with_mask,
    precompute_freqs_cis,
    v4_half_rotary,
)
from .speaker_inversion import SpeakerInversionEmbedding


# Projected keys and values of the condition contexts, one tuple per diffusion block
# (see JointAttention.project_context).
ContextKV = list[tuple[torch.Tensor, ...]]


class JointAttention(nn.Module):
    """Joint attention over the target latents and the text, speaker, voice, style and
    preceding-audio contexts, each with its own key/value projections.

    Target frames and preceding-audio patches share one position axis in frames (rotary,
    on half of the heads); the other contexts carry no position.

    A v4.1 model attends to the text, speaker and caption contexts only; its caption
    projections are named ``wk_caption`` / ``wv_caption`` and read the ``voice`` slot.
    """

    def __init__(self, cfg: AnyModelConfig):
        super().__init__()
        dim, heads = cfg.model_dim, cfg.num_heads
        if dim % heads != 0:
            raise ValueError(f"dim={dim} must be divisible by heads={heads}")
        if (dim // heads) % 2 != 0:
            raise ValueError("head_dim must be even for RoPE")
        self.dim = dim
        self.heads = heads
        self.head_dim = dim // heads

        self.wq = nn.Linear(dim, dim, bias=False)
        self.wk = nn.Linear(dim, dim, bias=False)
        self.wv = nn.Linear(dim, dim, bias=False)
        self.wk_text = nn.Linear(cfg.text_dim, dim, bias=False)
        self.wv_text = nn.Linear(cfg.text_dim, dim, bias=False)
        self.wk_speaker = nn.Linear(cfg.speaker_dim, dim, bias=False)
        self.wv_speaker = nn.Linear(cfg.speaker_dim, dim, bias=False)
        # v4 projects a single caption and has no continuation keys or values
        self.is_v4 = isinstance(cfg, V4ModelConfig)
        if isinstance(cfg, V4ModelConfig):
            # Optimizer state follows registration order, including the position of the gate
            self.wk_caption = nn.Linear(cfg.caption_dim_resolved, dim, bias=False)
            self.wv_caption = nn.Linear(cfg.caption_dim_resolved, dim, bias=False)
        self.gate = nn.Linear(dim, dim, bias=False)
        self.wo = nn.Linear(dim, dim, bias=False)

        self.q_norm = RMSNorm((self.heads, self.head_dim), eps=cfg.norm_eps)
        self.k_norm = RMSNorm((self.heads, self.head_dim), eps=cfg.norm_eps)
        if isinstance(cfg, V4ModelConfig):
            return

        self.wk_voice = nn.Linear(cfg.caption_dim, dim, bias=False)
        self.wv_voice = nn.Linear(cfg.caption_dim, dim, bias=False)
        self.wk_style = copy.deepcopy(self.wk_voice)
        self.wv_style = copy.deepcopy(self.wv_voice)
        # wk_latent / wv_latent project the preceding audio (the prefix).
        self.wk_latent = nn.Linear(cfg.prefix_dim, dim, bias=False)
        self.wv_latent = nn.Linear(cfg.prefix_dim, dim, bias=False)

    def project_context(self, conditions: Conditions) -> tuple[torch.Tensor, ...]:
        """Projected keys/values of every context, in the order (text, speaker, voice,
        style, preceding audio). Samplers rely on entries 2 and 3 being the speaker's.

        They depend on the condition states only, not on the masks or the noisy latents,
        so a sampler can compute them once and reuse them at every step.

        A v4.1 model returns (text, speaker, caption), the caption being the ``voice`` slot."""
        head_shape = (self.heads, self.head_dim)
        if self.is_v4:
            projected_v4 = []
            for state, suffix in (
                (conditions.text, "text"),
                (conditions.speaker, "speaker"),
                (conditions.voice, "caption"),
            ):
                wk, wv = getattr(self, "wk_" + suffix), getattr(self, "wv_" + suffix)
                projected_v4.append(self.k_norm(wk(state).unflatten(-1, head_shape)))
                projected_v4.append(wv(state).unflatten(-1, head_shape))
            return tuple(projected_v4)
        projected = []
        for name in CONDITION_NAMES:
            state = getattr(conditions, name)
            wk, wv = getattr(self, "wk_" + name), getattr(self, "wv_" + name)
            projected.append(self.k_norm(wk(state).unflatten(-1, head_shape)))
            projected.append(wv(state).unflatten(-1, head_shape))
        k = self.k_norm(self.wk_latent(conditions.prefix).unflatten(-1, head_shape))
        v = self.wv_latent(conditions.prefix).unflatten(-1, head_shape)
        return (*projected, half_rotary(k, conditions.prefix_positions), v)

    def forward(
        self,
        x: torch.Tensor,
        conditions: Conditions,
        mask: torch.Tensor,
        context_kv: tuple[torch.Tensor, ...] | None = None,
        v4_freqs: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """``x`` (B, S, dim) are the target frames and ``mask`` (B, S) their validity;
        ``context_kv`` is ``project_context(conditions)`` when the caller has it."""
        b, n, d = x.shape
        q = self.q_norm(self.wq(x).reshape(b, n, self.heads, self.head_dim))
        k = self.k_norm(self.wk(x).reshape(b, n, self.heads, self.head_dim))
        if v4_freqs is None:
            positions = conditions.target_start[:, None] + torch.arange(n, device=x.device)[None]
            q, k = half_rotary(q, positions), half_rotary(k, positions)
        else:
            q, k = v4_half_rotary(q, v4_freqs), v4_half_rotary(k, v4_freqs)
        v = self.wv(x).reshape(b, n, self.heads, self.head_dim)
        if context_kv is None:
            context_kv = self.project_context(conditions)
        keys, values = [k], [v]
        for i in range(0, len(context_kv), 2):
            keys.append(context_kv[i])
            values.append(context_kv[i + 1])
        # Independent condition dropout leaves arbitrary holes in the key mask.
        if self.is_v4:
            context_masks = (conditions.text_mask, conditions.speaker_mask, conditions.voice_mask)
        else:
            context_masks = (
                conditions.text_mask,
                conditions.speaker_mask,
                conditions.voice_mask,
                conditions.style_mask,
                conditions.prefix_mask,
            )
        allowed = torch.cat((mask, *context_masks), 1)[:, None, None, :]
        y = F.scaled_dot_product_attention(
            q.transpose(1, 2),
            torch.cat(keys, 1).transpose(1, 2),
            torch.cat(values, 1).transpose(1, 2),
            attn_mask=allowed,
        )
        y = y.transpose(1, 2).reshape(b, n, d) * torch.sigmoid(self.gate(x))
        return self.wo(y)


class DiffusionBlock(nn.Module):
    """Joint attention and SwiGLU MLP, each normalized and gated by the timestep embedding
    (``cond_embed``, see :class:`~irodori_tts.layers.LowRankAdaLN`)."""

    def __init__(self, cfg: AnyModelConfig):
        super().__init__()
        self.attention = JointAttention(cfg)
        self.mlp = SwiGLU(cfg.model_dim, int(cfg.model_dim * cfg.mlp_ratio))
        adaln_rank = max(1, min(int(cfg.adaln_rank), int(cfg.model_dim)))
        self.attention_adaln = LowRankAdaLN(
            model_dim=cfg.model_dim,
            rank=adaln_rank,
            eps=cfg.norm_eps,
        )
        self.mlp_adaln = LowRankAdaLN(
            model_dim=cfg.model_dim,
            rank=adaln_rank,
            eps=cfg.norm_eps,
        )
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(
        self,
        x: torch.Tensor,
        cond_embed: torch.Tensor,
        conditions: Conditions,
        self_mask: torch.Tensor,
        context_kv: tuple[torch.Tensor, ...] | None = None,
        v4_freqs: torch.Tensor | None = None,
    ) -> torch.Tensor:
        h, attention_gate = self.attention_adaln(x, cond_embed)
        attention = self.attention(h, conditions, self_mask, context_kv, v4_freqs)
        x = x + self.dropout(attention_gate * attention)

        h, mlp_gate = self.mlp_adaln(x, cond_embed)
        x = x + self.dropout(mlp_gate * self.mlp(h))
        return x


def _timestep_mlp(cfg: AnyModelConfig) -> nn.Sequential:
    """Maps a timestep embedding to the (shift, scale, gate) condition of the blocks."""
    return nn.Sequential(
        nn.Linear(cfg.timestep_embed_dim, cfg.model_dim, bias=False),
        nn.SiLU(),
        nn.Linear(cfg.model_dim, cfg.model_dim, bias=False),
        nn.SiLU(),
        nn.Linear(cfg.model_dim, cfg.model_dim * 3, bias=False),
    )


def _prepend_masked_mean_token(
    state: torch.Tensor,
    mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Prepend one global summary token computed as masked mean over time."""
    mask_f = mask.unsqueeze(-1).to(dtype=state.dtype)
    denom = mask_f.sum(dim=1, keepdim=True).clamp_min(1.0)
    mean_token = (state * mask_f).sum(dim=1, keepdim=True) / denom
    has_any = mask.any(dim=1, keepdim=True)
    state = torch.cat([mean_token, state], dim=1)
    mask = torch.cat([has_any, mask], dim=1)
    return state, mask


def _expand_speaker_condition_batch(
    state: torch.Tensor,
    mask: torch.Tensor | None,
    *,
    batch_size: int,
    speaker_dim: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Bring given speaker states (S, D) or (1 or B, S, D), and their optional mask, to
    batch size B. Without a mask every token is valid."""
    if state.ndim == 2:
        state = state.unsqueeze(0)
    if state.ndim != 3:
        raise ValueError(
            f"speaker_state must have shape (B,S,D) or (S,D), got {tuple(state.shape)}"
        )
    if int(state.shape[-1]) != int(speaker_dim):
        raise ValueError(
            f"speaker_state last dim must be {int(speaker_dim)}, got {int(state.shape[-1])}"
        )
    if state.shape[0] == 1 and batch_size != 1:
        state = state.expand(batch_size, -1, -1)
    elif int(state.shape[0]) != int(batch_size):
        raise ValueError(
            f"speaker_state batch mismatch: expected {int(batch_size)}, got {int(state.shape[0])}"
        )

    if mask is None:
        mask = torch.ones(state.shape[:2], dtype=torch.bool, device=state.device)
    else:
        if mask.ndim == 1:
            mask = mask.unsqueeze(0)
        if mask.ndim != 2:
            raise ValueError(f"speaker_mask must have shape (B,S) or (S,), got {tuple(mask.shape)}")
        if mask.shape[0] == 1 and batch_size != 1:
            mask = mask.expand(batch_size, -1)
        elif int(mask.shape[0]) != int(batch_size):
            raise ValueError(
                f"speaker_mask batch mismatch: expected {int(batch_size)}, got {int(mask.shape[0])}"
            )
        if int(mask.shape[1]) != int(state.shape[1]):
            raise ValueError(
                f"speaker_mask token mismatch: state={tuple(state.shape)} mask={tuple(mask.shape)}"
            )
        mask = mask.to(device=state.device, dtype=torch.bool)
    return state, mask


class TextToLatentRFDiT(nn.Module):
    """
    Text, reference, voice/style caption and preceding-audio conditioned flow model over
    DACVAE latent sequences, with an optional Duration Predictor.

    The parts, in the order a prediction uses them:

    - :meth:`encode_conditions` turns a collated batch (token IDs, reference latents,
      preceding latents) into :class:`~irodori_tts.conditions.Conditions`.
    - :meth:`velocity` predicts the flow velocity of noisy latents x_t, (B, S, latent_dim),
      for encoded conditions. With ``flow_parameterization="meanflow"`` it predicts the
      average velocity over an interval instead.
    - :meth:`duration_log_frames` runs the Duration Predictor on encoded conditions.

    :meth:`forward` combines them for training (see there).

    With a :class:`~irodori_tts.config.V4ModelConfig` the model is a v4.1 model (see the
    module docstring and :attr:`is_v4`).
    """

    def __init__(
        self,
        cfg: AnyModelConfig,
        *,
        pretrained_backbone_config: dict[str, object] | None = None,
        load_pretrained_backbone_weights: bool = True,
    ):
        super().__init__()
        self.cfg = cfg
        self._train_mode = "rf"
        if isinstance(cfg, V4ModelConfig):
            self._init_v4(
                cfg,
                pretrained_backbone_config=pretrained_backbone_config,
                load_pretrained_backbone_weights=load_pretrained_backbone_weights,
            )
            return
        if cfg.prefix_patch_size < 1:
            raise ValueError("prefix_patch_size must be positive")
        if cfg.prefix_dim % cfg.prefix_heads or (cfg.prefix_dim // cfg.prefix_heads) % 2:
            raise ValueError("Prefix head dimension must be even")
        self.pretrained_text_backbone = PretrainedTextBackbone(
            cfg.text_tokenizer_repo,
            revision=cfg.text_encoder_revision,
            config_dict=pretrained_backbone_config,
            load_pretrained_weights=load_pretrained_backbone_weights,
        )
        if cfg.text_special_tokens_resolved:
            self._add_special_token_embeddings(mean_resizing=load_pretrained_backbone_weights)
        self.text_encoder = self._condition_projector(cfg.text_dim)
        # caption_encoder and caption_norm belong to the Voice caption (the Style caption
        # has style_encoder and style_norm); the names are kept for checkpoint compatibility.
        self.caption_encoder = self._condition_projector(cfg.caption_dim)
        self.caption_norm = RMSNorm(cfg.caption_dim, eps=cfg.norm_eps)
        self.speaker_encoder = LatentEncoder(
            in_dim=cfg.latent_dim * cfg.speaker_patch_size,
            dim=cfg.speaker_dim,
            layers=cfg.speaker_layers,
            heads=cfg.speaker_heads,
            mlp_ratio=cfg.speaker_mlp_ratio,
            norm_eps=cfg.norm_eps,
            dropout=cfg.dropout,
        )
        self.text_norm = RMSNorm(cfg.text_dim, eps=cfg.norm_eps)
        self.speaker_norm = RMSNorm(cfg.speaker_dim, eps=cfg.norm_eps)
        self.duration_predictor: DurationPredictor | V4DurationPredictor | None = None
        if cfg.use_duration_predictor:
            self.duration_predictor = DurationPredictor(
                text_dim=cfg.text_dim,
                hidden_dim=cfg.duration_hidden_dim,
                layers=cfg.duration_layers,
                dropout=cfg.duration_dropout,
                speaker_dim=cfg.speaker_dim,
                caption_dim=cfg.caption_dim,
                norm_eps=cfg.norm_eps,
                token_init_frames=cfg.duration_token_init_frames,
                scope_pairs=scope_token_pairs(
                    cfg.text_special_tokens_resolved, cfg.text_vocab_size
                ),
                bracket_vocab_size=cfg.text_vocab_size_resolved,
                bracket_init_frames=cfg.duration_bracket_init_frames,
            )

        self.cond_module = _timestep_mlp(cfg)
        self.delta_cond_module = None
        flow_parameterization = str(cfg.flow_parameterization).strip().lower()
        if flow_parameterization not in {"rf_velocity", "meanflow"}:
            raise ValueError(
                "flow_parameterization must be 'rf_velocity' or 'meanflow', "
                f"got {cfg.flow_parameterization!r}."
            )
        self.cfg.flow_parameterization = flow_parameterization
        if flow_parameterization == "meanflow":
            self._add_meanflow_delta_condition()

        self.in_proj = nn.Linear(cfg.latent_dim, cfg.model_dim)
        self.blocks = nn.ModuleList(DiffusionBlock(cfg) for _ in range(cfg.num_layers))
        self.gradient_checkpointing = False
        self.gradient_checkpointing_store_every = 0
        self.out_norm = RMSNorm(cfg.model_dim, eps=cfg.norm_eps)
        self.out_proj = nn.Linear(cfg.model_dim, cfg.latent_dim)
        # Echo/JAX training initializes decoder out projection to zero for stable early training.
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

        # Captions have their own backbone, and style its own projector and norm. They are
        # independent parameters that start as copies; initialization from the published
        # v4.1 weights replaces these values with the v4.1 ones, not with hub weights.
        self.pretrained_caption_backbone = copy.deepcopy(self.pretrained_text_backbone)
        self.style_encoder = copy.deepcopy(self.caption_encoder)
        self.style_norm = copy.deepcopy(self.caption_norm)
        self.prefix_encoder = LatentEncoder(
            in_dim=cfg.latent_dim * cfg.prefix_patch_size,
            dim=cfg.prefix_dim,
            layers=cfg.prefix_layers,
            heads=cfg.prefix_heads,
            mlp_ratio=cfg.prefix_mlp_ratio,
            norm_eps=cfg.norm_eps,
            dropout=cfg.dropout,
        )
        self.prefix_norm = RMSNorm(cfg.prefix_dim, eps=cfg.norm_eps)

    def _init_v4(
        self,
        cfg: V4ModelConfig,
        *,
        pretrained_backbone_config: dict[str, object] | None,
        load_pretrained_backbone_weights: bool,
    ) -> None:
        """
        v4 系のチェックポイントと同じ名前・順序で各層を登録する。
        本文とキャプションは事前学習済みのバックボーンを共有する。
        スタイル専用の層と先行音声のエンコーダーは持たない。

        Args:
            cfg (V4ModelConfig): v4 系のモデル構成
            pretrained_backbone_config (dict[str, object] | None): バックボーンの構成
                None の場合は Hugging Face Hub から取得する
            load_pretrained_backbone_weights (bool): Hub から重みを読み込む場合は True
        """

        self.pretrained_text_backbone = PretrainedTextBackbone(
            cfg.text_tokenizer_repo,
            revision=cfg.text_encoder_revision,
            config_dict=pretrained_backbone_config,
            load_pretrained_weights=load_pretrained_backbone_weights,
        )
        self.text_encoder = self._condition_projector(cfg.text_dim)
        self.caption_encoder = self._condition_projector(cfg.caption_dim_resolved)
        self.caption_norm = RMSNorm(cfg.caption_dim_resolved, eps=cfg.norm_eps)
        self.speaker_encoder = LatentEncoder(
            in_dim=cfg.latent_dim * cfg.speaker_patch_size,
            dim=cfg.speaker_dim,
            layers=cfg.speaker_layers,
            heads=cfg.speaker_heads,
            mlp_ratio=cfg.speaker_mlp_ratio_resolved,
            norm_eps=cfg.norm_eps,
            dropout=cfg.dropout,
        )
        self.text_norm = RMSNorm(cfg.text_dim, eps=cfg.norm_eps)
        self.speaker_norm = RMSNorm(cfg.speaker_dim, eps=cfg.norm_eps)
        self.duration_predictor = None
        if cfg.use_duration_predictor:
            self.duration_predictor = V4DurationPredictor(
                text_dim=cfg.text_dim,
                hidden_dim=cfg.duration_hidden_dim,
                layers=cfg.duration_layers,
                dropout=cfg.duration_dropout,
                speaker_dim=cfg.speaker_dim,
                caption_dim=cfg.caption_dim_resolved,
                norm_eps=cfg.norm_eps,
                token_init_frames=cfg.duration_token_init_frames,
            )
        self.cond_module = _timestep_mlp(cfg)
        # v4 predicts RF velocity without an interval embedding
        self.delta_cond_module = None
        self.in_proj = nn.Linear(cfg.latent_dim, cfg.model_dim)
        self.blocks = nn.ModuleList(DiffusionBlock(cfg) for _ in range(cfg.num_layers))
        self.register_buffer(
            "_v4_freqs", torch.empty(0, 0, dtype=torch.complex64), persistent=False
        )
        self.gradient_checkpointing = False
        self.gradient_checkpointing_store_every = 0
        self.out_norm = RMSNorm(cfg.model_dim, eps=cfg.norm_eps)
        self.out_proj = nn.Linear(cfg.model_dim, cfg.latent_dim)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    @property
    def is_v4(self) -> bool:
        """Whether this is a v4.1 model: one caption in the ``voice`` slot, no style caption
        and no preceding audio (continuation is not supported)."""
        return isinstance(self.cfg, V4ModelConfig)

    def _add_special_token_embeddings(self, *, mean_resizing: bool) -> None:
        """Grow the text backbone's input embeddings by the configured special tokens,
        unless its vocabulary already includes them."""
        cfg = self.cfg
        assert not isinstance(cfg, V4ModelConfig)
        backbone = self.pretrained_text_backbone.backbone
        size = backbone.get_input_embeddings().num_embeddings
        self.source_vocab_size = size
        if size not in (cfg.text_vocab_size, cfg.text_vocab_size_resolved):
            raise ValueError("Backbone vocabulary does not match base/special-token config")
        if size != cfg.text_vocab_size_resolved:
            # A checkpoint-only backbone has no source weights yet. Its
            # added rows are initialized when the checkpoint is migrated.
            backbone.resize_token_embeddings(
                cfg.text_vocab_size_resolved,
                mean_resizing=mean_resizing,
            )
        self.pretrained_text_backbone.config_dict = backbone.config.to_dict()

    def _condition_projector(self, output_dim: int) -> PretrainedConditionProjector:
        cfg = self.cfg
        return PretrainedConditionProjector(
            self.pretrained_text_backbone.hidden_size,
            output_dim,
            hidden_ratio=cfg.pretrained_projector_hidden_ratio,
            dropout=cfg.pretrained_projector_dropout,
            norm_eps=cfg.norm_eps,
        )

    def _add_meanflow_delta_condition(self) -> None:
        if self.delta_cond_module is not None:
            return
        module = _timestep_mlp(self.cfg)
        nn.init.zeros_(module[-1].weight)
        self.delta_cond_module = module

    def enable_meanflow_parameterization(self) -> None:
        """Convert a loaded RF model into a zero-initialized MeanFlow student."""
        if isinstance(self.cfg, V4ModelConfig):
            raise ValueError("MeanFlow distillation is not available for v4.1 models.")
        if self.delta_cond_module is None:
            reference = next(self.cond_module.parameters())
            self._add_meanflow_delta_condition()
            self.delta_cond_module.to(device=reference.device, dtype=reference.dtype)
        self.cfg.flow_parameterization = "meanflow"

    def set_gradient_checkpointing(self, enabled: bool, store_every: int = 0) -> None:
        """
        Enable/disable activation checkpointing on the diffusion blocks.

        ``store_every`` keeps activations (skips checkpointing) for one out of
        every N blocks, trading memory for skipping their forward
        recomputation in backward. 0 checkpoints every block.
        """
        if int(store_every) < 0:
            raise ValueError(f"gradient checkpointing store_every must be >= 0, got {store_every}")
        self.gradient_checkpointing = bool(enabled)
        self.gradient_checkpointing_store_every = int(store_every)
        self.pretrained_text_backbone.set_gradient_checkpointing(enabled)
        if not self.is_v4:
            self.pretrained_caption_backbone.set_gradient_checkpointing(enabled)

    def enable_speaker_inversion(
        self,
        *,
        num_tokens: int,
        init_std: float,
        init_embedding: torch.Tensor | None = None,
    ) -> SpeakerInversionEmbedding:
        """Add learned speaker tokens that replace the encoded reference for every row."""
        module = SpeakerInversionEmbedding(
            num_tokens=int(num_tokens),
            speaker_dim=int(self.cfg.speaker_dim),
            init_std=float(init_std),
            init_embedding=init_embedding,
        )
        self.speaker_inversion = module
        return module

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    @property
    def dtype(self) -> torch.dtype:
        return next(self.parameters()).dtype

    def condition_token_embedding_keys(self) -> set[str]:
        """Only input word embeddings may grow when control tokens are appended."""
        backbones = [self.pretrained_text_backbone]
        if not self.is_v4:
            backbones.append(self.pretrained_caption_backbone)
        weights = {id(backbone.backbone.get_input_embeddings().weight) for backbone in backbones}
        return {name for name, parameter in self.named_parameters() if id(parameter) in weights}

    def set_train_mode(self, train_mode: str) -> None:
        """Tell the model which ``train_mode`` of the training config it is trained in
        (``rf``, ``duration_only`` or ``meanflow_distill``). :meth:`train` reads it, so it
        takes effect at the next ``train()`` call."""
        self._train_mode = train_mode

    def train(self, mode=True):
        """Outside plain RF training (see :meth:`set_train_mode`), keep the child modules
        without trainable parameters in eval mode: dropout must not perturb frozen parts."""
        super().train(mode)
        if mode and self._train_mode != "rf":
            for module in self.children():
                if not any(p.requires_grad for p in module.parameters()):
                    module.eval()
        return self

    # ------------------------------------------------------------------ conditions

    @staticmethod
    def _encode_tokens(
        projector: PretrainedConditionProjector,
        backbone: PretrainedTextBackbone,
        ids: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        # Encode the present input, then drop its output mask. This avoids
        # all-masked pretrained attention and keeps CFG caches reusable.
        safe_mask = mask.clone()
        safe_mask[:, 0] |= ~safe_mask.any(1)
        state = projector(backbone, ids, safe_mask)
        return state * mask[:, :, None]

    def encode_text(self, ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Transcript states (B, S, text_dim) for token IDs and their mask, both (B, S)."""
        return self.text_norm(
            self._encode_tokens(self.text_encoder, self.pretrained_text_backbone, ids, mask)
        )

    def encode_caption(
        self, kind: Literal["voice", "style"], ids: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        """
        :meth:`encode_conditions` と同じ手順でキャプションを符号化し、正規化する。

        v5 の voice と style はキャプション用のバックボーンを共有する。
        voice には `caption_encoder` と `caption_norm` を使う。
        style には `style_encoder` と `style_norm` を使う。
        v4 系では voice だけを使い、本文と同じバックボーンで符号化する。
        有効なトークンがない行は、Attention で全要素をマスクせず、出力をゼロにする。

        Args:
            kind (Literal["voice", "style"]): 符号化するキャプションの枠
            ids (torch.Tensor): トークン ID (B, S)。必要な接頭辞はトークン化の前に付ける
            mask (torch.Tensor): 有効トークンのマスク (B, S)

        Returns:
            torch.Tensor: 正規化済みのキャプションの状態 (B, S, caption_dim)

        Raises:
            ValueError: 未知の `kind` を指定した場合、または v4 系で style を指定した場合
        """

        if kind not in ("voice", "style"):
            raise ValueError(f"Unknown caption kind: {kind!r}; expected 'voice' or 'style'.")
        if self.is_v4:
            if kind == "style":
                raise ValueError(
                    "v4.1 models have one caption in the voice slot and no style caption."
                )
            return self.caption_norm(
                self._encode_tokens(self.caption_encoder, self.pretrained_text_backbone, ids, mask)
            )
        if kind == "voice":
            return self.caption_norm(
                self._encode_tokens(
                    self.caption_encoder, self.pretrained_caption_backbone, ids, mask
                )
            )
        return self.style_norm(
            self._encode_tokens(self.style_encoder, self.pretrained_caption_backbone, ids, mask)
        )

    def encode_untagged_text(
        self,
        conditions: Conditions,
        ids: torch.Tensor,
        mask: torch.Tensor,
        rows: torch.Tensor,
    ) -> tuple[Conditions, torch.Tensor, torch.Tensor]:
        """Encode the tag-free transcripts of ``rows`` for the tag guidance branch.

        ``ids`` and ``mask`` (B, S') hold the transcripts without their tags and ``rows``
        selects the rows that have one (bool mask or indices). Returns the conditions, the
        new text states (R, S'', text_dim) and their mask (R, S''), where both text widths
        are padded to the wider one so that the branches can share one packed forward.
        """
        mask = mask[rows]
        text = self.encode_text(ids[rows], mask)
        pad = text.shape[1] - conditions.text.shape[1]
        if pad > 0:
            conditions = replace(
                conditions,
                text=F.pad(conditions.text, (0, 0, 0, pad)),
                text_mask=F.pad(conditions.text_mask, (0, pad)),
            )
        elif pad < 0:
            text, mask = F.pad(text, (0, 0, 0, -pad)), F.pad(mask, (0, -pad))
        return conditions, text, mask

    def _encode_speaker(
        self, batch: Mapping[str, torch.Tensor], text: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Speaker states and mask from, in this order of precedence: states given in the
        batch, the Speaker Inversion embedding, the encoded reference latents."""
        inversion = getattr(self, "speaker_inversion", None)
        if batch.get("speaker_state_override") is not None:
            speaker, speaker_mask = _expand_speaker_condition_batch(
                batch["speaker_state_override"],
                batch.get("speaker_mask_override"),
                batch_size=text.shape[0],
                speaker_dim=self.cfg.speaker_dim,
            )
            return speaker.to(text), speaker_mask.to(device=text.device)
        if isinstance(inversion, SpeakerInversionEmbedding):
            return inversion(batch_size=text.shape[0], device=text.device, dtype=text.dtype)
        return self.encode_speaker_condition(batch["ref_latent"], batch["ref_mask"])

    def encode_speaker_condition(
        self, ref_latent: torch.Tensor, ref_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        参照音声から :meth:`encode_conditions` と同じ話者条件を作る。
        結果を `speaker_state_override` に指定すると、同じ参照音声の再エンコードを省ける。

        Args:
            ref_latent (torch.Tensor): 参照音声の潜在 (B, S, latent_dim)
            ref_mask (torch.Tensor): 有効なフレームを示すマスク (B, S)

        Returns:
            tuple[torch.Tensor, torch.Tensor]: 話者状態 (B, P + 1, speaker_dim) とマスク (B, P + 1)
                先頭のトークンは有効なパッチの平均
        """

        # A partial reference patch is a valid speaker token only in v5
        patch = patch_complete_sequence_with_mask if self.is_v4 else patch_sequence_with_mask
        ref, speaker_mask = patch(ref_latent, ref_mask, self.cfg.speaker_patch_size)
        speaker = self.speaker_norm(self.speaker_encoder(ref, speaker_mask))
        return _prepend_masked_mean_token(speaker, speaker_mask)

    def encode_prefix(
        self, latent: torch.Tensor, mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode the audio preceding the target: latents (B, S, latent_dim), mask (B, S).

        Returns the patch states, their mask, their positions and the target start. The
        positions stay in frames: the encoder's own RoPE uses patch indices, like the
        speaker encoder, but the keys the DiT attends to carry the first frame of each
        patch, counted from the start of the preceding audio. The target starts at the
        real length of that audio, never the padded length.

        A v4.1 model has no preceding-audio encoder.
        """
        if isinstance(self.cfg, V4ModelConfig):
            raise ValueError("v4.1 models do not support preceding audio (continuation).")
        target_start = mask.sum(1)
        patched, patch_mask = patch_sequence_with_mask(latent, mask, self.cfg.prefix_patch_size)
        positions = (
            torch.arange(patched.shape[1], device=latent.device) * self.cfg.prefix_patch_size
        )[None].repeat(latent.shape[0], 1)
        state = self.prefix_norm(self.prefix_encoder(patched, patch_mask))
        return state, patch_mask, positions, target_start

    def encode_conditions(
        self, batch: Mapping[str, torch.Tensor], *, include_prefix: bool = True
    ) -> Conditions:
        """Encode a collated batch.

        Reads ``text_ids``, ``voice_ids``, ``style_ids`` with their ``*_mask``;
        ``ref_latent`` / ``ref_mask`` (or ``speaker_state_override`` with an optional
        ``speaker_mask_override``); ``prefix_latent`` / ``prefix_mask``. Condition dropout
        is not applied here (see :meth:`Conditions.drop_rows`).

        With ``include_prefix=False`` the preceding audio is left out (one masked
        placeholder patch) and the target start is the batch's ``target_start``: the
        Duration Predictor does not use it, and the sampler encodes it separately.

        A v4.1 model reads its caption from ``voice_ids`` / ``voice_mask``; its style and
        preceding audio are masked placeholders and its target starts at frame 0.
        """
        if self.is_v4:
            return self._encode_v4_conditions(batch)
        text = self.encode_text(batch["text_ids"], batch["text_mask"])
        voice_mask = batch["voice_mask"]
        if batch.get("voice_state_override") is not None:
            voice, voice_mask = batch["voice_state_override"], batch["voice_mask_override"]
        else:
            voice = self.encode_caption("voice", batch["voice_ids"], voice_mask)
        style_mask = batch["style_mask"]
        if batch.get("style_state_override") is not None:
            style, style_mask = batch["style_state_override"], batch["style_mask_override"]
        else:
            style = self.encode_caption("style", batch["style_ids"], style_mask)
        speaker, speaker_mask = self._encode_speaker(batch, text)
        if include_prefix:
            prefix, prefix_mask, prefix_positions, target_start = self.encode_prefix(
                batch["prefix_latent"], batch["prefix_mask"]
            )
        else:
            prefix = text.new_zeros(text.shape[0], 1, self.cfg.prefix_dim)
            prefix_mask = batch["prefix_mask"].new_zeros(text.shape[0], 1)
            prefix_positions = batch["target_start"].new_zeros(text.shape[0], 1)
            target_start = batch["target_start"]
        return Conditions(
            text,
            batch["text_mask"],
            speaker,
            speaker_mask,
            voice,
            voice_mask,
            style,
            style_mask,
            prefix,
            prefix_mask,
            prefix_positions,
            target_start,
        )

    def _encode_v4_conditions(self, batch: Mapping[str, torch.Tensor]) -> Conditions:
        """
        v4 系の本文・話者・キャプションを符号化する。

        単一のキャプションを本文と同じバックボーンで符号化し、`voice` に格納する。
        スタイルと先行音声には、マスクで無効にしたトークンを1つずつ入れる。
        先行音声がないため、生成は常にフレーム0から始まる。

        Args:
            batch (Mapping[str, torch.Tensor]): 本文とキャプションの ID 列・マスクと参照音声
                話者条件は `speaker_state_override` で指定できる。
                本文は `text_state_override` と `text_mask_override` を指定すると再利用する。
                キャプションは `voice_state_override` と `voice_mask_override` で再利用する

        Returns:
            Conditions: エンコードした条件
        """

        # Reading control supplies the encoded text before condition dropout
        text_mask = batch["text_mask"]
        if batch.get("text_state_override") is not None:
            text, text_mask = batch["text_state_override"], batch["text_mask_override"]
        else:
            text = self.encode_text(batch["text_ids"], text_mask)
        # Reuse caller-provided caption states without re-encoding the string
        caption_mask = batch["voice_mask"]
        if batch.get("voice_state_override") is not None:
            caption, caption_mask = batch["voice_state_override"], batch["voice_mask_override"]
        else:
            caption = self.encode_caption("voice", batch["voice_ids"], caption_mask)
        speaker, speaker_mask = self._encode_speaker(batch, text)
        rows = text.shape[0]
        empty_mask = batch["text_mask"].new_zeros(rows, 1)
        empty_index = batch["text_ids"].new_zeros(rows, 1)
        return Conditions(
            text,
            text_mask,
            speaker,
            speaker_mask,
            caption,
            caption_mask,
            caption.new_zeros(rows, 1, caption.shape[-1]),
            empty_mask,
            text.new_zeros(rows, 1, self.cfg.speaker_dim),
            empty_mask,
            empty_index,
            empty_index[:, 0],
        )

    def project_context(self, conditions: Conditions) -> ContextKV:
        """Every block's projected condition keys/values, to pass to :meth:`velocity` as
        ``context_kv`` when the same conditions are evaluated repeatedly."""
        return [block.attention.project_context(conditions) for block in self.blocks]

    # ------------------------------------------------------------------ predictions

    def _timestep_condition(
        self, t: torch.Tensor, delta_t: torch.Tensor | None, dtype: torch.dtype
    ) -> torch.Tensor:
        """The blocks' (B, 1, 3 * model_dim) condition for time ``t`` and, in a MeanFlow
        model, interval length ``delta_t``."""
        t_embed = get_timestep_embedding(t, self.cfg.timestep_embed_dim).to(dtype=dtype)
        cond_embed = self.cond_module(t_embed)
        if self.delta_cond_module is not None:
            if delta_t is None:
                raise ValueError("delta_t is required for a MeanFlow forward pass.")
            if delta_t.shape != t.shape:
                raise ValueError(
                    f"delta_t must match t shape {tuple(t.shape)}, got {tuple(delta_t.shape)}"
                )
            delta_embed = get_timestep_embedding(delta_t, self.cfg.timestep_embed_dim).to(
                dtype=dtype
            )
            cond_embed = cond_embed + self.delta_cond_module(delta_embed)
        elif delta_t is not None:
            raise ValueError("delta_t was provided to an RF velocity model.")
        return cond_embed[:, None, :]

    def velocity(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        conditions: Conditions,
        latent_mask: torch.Tensor,
        delta_t: torch.Tensor | None = None,
        context_kv: ContextKV | None = None,
    ) -> torch.Tensor:
        """Velocity for noisy latents under encoded conditions.

        ``x_t`` (B, S, latent_dim) at flow times ``t`` (B,), ``latent_mask`` (B, S) marks
        the real frames. A MeanFlow model takes the interval length ``delta_t`` (B,) and
        returns the average velocity from ``t`` to ``t - delta_t``. ``context_kv`` is
        :meth:`project_context` of the same conditions, for repeated sampling steps.
        Returns (B, S, latent_dim), zero outside the mask.
        """
        cond_embed = self._timestep_condition(t, delta_t, x_t.dtype)

        x = self.in_proj(x_t)
        v4_freqs = None
        if self.is_v4:
            # v4 uses the same CPU-computed angles for every row and every block.
            if self._v4_freqs.shape[0] < x.shape[1]:
                self._v4_freqs = precompute_freqs_cis(
                    self.cfg.model_dim // self.cfg.num_heads, x.shape[1]
                ).to(x.device)
            v4_freqs = self._v4_freqs[: x.shape[1]]
        use_checkpoint = self.gradient_checkpointing and self.training and context_kv is None
        store_every = max(0, int(self.gradient_checkpointing_store_every))
        for i, block in enumerate(self.blocks):
            store_this_block = store_every > 0 and (i % store_every == store_every - 1)
            if use_checkpoint and not store_this_block:
                x = _torch_checkpoint(
                    block,
                    x,
                    cond_embed,
                    conditions,
                    latent_mask,
                    None,
                    v4_freqs,
                    use_reentrant=False,
                )
            else:
                x = block(
                    x,
                    cond_embed,
                    conditions,
                    latent_mask,
                    None if context_kv is None else context_kv[i],
                    v4_freqs,
                )

        x = self.out_norm(x)
        x = self.out_proj(x)
        x = x.to(dtype=x_t.dtype)
        return x * latent_mask[:, :, None]

    def duration_log_frames(
        self,
        conditions: Conditions,
        text_ids: torch.Tensor,
        *,
        detach_conditions: bool = True,
    ) -> torch.Tensor:
        """Duration Predictor output for encoded conditions: ``log1p(frames)`` per row,
        (B,) float32. ``text_ids`` (B, S) are the token IDs behind ``conditions.text``.
        The preceding audio is not used.

        With ``detach_conditions=False`` the duration loss reaches the text, caption and
        speaker states (``train.duration_backprop_to_condition``); in Speaker Inversion
        only the speaker tokens are trainable, so they alone receive it."""
        if self.duration_predictor is None:
            raise RuntimeError("Duration predictor is disabled for this model.")

        def condition(state: torch.Tensor) -> torch.Tensor:
            # The predictor normally trains on detached conditions
            return state.detach() if detach_conditions else state

        # LoRA can wrap the predictor, so dispatch on the model family
        if self.is_v4:
            # The voice slot carries the single v4 caption
            return self.duration_predictor(
                condition(conditions.text),
                text_mask=conditions.text_mask,
                speaker_state=condition(conditions.speaker),
                has_speaker=conditions.speaker_mask.any(1),
                caption_state=condition(conditions.voice),
                caption_mask=conditions.voice_mask,
            ).float()
        prediction = self.duration_predictor(
            condition(conditions.text),
            text_mask=conditions.text_mask,
            text_ids=text_ids,
            speaker_state=condition(conditions.speaker),
            has_speaker=conditions.speaker_mask.any(1),
            voice_vec=condition(masked_mean(conditions.voice, conditions.voice_mask)),
            style_vec=condition(masked_mean(conditions.style, conditions.style_mask)),
        )
        return prediction.float()

    # ------------------------------------------------------------------ batch forwards

    def duration_from_batch(self, batch: Mapping[str, torch.Tensor]) -> torch.Tensor:
        """``log1p(frames)`` per row for a collated batch, with its ``*_drop`` row masks
        applied. The preceding audio is not encoded."""
        conditions = self.encode_conditions(batch, include_prefix=False).drop_rows(batch)
        return self.duration_log_frames(conditions, batch["text_ids"])

    def velocity_from_batch(
        self,
        batch: Mapping[str, torch.Tensor],
        x_t: torch.Tensor,
        t: torch.Tensor,
        latent_mask: torch.Tensor,
        delta_t: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Velocity for a collated batch, with its ``*_drop`` row masks applied."""
        conditions = self.encode_conditions(batch).drop_rows(batch)
        return self.velocity(x_t, t, conditions, latent_mask, delta_t)

    def velocity_and_duration_from_batch(
        self,
        batch: Mapping[str, torch.Tensor],
        x_t: torch.Tensor,
        t: torch.Tensor,
        latent_mask: torch.Tensor,
        delta_t: torch.Tensor | None = None,
        *,
        duration_backprop_to_condition: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Velocity and Duration Predictor output from one encoding of the batch.

        The two keep independent dropout profiles: ``*_drop`` for the velocity,
        ``duration_{speaker,voice,style}_drop`` for the Duration Predictor, which always
        sees the full transcript. ``duration_backprop_to_condition`` lets the duration
        loss reach the encoded conditions (see :meth:`duration_log_frames`).
        """
        full = self.encode_conditions(batch)
        duration_conditions = full.drop_rows(
            batch, prefix="duration_", names=("speaker", "voice", "style")
        )
        duration = self.duration_log_frames(
            duration_conditions,
            batch["text_ids"],
            detach_conditions=not duration_backprop_to_condition,
        )
        velocity = self.velocity(x_t, t, full.drop_rows(batch), latent_mask, delta_t)
        return velocity, duration

    def forward(
        self,
        batch: Mapping[str, torch.Tensor] | None = None,
        *,
        x_t: torch.Tensor | None = None,
        t: torch.Tensor | None = None,
        latent_mask: torch.Tensor | None = None,
        delta_t: torch.Tensor | None = None,
        conditions: Conditions | None = None,
        duration_only: bool = False,
        return_duration: bool = False,
        duration_backprop_to_condition: bool = False,
    ):
        """Training entry point. DDP and ``torch.compile`` wrap only ``forward``, so the
        training operations are all reached through it:

        - ``conditions=`` (already encoded): :meth:`velocity`;
        - ``batch`` and ``duration_only=True``: :meth:`duration_from_batch`;
        - ``batch`` and ``return_duration=True``: :meth:`velocity_and_duration_from_batch`,
          with ``duration_backprop_to_condition``;
        - ``batch`` alone: :meth:`velocity_from_batch`.

        ``duration_only`` always detaches the conditions, whatever
        ``duration_backprop_to_condition`` says: it trains the predictor of a frozen model.
        """
        if conditions is not None:
            if duration_only or return_duration:
                raise ValueError(
                    "conditions= selects the velocity alone; call duration_log_frames() "
                    "for the Duration Predictor."
                )
            return self.velocity(x_t, t, conditions, latent_mask, delta_t)
        if batch is None:
            raise ValueError("batch or conditions is required")
        if duration_only:
            return self.duration_from_batch(batch)
        if return_duration:
            return self.velocity_and_duration_from_batch(
                batch,
                x_t,
                t,
                latent_mask,
                delta_t,
                duration_backprop_to_condition=duration_backprop_to_condition,
            )
        return self.velocity_from_batch(batch, x_t, t, latent_mask, delta_t)
