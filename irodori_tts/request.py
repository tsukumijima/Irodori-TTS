"""What a caller asks the inference runtime for and gets back.

``SamplingRequest`` describes one utterance, ``SamplingResult`` is its audio. The rest of
the module is what the runtime needs to know about requests before it touches the model:
which requests may share a batch (:func:`batch_compatibility_key`), and the checks that turn
the fields of a request into the resolved values of a :class:`RequestPlan`.

Units: ``*_seconds`` are seconds of audio, ``*_len`` are token counts, frames are codec
latent frames (``codec.FRAMES_PER_SECOND`` per second).

A v4.1 model takes one ``caption`` instead of the voice and style captions, and no
continuation; :func:`check_model_family_inputs` checks the fields against the model.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Literal

import torch

from .guidance import DEFAULT_TAG_SCALE, CfgGuidance
from .limits import InputLimitExceededError
from .text_normalization import normalize_text, normalize_v4_text, tag_dropout_text


if TYPE_CHECKING:
    from .reading_lora import ExtraTextHLFn, ExtraTextToMorasFn, ReadingSpan
    from .waveex import WaveExConfig


DEFAULT_RF_STEPS = 40
DEFAULT_MEANFLOW_STEPS = 4
# Flow time down to which speaker_kv_scale applies when a request sets no speaker_kv_min_t.
DEFAULT_SPEAKER_KV_MIN_T = 0.9
# Values of ``lora_adapter`` that select the base model, like None.
BASE_MODEL_ADAPTER_NAMES = {"", "none", "null", "off", "disable", "disabled", "base"}


@dataclass(frozen=True)
class SpeakerCondition:
    """
    参照音声や話者埋め込みから取得した話者条件を保持する。
    :meth:`~irodori_tts.inference_runtime.InferenceRuntime.encode_speaker_condition` の戻り値。
    :attr:`SamplingRequest.speaker_condition_override` に渡すと参照音声の再処理を省ける。

    Attributes:
        state (torch.Tensor): 要約トークンを先頭に含む話者状態 `(1, tokens, speaker_dim)`
        mask (torch.Tensor): 話者状態の有効トークンを示す `(1, tokens)` のマスク
    """

    state: torch.Tensor
    mask: torch.Tensor


@dataclass(frozen=True)
class CaptionCondition:
    """
    キャプションの状態と有効トークンの範囲を保持する。

    :meth:`~irodori_tts.inference_runtime.InferenceRuntime.encode_caption_condition` の戻り値。
    合成時にキャプションの代わりに使う場合は、状態を `caption_state_override` に指定する。
    対応するマスクは `caption_mask_override` に指定する。

    Attributes:
        state (torch.Tensor): 正規化済みのキャプションの状態 `(1, tokens, caption_dim)`
        mask (torch.Tensor): キャプションの有効トークンを示す `(1, tokens)` のマスク
    """

    state: torch.Tensor
    mask: torch.Tensor


@dataclass(frozen=True)
class InputLimits:
    """
    チェックポイントに記録された入力の上限。
    v4 系は `caption`、v5 は `voice_caption` と `style_caption` を使う。
    対応していないキャプションの上限は0とする。

    Attributes:
        max_text_tokens (int): 本文のトークン上限 (BOS 込み)
        max_caption_tokens (int): v4.1 の単一キャプションのトークン上限 (v5 では 0)
        max_voice_tokens (int): v5 の声質キャプションの上限 (接頭辞 `"Voice: "` を含む)
        max_style_tokens (int): v5 のスタイルキャプションの上限 (接頭辞 `"Style: "` を含む)
        max_speaker_tokens (int | None): 話者条件の最大トークン数 (参照音声の上限がなければ None)
        max_seconds (float): 1回の生成で作れる音声の最大秒数 (学習時のクリップ長)
    """

    max_text_tokens: int
    max_caption_tokens: int
    max_voice_tokens: int
    max_style_tokens: int
    max_speaker_tokens: int | None
    max_seconds: float


@dataclass(frozen=True)
class InputTokenCounts:
    """
    合成と同じ正規化・トークン化の規則で数えた入力のトークン数 (BOS 込み)。
    与えられなかったキャプションと空のキャプションは 0 になる。

    Attributes:
        text_tokens (int): 正規化後の本文のトークン数
        caption_tokens (int): v4.1 の単一キャプションのトークン数
        voice_tokens (int): v5 の声質キャプションのトークン数 (`"Voice: "` の接頭辞込み)
        style_tokens (int): v5 のスタイルキャプションのトークン数 (`"Style: "` の接頭辞込み)
    """

    text_tokens: int
    caption_tokens: int
    voice_tokens: int
    style_tokens: int


@dataclass
class SamplingRequest:
    """One utterance to synthesize.

    The speaker comes from at most one source: reference audio (``ref_wav`` / ``ref_wavs``
    / ``ref_latent`` / ``ref_latents``), a Speaker Inversion embedding (``ref_embed``) or a
    ``voice_caption``. A continuation gives the preceding audio (``continuation_wav`` or
    ``continuation_latent``) with its transcript (``original_text``); ``text`` is then only
    what is spoken next.

    ``cfg_guidance_mode`` and the ``cfg_*``, ``truncation_factor``, ``rescale_*``,
    ``speaker_kv_*``, ``speaker_uncond_mode``, ``t_schedule_mode`` and ``sway_coeff`` fields
    apply to RF models; a MeanFlow model has its guidance distilled in and ignores them.

    A v4.1 model takes ``caption`` (guided by ``cfg_scale_caption`` on the interval of
    ``cfg_min_t`` / ``cfg_max_t``) together with any speaker source, and neither the voice and
    style captions nor a continuation.
    """

    text: str

    # --- conditions
    voice_caption: str | None = None
    style_caption: str | None = None
    # Paths. The plural forms are concatenated in the given order.
    ref_wav: str | None = None
    ref_wavs: list[str] | None = None
    ref_latent: str | None = None
    ref_latents: list[str] | None = None
    ref_embed: str | None = None
    # Loudness target of reference waveforms before encoding; None leaves the level alone,
    # and ref_ensure_max then only scales down a clip that peaks above 1.
    ref_normalize_db: float | None = -16.0
    ref_ensure_max: bool = True
    # None selects the cap the checkpoint was trained with (30 s if it had none). A
    # non-positive value disables the cap; NaN and infinity are errors.
    max_ref_seconds: float | None = None
    original_text: str | None = None
    continuation_wav: str | None = None
    continuation_latent: str | None = None
    # Token limits; None uses the limits the checkpoint was trained with.
    max_text_len: int | None = None
    max_voice_len: int | None = None
    max_style_len: int | None = None
    # Runtime LoRA adapter directory; None (or a name such as "none", see
    # BASE_MODEL_ADAPTER_NAMES) runs the base model.
    lora_adapter: str | None = None

    # --- length of the generated audio
    # None lets the Duration Predictor decide; duration_scale then stretches its result.
    seconds: float | None = None
    duration_scale: float = 1.0
    min_seconds: float = 0.5
    # None uses the training clip length, which is also the upper bound.
    max_seconds: float | None = None

    # --- sampling
    # None: 40 steps for an RF model, 4 for a MeanFlow model.
    num_steps: int | None = None
    # None draws a random seed; candidate i uses seed + 100000 * i.
    seed: int | None = None
    num_candidates: int = 1
    cfg_guidance_mode: str = "independent"
    cfg_scale_text: float = 3.0
    cfg_scale_speaker: float = 5.0
    cfg_scale_voice: float = 3.0
    cfg_scale_style: float = 5.0
    # Guidance of the transcript's annotation tags.
    cfg_scale_tag: float = DEFAULT_TAG_SCALE
    # Guidance interval in flow time (t=1 is noise). The weak conditions guide only at high
    # noise (see guidance.CfgGuidance).
    cfg_min_t: float = 0.5
    cfg_max_t: float = 1.0
    cfg_min_t_voice: float = 0.7
    cfg_min_t_style: float = 0.7
    cfg_min_t_tag: float = 0.7
    truncation_factor: float | None = None
    rescale_k: float | None = None
    rescale_sigma: float | None = None
    context_kv_cache: bool = True
    speaker_kv_scale: float | None = None
    speaker_kv_min_t: float | None = None
    speaker_kv_max_layers: int | None = None
    speaker_uncond_mode: str = "mask"
    t_schedule_mode: str = "linear"
    sway_coeff: float = -1.0

    # --- decoding
    # "sequential" decodes one candidate at a time, "batch" all at once.
    decode_mode: str = "sequential"
    # Cut each candidate where its latent goes flat (see audio_io.find_flattening_point);
    # tail_window_size is in frames.
    trim_tail: bool = True
    tail_window_size: int = 20
    tail_std_threshold: float = 0.05
    tail_mean_threshold: float = 0.1

    # Opt-in NVIDIA CUDA Graph replay of RF velocity evaluations.
    rf_cuda_graph: bool = False

    # Keep the v5 positional arguments above in their original order.
    # v4 guides its single caption on the text and speaker interval.
    caption: str | None = None
    max_caption_len: int | None = None
    cfg_scale_caption: float = 3.0
    # Callers that split long texts can retry with a shorter input.
    strict_duration_limit: bool = True
    # WaveEx extrapolates between selected RF evaluations.
    waveex: WaveExConfig | None = None

    # --- speaker and caption conditions computed by the caller (no command-line option)
    # Reuse a speaker condition in place of reference audio or an embedding
    speaker_condition_override: SpeakerCondition | None = None
    # Supply the encoded caption and its mask together in place of caption text
    caption_state_override: torch.Tensor | None = None
    caption_mask_override: torch.Tensor | None = None
    caption_override_kind: Literal["voice", "style"] | None = None
    # Capture the first candidate as a reference for subsequent requests
    capture_generated_speaker_condition: bool = False

    # --- reading and accent control (v4.1 checkpoints with RuntimeKey.reading_lora_adapter)
    # Reading spans use character offsets in the original text
    reading_spans: tuple[ReadingSpan, ...] | None = None
    # None inherits the runtime tokenizer policy
    use_rare_token_split: bool | None = None
    # Optional readings for spans expanded to token boundaries
    reading_extra_text_to_moras: ExtraTextToMorasFn | None = None
    reading_extra_text_hl: ExtraTextHLFn | None = None

    @property
    def speaker_kind(self) -> str:
        """Where the speaker condition comes from: ``"condition"`` (a precomputed
        :class:`SpeakerCondition`), ``"embed"`` (a Speaker Inversion embedding),
        ``"reference"`` (reference audio) or ``"none"``."""
        if self.speaker_condition_override is not None:
            return "condition"
        if self.ref_embed is not None:
            return "embed"
        if any((self.ref_wav, self.ref_wavs, self.ref_latent, self.ref_latents)):
            return "reference"
        return "none"

    @property
    def uses_speaker(self) -> bool:
        """Whether the request is conditioned on a speaker."""
        return self.speaker_kind != "none"

    @property
    def lora_adapter_dir(self) -> str | None:
        """The adapter directory the request names, as written, or None for the base model."""
        if self.lora_adapter is None:
            return None
        name = str(self.lora_adapter).strip()
        return None if name.lower() in BASE_MODEL_ADAPTER_NAMES else name

    def guidance(self) -> CfgGuidance:
        """The guidance scales and intervals this request asks for."""
        return CfgGuidance(
            scale_text=float(self.cfg_scale_text),
            scale_speaker=float(self.cfg_scale_speaker),
            scale_voice=float(self.cfg_scale_voice),
            scale_style=float(self.cfg_scale_style),
            scale_tag=float(self.cfg_scale_tag),
            min_t=float(self.cfg_min_t),
            max_t=float(self.cfg_max_t),
            min_t_voice=float(self.cfg_min_t_voice),
            min_t_style=float(self.cfg_min_t_style),
            min_t_tag=float(self.cfg_min_t_tag),
        )

    def v4_guidance(self) -> CfgGuidance:
        """
        v4 系のガイダンスの強度と適用区間を返す。
        単一のキャプションには voice の条件を使う。
        適用区間は本文・話者と共通で、`cfg_min_t` から `cfg_max_t` までとする。

        Returns:
            CfgGuidance: キャプションを voice の枠へ割り当て、スタイルを使わないガイダンス
        """

        return replace(
            self.guidance(),
            scale_voice=float(self.cfg_scale_caption),
            min_t_voice=float(self.cfg_min_t),
            scale_style=0.0,
        )

    @property
    def separate_tag_scale(self) -> float | None:
        """The tag scale if tags need their own (tag-drop) branch, else None (see
        ``CfgGuidance.needs_tag_branch``)."""
        guidance = self.guidance()
        return guidance.scale_tag if guidance.needs_tag_branch else None


@dataclass
class SamplingResult:
    """The audio of one request.

    ``audios`` holds one (1, samples) tensor per candidate at ``sample_rate`` Hz, and
    ``audio`` is the first of them. ``stage_timings`` lists (stage name, seconds) in
    execution order, ``total_to_decode`` is the seconds from the end of request validation
    to the finished (decoded and watermarked) audio, and ``messages`` are the ``info:`` /
    ``warning:`` notes for the user.
    """

    audio: torch.Tensor
    audios: list[torch.Tensor]
    sample_rate: int
    stage_timings: list[tuple[str, float]]
    total_to_decode: float
    used_seed: int
    messages: list[str]
    # The first generated candidate, when requested as a speaker condition
    speaker_condition: SpeakerCondition | None = None


# ------------------------------------------------------------------------------- batching


def conditioning_text(req: SamplingRequest, normalized_text: str) -> str:
    """The transcript the model is conditioned on: ``normalized_text``, preceded by the
    transcript of the continuation audio if there is one."""
    if req.original_text:
        normalized_text = normalize_text(req.original_text, preserve_tags=True) + normalized_text
    return normalized_text.strip()


def has_droppable_tags(req: SamplingRequest) -> bool:
    """Whether the request's transcript has annotation tags that a tag-drop branch removes."""
    full_text = conditioning_text(req, normalize_text(req.text, preserve_tags=True))
    return tag_dropout_text(full_text) is not None


def shared_tag_scale(requests: Sequence[SamplingRequest]) -> float | None:
    """The tag scale of a batch, or None if no row needs a tag-drop branch.

    Only a tagged transcript can set it. Plain rows may join that batch regardless of the
    tag scale they ask for, since they have no tags to guide.
    """
    for req in requests:
        if req.separate_tag_scale is not None and has_droppable_tags(req):
            return req.separate_tag_scale
    return None


def batch_compatibility_key(
    req: SamplingRequest, *, plain_tag_scale: float | None = None
) -> tuple[Any, ...] | None:
    """Requests with equal keys can share one ``synthesize_batch`` call; None means the
    request must run alone.

    A batch runs one sampler with one set of guidance settings, and the set of conditions
    that are present decides which guidance branches exist, so both are part of the key.
    ``plain_tag_scale`` is the batch's tag scale (:func:`shared_tag_scale`), which a
    request without tags adopts.
    """
    if str(req.speaker_uncond_mode).strip().lower() == "noise":
        return None
    # With only tag guidance enabled on the text axis, alternating CFG has a
    # text turn only for transcripts with droppable tags.
    tag_scale = req.separate_tag_scale
    has_tags = (tag_scale is not None or plain_tag_scale is not None) and has_droppable_tags(req)
    tag_only_turn = (
        str(req.cfg_guidance_mode).strip().lower() == "alternating"
        and req.cfg_scale_text <= 0
        and has_tags
        and tag_scale is not None
        and tag_scale > 0
    )
    return (
        req.lora_adapter_dir,
        req.num_steps,
        req.cfg_guidance_mode,
        req.cfg_scale_text,
        tag_scale if has_tags else plain_tag_scale,
        tag_only_turn,
        req.cfg_scale_speaker,
        req.cfg_scale_voice,
        req.cfg_scale_style,
        req.cfg_min_t,
        req.cfg_max_t,
        req.cfg_min_t_voice,
        req.cfg_min_t_style,
        req.cfg_min_t_tag,
        req.truncation_factor,
        req.rescale_k,
        req.rescale_sigma,
        req.context_kv_cache,
        req.rf_cuda_graph,
        req.speaker_kv_scale,
        req.speaker_kv_min_t,
        req.speaker_kv_max_layers,
        req.speaker_uncond_mode,
        req.t_schedule_mode,
        req.sway_coeff,
        req.waveex,
        req.max_text_len,
        req.speaker_kind,
        req.voice_caption is not None and req.voice_caption.strip() != "",
        req.style_caption is not None and req.style_caption.strip() != "",
        req.caption is not None and req.caption.strip() != "",
        req.caption_state_override is not None,
        req.caption_override_kind,
        req.cfg_scale_caption,
        req.max_caption_len,
        req.use_rare_token_split,
        bool(req.reading_spans),
    )


def check_batch_compatible(requests: Sequence[SamplingRequest], *, tag_scale: float | None) -> None:
    """Raise unless ``requests`` can share one batch with the tag scale ``tag_scale``."""
    if len(requests) <= 1:
        return
    first_key = batch_compatibility_key(requests[0], plain_tag_scale=tag_scale)
    if first_key is None:
        raise ValueError("Request 0 cannot run in a batch; see batch_compatibility_key.")
    for index, req in enumerate(requests[1:], start=1):
        if batch_compatibility_key(req, plain_tag_scale=tag_scale) != first_key:
            raise ValueError(
                f"Request {index} cannot share a batch with request 0; see batch_compatibility_key."
            )


# --------------------------------------------------------------------- validating a request


@dataclass
class RequestPlan:
    """A request on its way through the runtime.

    Planning checks the request and resolves its defaults (the first block of fields);
    preparing it then loads its inputs and fixes the target length (the second block).
    """

    req: SamplingRequest
    messages: list[str]
    stage_timings: list[tuple[str, float]]
    uses_speaker: bool
    num_steps: int
    # Length of the audio to generate, in seconds: the manual length if the request sets
    # one, and the bounds applied to it or to the predicted length.
    manual_seconds: float | None
    duration_scale: float
    min_seconds: float
    max_seconds: float
    num_candidates: int
    decode_mode: str
    # The new text, normalized; the transcript of a continuation is not part of it.
    normalized_text: str
    # Token limits of the transcript and of the voice and style captions (and of the caption
    # of a v4.1 model).
    max_text_len: int
    max_voice_len: int
    max_style_len: int
    max_caption_len: int
    guidance: CfgGuidance
    # Keyword arguments of rf.sample_euler_rf_cfg; unused for a MeanFlow model.
    rf_options: dict[str, Any]
    used_seed: int

    # One row per candidate, as model.encode_conditions reads it.
    condition_batch: dict[str, torch.Tensor] | None = None
    # (frames, latent_dim) on the CPU: the most recent audio before the target; no frames
    # without a continuation.
    history_latent: torch.Tensor | None = None
    target_frames: int = 0
    target_samples: int = 0
    # Reading spans mapped to the normalized text
    reading_spans: list[ReadingSpan] = field(default_factory=list)
    # The duration predictor always sees the first pass, before reading overrides
    duration_text_override: tuple[torch.Tensor, torch.Tensor] | None = None


def check_condition_inputs(req: SamplingRequest) -> None:
    """Raise on condition fields that are out of range or contradict each other."""
    if req.max_ref_seconds is not None and not math.isfinite(req.max_ref_seconds):
        raise ValueError(
            "max_ref_seconds must be a finite number (a value <= 0 disables the cap), "
            f"got {req.max_ref_seconds}"
        )
    if not math.isfinite(req.cfg_scale_tag) or req.cfg_scale_tag < 0:
        raise ValueError("cfg_scale_tag must be finite and nonnegative")
    if req.continuation_wav and req.continuation_latent:
        raise ValueError("Specify one continuation audio source")
    if bool(req.continuation_wav or req.continuation_latent) != bool(
        req.original_text and req.original_text.strip()
    ):
        raise ValueError("Continuation requires original_text and original audio")
    if req.uses_speaker and (req.voice_caption or "").strip():
        raise ValueError(
            "voice_caption cannot be combined with a speaker reference "
            "(reference audio or a Speaker Inversion embedding); choose one"
        )
    override = req.speaker_condition_override
    if override is not None and (
        override.state.ndim != 3
        or override.mask.ndim != 2
        or override.state.shape[0] != 1
        or override.mask.shape != override.state.shape[:2]
    ):
        raise ValueError(
            "speaker_condition_override must hold one row: state (1, tokens, dim) and mask "
            f"(1, tokens), got state={tuple(override.state.shape)} "
            f"mask={tuple(override.mask.shape)}."
        )
    caption_state, caption_mask = req.caption_state_override, req.caption_mask_override
    if (caption_state is None) != (caption_mask is None):
        raise ValueError("caption_state_override and caption_mask_override must be set together.")
    if req.caption_override_kind is not None:
        if req.caption_override_kind not in ("voice", "style"):
            raise ValueError(
                "caption_override_kind must be 'voice' or 'style', "
                f"got {req.caption_override_kind!r}."
            )
        if caption_state is None:
            raise ValueError(
                "caption_override_kind requires caption_state_override and caption_mask_override."
            )
    if caption_state is not None and caption_mask is not None:
        if (
            caption_state.ndim != 3
            or caption_mask.ndim != 2
            or caption_state.shape[0] != 1
            or caption_state.shape[1] < 1
            or caption_mask.shape != caption_state.shape[:2]
        ):
            raise ValueError(
                "caption_state_override and caption_mask_override must hold one row: state "
                f"(1, tokens, dim) and mask (1, tokens), got state={tuple(caption_state.shape)} "
                f"mask={tuple(caption_mask.shape)}."
            )
        if not caption_state.is_floating_point():
            raise ValueError(
                f"caption_state_override must be floating point, got {caption_state.dtype}."
            )
        if caption_mask.dtype != torch.bool:
            raise ValueError(
                f"caption_mask_override must have dtype torch.bool, got {caption_mask.dtype}."
            )


def resolve_caption_override_kind(
    req: SamplingRequest, *, v4: bool
) -> Literal["voice", "style"] | None:
    """
    `caption_state_override` が差し替えるキャプションの枠 (`voice` または `style`) を決める。

    v4 系では単一のキャプションを `voice` に格納するため、None または `"voice"` を受け付ける。
    v5 では `caption_override_kind` を省略すると、符号化時と同じく `"style"` を使う。
    声質を差し替える場合は、符号化時の `kind` と合成時の `caption_override_kind` に
    それぞれ `"voice"` を指定する。

    Args:
        req (SamplingRequest): 検証済みの要求
        v4 (bool): v4.1 のモデルなら True

    Returns:
        Literal["voice", "style"] | None: 差し替え先の枠 (`caption_state_override` がなければ None)

    Raises:
        ValueError: モデル系列で無効な `caption_override_kind` が指定された場合
    """

    if req.caption_state_override is None:
        return None
    if v4:
        if req.caption_override_kind not in (None, "voice"):
            raise ValueError(
                "v4.1 checkpoints have a single caption; caption_override_kind cannot be 'style'."
            )
        return "voice"
    if req.caption_override_kind is not None:
        return req.caption_override_kind
    return "style"


def check_model_family_inputs(req: SamplingRequest, *, v4: bool) -> None:
    """
    要求の条件が、モデルの系列 (v5 か v4.1) で使えるものかを検証する。

    v4.1 のモデルは単一キャプション (`caption`) を参照音声と組み合わせて使え、
    声質・スタイルのキャプションと継続生成を持たない。v5 のモデルは `caption` を持たず、
    `voice_caption` / `style_caption` と `caption_state_override` を使う。

    Args:
        req (SamplingRequest): 検証する要求
        v4 (bool): v4.1 のモデルなら True

    Raises:
        ValueError: モデルの系列で使えない条件が指定された場合
    """

    override_kind = resolve_caption_override_kind(req, v4=v4)
    if v4:
        if (req.voice_caption or "").strip() or (req.style_caption or "").strip():
            raise ValueError(
                "v4.1 checkpoints take one caption (caption / --caption), not voice_caption "
                "or style_caption."
            )
        if req.continuation_wav or req.continuation_latent or (req.original_text or "").strip():
            raise ValueError("v4.1 checkpoints do not support continuation.")
        return
    if (req.caption or "").strip():
        raise ValueError(
            "caption (--caption) is the single caption of v4.1 checkpoints; "
            "v5 checkpoints take voice_caption and style_caption."
        )
    if override_kind == "voice" and req.uses_speaker:
        raise ValueError(
            "voice caption override cannot be combined with a speaker reference "
            "(reference audio or a Speaker Inversion embedding); choose one."
        )


def resolve_num_steps(req: SamplingRequest, *, is_meanflow: bool) -> int:
    """The number of sampling steps: the request's, else the default of the model kind."""
    default = DEFAULT_MEANFLOW_STEPS if is_meanflow else DEFAULT_RF_STEPS
    num_steps = default if req.num_steps is None else int(req.num_steps)
    if num_steps <= 0:
        raise ValueError(f"num_steps must be > 0, got {req.num_steps}")
    return num_steps


def resolve_duration_bounds(
    req: SamplingRequest, *, clip_seconds: float
) -> tuple[float | None, float, float, float]:
    """``(manual_seconds, duration_scale, min_seconds, max_seconds)`` of a request.

    Generation is one pass, so ``max_seconds`` never exceeds ``clip_seconds``, the length
    of a training clip.
    """
    manual_seconds = None if req.seconds is None else float(req.seconds)
    if manual_seconds is not None and (not math.isfinite(manual_seconds) or manual_seconds <= 0):
        raise ValueError(f"seconds must be > 0 when provided, got {req.seconds}")
    duration_scale = float(req.duration_scale)
    if not math.isfinite(duration_scale) or duration_scale <= 0:
        raise ValueError(f"duration_scale must be > 0, got {duration_scale}")
    min_seconds = float(req.min_seconds)
    max_seconds = (
        clip_seconds if req.max_seconds is None else min(float(req.max_seconds), clip_seconds)
    )
    if not math.isfinite(min_seconds) or min_seconds <= 0:
        raise ValueError(f"min_seconds must be > 0, got {min_seconds}")
    if math.isnan(max_seconds) or max_seconds < min_seconds:
        raise ValueError(
            f"max_seconds must be >= min_seconds, got min={min_seconds} max={max_seconds}"
        )
    return manual_seconds, duration_scale, min_seconds, max_seconds


def resolve_decode_options(req: SamplingRequest) -> tuple[int, str]:
    """``(num_candidates, decode_mode)`` of a request."""
    num_candidates = int(req.num_candidates)
    if num_candidates <= 0:
        raise ValueError(f"num_candidates must be > 0, got {num_candidates}")
    decode_mode = str(req.decode_mode).strip().lower()
    if decode_mode not in {"sequential", "batch"}:
        raise ValueError(
            f"Unsupported decode_mode={req.decode_mode!r}. Expected one of: sequential, batch."
        )
    return num_candidates, decode_mode


def normalize_request_text(text: str, *, v4: bool) -> str:
    """
    要求の本文を、モデルの系列の推論時の規則で正規化する。

    v4 系では :func:`~irodori_tts.text_normalization.normalize_v4_text` を使う。
    v5 の継続生成では、前の本文との区切りを保つために前後の空白を残す。
    空白を取り除くのはトークン化の直前とする。

    Args:
        text (str): 正規化する本文
        v4 (bool): v4.1 のモデルなら True

    Returns:
        str: 正規化した本文 (空になることもある)
    """

    if v4:
        return normalize_v4_text(text).strip()
    return normalize_text(text, preserve_tags=True)


def resolve_text(req: SamplingRequest, *, v4: bool = False) -> str:
    """The normalized text of a request (:func:`normalize_request_text`); an error if
    nothing is left."""
    normalized_text = normalize_request_text(str(req.text), v4=v4)
    if not normalized_text.strip():
        raise ValueError("text became empty after normalization.")
    return normalized_text


def resolve_token_limits(
    req: SamplingRequest,
    *,
    default_text: int,
    default_voice: int,
    default_style: int,
    default_caption: int,
) -> tuple[int, int, int, int]:
    """``(max_text_len, max_voice_len, max_style_len, max_caption_len)`` of a request: its own
    limits, else the given defaults (the limits the checkpoint was trained with).

    A limit above the trained one raises :class:`~irodori_tts.limits.InputLimitExceededError`:
    the model has never seen longer inputs, and nothing is truncated to fit."""
    limits = []
    for name, default in (
        ("max_text_len", default_text),
        ("max_voice_len", default_voice),
        ("max_style_len", default_style),
        ("max_caption_len", default_caption),
    ):
        requested = getattr(req, name)
        limit = default if requested is None else int(requested)
        if limit <= 0:
            raise ValueError(f"{name} must be > 0, got {limit}")
        if limit > default:
            raise InputLimitExceededError(name=name, actual=limit, limit=default)
        limits.append(limit)
    return limits[0], limits[1], limits[2], limits[3]


def resolve_noise_options(req: SamplingRequest) -> dict[str, float | None]:
    """The request's initial-noise truncation and temporal score rescaling, as sampler
    arguments."""
    truncation_factor = None if req.truncation_factor is None else float(req.truncation_factor)
    rescale_k = None if req.rescale_k is None else float(req.rescale_k)
    rescale_sigma = None if req.rescale_sigma is None else float(req.rescale_sigma)
    if truncation_factor is not None and truncation_factor <= 0:
        raise ValueError(f"truncation_factor must be > 0, got {truncation_factor}")
    if (rescale_k is None) != (rescale_sigma is None):
        raise ValueError("rescale_k and rescale_sigma must be set together.")
    if rescale_k is not None and rescale_k <= 0:
        raise ValueError(f"rescale_k must be > 0, got {rescale_k}")
    if rescale_sigma is not None and rescale_sigma <= 0:
        raise ValueError(f"rescale_sigma must be > 0, got {rescale_sigma}")
    return {
        "truncation_factor": truncation_factor,
        "rescale_k": rescale_k,
        "rescale_sigma": rescale_sigma,
    }


def resolve_speaker_kv_options(
    req: SamplingRequest, *, uses_speaker: bool
) -> tuple[dict[str, float | int | None], list[str]]:
    """The request's speaker key/value scaling as sampler arguments, and the notes about
    it. The scaling is dropped when the request has no speaker."""
    scale = None if req.speaker_kv_scale is None else float(req.speaker_kv_scale)
    min_t = None
    max_layers = None if req.speaker_kv_max_layers is None else int(req.speaker_kv_max_layers)
    messages: list[str] = []
    if scale is not None and not uses_speaker:
        messages.append(
            "info: speaker conditioning is disabled for this request; ignoring speaker_kv_scale."
        )
        scale = None
    elif scale is not None:
        if scale <= 0:
            raise ValueError(f"speaker_kv_scale must be > 0, got {scale}")
        min_t = (
            DEFAULT_SPEAKER_KV_MIN_T
            if req.speaker_kv_min_t is None
            else float(req.speaker_kv_min_t)
        )
        if not (0.0 <= min_t <= 1.0):
            raise ValueError(f"speaker_kv_min_t must be in [0, 1], got {min_t}")
        if max_layers is not None and max_layers < 0:
            raise ValueError(f"speaker_kv_max_layers must be >= 0 when specified, got {max_layers}")
    return {
        "speaker_kv_scale": scale,
        "speaker_kv_max_layers": max_layers,
        "speaker_kv_min_t": min_t,
    }, messages


def resolve_guidance(
    req: SamplingRequest,
    *,
    is_meanflow: bool,
    uses_speaker: bool,
    num_steps: int,
    v4: bool = False,
) -> tuple[CfgGuidance, str, list[str]]:
    """``(guidance, guidance mode, notes)`` for a request on its own.

    Speaker guidance is switched off for a request without a speaker. A MeanFlow model was
    distilled from guided targets and takes no guidance at inference. A v4.1 model guides
    its caption in the voice slot (:meth:`SamplingRequest.v4_guidance`).
    """
    guidance = req.v4_guidance() if v4 else req.guidance()
    if is_meanflow:
        return (
            replace(guidance, scale_text=0.0, scale_speaker=0.0),
            "independent",
            [
                f"info: MeanFlow checkpoint uses fused training-time CFG with "
                f"{num_steps} NFE; runtime CFG and RF sampler controls are ignored."
            ],
        )
    mode = str(req.cfg_guidance_mode).strip().lower()
    if mode not in {"independent", "alternating"}:
        raise ValueError(
            f"Unsupported cfg_guidance_mode={req.cfg_guidance_mode!r}. "
            "Expected one of: independent, alternating."
        )
    messages: list[str] = []
    if not uses_speaker:
        if guidance.scale_speaker > 0.0:
            messages.append(
                "info: speaker conditioning is disabled for this checkpoint or request; "
                "ignoring cfg_scale_speaker."
            )
        guidance = replace(guidance, scale_speaker=0.0)
    return guidance, mode, messages
