"""The DACVAE audio codec: waveform <-> latent frames, and helpers for stored latents."""

from __future__ import annotations

import sys
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import numpy as np
import torch
import torchaudio
from huggingface_hub import hf_hub_download
from numpy.typing import NDArray
from torch.nn.utils.weight_norm import WeightNorm

from .audio_io import load_audio
from .audiotools_loudness import AudioToolsLoudness
from .devices import release_device_memory


_CODEC_DEFAULT = object()
# Cache resampling kernels by rate, device and dtype.
_RESAMPLER_CACHE_MAX_ENTRIES = 32

# Latent frames per second of audio.
FRAMES_PER_SECOND = 25
# Legacy alias retained for public API compatibility with existing callers.
DACVAE_LATENT_FRAMES_PER_SECOND = FRAMES_PER_SECOND


DACVAE_WINDOW_MAX_FRAMES = 320
# Context discarded on each side of a decoded window.
DACVAE_WINDOW_OVERLAP_FRAMES = 8

DACVAE_WINDOW_MIN_FRAMES = 32


def coerce_latent_shape(latent: torch.Tensor, latent_dim: int) -> torch.Tensor:
    """
    Normalize a stored latent to (T, D): T frames of ``latent_dim`` values.
    Accepts common layouts: (T, D), (D, T), (1, T, D), (1, D, T).
    """
    if latent.ndim == 3 and latent.shape[0] == 1:
        latent = latent[0]
    if latent.ndim != 2:
        raise ValueError(f"Unsupported latent shape: {tuple(latent.shape)}")

    if latent.shape[1] == latent_dim:
        return latent
    if latent.shape[0] == latent_dim:
        return latent.transpose(0, 1).contiguous()
    raise ValueError(
        f"Could not infer latent layout for shape={tuple(latent.shape)} and latent_dim={latent_dim}"
    )


@dataclass
class DACVAECodec:
    """A loaded DACVAE model with the settings to encode and decode with it.

    Audio is mono at ``sample_rate`` Hz; a latent has ``latent_dim`` values per frame and
    one frame per ``model.hop_length`` samples.
    """

    model: torch.nn.Module
    sample_rate: int
    latent_dim: int
    device: torch.device
    dtype: torch.dtype
    deterministic_encode: bool
    deterministic_decode: bool
    normalize_db: float | None
    _resamplers: OrderedDict[
        tuple[int, torch.device, torch.dtype],
        torchaudio.transforms.Resample,
    ] = field(
        default_factory=OrderedDict,
        init=False,
        repr=False,
    )

    def park_weights(self) -> None:
        """Keep execution settings intact while returning the idle codec weights to RAM."""
        self.model.cpu()
        # Legacy weight_norm also caches a computed tensor outside parameters and buffers.
        for layer in self.model.modules():
            for hook in layer._forward_pre_hooks.values():
                if isinstance(hook, WeightNorm):
                    setattr(layer, hook.name, getattr(layer, hook.name).detach().cpu())

    @classmethod
    def load(
        cls,
        repo_id: str = "Aratako/Semantic-DACVAE-Japanese-32dim",
        device: str = "cuda",
        dtype: torch.dtype | None = None,
        deterministic_encode: bool = True,
        deterministic_decode: bool = True,
        normalize_db: float | None = -16.0,
    ) -> DACVAECodec:
        # Prefer installed package; fallback to local clone at ../dacvae.
        try:
            from dacvae import DACVAE
        except ImportError:
            local_repo = Path(__file__).resolve().parents[2] / "dacvae"
            if local_repo.exists():
                sys.path.insert(0, str(local_repo))
            from dacvae import DACVAE

        location = str(repo_id).strip()
        if location.startswith("hf://"):
            location = location[len("hf://") :]
        if not Path(location).exists() and "/" in location and not location.endswith(".pth"):
            try:
                location = hf_hub_download(repo_id=location, filename="weights.pth")
                print(f"[codec] dacvae: hf://{repo_id} -> {location}", flush=True)
            except Exception:
                # Let DACVAE.load surface a clearer error if this is not a valid path/repo.
                pass

        # Cast before upload to avoid a temporary full-precision copy on the GPU.
        model = DACVAE.load(location).eval()
        if dtype is not None:
            model = model.to(device=device, dtype=dtype)
        else:
            model = model.to(device=device)

        decoder = getattr(model, "decoder", None)
        if decoder is not None and hasattr(decoder, "alpha"):
            decoder.alpha = 0.0
            if hasattr(decoder, "wm_model"):
                # Irodori checkpoints were trained without the DACVAE watermark branch.
                # Keep decode output mono while skipping that encode/decode path.
                def _watermark_passthrough(
                    x: torch.Tensor,
                    message: torch.Tensor | None = None,
                    _decoder=decoder,
                ) -> torch.Tensor:
                    del message
                    return _decoder.wm_model.encoder_block.forward_no_conv(x)

                decoder.watermark = _watermark_passthrough

        if deterministic_decode:
            cls._configure_deterministic_decode(model=model, device=device)

        model_dtype = next(model.parameters()).dtype
        # Infer latent dimension by encoding a tiny random signal.
        dummy = torch.zeros(1, 1, 2048, device=device, dtype=model_dtype)
        with torch.inference_mode():
            z = model.encode(dummy)  # (B, D, T)
        return cls(
            model=model,
            sample_rate=int(model.sample_rate),
            latent_dim=int(z.shape[1]),
            device=torch.device(device),
            dtype=model_dtype,
            deterministic_encode=bool(deterministic_encode),
            deterministic_decode=bool(deterministic_decode),
            normalize_db=None if normalize_db is None else float(normalize_db),
        )

    @staticmethod
    def _configure_deterministic_decode(model: torch.nn.Module, device: str | torch.device) -> None:
        decoder = getattr(model, "decoder", None)
        wm_model = getattr(decoder, "wm_model", None)
        msg_processor = getattr(wm_model, "msg_processor", None)
        if wm_model is None or msg_processor is None:
            return
        nbits = int(msg_processor.nbits)
        message_device = torch.device(device)

        def _fixed_message(batch_size: int) -> torch.Tensor:
            return torch.zeros((batch_size, nbits), dtype=torch.float32, device=message_device)

        wm_model.random_message = _fixed_message

    @staticmethod
    def measure_loudness(wav: torch.Tensor, sample_rate: int) -> torch.Tensor:
        """
        AudioTools 0.7.2 と同じ統合ラウドネスを CPU で測定する。

        Args:
            wav (torch.Tensor): モノラル波形
            sample_rate (int): サンプリング周波数

        Returns:
            torch.Tensor: CPU 上の float32 ラウドネス値

        Raises:
            ValueError: 入力が1次元のモノラル波形ではない場合
        """

        return AudioToolsLoudness.measure(wav, sample_rate)

    @staticmethod
    def _normalize_loudness(
        wav: torch.Tensor, sample_rate: int, target_db: float | None
    ) -> torch.Tensor:
        """
        AudioTools 0.7.2 と同じ順序でラウドネスとピークを正規化する。

        Args:
            wav (torch.Tensor): モノラル波形または単一チャンネル波形
            sample_rate (int): サンプリング周波数
            target_db (float | None): 目標ラウドネス。None の場合は入力を変更しない

        Returns:
            torch.Tensor: 入力と同じデバイス上の float32 モノラル波形

        Raises:
            ValueError: 入力をモノラル波形として扱えない場合
        """

        return AudioToolsLoudness.normalize(wav, sample_rate, target_db)

    @torch.inference_mode()
    def encode_waveform(
        self,
        waveform: torch.Tensor,
        sample_rate: int,
        *,
        normalize_db: float | None | object = _CODEC_DEFAULT,
        ensure_max: bool | None = None,
    ) -> torch.Tensor:
        """
        Input:
          waveform: (B, C, T) or (C, T)
          normalize_db: Optional target loudness (LUFS-like dB) applied before encode
          ensure_max: If True and normalize_db is None, scale down only when abs peak exceeds 1.0
        Output:
          latent: (B, T_latent, D_latent)
        """
        if waveform.ndim == 2:
            waveform = waveform.unsqueeze(0)
        if waveform.ndim != 3:
            raise ValueError(f"Expected waveform ndim=3, got shape={tuple(waveform.shape)}")

        if waveform.shape[1] != 1:
            waveform = waveform.mean(dim=1, keepdim=True)
        if sample_rate != self.sample_rate:
            resampler_key = (sample_rate, waveform.device, waveform.dtype)
            resampler = self._resamplers.get(resampler_key)
            if resampler is None:
                resampler = torchaudio.transforms.Resample(
                    sample_rate,
                    self.sample_rate,
                    dtype=waveform.dtype,
                ).to(device=waveform.device)
                self._resamplers[resampler_key] = resampler
                if len(self._resamplers) > _RESAMPLER_CACHE_MAX_ENTRIES:
                    self._resamplers.popitem(last=False)
            else:
                self._resamplers.move_to_end(resampler_key)
            waveform = resampler(waveform)

        if normalize_db is _CODEC_DEFAULT:
            effective_normalize_db = self.normalize_db
        elif normalize_db is None:
            effective_normalize_db = None
        else:
            effective_normalize_db = float(normalize_db)
        # audiotools normalization already applies ensure_max_of_audio(), so codec-side
        # peak scaling is only needed when normalization is disabled.
        effective_ensure_max = (
            effective_normalize_db is None and bool(ensure_max) if ensure_max is not None else False
        )

        if effective_normalize_db is not None or effective_ensure_max:
            # Only loudness normalization and peak limiting require float32 on the CPU.
            waveform = waveform.to(device="cpu", dtype=torch.float32)
            # Keep behavior deterministic per utterance by normalizing each waveform independently.
            processed: list[torch.Tensor] = []
            for wav in waveform.squeeze(1):
                if effective_normalize_db is not None:
                    wav = self._normalize_loudness(
                        wav, sample_rate=self.sample_rate, target_db=effective_normalize_db
                    )
                wav = wav.squeeze()
                if wav.ndim != 1:
                    raise RuntimeError(
                        "Expected mono per-item waveform after preprocessing, "
                        f"got shape={tuple(wav.shape)}"
                    )
                if effective_ensure_max:
                    peak = wav.abs().max()
                    if torch.isfinite(peak) and peak > 1.0:
                        wav = wav * (1.0 / float(peak))
                processed.append(wav)
            waveform = torch.stack(processed, dim=0).unsqueeze(1)

        # Transfer once, after loudness processing.
        waveform = waveform.to(self.device, dtype=self.dtype)
        if self.deterministic_encode:
            required_paths_present = (
                hasattr(self.model, "encoder")
                and hasattr(self.model, "_pad")
                and hasattr(self.model, "quantizer")
                and hasattr(self.model.quantizer, "in_proj")
            )
            if not required_paths_present:
                raise RuntimeError(
                    "deterministic_encode=True requires encoder/_pad/quantizer.in_proj on DACVAE model."
                )
            z = self.model.encoder(self.model._pad(waveform))
            mean, _scale = self.model.quantizer.in_proj(z).chunk(2, dim=1)
            encoded = mean
        else:
            encoded = self.model.encode(waveform)  # (B, D, T)
        return encoded.transpose(1, 2).contiguous()  # (B, T, D)

    @torch.inference_mode()
    def decode_latent(self, latent: torch.Tensor) -> torch.Tensor:
        """
        Input:
          latent: (B, T, D)
        Output:
          audio: (B, 1, samples)
        """
        if latent.ndim != 3:
            raise ValueError(f"Expected latent ndim=3, got shape={tuple(latent.shape)}")
        z = latent.transpose(1, 2).contiguous().to(self.device, dtype=self.dtype)  # (B, D, T)
        return self.model.decode(z)

    def encode_file(self, path: str | Path) -> torch.Tensor:
        """Encode an audio file; returns the latent (1, T_latent, D_latent) on the CPU."""
        wav, sr = load_audio(path)
        wav = wav.unsqueeze(0)  # (1, C, T)
        return self.encode_waveform(wav, sr).cpu()


@dataclass(frozen=True, slots=True)
class DacvaeWindow:
    """
    1回の復号で使う入力区間と、波形として取り出す出力区間。

    入力区間 [input_start, input_end) には前後の文脈を含める。
    復号した波形から出力区間 [output_start, output_end) だけを取り出す。
    全区間を順につなぐと、元のフレーム列を重複も欠落もなく復元できる。

    Attributes:
        input_start (int): 復号器へ入れる区間の開始フレーム
        input_end (int): 復号器へ入れる区間の終了フレーム (この位置は含まない)
        output_start (int): 出力へ使う区間の開始フレーム
        output_end (int): 出力へ使う区間の終了フレーム (この位置は含まない)
    """

    input_start: int
    input_end: int
    output_start: int
    output_end: int


class LatentDecoder(Protocol):
    """
    潜在を波形へ復号する復号器 (:class:`DACVAECodec` と同じ呼び出し形)。

    固定長の入力形状しか受け付けない復号器 (事前にコンパイルした推論エンジンなど) も、
    この形で包めば :func:`decode_latent_windowed` へ渡せる。
    """

    def decode_latent(self, latent: torch.Tensor) -> torch.Tensor:
        """
        潜在を波形へ復号する。

        Args:
            latent (torch.Tensor): 潜在 (B, T, D)

        Returns:
            torch.Tensor: 波形 (B, 1, T * hop_length 以上)
        """
        ...


def plan_dacvae_windows(
    total_frames: int,
    *,
    t_max: int = DACVAE_WINDOW_MAX_FRAMES,
    overlap: int = DACVAE_WINDOW_OVERLAP_FRAMES,
    t_min: int = DACVAE_WINDOW_MIN_FRAMES,
) -> list[DacvaeWindow]:
    """
    復号器の入力フレーム数の下限と上限を守る窓の並びを作る。

    t_max フレーム以下なら1つの窓で復号する。
    それより長い場合は、出力を t_max - 2 * overlap フレームずつに分ける。
    窓の境界で生じるクリックノイズや歪みを抑えるため、
    前後に最大 overlap フレームを加えて復号し、重複する部分は出力から除く。
    最後の窓が t_min フレームに満たない場合は、入力の開始位置を前にずらして下限を確保する。

    Args:
        total_frames (int): 潜在のフレーム数
        t_max (int): 1つの窓へ入れる最大フレーム数
        overlap (int): 隣の窓と重ねる左右それぞれのフレーム数
        t_min (int): 1つの窓へ入れる最小フレーム数

    Returns:
        list[DacvaeWindow]: 出力区間の昇順に並んだ窓

    Raises:
        ValueError: フレーム数や窓の設定が正でない場合、または上限が下限と重なりを収められない場合
    """

    if total_frames < 1:
        raise ValueError(f"total_frames must be positive: {total_frames}")
    if t_min < 1 or overlap < 0 or t_max < t_min or t_max - 2 * overlap < 1:
        raise ValueError(
            f"Invalid DACVAE window settings: t_max={t_max}, overlap={overlap}, t_min={t_min}"
        )

    # 上限以下の潜在は分割せず、1つの窓で全体を復号する
    if total_frames <= t_max:
        return [DacvaeWindow(0, total_frames, 0, total_frames)]

    # 左右に重なりを加えても上限に収まる出力フレーム数ずつ進める
    stride = t_max - 2 * overlap
    windows: list[DacvaeWindow] = []
    position = 0
    while position < total_frames:
        # 残りが右側の重なりを必要としない長さに収まる場合は、短い端数の窓を作らずに最終窓で一括して復号する
        if total_frames - position <= t_max - overlap:
            end = total_frames
        else:
            end = position + stride
        input_start = max(0, position - overlap)
        input_end = min(total_frames, end + overlap)
        # 窓の入力が下限に満たない場合は、左側へ広げ、先頭に当たってまだ足りない分を右側へ広げて下限を確保する
        if input_end - input_start < t_min:
            input_start = max(0, input_end - t_min)
        if input_end - input_start < t_min:
            input_end = min(total_frames, input_start + t_min)
        windows.append(DacvaeWindow(input_start, input_end, position, end))
        position = end
    return windows


def decode_latent_windowed(
    codec: LatentDecoder,
    latent: torch.Tensor,
    *,
    hop_length: int,
    t_max: int = DACVAE_WINDOW_MAX_FRAMES,
    overlap: int = DACVAE_WINDOW_OVERLAP_FRAMES,
    t_min: int = DACVAE_WINDOW_MIN_FRAMES,
) -> NDArray[np.float32]:
    """
    1発話分の潜在表現を復号し、モノラルの float32 波形を返す。
    t_min フレーム未満なら実際の長さのまま復号器に渡す。
    それ以外は :func:`plan_dacvae_windows` が返す窓ごとに復号し、出力区間だけをつなぐ。

    Args:
        codec (LatentDecoder): 潜在の復号器
        latent (torch.Tensor): 1発話分の潜在 (T, D)
        hop_length (int): 潜在1フレームあたりの波形のサンプル数
        t_max (int): 1つの窓へ入れる最大フレーム数
        overlap (int): 隣の窓と重ねる左右それぞれのフレーム数
        t_min (int): 1つの窓へ入れる最小フレーム数

    Returns:
        NDArray[np.float32]: T * hop_length サンプルのモノラル波形

    Raises:
        ValueError: 潜在が (T, D) の形でない場合、または復号した波形が期待する長さに満たない場合
    """

    if isinstance(hop_length, bool) or hop_length < 1:
        raise ValueError(f"hop_length must be a positive integer, got {hop_length!r}.")
    if latent.ndim != 2 or latent.shape[0] < 1:
        raise ValueError(f"Expected one latent sequence (T, D), got {tuple(latent.shape)}.")
    total_frames = int(latent.shape[0])

    # 下限に満たない短尺は窓計画を通さず、実際の長さのまま直接復号する
    if total_frames < t_min:
        decoded = codec.decode_latent(latent[None].contiguous())[0, 0]
        if decoded.shape[0] < total_frames * hop_length:
            raise ValueError(f"Decoded waveform is shorter than {total_frames} frames.")
        return np.ascontiguousarray(
            decoded[: total_frames * hop_length].float().cpu().numpy(), dtype=np.float32
        )

    # 窓ごとに文脈付きで復号し、重なりの文脈部分を捨てて出力区間だけをつなぐ
    pieces: list[torch.Tensor] = []
    for window in plan_dacvae_windows(total_frames, t_max=t_max, overlap=overlap, t_min=t_min):
        decoded = codec.decode_latent(
            latent[None, window.input_start : window.input_end].contiguous()
        )[0, 0]
        left = (window.output_start - window.input_start) * hop_length
        right = left + (window.output_end - window.output_start) * hop_length
        if decoded.shape[0] < right:
            raise ValueError(
                f"Decoded window [{window.input_start}, {window.input_end}) is shorter than expected."
            )
        pieces.append(decoded[left:right].float())
    return np.ascontiguousarray(torch.cat(pieces).cpu().numpy(), dtype=np.float32)


def warm_up_latent_decoder(
    codec: LatentDecoder,
    *,
    latent_dim: int,
    device: torch.device,
    dtype: torch.dtype,
    hop_length: int,
) -> None:
    """
    窓の最大長の潜在を1回復号し、復号器の初回の呼び出しだけにかかる初期化を済ませる。

    新しいプロセスで最初に復号すると、畳み込みカーネルの選択と読み込みの分だけ遅れる。
    最大長の窓は通常の要求で最も大きな作業領域を使うため、復号後にデバイスのキャッシュ領域を返却し、
    ウォームアップで予約した領域を他の用途へ残す。
    復号した波形を CPU へ写す時点でデバイスの処理は完了しているため、返却の前に別途同期しない。

    Args:
        codec (LatentDecoder): 潜在の復号器
        latent_dim (int): 潜在の次元数
        device (torch.device): 復号器のデバイス
        dtype (torch.dtype): 復号器へ入れる潜在のデータ型
        hop_length (int): 潜在1フレームあたりの波形のサンプル数
    """

    with torch.inference_mode():
        decode_latent_windowed(
            codec,
            torch.zeros((DACVAE_WINDOW_MAX_FRAMES, latent_dim), device=device, dtype=dtype),
            hop_length=hop_length,
        )
    release_device_memory(device)
