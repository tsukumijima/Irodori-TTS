"""
読み・アクセント制御 LoRA を使って、読みを指定した範囲だけ本文の表現を差し替える。

1パス目は LoRA を無効にして本文を符号化し、発話時間の予測に使う。
2パス目は LoRA を有効にして、読みを指定した範囲ごとにタグを付けた本文をまとめて符号化する。
音声生成には、1パス目の本文に2パス目の読みの部分だけを組み込んだ結果を使う。

v4 系では :class:`V4ScopedTextLoRAController` が読みの指定範囲をトークン境界に合わせる。
v5 では :class:`V5ScopedTextLoRAController` で本文用の層だけに LoRA を適用する。
:func:`encode_v5_two_pass_text` は呼び出し側が指定したトークン範囲を使う。
"""

from __future__ import annotations

import copy
import math
import re
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, Protocol

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open

from .limits import InputLimitExceededError
from .model import TextToLatentRFDiT
from .tokenizer import PretrainedTextTokenizer


TAG_PREFIX = "<|prefix|>"
TAG_MIDDLE = "<|middle|>"
TAG_SUFFIX = "<|suffix|>"

_SMALL_KANA = frozenset("ァィゥェォャュョヮヵヶ")
_L2_CASE_PARTICLES = frozenset("がをにへでとはも")
# 「日出」と「IC」のように隣接する短い語は、読みを1つのタグにまとめる
# 地名などが連続するとタグが長くなりすぎて読みが崩れるため、結合後のモーラ数に上限を設ける
_MAX_ADJACENT_L1_MERGE_MORAS = 8
_KANA_ONLY_RE = re.compile(r"^[ぁ-ゖァ-ヶー]+$")
_KANJI_RE = re.compile(r"[㐀-䶿一-鿿豈-﫿\U00020000-\U000323AF々〆]")
_BYTE_FALLBACK_TOKEN_RE = re.compile(r"^<0x[0-9A-Fa-f]{2}>$")
_ACCENT_MARK_RE = re.compile(r"([\[\]])")
_TAG_ESCAPE_RE = re.compile(
    "|".join(re.escape(token) for token in (TAG_PREFIX, TAG_MIDDLE, TAG_SUFFIX))
)

# モデルの系列に加えて、呼び出し側でトークン分割規則などを指定できる
_V5_REQUIRED_ADAPTER_METADATA: dict[str, str] = {"model_generation": "v5-Small"}
# バックボーン内の線形層は、アダプターの添字と同じ順序で列挙する
_BACKBONE_LORA_TARGETS = (("attn", "Wqkv"), ("attn", "Wo"), ("mlp", "Wi"), ("mlp", "Wo"))
# 本文射影層で LoRA を差し込む線形層の属性名の順序
_PROJECTOR_LORA_TARGETS = ("projector", "residual_up", "residual_down")

ExtraTextToMorasFn = Callable[[str, str, int], list[str]]
ExtraTextHLFn = Callable[[str, list[str], bool], list[bool]]
TextEncodeCallback = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]


@dataclass(frozen=True)
class ReadingSpan:
    """
    原文上の文字範囲に対する読み・アクセント指定。
    `hl` が None ならレベル1として、原表記と読みを併記する。
    モーラごとの高低を指定した場合はレベル2として、読みとアクセントを反映する。

    Attributes:
        char_start (int): 原文上の開始文字位置 (0始まり)
        char_end (int): 原文上の終了文字位置 (排他的)
        reading_moras (tuple[str, ...]): カタカナモーラ列 (例: `("ミョ", "ウ", "ガ")`)
        hl (tuple[bool, ...] | None): 各モーラの高低 (高は True、低は False、読みのみなら None)
        has_final_drop (bool): 尾高型のように語末直後に下降があり直後助詞が Low になる場合は True
    """

    char_start: int
    char_end: int
    reading_moras: tuple[str, ...]
    hl: tuple[bool, ...] | None = None
    has_final_drop: bool = False


@dataclass(frozen=True)
class SnappedReadingSpan:
    """
    原文トークン境界へ整列済みの読み・アクセントスパン。

    Attributes:
        tok_start (int): 原文トークン列 (BOS 込み) 上の開始位置
        tok_end (int): 原文トークン列 (BOS 込み) 上の終了位置 (排他的)
        char_start (int): 境界スナップ後の原文開始文字位置
        char_end (int): 境界スナップ後の原文終了文字位置 (排他的)
        reading_moras (tuple[str, ...]): 境界補完済みのカタカナモーラ列
        hl (tuple[bool, ...] | None): 境界補完済みの High/Low 列 (読みのみ指定時は None)
        has_final_drop (bool): 尾高型のように語末直後に下降がある場合は True
    """

    tok_start: int
    tok_end: int
    char_start: int
    char_end: int
    reading_moras: tuple[str, ...]
    hl: tuple[bool, ...] | None = None
    has_final_drop: bool = False


@dataclass(frozen=True)
class EncodedTwoPassText:
    """
    読みを反映した音声生成用の本文と、発話時間の予測に使う1パス目の本文。

    Attributes:
        spliced_state (torch.Tensor): 読みを反映した本文の状態 (1, S_spliced, text_dim)
        spliced_mask (torch.Tensor): 結合後の有効トークンのマスク (1, S_spliced)
        plain_state (torch.Tensor): 1パス目の本文の状態 (1, S_plain, text_dim)
        plain_mask (torch.Tensor): 1パス目の有効トークンのマスク (1, S_plain)
        plain_ids (torch.Tensor): パディング前の本文のトークン ID 列
        applied_spans (tuple[SnappedReadingSpan, ...]): v4 系でトークン境界に合わせた範囲
    """

    spliced_state: torch.Tensor
    spliced_mask: torch.Tensor
    plain_state: torch.Tensor
    plain_mask: torch.Tensor
    plain_ids: torch.Tensor
    applied_spans: tuple[SnappedReadingSpan, ...] = ()


def strip_control_tags(text: str) -> str:
    """
    通常入力に混入した読み制御用の特殊タグ文字列を除去する。

    Args:
        text (str): 検査対象の入力テキスト

    Returns:
        str: `<|prefix|>` / `<|middle|>` / `<|suffix|>` を取り除いた文字列
    """

    return _TAG_ESCAPE_RE.sub("", text)


def hiragana_to_katakana(text: str) -> str:
    """
    ひらがなをカタカナへ変換する。

    Args:
        text (str): 変換対象の文字列

    Returns:
        str: ひらがなをカタカナへ置き換えた文字列
    """

    return "".join(chr(ord(char) + 0x60) if "ぁ" <= char <= "ゖ" else char for char in text)


def split_katakana_moras(katakana: str) -> list[str]:
    """
    カタカナ文字列を1モーラごとのリストへ分割する。
    小書き文字 (`ァィゥェォャュョヮヵヶ`) は直前の基底文字と結合して1モーラとする。

    Args:
        katakana (str): カタカナ文字列 (ひらがなが混在していてもカタカナ化して扱う)

    Returns:
        list[str]: モーラ単位のカタカナ文字列リスト
    """

    moras: list[str] = []
    for char in hiragana_to_katakana(katakana):
        if char in {"’", "'", " "}:
            continue
        if char in _SMALL_KANA and len(moras) > 0:
            moras[-1] += char
        else:
            moras.append(char)
    return moras


def validate_tokyo_phrase_hl(hl: Sequence[bool]) -> tuple[bool, int]:
    """
    1アクセント句の High/Low 列が東京式規則 (下降が0回または1回) を満たすか判定する。

    Args:
        hl (Sequence[bool]): モーラごとの High (`True`) / Low (`False`) 列

    Returns:
        tuple[bool, int]: `(妥当か, 核位置 0=平板 / 1..N=核の1始まりモーラ番号。違反時は -1)`
    """

    if len(hl) == 0:
        return False, -1
    if len(hl) == 1:
        return (hl[0] is True), (1 if hl[0] is True else -1)
    # 東京式の単一アクセント句では1拍目と2拍目の高低が必ず異なり、2拍目以降に新たな上昇は起きない
    if hl[0] is hl[1]:
        return False, -1
    drops: list[int] = []
    for index in range(len(hl) - 1):
        if hl[index] is True and hl[index + 1] is False:
            drops.append(index + 1)
        elif index >= 1 and hl[index] is False and hl[index + 1] is True:
            return False, -1
    if len(drops) > 1:
        return False, -1
    if len(drops) == 1:
        if any(hl[drops[0] :]):
            return False, -1
        return True, drops[0]
    if all(flag is False for flag in hl):
        return False, -1
    return True, 0


def format_accent_moras(
    moras: Sequence[str],
    hl: Sequence[bool] | None,
    *,
    has_final_drop: bool = False,
) -> str:
    """
    モーラ列と High/Low 列から、モデルが学習した遷移記号 (`[` `]`) 付きの読み列を組み立てる。

    モーラ間で音が上がる位置に `[`、下がる位置に `]` を置く。
    1モーラの語は High ならアクセント核を表す `]` を付ける。
    尾高型 (`has_final_drop=True`) は語末に `]` を付けて平板型と区別する。

    Args:
        moras (Sequence[str]): カタカナモーラ列
        hl (Sequence[bool] | None): モーラごとの High/Low 列 (None の場合は読みのみ)
        has_final_drop (bool): 尾高型のように語末直後に下降がある場合は True

    Returns:
        str: モーラと遷移記号を連結した読み文字列
    """

    if hl is None or len(moras) != len(hl) or len(moras) == 0:
        return "".join(moras)
    if len(moras) == 1:
        return moras[0] + ("]" if hl[0] else "")
    parts = [moras[0]]
    for previous_high, current_high, mora in zip(hl[:-1], hl[1:], moras[1:], strict=True):
        if previous_high != current_high:
            parts.append("[" if current_high else "]")
        parts.append(mora)
    if has_final_drop is True and hl[-1]:
        parts.append("]")
    return "".join(parts)


def _reading_lora_targets(
    text_backbone: nn.Module, text_encoder: nn.Module
) -> list[tuple[str, Any, str]]:
    """
    読み・アクセント制御 LoRA を差し込む線形層を、アダプターのテンソル名の順に列挙する。

    本文バックボーンの各層の `attn.Wqkv` / `attn.Wo` / `mlp.Wi` / `mlp.Wo` を `backbone.{i}`、
    本文射影層の `projector` / `residual_up` / `residual_down` を `projector.{i}` とする。
    v4.1 と v5 のアダプターは同じテンソル名の規則で保存されている。

    Args:
        text_backbone (nn.Module): 本文バックボーン (`backbone.layers` の下に ModernBERT の各層を持つ)
        text_encoder (nn.Module): 本文射影層

    Returns:
        list[tuple[str, Any, str]]: `(テンソル名の接頭辞, 線形層を持つ親, 属性名)` の列
    """

    targets: list[tuple[str, Any, str]] = []
    for layer in text_backbone.get_submodule("backbone.layers").children():
        # ModernBERT では Attention と MLP は各層の直下にある
        for submodule_name, attr_name in _BACKBONE_LORA_TARGETS:
            targets.append((f"backbone.{len(targets)}", getattr(layer, submodule_name), attr_name))
    for index, attr_name in enumerate(_PROJECTOR_LORA_TARGETS):
        targets.append((f"projector.{index}", text_encoder, attr_name))
    return targets


def _match_lora_tensors(
    targets: Sequence[tuple[str, Any, str]],
    base_layers: Sequence[nn.Linear],
    state_dict: Mapping[str, torch.Tensor],
    *,
    rank: int | None = None,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """
    アダプターのテンソルが注入先の線形層と1対1に対応し、形状が合うことを検証する。

    Args:
        targets (Sequence[tuple[str, Any, str]]): :func:`_reading_lora_targets` の列
        base_layers (Sequence[nn.Linear]): 各注入先の元の線形層 (`targets` と同じ順序)
        state_dict (Mapping[str, torch.Tensor]): アダプターのテンソル
        rank (int | None): 求める LoRA のランク (None なら `lora_a` と `lora_b` の間で一致していればよい)

    Returns:
        list[tuple[torch.Tensor, torch.Tensor]]: 各注入先の `(lora_a, lora_b)` (`targets` と同じ順序)

    Raises:
        ValueError: テンソル名の集合が注入先と一致しない場合、または形状が注入先の線形層と合わない場合
    """

    expected_keys = {f"{prefix}.lora_{side}" for prefix, _, _ in targets for side in "ab"}
    if set(state_dict) != expected_keys:
        raise ValueError(
            "Reading LoRA weight keys do not match the model: "
            f"missing={sorted(expected_keys - set(state_dict))}, "
            f"unexpected={sorted(set(state_dict) - expected_keys)}."
        )
    matched: list[tuple[torch.Tensor, torch.Tensor]] = []
    for (prefix, parent, attr_name), base_layer in zip(targets, base_layers, strict=True):
        lora_a = state_dict[f"{prefix}.lora_a"]
        lora_b = state_dict[f"{prefix}.lora_b"]
        if (
            lora_a.ndim != 2
            or lora_b.ndim != 2
            or lora_a.shape[1] != base_layer.in_features
            or lora_b.shape[0] != base_layer.out_features
            or lora_a.shape[0] != lora_b.shape[1]
            or (rank is not None and lora_a.shape[0] != rank)
        ):
            raise ValueError(
                f"LoRA shape mismatch for {type(parent).__name__}.{attr_name}: "
                f"base=({base_layer.out_features}, {base_layer.in_features}), "
                f"lora_a={tuple(lora_a.shape)}, lora_b={tuple(lora_b.shape)}"
                + (f", rank={rank}." if rank is not None else ".")
            )
        matched.append((lora_a, lora_b))
    return matched


def _default_extra_text_to_moras(extra_text: str, _full_text: str, _char_start: int) -> list[str]:
    """
    境界スナップで取り込んだ仮名片を、外部 G2P なしでカタカナモーラ列へ変換する。

    Args:
        extra_text (str): 境界スナップではみ出した部分文字列
        _full_text (str): 文全体 (フォールバック実装では未使用)
        _char_start (int): 開始文字位置 (フォールバック実装では未使用)

    Returns:
        list[str]: 変換後のカタカナモーラ列

    Raises:
        ValueError: 漢字の補完に文脈付きの読みが必要な場合
    """

    if extra_text == "は":
        return ["ワ"]
    if extra_text == "へ":
        return ["エ"]
    if extra_text == "を":
        return ["オ"]
    # 漢字をモーラに混ぜると、読みタグの中で熟語の残りが別の語として解釈される
    if _KANJI_RE.search(extra_text) is not None:
        raise ValueError(
            f"Specify a reading for the entire word containing {extra_text!r} "
            "or supply context-aware reading alignment."
        )
    return split_katakana_moras(extra_text)


def _default_extra_text_hl(
    _extra_text: str, extra_moras: list[str], previous_high: bool
) -> list[bool]:
    """
    境界スナップで取り込んだ右端モーラ列へ直前の高さを引き継いだ High/Low 列を返す。

    Args:
        _extra_text (str): 右端テキスト (フォールバック実装では未使用)
        extra_moras (list[str]): 右端モーラ列
        previous_high (bool): 直前モーラの高さ (または語末核後の Low)

    Returns:
        list[bool]: 右端モーラ列と同じ長さの High/Low 列
    """

    return [previous_high] * len(extra_moras)


def _load_reading_lora(adapter_path: str | Path) -> tuple[dict[str, str], dict[str, torch.Tensor]]:
    """
    読み・アクセント制御 LoRA のメタデータと重みを CPU に読み込む。

    Args:
        adapter_path (str | Path): アダプターの safetensors ファイル

    Returns:
        tuple[dict[str, str], dict[str, torch.Tensor]]: メタデータと重み
    """

    resolved_path = Path(adapter_path).expanduser().resolve()
    if resolved_path.is_file() is False:
        raise FileNotFoundError(f"Reading LoRA adapter file was not found: {resolved_path}")
    with safe_open(str(resolved_path), framework="pt", device="cpu") as adapter_file:
        metadata = dict(adapter_file.metadata() or {})
        return metadata, {key: adapter_file.get_tensor(key) for key in adapter_file.keys()}


class _ScopedTextLoRALinear(nn.Module):
    """LoRA の有効状態にかかわらず、元の線形層の重みとバイアスを公開する。"""

    def __init__(self, base: nn.Linear) -> None:
        """
        Args:
            base (nn.Linear): LoRA を適用する線形層
        """

        super().__init__()
        self.base = base
        self.enabled = False

    @property
    def weight(self) -> torch.Tensor:
        """
        ベース線形層の重みを透過的に参照する。

        Returns:
            torch.Tensor: `self.base.weight`
        """

        return self.base.weight

    @property
    def bias(self) -> torch.Tensor | None:
        """
        ベース線形層のバイアスを透過的に参照する。

        Returns:
            torch.Tensor | None: `self.base.bias`
        """

        return self.base.bias


class V4ScopedTextLoRALinear(_ScopedTextLoRALinear):
    """
    v4 系の線形層と同じ精度で LoRA の差分を加算する。
    推論ごとに転置やスケールの計算が発生しないよう、読み込み時に済ませておく。
    """

    lora_a_t: torch.Tensor
    lora_b_t_scaled: torch.Tensor

    def __init__(
        self,
        base: nn.Linear,
        lora_a: torch.Tensor,
        lora_b: torch.Tensor,
        *,
        alpha: float,
    ) -> None:
        """
        ベース線形層と学習済み LoRA 行列をモデルと同じデバイス・精度で保持する。

        Args:
            base (nn.Linear): ラップ対象の既存線形層
            lora_a (torch.Tensor): 低ランク射影行列 `(rank, in_features)`
            lora_b (torch.Tensor): 出力側射影行列 `(out_features, rank)`
            alpha (float): スケーリング係数 alpha (`scale = alpha / rank`)
        """

        super().__init__(base)
        scale = float(alpha) / float(lora_a.shape[0])
        device = base.weight.device
        dtype = base.weight.dtype
        # ベース層と同じ dtype で保持し、推論時の不要なキャストと VRAM 消費を抑える
        self.register_buffer("lora_a_t", lora_a.t().contiguous().to(device=device, dtype=dtype))
        self.register_buffer(
            "lora_b_t_scaled",
            (lora_b.t().contiguous() * scale).to(device=device, dtype=dtype),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        ベース線形変換を実行し、有効時のみ低ランク差分を加算する。

        Args:
            x (torch.Tensor): 入力テンソル `(..., in_features)`

        Returns:
            torch.Tensor: 出力テンソル `(..., out_features)`
        """

        out = self.base(x)
        if self.enabled is False:
            return out
        return out + (x @ self.lora_a_t) @ self.lora_b_t_scaled


class _ScopedTextLoRAController:
    """本文の符号化中だけ LoRA の適用状態を切り替える。"""

    _lora_modules: Sequence[_ScopedTextLoRALinear]

    @contextmanager
    def text_lora_scope(self, enabled: bool) -> Iterator[None]:
        """
        コンテキスト内だけ LoRA 有効状態を切り替え、抜けるときに元の状態へ戻す。

        Args:
            enabled (bool): スコープ内で設定する LoRA 有効フラグ

        Yields:
            None: 状態切替中の実行コンテキスト
        """

        previous_states = [module.enabled for module in self._lora_modules]
        for module in self._lora_modules:
            module.enabled = enabled
        try:
            yield
        finally:
            for module, previous in zip(self._lora_modules, previous_states, strict=True):
                module.enabled = previous


class V4ScopedTextLoRAController(_ScopedTextLoRAController):
    """
    v4 系の本文とキャプションが共有するバックボーンに読み・アクセント制御 LoRA を適用する。
    読みの指定範囲をトークン境界に合わせ、2パス目で符号化した読みを本文に組み込む。
    """

    def __init__(
        self,
        model: TextToLatentRFDiT,
        tokenizer: PretrainedTextTokenizer,
        *,
        adapter_path: str | Path,
    ) -> None:
        """
        学習済み読み・アクセント制御 LoRA を読み込み、対象層へ装着する。

        バックボーンには `backbone.{i}`、本文の射影層には `projector.{i}` の重みを使う。
        各層に対応する `lora_a` と `lora_b` の組を検証してから取り付ける。
        キャプションの符号化に影響しないよう、本文の2パス目だけで LoRA を有効にする。

        Args:
            model (TextToLatentRFDiT): 事前学習済みテキストバックボーンを持つモデル
            tokenizer (PretrainedTextTokenizer): 本文用トークナイザ
            adapter_path (str | Path): `adapter.safetensors` のパス

        Raises:
            FileNotFoundError: アダプタファイルが見つからない場合
            RuntimeError: 事前学習済みテキストバックボーンを持たないモデルの場合
            ValueError: 特殊トークン・メタデータ・重みキー・行列形状のいずれかがモデルと合わない場合
        """

        backbone = model.pretrained_text_backbone
        if backbone is None:
            raise RuntimeError(
                "V4ScopedTextLoRAController requires a model with pretrained_text_backbone."
            )

        hf_tokenizer = tokenizer.tokenizer
        tag_ids = tuple(
            hf_tokenizer.convert_tokens_to_ids(tag) for tag in (TAG_PREFIX, TAG_MIDDLE, TAG_SUFFIX)
        )
        if len(set(tag_ids)) != len(tag_ids) or not all(
            isinstance(token_id, int) and token_id > 0 and token_id != hf_tokenizer.unk_token_id
            for token_id in tag_ids
        ):
            raise ValueError(
                "Tokenizer is missing required reading control special tokens "
                f"({TAG_PREFIX}, {TAG_MIDDLE}, {TAG_SUFFIX})."
            )

        metadata, state_dict = _load_reading_lora(adapter_path)

        if "alpha" not in metadata:
            raise ValueError("Reading LoRA adapter metadata is missing alpha.")

        targets = _reading_lora_targets(backbone, model.text_encoder)
        base_layers: list[nn.Linear] = []
        for _, parent, attr_name in targets:
            base_layer = getattr(parent, attr_name, None)
            if not isinstance(base_layer, nn.Linear):
                raise ValueError(
                    f"Expected nn.Linear at {type(parent).__name__}.{attr_name}, "
                    f"got {type(base_layer).__name__}."
                )
            base_layers.append(base_layer)
        # 検証の途中でモデルの一部だけが書き換わらないよう、先に全層の重みを照合する
        matched = _match_lora_tensors(targets, base_layers, state_dict)

        alpha = float(metadata["alpha"])
        self.model = model
        self.tokenizer = tokenizer
        # use_rare_token_split=True の符号化で使う分割用トークナイザ (初回の要求で作る)
        self._split_tokenizer: PretrainedTextTokenizer | None = None
        self.prefix_id, self.middle_id, self.suffix_id = (int(token_id) for token_id in tag_ids)
        self._mora_token_cache: dict[str, tuple[int, ...]] = {}
        modules = []
        for (_, parent, attr_name), base_layer, (lora_a, lora_b) in zip(
            targets, base_layers, matched, strict=True
        ):
            wrapped = V4ScopedTextLoRALinear(base_layer, lora_a, lora_b, alpha=alpha)
            setattr(parent, attr_name, wrapped)
            modules.append(wrapped)
        self._lora_modules = modules

    def _text_tokenizer(self, use_rare_token_split: bool | None) -> PretrainedTextTokenizer:
        """
        原文の符号化に使うトークナイザを、低頻度長トークン分割の指定に応じて返す。

        Args:
            use_rare_token_split (bool | None): 分割の明示指定 (None なら渡されたトークナイザのまま)

        Returns:
            PretrainedTextTokenizer: 分割するなら分割用、しないなら分割しないトークナイザ
        """

        if use_rare_token_split is None:
            return self.tokenizer
        if use_rare_token_split:
            if self.tokenizer.rare_token_splitter is not None:
                return self.tokenizer
            if self._split_tokenizer is None:
                self._split_tokenizer = self.tokenizer.with_rare_token_split()
            return self._split_tokenizer
        if self.tokenizer.rare_token_splitter is None:
            return self.tokenizer
        # 分割器を外した複製で、同じ Hugging Face のトークナイザをそのまま使う
        plain = copy.copy(self.tokenizer)
        plain.rare_token_splitter = None
        return plain

    def snap_spans_to_plain_tokens(
        self,
        plain_text: str,
        spans: Sequence[ReadingSpan],
        char_offsets: Sequence[tuple[int, int]],
        *,
        extra_text_to_moras: ExtraTextToMorasFn = _default_extra_text_to_moras,
        extra_text_hl: ExtraTextHLFn = _default_extra_text_hl,
    ) -> list[SnappedReadingSpan]:
        """
        文字範囲で与えられたスパン群を、原文トークン境界へ整列し重複を解消する。

        原文のトークンを途中で分割しないように、指定範囲をトークンの両端まで広げて読みを補う。
        直後の仮名が語末と同じ音で始まる場合や、尾高型の語に続く場合は、その仮名も取り込む。
        レベル2では直後の1文字の格助詞も取り込み、東京式アクセントの規則に従って高低を補う。

        Args:
            plain_text (str): タグを含まない原文
            spans (Sequence[ReadingSpan]): 読み・アクセント指定スパン群
            char_offsets (Sequence[tuple[int, int]]): BOS 込みの原文トークン文字オフセット列
            extra_text_to_moras (ExtraTextToMorasFn): 境界はみ出し文字をモーラ列へ変換する関数
            extra_text_hl (ExtraTextHLFn): 境界はみ出し文字の High/Low を補完する関数

        Returns:
            list[SnappedReadingSpan]: トークン境界に整列した非重複スパン一覧
        """

        aligned = self._align_spans_to_tokens(
            plain_text, spans, char_offsets, extra_text_to_moras, extra_text_hl
        )

        snapped: list[SnappedReadingSpan] = []
        for index, span in enumerate(aligned):
            next_limit = (
                aligned[index + 1].tok_start if index + 1 < len(aligned) else len(char_offsets)
            )
            if span.tok_end < next_limit:
                next_char_start, next_char_end = char_offsets[span.tok_end]
                next_text = plain_text[next_char_start:next_char_end]
                if _KANA_ONLY_RE.match(next_text) is not None:
                    next_moras = extra_text_to_moras(next_text, plain_text, next_char_start)
                    # 同音境界は連続モーラの脱落を防ぎ、尾高型と格助詞は文節単位のアクセント句へそろえる
                    if 0 < len(next_moras) <= 4 and (
                        next_moras[0] == span.reading_moras[-1]
                        or (span.hl is not None and span.has_final_drop is True)
                        or (
                            span.hl is not None
                            and next_char_start == span.char_end
                            and next_text in _L2_CASE_PARTICLES
                            and len(next_moras) == 1
                        )
                    ):
                        new_hl: tuple[bool, ...] | None = None
                        if span.hl is not None:
                            # 語末下降がある場合は Low、それ以外は語末モーラの高さを引き継ぐ
                            previous_high = (
                                span.has_final_drop is False
                                and len(span.hl) > 0
                                and bool(span.hl[-1]) is True
                            )
                            new_hl = (
                                *span.hl,
                                *extra_text_hl(next_text, next_moras, previous_high),
                            )
                        snapped.append(
                            SnappedReadingSpan(
                                tok_start=span.tok_start,
                                tok_end=span.tok_end + 1,
                                char_start=span.char_start,
                                char_end=next_char_end,
                                reading_moras=(*span.reading_moras, *next_moras),
                                hl=new_hl,
                            )
                        )
                        continue
            snapped.append(span)
        return snapped

    def _align_spans_to_tokens(
        self,
        plain_text: str,
        spans: Sequence[ReadingSpan],
        char_offsets: Sequence[tuple[int, int]],
        extra_text_to_moras: ExtraTextToMorasFn,
        extra_text_hl: ExtraTextHLFn,
    ) -> list[SnappedReadingSpan]:
        """
        スパン群を重なる原文トークン範囲へ広げ、結合すべき指定同士を1スパンへまとめる。

        Args:
            plain_text (str): タグを含まない原文
            spans (Sequence[ReadingSpan]): 読み・アクセント指定スパン群
            char_offsets (Sequence[tuple[int, int]]): BOS 込みの原文トークン文字オフセット列
            extra_text_to_moras (ExtraTextToMorasFn): 境界はみ出し文字をモーラ列へ変換する関数
            extra_text_hl (ExtraTextHLFn): 境界はみ出し文字の High/Low を補完する関数

        Returns:
            list[SnappedReadingSpan]: トークン境界に整列した非重複スパン一覧
        """

        @dataclass
        class SpanCluster:
            """同じタグへまとめるスパン群と、それが覆う原文トークン範囲。"""

            tok_start: int
            tok_end: int
            spans: list[ReadingSpan]

        def count_extra_moras(char_start: int, char_end: int) -> int:
            """
            トークン境界まで広げたときに取り込む文字のモーラ数を数える。

            Args:
                char_start (int): 取り込む文字の開始位置
                char_end (int): 取り込む文字の終了位置 (排他的)

            Returns:
                int: 取り込むモーラ数 (取り込む文字がなければ 0)
            """

            if char_start >= char_end:
                return 0
            return len(extra_text_to_moras(plain_text[char_start:char_end], plain_text, char_start))

        # 「東京大学」の「東京」と「大学」のように、同じトークンに含まれる指定はまとめる
        # 隣り合う別のトークンをまとめるのは、原文でも隣接し、両方がレベル1の場合に限る
        # その際は、境界を広げて補った読みも含めてモーラ数の上限を判定する
        first_token = 1 if self.tokenizer.add_bos is True else 0
        clusters: list[SpanCluster] = []
        for span in sorted(spans, key=lambda item: (item.char_start, item.char_end)):
            if span.hl is not None and len(span.hl) != len(span.reading_moras):
                raise ValueError(
                    f"ReadingSpan hl length ({len(span.hl)}) must match "
                    f"reading_moras length ({len(span.reading_moras)})."
                )
            if span.char_end <= span.char_start or len(span.reading_moras) == 0:
                continue
            overlapping_tokens = [
                token_index
                for token_index in range(first_token, len(char_offsets))
                if char_offsets[token_index][1] > span.char_start
                and char_offsets[token_index][0] < span.char_end
            ]
            if len(overlapping_tokens) == 0:
                continue
            tok_start = overlapping_tokens[0]
            tok_end = overlapping_tokens[-1] + 1
            previous = clusters[-1] if len(clusters) > 0 else None
            should_merge = False
            if previous is not None and tok_start < previous.tok_end:
                should_merge = True
            elif (
                previous is not None
                and tok_start == previous.tok_end
                and previous.spans[-1].char_end == span.char_start
                and span.hl is None
                and all(previous_span.hl is None for previous_span in previous.spans)
            ):
                merged_mora_count = (
                    count_extra_moras(
                        char_offsets[previous.tok_start][0], previous.spans[0].char_start
                    )
                    + sum(len(previous_span.reading_moras) for previous_span in previous.spans)
                    + len(span.reading_moras)
                    + count_extra_moras(span.char_end, char_offsets[tok_end - 1][1])
                )
                should_merge = merged_mora_count <= _MAX_ADJACENT_L1_MERGE_MORAS
            if previous is not None and should_merge is True:
                previous.tok_end = max(previous.tok_end, tok_end)
                previous.spans.append(span)
            else:
                clusters.append(SpanCluster(tok_start=tok_start, tok_end=tok_end, spans=[span]))

        aligned: list[SnappedReadingSpan] = []
        for cluster in clusters:
            snap_char_start = char_offsets[cluster.tok_start][0]
            snap_char_end = char_offsets[cluster.tok_end - 1][1]
            has_level2 = any(span.hl is not None for span in cluster.spans)

            merged_moras: list[str] = []
            merged_hl: list[bool] = []
            cursor = snap_char_start
            previous_has_final_drop = False
            previous_high = False
            had_span = False
            for span in cluster.spans:
                if span.char_start < cursor:
                    continue
                if span.char_start > cursor:
                    gap_text = plain_text[cursor : span.char_start]
                    gap_moras = extra_text_to_moras(gap_text, plain_text, cursor)
                    if len(gap_moras) > 0:
                        merged_moras.extend(gap_moras)
                        if has_level2 is True:
                            gap_high = had_span and not previous_has_final_drop and previous_high
                            merged_hl.extend(extra_text_hl(gap_text, gap_moras, gap_high))
                            previous_high = bool(merged_hl[-1])
                            previous_has_final_drop = False

                merged_moras.extend(span.reading_moras)
                if has_level2 is True:
                    if span.hl is not None:
                        merged_hl.extend(bool(flag) for flag in span.hl)
                        previous_has_final_drop = bool(span.has_final_drop)
                    else:
                        inferred_high = had_span and not previous_has_final_drop and previous_high
                        merged_hl.extend(
                            bool(flag)
                            for flag in extra_text_hl(
                                plain_text[span.char_start : span.char_end],
                                list(span.reading_moras),
                                inferred_high,
                            )
                        )
                        previous_has_final_drop = False
                    if len(merged_hl) > 0:
                        previous_high = bool(merged_hl[-1])
                had_span = True
                cursor = span.char_end

            if had_span is False:
                continue

            has_final_drop = has_level2 and previous_has_final_drop
            if cursor < snap_char_end:
                right_text = plain_text[cursor:snap_char_end]
                right_moras = extra_text_to_moras(right_text, plain_text, cursor)
                if len(right_moras) > 0:
                    merged_moras.extend(right_moras)
                    if has_level2 is True:
                        right_high = not previous_has_final_drop and previous_high
                        merged_hl.extend(extra_text_hl(right_text, right_moras, right_high))
                    has_final_drop = False

            aligned.append(
                SnappedReadingSpan(
                    tok_start=cluster.tok_start,
                    tok_end=cluster.tok_end,
                    char_start=snap_char_start,
                    char_end=snap_char_end,
                    reading_moras=tuple(merged_moras),
                    hl=tuple(merged_hl) if has_level2 is True else None,
                    has_final_drop=has_final_drop,
                )
            )
        return aligned

    def _encode_mora_piece(self, piece: str) -> tuple[int, ...]:
        """
        単一モーラまたはアクセント記号を固定トークン ID 列へ変換してキャッシュする。

        Args:
            piece (str): 1モーラのカタカナまたはアクセント記号

        Returns:
            tuple[int, ...]: トークン ID 列
        """

        cached = self._mora_token_cache.get(piece)
        if cached is None:
            cached = tuple(
                int(token_id)
                for token_id in self.tokenizer.tokenizer.encode(piece, add_special_tokens=False)
            )
            self._mora_token_cache[piece] = cached
        return cached

    def encode_text_state(
        self,
        input_ids: torch.Tensor,
        mask: torch.Tensor,
        *,
        enable_lora: bool,
    ) -> torch.Tensor:
        """
        モデルのテキストエンコーダと正規化層を eager 実行してテキスト状態を得る。

        Args:
            input_ids (torch.Tensor): トークン ID テンソル `(B, L)`
            mask (torch.Tensor): 有効トークンマスク `(B, L)`
            enable_lora (bool): True で LoRA ON、False で LoRA OFF

        Returns:
            torch.Tensor: `text_norm` 適用済みのテキスト状態 `(B, L, D)`
        """

        with self.text_lora_scope(enable_lora):
            state = self.model.text_encoder(self.model.pretrained_text_backbone, input_ids, mask)
            return self.model.text_norm(state)

    def encode_two_pass_spliced(
        self,
        plain_text: str,
        spans: Sequence[ReadingSpan],
        *,
        max_length: int = 256,
        pad_to_length: int | None = None,
        use_rare_token_split: bool | None = None,
        extra_text_to_moras: ExtraTextToMorasFn | None = None,
        extra_text_hl: ExtraTextHLFn | None = None,
        encode_base_fn: TextEncodeCallback | None = None,
        encode_lora_fn: TextEncodeCallback | None = None,
        device: torch.device | str | None = None,
    ) -> EncodedTwoPassText:
        """
        原文パス1 (LoRA OFF) とスパンごとのパス2 (LoRA ON) を結合してテキスト状態を返す。

        パス2では各スパンだけをタグで展開した系列を1行ずつ並べて一括で符号化するため、
        離れたスパン同士で RoPE の位置がずれず、スパン外トークンは原文と完全一致する。
        UTF-8 バイトフォールバックを含むスパンはパス1の該当箇所を読みカナへ置換し、
        Duration Predictor の尺崩れと直後文脈の劣化を防ぐ。
        `encode_base_fn` / `encode_lora_fn` へ CUDA Graph の再生関数を渡すと、
        モデル本体と同じ出力を保ったまま固定長バケット上で実行できる。

        Args:
            plain_text (str): タグを含まない原文
            spans (Sequence[ReadingSpan]): 読み・アクセント指定スパン群 (空ならパス1のみ実行)
            max_length (int): 最大テキストトークン長
            pad_to_length (int | None): 返却テンソルを右ゼロパディングする固定長 (None なら実長)
            use_rare_token_split (bool | None): 出現頻度の低い長いトークンを分割するか
                None の場合はトークナイザーの設定に従う
            extra_text_to_moras (ExtraTextToMorasFn | None): 指定範囲の外にある文字の読みを補う関数
                None の場合は組み込みの仮名変換を使う
            extra_text_hl (ExtraTextHLFn | None): 補った読みの高低を決める関数
                None の場合は直前の高さを引き継ぐ
            encode_base_fn (TextEncodeCallback | None): LoRA を使わず正規化済みの本文を返す関数
            encode_lora_fn (TextEncodeCallback | None): LoRA を適用し正規化済みの本文を返す関数
            device (torch.device | str | None): 出力テンソルの配置デバイス (省略時はモデル配置先)

        Returns:
            EncodedTwoPassText: 読みを反映した本文の状態と1パス目の本文の状態

        Raises:
            InputLimitExceededError: 原文、タグ展開、またはスプライス後の系列が上限を超えた場合
            ValueError: スパンの読みが1つもトークンにならない場合
        """

        to_moras = extra_text_to_moras or _default_extra_text_to_moras
        to_hl = extra_text_hl or _default_extra_text_hl
        target_device = (
            torch.device(device)
            if device is not None
            else next(self.model.text_encoder.parameters()).device
        )
        output_limit = min(max_length, pad_to_length) if pad_to_length is not None else max_length
        text_tokenizer = self._text_tokenizer(use_rare_token_split)
        plain_ids, char_offsets = text_tokenizer.encode_with_offsets(plain_text)
        if len(plain_ids) > output_limit:
            raise InputLimitExceededError(
                name="text_tokens", actual=len(plain_ids), limit=output_limit
            )
        snapped = self.snap_spans_to_plain_tokens(
            plain_text,
            spans,
            char_offsets,
            extra_text_to_moras=to_moras,
            extra_text_hl=to_hl,
        )

        # 1パス目に UTF-8 のバイト列が残ると、予測される発話時間が短くなったり、
        # 直後のトークンの表現が乱れたりするため、その範囲だけ読み仮名に置き換えて符号化し直す
        hf_tokenizer = self.tokenizer.tokenizer
        byte_fallback_indices = {
            index
            for index, span in enumerate(snapped)
            if any(
                _BYTE_FALLBACK_TOKEN_RE.fullmatch(token) is not None
                for token in hf_tokenizer.convert_ids_to_tokens(
                    plain_ids[span.tok_start : span.tok_end]
                )
            )
        }
        if len(byte_fallback_indices) > 0:
            pieces: list[str] = []
            shifted_spans: list[ReadingSpan] = []
            cursor = 0
            shift = 0
            for index, span in enumerate(snapped):
                new_start = span.char_start + shift
                new_end = span.char_end + shift
                if index in byte_fallback_indices:
                    replacement = "".join(span.reading_moras)
                    pieces.extend((plain_text[cursor : span.char_start], replacement))
                    cursor = span.char_end
                    new_end = new_start + len(replacement)
                    shift += len(replacement) - (span.char_end - span.char_start)
                shifted_spans.append(
                    ReadingSpan(
                        char_start=new_start,
                        char_end=new_end,
                        reading_moras=span.reading_moras,
                        hl=span.hl,
                        has_final_drop=span.has_final_drop,
                    )
                )
            pieces.append(plain_text[cursor:])
            pass1_text = "".join(pieces)
            plain_ids, char_offsets = text_tokenizer.encode_with_offsets(pass1_text)
            if len(plain_ids) > output_limit:
                raise InputLimitExceededError(
                    name="reading_text_tokens", actual=len(plain_ids), limit=output_limit
                )
            # 直後の仮名の取り込みは初回のスナップで済んでいるため、再整列では取り込まない
            snapped = self._align_spans_to_tokens(
                pass1_text, shifted_spans, char_offsets, to_moras, to_hl
            )

        # タグを展開したパス2の各行を、符号化する前に組み立てて長さ上限を検査する
        plain_len = len(plain_ids)
        rows: list[tuple[list[int], SnappedReadingSpan, list[int]]] = []
        for span in snapped:
            # レベル1は元トークン列を `<|middle|>` の前へ併記し、暗黙のアクセント知識を維持する
            span_ids = [self.prefix_id]
            if span.hl is None:
                span_ids.extend(plain_ids[span.tok_start : span.tok_end])
                span_ids.append(self.middle_id)
            body = format_accent_moras(
                span.reading_moras, span.hl, has_final_drop=span.has_final_drop
            )
            # アクセント記号自体は DiT へ露出せず、カナ表現への文脈影響だけを取り出す
            visible_indices: list[int] = []
            for piece in _ACCENT_MARK_RE.split(body):
                if piece in ("[", "]"):
                    span_ids.extend(self._encode_mora_piece(piece))
                    continue
                for mora in split_katakana_moras(piece):
                    piece_ids = self._encode_mora_piece(mora)
                    visible_start = span.tok_start + len(span_ids)
                    visible_indices.extend(range(visible_start, visible_start + len(piece_ids)))
                    span_ids.extend(piece_ids)
            span_ids.append(self.suffix_id)
            if len(visible_indices) == 0:
                raise ValueError("A reading span must encode to at least one visible token.")
            row_ids = [*plain_ids[: span.tok_start], *span_ids, *plain_ids[span.tok_end :]]
            if len(row_ids) > max_length:
                raise InputLimitExceededError(
                    name="reading_text_tokens", actual=len(row_ids), limit=max_length
                )
            rows.append((row_ids, span, visible_indices))

        spliced_length = plain_len + sum(
            len(visible_indices) - (span.tok_end - span.tok_start)
            for _, span, visible_indices in rows
        )
        if spliced_length > output_limit:
            raise InputLimitExceededError(
                name="reading_text_tokens", actual=spliced_length, limit=output_limit
            )

        # パス1は必ず LoRA OFF で符号化し、スパン外表現と Duration Predictor 入力を確定する
        plain_input_ids = torch.tensor([plain_ids], dtype=torch.long, device=target_device)
        plain_input_mask = torch.ones((1, plain_len), dtype=torch.bool, device=target_device)
        if encode_base_fn is not None:
            # CUDA Graph が同じ出力バッファを再利用すると、2パス目で原文の状態が上書きされる
            # 読みを指定していない部分をそのまま使えるよう、1パス目の結果を複製しておく
            plain_state_active = encode_base_fn(plain_input_ids, plain_input_mask).clone()
        else:
            plain_state_active = self.encode_text_state(
                plain_input_ids, plain_input_mask, enable_lora=False
            )
        plain_state, plain_mask = self._pad_state_and_mask(
            plain_state_active, plain_input_mask, pad_to_length=pad_to_length
        )
        if not rows:
            return EncodedTwoPassText(
                plain_state, plain_mask, plain_state, plain_mask, plain_input_ids
            )

        spliced_active, spliced_active_mask = _encode_reading_spans(
            plain_state_active,
            rows,
            self.tokenizer.pad_token_id,
            encode_lora_fn
            if encode_lora_fn is not None
            else partial(self.encode_text_state, enable_lora=True),
        )
        spliced_state, spliced_mask = self._pad_state_and_mask(
            spliced_active, spliced_active_mask, pad_to_length=pad_to_length
        )
        return EncodedTwoPassText(
            spliced_state=spliced_state,
            spliced_mask=spliced_mask,
            plain_state=plain_state,
            plain_mask=plain_mask,
            plain_ids=plain_input_ids,
            applied_spans=tuple(span for _, span, _ in rows),
        )

    @staticmethod
    def _pad_state_and_mask(
        state: torch.Tensor,
        mask: torch.Tensor,
        *,
        pad_to_length: int | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        テキスト状態と有効マスクを指定固定長まで右ゼロパディングする。

        Args:
            state (torch.Tensor): 有効部分のテキスト状態 `(B, L, D)`
            mask (torch.Tensor): 有効マスク `(B, L)`
            pad_to_length (int | None): パディング先の固定長 (None または現在長と同じならそのまま返す)

        Returns:
            tuple[torch.Tensor, torch.Tensor]: 調整済みの `(state, mask)`
        """

        if pad_to_length is None:
            return state, mask
        current_length = int(state.shape[1])
        if current_length == pad_to_length:
            return state, mask
        if current_length > pad_to_length:
            return state[:, :pad_to_length, :].contiguous(), mask[:, :pad_to_length].contiguous()
        pad_length = pad_to_length - current_length
        padded_state = F.pad(state, (0, 0, 0, pad_length), value=0.0)
        padded_mask = F.pad(mask, (0, pad_length), value=False)
        return padded_state, padded_mask


class V5ScopedTextLoRALinear(_ScopedTextLoRALinear):
    """
    v5 系の本文用の線形層に、FP32 で計算した LoRA の差分を加算する。
    元の重みが FP16 や BF16 の場合も、差分の計算精度を保つ。
    """

    lora_a: torch.Tensor
    lora_b: torch.Tensor

    def __init__(self, base: nn.Linear, *, rank: int, alpha: float) -> None:
        """
        元の線形層を包み、0 で初期化した F32 の LoRA 行列を元の重みと同じデバイスへ確保する。

        Args:
            base (nn.Linear): 包む元の線形層
            rank (int): LoRA のランク
            alpha (float): LoRA のスケール係数 (差分へ `alpha / rank` を掛ける)
        """

        super().__init__(base)
        self.scale = float(alpha) / float(rank)
        # LoRA 行列はアダプターの状態であってモデルの重みではないため、state_dict へ含めない
        device = base.weight.device
        self.register_buffer(
            "lora_a",
            torch.zeros((rank, base.in_features), device=device, dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "lora_b",
            torch.zeros((base.out_features, rank), device=device, dtype=torch.float32),
            persistent=False,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        元の線形層の出力に、有効時だけ LoRA 差分を足して返す。

        Args:
            x (torch.Tensor): 入力 (..., in_features)

        Returns:
            torch.Tensor: 出力 (..., out_features) (無効時は元の線形層の出力そのもの)
        """

        out = self.base(x)
        if self.enabled is False:
            return out
        # autocast 下でも LoRA 差分の行列積は FP32 で計算し、ベース層の精度設定へ影響させない
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            delta = (x.float() @ self.lora_a.t()) @ self.lora_b.t()
        return out + (delta * self.scale).to(dtype=out.dtype)


class V5TextModel(Protocol):
    """
    :class:`V5ScopedTextLoRAController` が LoRA を注入する v5 のモデルに求める属性。
    """

    @property
    def pretrained_text_backbone(self) -> nn.Module:
        """
        本文バックボーン (`backbone.layers` の下に ModernBERT の各層を持つ) を返す。

        Returns:
            nn.Module: 本文バックボーン
        """
        ...

    @property
    def text_encoder(self) -> nn.Module:
        """
        本文射影層 (`projector` / `residual_up` / `residual_down` を持つ) を返す。

        Returns:
            nn.Module: 本文射影層
        """
        ...

    @property
    def device(self) -> torch.device:
        """
        モデルの重みが置かれたデバイスを返す。

        Returns:
            torch.device: 重みのデバイス
        """
        ...

    def encode_text(self, ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """
        本文のトークン ID 列から正規化済みの本文の状態を返す。

        Args:
            ids (torch.Tensor): トークン ID (B, S)
            mask (torch.Tensor): 有効トークンのマスク (B, S)

        Returns:
            torch.Tensor: 本文の状態 (B, S, text_dim)
        """
        ...


class TwoPassSpanLike(Protocol):
    """
    2パス目で置き換える原文上のトークン範囲。
    """

    @property
    def tok_start(self) -> int:
        """
        原文のトークン列 (BOS 込み) 上の開始位置を返す。

        Returns:
            int: 開始位置
        """
        ...

    @property
    def tok_end(self) -> int:
        """
        原文のトークン列 (BOS 込み) 上の終了位置 (この位置は含まない) を返す。

        Returns:
            int: 終了位置
        """
        ...


class TwoPassSpanSequenceLike(Protocol):
    """
    1スパン分の2パス目の入力列 (原文のうち対象スパンだけを読みの展開列へ置き換えた列)。
    """

    @property
    def span(self) -> TwoPassSpanLike:
        """
        置き換える原文上のトークン範囲を返す。

        Returns:
            TwoPassSpanLike: トークン範囲
        """
        ...

    @property
    def tagged_ids(self) -> Sequence[int]:
        """
        2パス目へ入力するトークン ID 列 (BOS 込み) を返す。

        Returns:
            Sequence[int]: トークン ID 列
        """
        ...

    @property
    def dit_visible(self) -> Sequence[bool]:
        """
        `tagged_ids` の各位置を DiT へ見せるか (スパン外と読みのモーラだけ True) を返す。

        Returns:
            Sequence[bool]: 位置ごとの可視フラグ
        """
        ...

    @property
    def is_outer(self) -> Sequence[bool]:
        """
        `tagged_ids` の各位置がスパン外 (原文のトークンと1対1に対応する位置) かを返す。

        Returns:
            Sequence[bool]: 位置ごとのスパン外フラグ
        """
        ...


class TwoPassPlanLike(Protocol):
    """
    2パス結合符号化の計画。
    """

    @property
    def plain_ids(self) -> Sequence[int]:
        """
        1パス目のトークン ID 列 (BOS 込み) を返す。

        Returns:
            Sequence[int]: トークン ID 列
        """
        ...

    @property
    def pad_id(self) -> int:
        """
        2パス目の入力列をバッチへ詰めるときのパディングのトークン ID を返す。

        Returns:
            int: パディングのトークン ID
        """
        ...

    @property
    def span_sequences(self) -> Sequence[TwoPassSpanSequenceLike]:
        """
        2パス目の入力列をトークン位置の昇順で返す (読み指定がなければ空)。

        Returns:
            Sequence[TwoPassSpanSequenceLike]: スパンごとの入力列
        """
        ...


def _encode_reading_spans(
    plain_state: torch.Tensor,
    rows: Sequence[tuple[Sequence[int], TwoPassSpanLike, list[int]]],
    pad_id: int,
    encode: TextEncodeCallback,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    読みを指定した範囲ごとに本文をまとめて符号化し、対応する部分だけを差し替える。
    タグの追加で他の範囲のトークン位置がずれないよう、1行には1か所だけタグを付ける。

    Args:
        plain_state (torch.Tensor): パディング前の1パス目の本文の状態
        rows (Sequence): タグ付きの ID 列、原文のトークン範囲、読みのトークン位置の組
        pad_id (int): パディング用のトークン ID
        encode (TextEncodeCallback): LoRA を有効にして本文を符号化する関数

    Returns:
        tuple[torch.Tensor, torch.Tensor]: 結合後の本文の状態と有効トークンのマスク
    """

    device = plain_state.device
    width = max(len(ids) for ids, _, _ in rows)
    batch_ids = torch.full((len(rows), width), pad_id, dtype=torch.long, device=device)
    batch_mask = torch.zeros_like(batch_ids, dtype=torch.bool)
    for row, (ids, _, _) in enumerate(rows):
        batch_ids[row, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)
        batch_mask[row, : len(ids)] = True
    tagged_states = encode(batch_ids, batch_mask)

    chunks: list[torch.Tensor] = []
    cursor = 0
    for row, (_, span, positions) in enumerate(rows):
        chunks.append(plain_state[0, cursor : span.tok_start])
        indices = torch.tensor(positions, dtype=torch.long, device=device)
        chunks.append(tagged_states[row].index_select(0, indices))
        cursor = span.tok_end
    chunks.append(plain_state[0, cursor:])
    state = torch.cat(chunks, dim=0).unsqueeze(0)
    return state, torch.ones(state.shape[:2], dtype=torch.bool, device=device)


class V5ScopedTextLoRAController(_ScopedTextLoRAController):
    """
    v5 系の本文用バックボーンと射影層に読み・アクセント制御 LoRA を適用する。

    キャプションには専用のバックボーンがあるため、本文への適用はキャプションに影響しない。
    LoRA の有効状態は各層が保持するため、複数のスレッドで同じモデルを同時に使わない。
    LoRA 行列は FP32 で保持するため、モデルのデバイスと精度を決めてから取り付ける。
    """

    def __init__(
        self,
        model: V5TextModel,
        adapter_path: str | Path,
        *,
        rank: int = 16,
        alpha: float = 32.0,
        expected_metadata: Mapping[str, str] | None = None,
    ) -> None:
        """
        アダプターを検証してから、モデルの本文経路へ LoRA を注入して読み込む。

        テンソル名・形状・`alpha`・メタデータをすべて検証してからモデルを書き換えるため、
        検証に失敗したアダプターはモデルを一切変更しない。
        同じモデルへ2回目に注入する場合は、注入済みの層を包み直さずに LoRA 行列だけを入れ替える。

        Args:
            model (V5TextModel): 対象の v5 のモデル
            adapter_path (str | Path): 読み・アクセント制御 LoRA の safetensors ファイル
            rank (int): 求める LoRA のランク
            alpha (float): 求める LoRA のスケール係数 (メタデータの `alpha` と一致しなければならない)
            expected_metadata (Mapping[str, str] | None): アダプターに求めるメタデータ
                既定の `{"model_generation": "v5-Small"}` に項目を追加するか、値を上書きする

        Raises:
            FileNotFoundError: アダプターのファイルが見つからない場合
            ValueError: モデル構造や重みの名前・形状、メタデータが指定と一致しない場合
        """

        # 本文とキャプションがバックボーンを共有すると、読みの指定がキャプションにも影響してしまう
        if getattr(model, "is_v4", False) or (
            getattr(model, "pretrained_caption_backbone", None) is model.pretrained_text_backbone
        ):
            raise ValueError(
                "V5ScopedTextLoRAController requires a v5 model with a separate caption backbone; "
                "v4.1 models share the text and caption backbone."
            )

        metadata, state_dict = _load_reading_lora(adapter_path)

        # 学習時の推論契約 (モデル世代・トークン分割規則など) と一致しないアダプターは読み込まない
        required_metadata = {**_V5_REQUIRED_ADAPTER_METADATA, **(expected_metadata or {})}
        for key, expected_value in required_metadata.items():
            if metadata.get(key) != expected_value:
                raise ValueError(
                    f"Reading LoRA adapter metadata {key!r} must be {expected_value!r}, "
                    f"got {metadata.get(key)!r}."
                )
        alpha_text = metadata.get("alpha")
        if alpha_text is None or math.isclose(float(alpha_text), float(alpha)) is False:
            raise ValueError(f"Reading LoRA adapter alpha must be {alpha}, got {alpha_text!r}.")

        # 適用済みの層は再利用し、元の線形層に対して重みの形状を確認する
        targets = _reading_lora_targets(model.pretrained_text_backbone, model.text_encoder)
        current_layers: list[nn.Module] = []
        base_layers: list[nn.Linear] = []
        for _, parent, attr_name in targets:
            current = getattr(parent, attr_name, None)
            base_layer = current.base if isinstance(current, V5ScopedTextLoRALinear) else current
            if not isinstance(base_layer, nn.Linear) or not isinstance(current, nn.Module):
                raise ValueError(
                    f"Expected nn.Linear at {type(parent).__name__}.{attr_name}, "
                    f"got {type(current).__name__}."
                )
            if isinstance(current, V5ScopedTextLoRALinear) and current.lora_a.shape[0] != rank:
                raise ValueError(
                    f"{type(parent).__name__}.{attr_name} already holds a LoRA of rank "
                    f"{current.lora_a.shape[0]}, not {rank}."
                )
            current_layers.append(current)
            base_layers.append(base_layer)
        matched = _match_lora_tensors(targets, base_layers, state_dict, rank=rank)

        # LoRA を注入した v5 のモデル (encode_text_state() で本文を符号化する)
        self.model = model
        # 本文バックボーンへ注入した LoRA 層 (アダプターの `backbone.{i}` と同じ順序)
        self.backbone_loras: list[V5ScopedTextLoRALinear] = []
        # 本文射影層へ注入した LoRA 層 (アダプターの `projector.{i}` と同じ順序)
        self.projector_loras: list[V5ScopedTextLoRALinear] = []
        # すべての検証が通った後に、層を包んで LoRA 行列へ書き込む
        for (prefix, parent, attr_name), current, base_layer, (lora_a, lora_b) in zip(
            targets, current_layers, base_layers, matched, strict=True
        ):
            if isinstance(current, V5ScopedTextLoRALinear):
                wrapped = current
                wrapped.scale = float(alpha) / float(rank)
            else:
                wrapped = V5ScopedTextLoRALinear(base_layer, rank=rank, alpha=alpha)
                setattr(parent, attr_name, wrapped)
            wrapped.lora_a.copy_(lora_a.to(device=wrapped.lora_a.device, dtype=torch.float32))
            wrapped.lora_b.copy_(lora_b.to(device=wrapped.lora_b.device, dtype=torch.float32))
            if prefix.startswith("backbone."):
                self.backbone_loras.append(wrapped)
            else:
                self.projector_loras.append(wrapped)
        self._lora_modules = (*self.backbone_loras, *self.projector_loras)

    @property
    def device(self) -> torch.device:
        """
        モデルの重みが置かれたデバイスを返す。

        Returns:
            torch.device: 重みのデバイス
        """

        return self.model.device

    def encode_text_state(
        self, input_ids: torch.Tensor, mask: torch.Tensor, *, enable_lora: bool
    ) -> torch.Tensor:
        """
        指定した LoRA の有効状態で本文を符号化する。

        Args:
            input_ids (torch.Tensor): トークン ID (B, S)
            mask (torch.Tensor): 有効トークンのマスク (B, S)
            enable_lora (bool): True なら LoRA ON、False なら注入前のモデルと同じ符号化

        Returns:
            torch.Tensor: 正規化済みの本文の状態 (B, S, text_dim)
        """

        with self.text_lora_scope(enable_lora):
            return self.model.encode_text(input_ids, mask)


@torch.no_grad()
def encode_v5_two_pass_text(
    controller: V5ScopedTextLoRAController,
    plan: TwoPassPlanLike,
    *,
    enable_lora: bool = True,
) -> EncodedTwoPassText:
    """
    2パス結合符号化の計画に従い、1パス目 (LoRA OFF) と2パス目 (LoRA ON) を結合した本文の状態を作る。

    2パス目では読みを指定した範囲ごとに入力を作り、まとめて符号化する。
    読みのモーラに対応する部分だけを差し替え、範囲外は1パス目の本文をそのまま使う。
    読みの指定がない場合や `enable_lora=False` の場合は、1パス目だけを実行する。

    Args:
        controller (V5ScopedTextLoRAController): LoRA を注入済みのコントローラー
        plan (TwoPassPlanLike): 呼び出し側のトークナイザーが作った符号化の計画
        enable_lora (bool): False なら読み指定を使わず1パス目の結果だけを返す

    Returns:
        EncodedTwoPassText: 結合済みの本文の状態と1パス目の本文の状態

    Raises:
        ValueError: スパンがトークン位置の昇順で重ならずに原文の範囲内へ並んでいない場合、
            入力列の長さがフラグ列と一致しない場合、または可視の内部トークンを持たないスパンがある場合
    """

    device = controller.device
    plain_ids = torch.tensor([list(plan.plain_ids)], dtype=torch.long, device=device)
    plain_mask = torch.ones_like(plain_ids, dtype=torch.bool)
    plain_state = controller.encode_text_state(plain_ids, plain_mask, enable_lora=False)
    if enable_lora is False or len(plan.span_sequences) == 0:
        return EncodedTwoPassText(
            spliced_state=plain_state,
            spliced_mask=plain_mask,
            plain_state=plain_state,
            plain_mask=plain_mask,
            plain_ids=plain_ids,
        )

    # 差し替える区間と可視の内部トークンの位置を、符号化する前にすべて検証する
    plain_length = int(plain_ids.shape[1])
    rows: list[tuple[Sequence[int], TwoPassSpanLike, list[int]]] = []
    cursor = 0
    for sequence in plan.span_sequences:
        start, end = int(sequence.span.tok_start), int(sequence.span.tok_end)
        if start < cursor or end <= start or end > plain_length:
            raise ValueError(
                "Two-pass spans must be ascending, non-overlapping token ranges inside the "
                f"plain text of {plain_length} tokens, got [{start}, {end}) after {cursor}."
            )
        positions = [
            position
            for position, (_, visible, outer) in enumerate(
                zip(sequence.tagged_ids, sequence.dit_visible, sequence.is_outer, strict=True)
            )
            if visible is True and outer is False
        ]
        if len(positions) == 0:
            raise ValueError(f"Two-pass span [{start}, {end}) has no visible inner token.")
        rows.append((sequence.tagged_ids, sequence.span, positions))
        cursor = end

    spliced_state, spliced_mask = _encode_reading_spans(
        plain_state, rows, plan.pad_id, partial(controller.encode_text_state, enable_lora=True)
    )
    return EncodedTwoPassText(
        spliced_state=spliced_state,
        spliced_mask=spliced_mask,
        plain_state=plain_state,
        plain_mask=plain_mask,
        plain_ids=plain_ids,
    )
