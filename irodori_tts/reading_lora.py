"""
テキストエンコーダ向けの読み・アクセント制御 LoRA と2パス結合エンコード。

原文をそのまま符号化するパス1 (LoRA OFF) と、各読みスパンを独立した単一スパンとして
符号化するパス2 (LoRA ON) を結合し、スパン外の表現と Duration Predictor の尺を
無指定原文と完全一致させたまま指定スパンの読みとアクセントを制御する。
"""

from __future__ import annotations

import hashlib
import inspect
import re
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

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

DEFAULT_READING_LORA_RANK = 16
DEFAULT_READING_LORA_ALPHA = 32.0

_SMALL_KANA = frozenset("ァィゥェォャュョヮヵヶ")
_L2_CASE_PARTICLES = frozenset("がをにへでとはも")
# 隣接トークンのレベル1スパン同士を1タグへ統合する際の合体後モーラ数上限
## 「日出」+「IC」(6モーラ) や「小規模」+「事業者」(8モーラ) のような短い複合語境界は統合しつつ、
## 連続する地名スパンなどが10〜20モーラ超の1タグへ癒着して読み崩れを起こすのを防ぐ
_MAX_ADJACENT_L1_MERGE_MORAS = 8
_TRUE_METADATA_VALUES = frozenset({"1", "true", "yes", "on"})
_KANA_ONLY_RE = re.compile(r"^[ぁ-ゖァ-ヶー]+$")
_KANJI_RE = re.compile(r"[\u3400-\u4DBF\u4E00-\u9FFF\uF900-\uFAFF\U00020000-\U000323AF々〆]")
_BYTE_FALLBACK_TOKEN_RE = re.compile(r"^<0x[0-9A-Fa-f]{2}>$")
_TAG_ESCAPE_RE = re.compile(
    "|".join(re.escape(token) for token in (TAG_PREFIX, TAG_MIDDLE, TAG_SUFFIX))
)

ExtraTextToMorasFn = Callable[[str, str, int], list[str]]
ExtraTextHLFn = Callable[[str, list[str], bool], list[bool]]
TextEncodeCallback = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]


@dataclass(frozen=True)
class ReadingSpan:
    """
    原文上の文字範囲に対する読み・アクセント指定。

    `hl` が None の場合はレベル1 (読みのみ指定・原表記併記)、
    `hl` がモーラごとの High/Low 列の場合はレベル2 (読みとアクセントを明示指定) として扱う。

    Attributes:
        char_start (int): 原文上の開始文字位置 (0始まり)
        char_end (int): 原文上の終了文字位置 (排他的)
        reading_moras (tuple[str, ...]): カタカナモーラ列 (例: `("ミョ", "ウ", "ガ")`)
        hl (tuple[bool, ...] | None): モーラごとの High (`True`) / Low (`False`) 列 (読みのみ指定時は None)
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
class TwoPassEncodedText:
    """
    2パス結合エンコードの結果。

    Duration Predictor には原文表現 (`plain_state` / `plain_mask`) を渡し、
    DiT のテキスト条件にはスパン結合済み表現 (`spliced_state` / `spliced_mask`) を渡す。

    Attributes:
        spliced_state (torch.Tensor): DiT へ渡す正規化済みテキスト状態 `(1, L, D)`
        spliced_mask (torch.Tensor): `spliced_state` の有効トークンマスク `(1, L)`
        plain_state (torch.Tensor): パス1の原文テキスト状態 `(1, L_p, D)`
        plain_mask (torch.Tensor): `plain_state` の有効トークンマスク `(1, L_p)`
        applied_spans (tuple[SnappedReadingSpan, ...]): 実際に結合へ採用したスパン一覧
        skipped_spans (tuple[SnappedReadingSpan, ...]): 長さ上限超過などで未適用になったスパン一覧
    """

    spliced_state: torch.Tensor
    spliced_mask: torch.Tensor
    plain_state: torch.Tensor
    plain_mask: torch.Tensor
    applied_spans: tuple[SnappedReadingSpan, ...]
    skipped_spans: tuple[SnappedReadingSpan, ...] = ()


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

    chars: list[str] = []
    for char in text:
        code = ord(char)
        if 0x3041 <= code <= 0x3096:
            chars.append(chr(code + 0x60))
        else:
            chars.append(char)
    return "".join(chars)


def split_katakana_moras(katakana: str) -> list[str]:
    """
    カタカナ文字列を1モーラごとのリストへ分割する。

    小書き文字 (`ァィゥェォャュョヮヵヶ`) は直前の基底文字と結合して1モーラとする。

    Args:
        katakana (str): カタカナ文字列 (ひらがなが混在していてもカタカナ化して扱う)

    Returns:
        list[str]: モーラ単位のカタカナ文字列リスト
    """

    normalized = hiragana_to_katakana(katakana)
    moras: list[str] = []
    for char in normalized:
        if char in {"’", "'", " "}:
            continue
        if char in _SMALL_KANA and len(moras) > 0:
            moras[-1] = moras[-1] + char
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
        drop_index = drops[0]
        if any(hl[drop_index:]):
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

    単一アクセント句の東京式規則を満たす場合は標準の上昇・下降記号へ整形し、
    尾高型 (`has_final_drop=True`) では語末へ下降記号 `]` を付与して平板型と区別する。
    複数句の結合などで2回以上の遷移を含む場合も隣り合う高低差から記号を展開する。

    Args:
        moras (Sequence[str]): カタカナモーラ列
        hl (Sequence[bool] | None): モーラごとの High/Low 列 (None の場合は読みのみ)
        has_final_drop (bool): 尾高型のように語末直後に下降がある場合は True

    Returns:
        str: モーラと遷移記号を連結した読み文字列
    """

    if len(moras) == 0:
        return ""
    if hl is None or len(moras) != len(hl):
        return "".join(moras)

    is_valid, nucleus = validate_tokyo_phrase_hl(hl)
    if is_valid is True:
        if len(moras) == 1:
            return moras[0] + ("]" if (nucleus == 1 or has_final_drop is True) else "")
        if nucleus == 1:
            return moras[0] + "]" + "".join(moras[1:])
        if nucleus == 0:
            suffix = "]" if (has_final_drop is True and bool(hl[-1]) is True) else ""
            return moras[0] + "[" + "".join(moras[1:]) + suffix
        return moras[0] + "[" + "".join(moras[1:nucleus]) + "]" + "".join(moras[nucleus:])

    # 複数アクセント句が結合されたスパンは隣接モーラの遷移位置へそのまま記号を置く
    parts: list[str] = []
    previous_high: bool | None = None
    for mora, current_high in zip(moras, hl, strict=True):
        if previous_high is not None:
            if previous_high is False and current_high is True:
                parts.append("[")
            elif previous_high is True and current_high is False:
                parts.append("]")
        parts.append(mora)
        previous_high = current_high
    if has_final_drop is True and bool(hl[-1]) is True:
        parts.append("]")
    return "".join(parts)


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


class InferenceLoRALinear(nn.Module):
    """
    元の `nn.Linear` と同一の重みを共有し、推論時に LoRA 差分だけを切り替えられる層。

    `enabled` が False のときは `self.base(x)` のみを実行するため、
    LoRA 無効パスでは元の線形層と完全に一致した出力と速度を保つ。
    """

    lora_a_t: torch.Tensor
    lora_b_t_scaled: torch.Tensor

    def __init__(
        self,
        base: nn.Linear,
        lora_a: torch.Tensor,
        lora_b: torch.Tensor,
        *,
        alpha: float = DEFAULT_READING_LORA_ALPHA,
    ) -> None:
        """
        ベース線形層と学習済み LoRA 行列をモデルと同じデバイス・精度で保持する。

        Args:
            base (nn.Linear): ラップ対象の既存線形層
            lora_a (torch.Tensor): 低ランク射影行列 `(rank, in_features)`
            lora_b (torch.Tensor): 出力側射影行列 `(out_features, rank)`
            alpha (float): スケーリング係数 alpha (`scale = alpha / rank`)
        """

        super().__init__()
        self.base = base
        rank = int(lora_a.shape[0])
        scale = float(alpha) / float(rank)
        device = base.weight.device
        dtype = base.weight.dtype
        # ベース層と同じ dtype で保持し、推論時の不要なキャストと VRAM 消費を抑える
        self.register_buffer("lora_a_t", lora_a.t().contiguous().to(device=device, dtype=dtype))
        self.register_buffer(
            "lora_b_t_scaled",
            (lora_b.t().contiguous() * scale).to(device=device, dtype=dtype),
        )
        self.enabled = False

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
        delta = (x @ self.lora_a_t) @ self.lora_b_t_scaled
        return out + delta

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


def _parse_metadata_bool(metadata: dict[str, str], key: str, default: bool = False) -> bool:
    """
    safetensors の文字列メタデータから真偽値フラグを解釈する。

    Args:
        metadata (dict[str, str]): safetensors ヘッダのメタデータ辞書
        key (str): 参照するキー名
        default (bool): キーが存在しない場合の既定値

    Returns:
        bool: 解釈した真偽値
    """

    raw_value = metadata.get(key)
    if raw_value is None:
        return default
    return raw_value.strip().lower() in _TRUE_METADATA_VALUES


class ReadingAccentLoRAAdapter:
    """
    ModernBERT テキストバックボーンとテキスト射影層へ読み・アクセント制御 LoRA を装着し、
    境界スナップ2パス結合エンコードを提供する公開コントローラ。
    """

    def __init__(
        self,
        model: TextToLatentRFDiT,
        tokenizer: PretrainedTextTokenizer,
        *,
        adapter_path: str | Path,
        alpha: float | None = None,
        coencode_contiguous_spans: bool | None = None,
        snap_l2_case_particle: bool | None = None,
    ) -> None:
        """
        学習済み読み・アクセント制御 LoRA を読み込み、対象層へ装着する。

        既定状態は LoRA OFF (`enabled=False`) とし、パス2または明示的なスコープ内でのみ
        LoRA 差分を有効化する。キャプションエンコーダが同じバックボーンを共有していても、
        既定が OFF であるためキャプション表現へ影響しない。
        `safetensors` ヘッダのメタデータ (`schema_version`, `alpha`,
        `coencode_contiguous_spans`, `snap_l2_case_particle`) を読み込み、
        メタデータ未記載の既存アダプタでは後方互換の既定値 (`False`) を維持する。

        Args:
            model (TextToLatentRFDiT): 事前学習済みテキストバックボーンを持つモデル
            tokenizer (PretrainedTextTokenizer): 本文用トークナイザ
            adapter_path (str | Path): `adapter.safetensors` のパス
            alpha (float | None): 学習時の LoRA alpha 値 (None ならメタデータまたは既定値を使用)
            coencode_contiguous_spans (bool | None): 隙間ゼロ隣接スパンの共符号化を有効にするか (None ならメタデータに従う)
            snap_l2_case_particle (bool | None): レベル2スパン直後の1文字格助詞取り込みを有効にするか (None ならメタデータに従う)

        Raises:
            FileNotFoundError: アダプタファイルが見つからない場合
            RuntimeError: 事前学習済みテキストバックボーンを持たないモデルの場合
            ValueError: 必須特殊トークンまたはアダプタ重みキーが不足している場合
        """

        resolved_path = Path(adapter_path).expanduser().resolve()
        if resolved_path.is_file() is False:
            raise FileNotFoundError(f"Reading LoRA adapter file was not found: {resolved_path}")

        backbone = model.pretrained_text_backbone
        if backbone is None:
            raise RuntimeError(
                "ReadingAccentLoRAAdapter requires a model with pretrained_text_backbone."
            )

        hf_tokenizer = tokenizer.tokenizer
        prefix_id = hf_tokenizer.convert_tokens_to_ids(TAG_PREFIX)
        middle_id = hf_tokenizer.convert_tokens_to_ids(TAG_MIDDLE)
        suffix_id = hf_tokenizer.convert_tokens_to_ids(TAG_SUFFIX)
        tag_ids = (prefix_id, middle_id, suffix_id)
        if len(set(tag_ids)) != len(tag_ids) or not all(
            isinstance(token_id, int) and token_id > 0 and token_id != hf_tokenizer.unk_token_id
            for token_id in tag_ids
        ):
            raise ValueError(
                "Tokenizer is missing required reading control special tokens "
                f"({TAG_PREFIX}, {TAG_MIDDLE}, {TAG_SUFFIX})."
            )

        with safe_open(str(resolved_path), framework="pt", device="cpu") as sf:
            raw_metadata = dict(sf.metadata() or {})
            state_dict = {key: sf.get_tensor(key) for key in sf.keys()}

        if alpha is not None:
            resolved_alpha = float(alpha)
        elif "alpha" in raw_metadata:
            resolved_alpha = float(raw_metadata["alpha"])
        else:
            resolved_alpha = DEFAULT_READING_LORA_ALPHA

        self.model = model
        self.tokenizer = tokenizer
        self.adapter_path = resolved_path
        self.adapter_metadata: dict[str, str] = raw_metadata
        self.schema_version: str | None = raw_metadata.get("schema_version")
        self.alpha: float = resolved_alpha
        self.coencode_contiguous_spans: bool = (
            bool(coencode_contiguous_spans)
            if coencode_contiguous_spans is not None
            else _parse_metadata_bool(raw_metadata, "coencode_contiguous_spans", default=False)
        )
        self.snap_l2_case_particle: bool = (
            bool(snap_l2_case_particle)
            if snap_l2_case_particle is not None
            else _parse_metadata_bool(raw_metadata, "snap_l2_case_particle", default=False)
        )
        # 学習時に低頻度長トークン分割を有効化していたか・分割器の指紋をメタデータから保持する
        raw_split_rare = raw_metadata.get("split_rare_tokens")
        self.split_rare_tokens: bool | None = (
            None
            if raw_split_rare is None
            else raw_split_rare.strip().lower() in _TRUE_METADATA_VALUES
        )
        raw_split_sha = raw_metadata.get("token_split_sha256")
        self.token_split_sha256: str | None = (
            raw_split_sha.strip()
            if raw_split_sha is not None and raw_split_sha.strip() != ""
            else None
        )
        # 学習時の指紋がある場合は、分割器のソースと照合してからモデルへアダプタを取り付ける
        ## メタデータには SHA-256 の先頭16桁を保存する学習コードもある
        if self.token_split_sha256 is not None:
            splitter = tokenizer.rare_token_splitter
            if splitter is None:
                raise ValueError("Reading LoRA adapter requires a rare token splitter.")
            actual_sha256 = hashlib.sha256(
                Path(inspect.getfile(type(splitter))).read_bytes()
            ).hexdigest()
            if self.token_split_sha256 not in (actual_sha256[:16], actual_sha256):
                raise ValueError(
                    f"Reading LoRA token_split_sha256 mismatch: adapter={self.token_split_sha256}, "
                    f"runtime={actual_sha256}."
                )
        self.prefix_id = int(prefix_id)
        self.middle_id = int(middle_id)
        self.suffix_id = int(suffix_id)
        self._mora_token_cache: dict[str, tuple[int, ...]] = {}
        self._lora_modules: list[InferenceLoRALinear] = []

        self._install_adapter(state_dict, alpha=resolved_alpha)

    def _install_adapter(self, state_dict: dict[str, torch.Tensor], *, alpha: float) -> None:
        """
        バックボーン各層とテキスト射影層の `nn.Linear` を `InferenceLoRALinear` でラップする。

        モデルを書き換える前に全キーの組と行列形状を事前検証し、
        アテンション層のみのアダプタでも途中変更を残さず安全に適用する。

        Args:
            state_dict (dict[str, torch.Tensor]): `adapter.safetensors` の重み辞書
            alpha (float): LoRA alpha 値

        Raises:
            ValueError: 想定される重みキーが存在しない、形状が一致しない、または対象が `nn.Linear` でない場合
        """

        backbone = self.model.pretrained_text_backbone
        assert backbone is not None
        hf_backbone = getattr(backbone, "backbone", backbone)
        layers = list(hf_backbone.layers)
        num_layers = len(layers)

        backbone_key_indices = sorted(
            int(key.split(".")[1])
            for key in state_dict
            if key.startswith("backbone.") and key.endswith(".lora_a")
        )
        expected_attn_only = num_layers * 2
        expected_attn_mlp = num_layers * 4
        if len(backbone_key_indices) == expected_attn_mlp:
            include_mlp = True
        elif len(backbone_key_indices) == expected_attn_only:
            include_mlp = False
        else:
            raise ValueError(
                f"Unexpected reading LoRA backbone key count: got {len(backbone_key_indices)}, "
                f"expected {expected_attn_only} (attn only) or {expected_attn_mlp} (attn+mlp)."
            )

        planned_wraps: list[tuple[nn.Module, str, torch.Tensor, torch.Tensor]] = []
        backbone_index = 0
        for layer in layers:
            targets: list[tuple[nn.Module, str]] = [
                (layer.attn, "Wqkv"),
                (layer.attn, "Wo"),
            ]
            if include_mlp is True:
                targets.extend(
                    [
                        (layer.mlp, "Wi"),
                        (layer.mlp, "Wo"),
                    ]
                )
            for parent, attr_name in targets:
                key_a = f"backbone.{backbone_index}.lora_a"
                key_b = f"backbone.{backbone_index}.lora_b"
                if key_a not in state_dict or key_b not in state_dict:
                    raise ValueError(f"Missing reading LoRA weight keys: {key_a}, {key_b}")
                self._validate_wrap_target(parent, attr_name, state_dict[key_a], state_dict[key_b])
                planned_wraps.append((parent, attr_name, state_dict[key_a], state_dict[key_b]))
                backbone_index += 1

        text_encoder = self.model.text_encoder
        projector_index = 0
        for attr_name in ("projector", "residual_up", "residual_down"):
            key_a = f"projector.{projector_index}.lora_a"
            key_b = f"projector.{projector_index}.lora_b"
            if key_a not in state_dict or key_b not in state_dict:
                break
            if hasattr(text_encoder, attr_name) is False:
                raise ValueError(
                    f"text_encoder is missing attribute {attr_name!r} required by adapter."
                )
            self._validate_wrap_target(
                text_encoder, attr_name, state_dict[key_a], state_dict[key_b]
            )
            planned_wraps.append((text_encoder, attr_name, state_dict[key_a], state_dict[key_b]))
            projector_index += 1

        # 全件の検証に通過してから一括で差し替え、失敗時にモデルが半端に書き換わるのを防ぐ
        for parent, attr_name, lora_a, lora_b in planned_wraps:
            wrapped = self._wrap_linear(parent, attr_name, lora_a, lora_b, alpha=alpha)
            self._lora_modules.append(wrapped)

        # 既定では常に LoRA OFF にしておき、通常経路やキャプションエンコードへ影響を与えない
        self.set_enabled(False)

    @staticmethod
    def _validate_wrap_target(
        parent: nn.Module,
        attr_name: str,
        lora_a: torch.Tensor,
        lora_b: torch.Tensor,
    ) -> None:
        """
        差し替え対象の線形層と LoRA 重み行列の形状整合性を事前に確認する。

        Args:
            parent (nn.Module): 対象属性を保持する親モジュール
            attr_name (str): 差し替える属性名
            lora_a (torch.Tensor): LoRA A 重み `(rank, in_features)`
            lora_b (torch.Tensor): LoRA B 重み `(out_features, rank)`

        Raises:
            ValueError: 対象が `nn.Linear` でない、または行列形状が一致しない場合
        """

        base_layer = getattr(parent, attr_name, None)
        if not isinstance(base_layer, nn.Linear):
            raise ValueError(
                f"Expected nn.Linear at {type(parent).__name__}.{attr_name}, "
                f"got {type(base_layer).__name__}."
            )
        if lora_a.ndim != 2 or lora_b.ndim != 2:
            raise ValueError(
                f"LoRA weights for {attr_name} must be 2D tensors, got {lora_a.shape} and {lora_b.shape}."
            )
        if (
            int(lora_a.shape[1]) != int(base_layer.in_features)
            or int(lora_b.shape[0]) != int(base_layer.out_features)
            or int(lora_a.shape[0]) != int(lora_b.shape[1])
        ):
            raise ValueError(
                f"LoRA shape mismatch for {type(parent).__name__}.{attr_name}: "
                f"base=({base_layer.out_features}, {base_layer.in_features}), "
                f"lora_a={tuple(lora_a.shape)}, lora_b={tuple(lora_b.shape)}."
            )

    @staticmethod
    def _wrap_linear(
        parent: nn.Module,
        attr_name: str,
        lora_a: torch.Tensor,
        lora_b: torch.Tensor,
        *,
        alpha: float,
    ) -> InferenceLoRALinear:
        """
        親モジュール配下の `nn.Linear` を `InferenceLoRALinear` へ差し替える。

        Args:
            parent (nn.Module): 対象属性を保持する親モジュール
            attr_name (str): 差し替える属性名
            lora_a (torch.Tensor): 低ランク射影行列 A
            lora_b (torch.Tensor): 出力側射影行列 B
            alpha (float): LoRA alpha 値

        Returns:
            InferenceLoRALinear: 差し替え後のラッパー層

        Raises:
            TypeError: 対象属性が `nn.Linear` でない場合
        """

        original = getattr(parent, attr_name)
        if isinstance(original, InferenceLoRALinear):
            original = original.base
        if isinstance(original, nn.Linear) is False:
            raise TypeError(f"Expected nn.Linear at {attr_name!r}, got {type(original).__name__}.")
        wrapped = InferenceLoRALinear(original, lora_a, lora_b, alpha=alpha)
        setattr(parent, attr_name, wrapped)
        return wrapped

    @property
    def num_wrapped_layers(self) -> int:
        """
        LoRA を装着した線形層の総数を返す。

        Returns:
            int: ラップ済み `InferenceLoRALinear` 層数
        """

        return len(self._lora_modules)

    def set_enabled(self, enabled: bool) -> None:
        """
        全 LoRA 層の有効状態を一括で切り替える。

        Args:
            enabled (bool): True で LoRA 差分を加算、False でベース層のみ実行
        """

        flag = bool(enabled)
        for module in self._lora_modules:
            module.enabled = flag

    @contextmanager
    def lora_scope(self, enabled: bool) -> Iterator[None]:
        """
        コンテキスト内だけ LoRA 有効状態を切り替え、抜けるときに元の状態へ戻す。

        Args:
            enabled (bool): スコープ内で設定する LoRA 有効フラグ

        Yields:
            None: 状態切替中の実行コンテキスト
        """

        previous_states = [module.enabled for module in self._lora_modules]
        self.set_enabled(enabled)
        try:
            yield
        finally:
            for module, prev in zip(self._lora_modules, previous_states, strict=True):
                module.enabled = prev

    def _encode_mora_piece(self, piece: str) -> tuple[int, ...]:
        """
        単一モーラまたはアクセント記号を固定トークン ID 列へ変換してキャッシュする。

        Args:
            piece (str): 1モーラのカタカナまたはアクセント記号

        Returns:
            tuple[int, ...]: トークン ID 列
        """

        cached = self._mora_token_cache.get(piece)
        if cached is not None:
            return cached
        ids = tuple(
            int(tid) for tid in self.tokenizer.tokenizer.encode(piece, add_special_tokens=False)
        )
        self._mora_token_cache[piece] = ids
        return ids

    def snap_spans_to_plain_tokens(
        self,
        plain_text: str,
        spans: Sequence[ReadingSpan],
        char_offsets: Sequence[tuple[int, int]],
        *,
        extra_text_to_moras: ExtraTextToMorasFn = _default_extra_text_to_moras,
        extra_text_hl: ExtraTextHLFn = _default_extra_text_hl,
        snap_same_mora_boundary: bool = True,
        snap_l2_case_particle: bool | None = None,
    ) -> list[SnappedReadingSpan]:
        """
        文字範囲で与えられたスパン群を、原文トークン境界へ整列し重複を解消する。

        原文の Unigram トークンを分断せずに差し替えられるよう、重なるトークン列全体へ
        左右の境界を拡張してはみ出した文字の読みを自動補完する。
        さらに `snap_same_mora_boundary` が有効な場合は、語末と同音の直後仮名トークン・
        尾高型の直後仮名トークンを取り込み、`snap_l2_case_particle` 有効時はレベル2スパン直後の
        1文字格助詞も東京式接続規則で取り込む。

        Args:
            plain_text (str): タグを含まない原文
            spans (Sequence[ReadingSpan]): 読み・アクセント指定スパン群
            char_offsets (Sequence[tuple[int, int]]): BOS 込みの原文トークン文字オフセット列
            extra_text_to_moras (ExtraTextToMorasFn): 境界はみ出し文字をモーラ列へ変換する関数
            extra_text_hl (ExtraTextHLFn): 右端はみ出し文字の High/Low を補完する関数
            snap_same_mora_boundary (bool): 語末同音・尾高・格助詞の直後仮名トークンを自動スナップするか
            snap_l2_case_particle (bool | None): レベル2スパン直後の1文字格助詞取り込みを行うか (None ならアダプタ設定に従う)

        Returns:
            list[SnappedReadingSpan]: トークン境界に整列した非重複スパン一覧
        """

        if len(spans) == 0:
            return []

        tok_offset_start = 1 if self.tokenizer.add_bos is True else 0
        # 各スパンが重なる原文トークン範囲を先に求め、結合すべき指定同士を1クラスタへまとめる
        ## 1. 同一トークンを共有する重複 (例: 「東京大学」の「東京」+「大学」) は必ず1クラスタへ統合する
        ## 2. 隣接トークン同士は、元文字上で隙間なく直結し両方とも Level 1 (読みのみ) で、
        ##    トークン境界のはみ出し補完を含めた合体後モーラ数が上限以内のときだけ統合する
        ##    例: 「日出」+「IC」は統合して境界脱落を防ぎ、連続地名や L1 + L2 の別句同士は分離して癒着タグを防ぐ
        clusters: list[dict[str, Any]] = []
        for span in sorted(spans, key=lambda item: (item.char_start, item.char_end)):
            if span.char_end <= span.char_start or len(span.reading_moras) == 0:
                continue
            overlapping_tokens = [
                ti
                for ti in range(tok_offset_start, len(char_offsets))
                if char_offsets[ti][1] > span.char_start and char_offsets[ti][0] < span.char_end
            ]
            if len(overlapping_tokens) == 0:
                continue
            tok_start = overlapping_tokens[0]
            tok_end = overlapping_tokens[-1] + 1
            should_merge = False
            if len(clusters) > 0:
                prev_cluster = clusters[-1]
                prev_tok_end = int(prev_cluster["tok_end"])
                if tok_start < prev_tok_end:
                    # 同一トークンを共有する重複スパンは必ず同じクラスタへ統合する
                    should_merge = True
                elif tok_start == prev_tok_end:
                    prev_spans: list[ReadingSpan] = prev_cluster["spans"]
                    prev_last_span = prev_spans[-1]
                    if (
                        prev_last_span.char_end == span.char_start
                        and all(prev_span.hl is None for prev_span in prev_spans) is True
                        and span.hl is None
                    ):
                        # 左端・右端のトークン境界はみ出し補完も含めた合体後モーラ数が上限以内のときだけ統合する
                        prev_tok_start = int(prev_cluster["tok_start"])
                        left_snap_start = char_offsets[prev_tok_start][0]
                        left_extra_moras = (
                            len(
                                extra_text_to_moras(
                                    plain_text[left_snap_start : prev_spans[0].char_start],
                                    plain_text,
                                    left_snap_start,
                                )
                            )
                            if left_snap_start < prev_spans[0].char_start
                            else 0
                        )
                        right_snap_end = char_offsets[tok_end - 1][1]
                        right_extra_moras = (
                            len(
                                extra_text_to_moras(
                                    plain_text[span.char_end : right_snap_end],
                                    plain_text,
                                    span.char_end,
                                )
                            )
                            if span.char_end < right_snap_end
                            else 0
                        )
                        merged_mora_count = (
                            left_extra_moras
                            + sum(len(prev_span.reading_moras) for prev_span in prev_spans)
                            + len(span.reading_moras)
                            + right_extra_moras
                        )
                        if merged_mora_count <= _MAX_ADJACENT_L1_MERGE_MORAS:
                            should_merge = True
            if should_merge is True:
                clusters[-1]["tok_end"] = max(int(clusters[-1]["tok_end"]), tok_end)
                clusters[-1]["spans"].append(span)
            else:
                clusters.append(
                    {
                        "tok_start": tok_start,
                        "tok_end": tok_end,
                        "spans": [span],
                    }
                )

        snapped: list[SnappedReadingSpan] = []
        for cluster in clusters:
            tok_start = int(cluster["tok_start"])
            tok_end = int(cluster["tok_end"])
            cluster_spans: list[ReadingSpan] = cluster["spans"]
            snap_char_start = char_offsets[tok_start][0]
            snap_char_end = char_offsets[tok_end - 1][1]
            has_any_level2 = any(span.hl is not None for span in cluster_spans)

            merged_moras: list[str] = []
            merged_hl: list[bool] = []
            cursor = snap_char_start
            prev_has_final_drop = False
            prev_last_high = False
            had_span = False

            for span in cluster_spans:
                if span.char_start < cursor:
                    continue
                if span.char_start > cursor:
                    gap_text = plain_text[cursor : span.char_start]
                    gap_moras = extra_text_to_moras(gap_text, plain_text, cursor)
                    if len(gap_moras) > 0:
                        merged_moras.extend(gap_moras)
                        if has_any_level2 is True:
                            if had_span is False:
                                merged_hl.extend(extra_text_hl(gap_text, gap_moras, False))
                            else:
                                gap_high = False if prev_has_final_drop is True else prev_last_high
                                merged_hl.extend(extra_text_hl(gap_text, gap_moras, gap_high))
                            prev_last_high = bool(merged_hl[-1])
                            prev_has_final_drop = False

                merged_moras.extend(span.reading_moras)
                if has_any_level2 is True:
                    if span.hl is not None:
                        merged_hl.extend(bool(flag) for flag in span.hl)
                        prev_has_final_drop = bool(span.has_final_drop)
                    else:
                        span_surface = plain_text[span.char_start : span.char_end]
                        inferred_high = (
                            False
                            if (had_span is False or prev_has_final_drop is True)
                            else prev_last_high
                        )
                        span_hl = extra_text_hl(
                            span_surface,
                            list(span.reading_moras),
                            inferred_high,
                        )
                        merged_hl.extend(bool(flag) for flag in span_hl)
                        prev_has_final_drop = False
                    if len(merged_hl) > 0:
                        prev_last_high = bool(merged_hl[-1])
                had_span = True
                cursor = span.char_end

            if had_span is False:
                continue

            cluster_has_final_drop = False
            if cursor < snap_char_end:
                right_extra = plain_text[cursor:snap_char_end]
                right_moras = extra_text_to_moras(right_extra, plain_text, cursor)
                if len(right_moras) > 0:
                    merged_moras.extend(right_moras)
                    if has_any_level2 is True:
                        right_high = False if prev_has_final_drop is True else prev_last_high
                        merged_hl.extend(extra_text_hl(right_extra, right_moras, right_high))
                    cluster_has_final_drop = False
                else:
                    cluster_has_final_drop = bool(has_any_level2 and prev_has_final_drop)
            else:
                cluster_has_final_drop = bool(has_any_level2 and prev_has_final_drop)

            if len(merged_moras) == 0:
                continue

            snapped.append(
                SnappedReadingSpan(
                    tok_start=tok_start,
                    tok_end=tok_end,
                    char_start=snap_char_start,
                    char_end=snap_char_end,
                    reading_moras=tuple(merged_moras),
                    hl=tuple(merged_hl) if has_any_level2 is True else None,
                    has_final_drop=cluster_has_final_drop,
                )
            )

        if snap_same_mora_boundary is True:
            snapped = self._extend_same_mora_boundary(
                plain_text,
                snapped,
                char_offsets,
                extra_text_to_moras=extra_text_to_moras,
                extra_text_hl=extra_text_hl,
                snap_l2_case_particle=snap_l2_case_particle,
            )
        return snapped

    def _extend_same_mora_boundary(
        self,
        plain_text: str,
        snapped: list[SnappedReadingSpan],
        char_offsets: Sequence[tuple[int, int]],
        *,
        extra_text_to_moras: ExtraTextToMorasFn,
        extra_text_hl: ExtraTextHLFn,
        snap_l2_case_particle: bool | None = None,
    ) -> list[SnappedReadingSpan]:
        """
        語末同音の直後仮名トークン、尾高型 (`has_final_drop=True`) の直後仮名トークン、
        および有効時はレベル2スパン直後の1文字格助詞トークンを取り込む。

        同音境界では連続同音モーラの脱落を防ぎ、尾高型および格助詞取り込みでは
        文節単位のアクセント句形式に合わせて直後助詞の High/Low を東京式接続規則で補完する。

        Args:
            plain_text (str): 原文
            snapped (list[SnappedReadingSpan]): 境界スナップ済みスパン一覧
            char_offsets (Sequence[tuple[int, int]]): 原文トークンの文字オフセット列
            extra_text_to_moras (ExtraTextToMorasFn): 仮名片のモーラ変換関数
            extra_text_hl (ExtraTextHLFn): 右端仮名片の High/Low 補完関数
            snap_l2_case_particle (bool | None): レベル2スパン直後の1文字格助詞を取り込むか (None ならアダプタ設定に従う)

        Returns:
            list[SnappedReadingSpan]: 境界延長を適用したスパン一覧
        """

        if len(snapped) == 0:
            return snapped

        use_l2_case_particle = (
            self.snap_l2_case_particle
            if snap_l2_case_particle is None
            else bool(snap_l2_case_particle)
        )

        extended: list[SnappedReadingSpan] = []
        for idx, span in enumerate(snapped):
            next_limit = snapped[idx + 1].tok_start if idx + 1 < len(snapped) else len(char_offsets)
            if span.tok_end < next_limit and len(span.reading_moras) > 0:
                next_char_start, next_char_end = char_offsets[span.tok_end]
                next_text = plain_text[next_char_start:next_char_end]
                if _KANA_ONLY_RE.match(next_text) is not None:
                    next_moras = extra_text_to_moras(next_text, plain_text, next_char_start)
                    same_mora_hit = (
                        len(next_moras) > 0
                        and len(next_moras) <= 4
                        and next_moras[0] == span.reading_moras[-1]
                    )
                    final_drop_hit = (
                        span.hl is not None
                        and span.has_final_drop is True
                        and len(next_moras) > 0
                        and len(next_moras) <= 4
                    )
                    case_particle_hit = (
                        use_l2_case_particle is True
                        and span.hl is not None
                        and next_char_start == span.char_end
                        and len(next_text) == 1
                        and next_text in _L2_CASE_PARTICLES
                        and len(next_moras) == 1
                    )
                    if same_mora_hit is True or final_drop_hit is True or case_particle_hit is True:
                        new_moras = (*span.reading_moras, *next_moras)
                        new_hl: tuple[bool, ...] | None = None
                        if span.hl is not None:
                            # 東京式接続規則に従い、語末下降がある場合は Low、それ以外は語末モーラの高さを引き継ぐ
                            prev_high = (
                                (span.has_final_drop is False)
                                and (len(span.hl) > 0)
                                and (bool(span.hl[-1]) is True)
                            )
                            new_hl = (
                                *span.hl,
                                *extra_text_hl(next_text, next_moras, prev_high),
                            )
                        extended.append(
                            SnappedReadingSpan(
                                tok_start=span.tok_start,
                                tok_end=span.tok_end + 1,
                                char_start=span.char_start,
                                char_end=next_char_end,
                                reading_moras=new_moras,
                                hl=new_hl,
                                has_final_drop=False,
                            )
                        )
                        continue
            extended.append(span)
        return extended

    def _build_span_tokens(
        self,
        plain_ids: Sequence[int],
        span: SnappedReadingSpan,
    ) -> tuple[list[int], list[bool]]:
        """
        1スパン分のパス2タグ付きトークン ID 列と可視カナマスクを構築する。

        Args:
            plain_ids (Sequence[int]): BOS 込みの原文トークン ID 列
            span (SnappedReadingSpan): 展開対象の単一スパン

        Returns:
            tuple[list[int], list[bool]]: `(span_ids, span_visible_kana)`
        """

        is_level2 = span.hl is not None
        body_str = (
            format_accent_moras(span.reading_moras, span.hl, has_final_drop=span.has_final_drop)
            if is_level2 is True
            else "".join(span.reading_moras)
        )

        span_ids: list[int] = [self.prefix_id]
        span_visible_kana: list[bool] = [False]

        # レベル1は元トークン列を `<|middle|>` の前へ併記し、暗黙のアクセント知識を維持する
        if is_level2 is False:
            orig_tokens = list(plain_ids[span.tok_start : span.tok_end])
            span_ids.extend(orig_tokens)
            span_visible_kana.extend([False] * len(orig_tokens))
            span_ids.append(self.middle_id)
            span_visible_kana.append(False)

        kana_buffer: list[str] = []

        def flush_kana() -> None:
            if len(kana_buffer) == 0:
                return
            kana_str = "".join(kana_buffer)
            kana_buffer.clear()
            for mora in split_katakana_moras(kana_str):
                piece_ids = self._encode_mora_piece(mora)
                span_ids.extend(piece_ids)
                span_visible_kana.extend([True] * len(piece_ids))

        for char in body_str:
            if char in {"[", "]", "#"}:
                flush_kana()
                sym_ids = self._encode_mora_piece(char)
                span_ids.extend(sym_ids)
                # アクセント記号自体は DiT へ露出せず、カナ表現への文脈影響だけを取り出す
                span_visible_kana.extend([False] * len(sym_ids))
            else:
                kana_buffer.append(char)
        flush_kana()

        span_ids.append(self.suffix_id)
        span_visible_kana.append(False)
        return span_ids, span_visible_kana

    def _build_single_span_sequence(
        self,
        plain_ids: Sequence[int],
        span: SnappedReadingSpan,
        *,
        max_length: int,
    ) -> tuple[list[int], list[bool]] | None:
        """
        単一スパンだけを展開したパス2用トークン列と、スパン内可視カナ位置のマスクを構築する。

        Args:
            plain_ids (Sequence[int]): BOS 込みの原文トークン ID 列
            span (SnappedReadingSpan): 展開対象の単一スパン
            max_length (int): パス2の最大トークン長

        Returns:
            tuple[list[int], list[bool]] | None: `(tagged_ids, visible_kana_mask)` (上限超過時は None)
        """

        built = self._build_cluster_sequence(plain_ids, [span], max_length=max_length)
        if built is None:
            return None
        tagged_ids, visible_kana_mask, _ = built
        return tagged_ids, visible_kana_mask

    @staticmethod
    def _group_contiguous_span_clusters(
        snapped: Sequence[SnappedReadingSpan],
    ) -> list[list[SnappedReadingSpan]]:
        """
        間に原文トークンを1つも挟まず、少なくとも一方がレベル2 (アクセント指定あり) である
        隣接スパン組 (`prev.tok_end == curr.tok_start`) を同じクラスタへまとめる。

        元文字上で隙間なく隣接するレベル1同士はスナップ段階で既に単一スパンへ統合済みであり、
        ここで隣接するレベル1同士は助詞の巻き込み等で隣り合った別文節同士に当たるため、
        長い連鎖による位置ずれを防ぐ目的で独立したパス2行へ分離したまま維持する。

        Args:
            snapped (Sequence[SnappedReadingSpan]): 原文トークン位置昇順のスパン列

        Returns:
            list[list[SnappedReadingSpan]]: 共符号化対象の隣接スパンごとにまとめたクラスタ列
        """

        clusters: list[list[SnappedReadingSpan]] = []
        for span in snapped:
            if (
                len(clusters) > 0
                and clusters[-1][-1].tok_end == span.tok_start
                and (clusters[-1][-1].hl is not None or span.hl is not None)
            ):
                clusters[-1].append(span)
            else:
                clusters.append([span])
        return clusters

    def _build_cluster_sequence(
        self,
        plain_ids: Sequence[int],
        cluster: Sequence[SnappedReadingSpan],
        *,
        max_length: int,
    ) -> tuple[list[int], list[bool], list[tuple[SnappedReadingSpan, list[int]]]] | None:
        """
        隙間ゼロで連続するスパン群を1つのパス2系列へ直列展開し、各スパンの可視カナ位置を返す。

        Args:
            plain_ids (Sequence[int]): BOS 込みの原文トークン ID 列
            cluster (Sequence[SnappedReadingSpan]): 連続するスパン列 (`len >= 1`)
            max_length (int): パス2の最大トークン長

        Returns:
            tuple[list[int], list[bool], list[tuple[SnappedReadingSpan, list[int]]]] | None:
                `(tagged_ids, visible_kana_mask, [(span, visible_indices), ...])` (上限超過時は None)
        """

        if len(cluster) == 0:
            return None
        first_start = cluster[0].tok_start
        last_end = cluster[-1].tok_end

        cluster_ids: list[int] = []
        cluster_visible: list[bool] = []
        per_span_visible: list[tuple[SnappedReadingSpan, list[int]]] = []

        for span in cluster:
            span_offset = first_start + len(cluster_ids)
            span_ids, span_vis = self._build_span_tokens(plain_ids, span)
            vis_indices = [span_offset + idx for idx, flag in enumerate(span_vis) if flag is True]
            if len(vis_indices) == 0:
                return None
            cluster_ids.extend(span_ids)
            cluster_visible.extend(span_vis)
            per_span_visible.append((span, vis_indices))

        total_length = first_start + len(cluster_ids) + (len(plain_ids) - last_end)
        if total_length > max_length:
            return None

        tagged_ids = [
            *plain_ids[:first_start],
            *cluster_ids,
            *plain_ids[last_end:],
        ]
        visible_kana_mask = [
            *([False] * first_start),
            *cluster_visible,
            *([False] * (len(plain_ids) - last_end)),
        ]
        return tagged_ids, visible_kana_mask, per_span_visible

    def _encode_eager(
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

        with self.lora_scope(enable_lora):
            state = self.model.text_encoder(self.model.pretrained_text_backbone, input_ids, mask)
            return self.model.text_norm(state)

    def _contains_byte_fallback_tokens(self, token_ids: Sequence[int]) -> bool:
        """
        トークン ID 列に UTF-8 バイトフォールバック (`<0x..>`) が含まれるかを判定する。

        Args:
            token_ids (Sequence[int]): 検査対象のトークン ID 列

        Returns:
            bool: バイトフォールバックトークンを 1 つ以上含む場合は True
        """

        if len(token_ids) == 0:
            return False
        raw_tokens = self.tokenizer.tokenizer.convert_ids_to_tokens(list(token_ids))
        tokens = [raw_tokens] if isinstance(raw_tokens, str) else list(raw_tokens)
        return any(
            isinstance(token, str) and _BYTE_FALLBACK_TOKEN_RE.fullmatch(token) is not None
            for token in tokens
        )

    def _substitute_byte_fallback_spans_for_pass1(
        self,
        plain_text: str,
        plain_ids: Sequence[int],
        snapped: Sequence[SnappedReadingSpan],
    ) -> tuple[str, list[ReadingSpan]] | None:
        """
        バイトフォールバックを含むスパンだけパス 1 原文側を読みカナへ置換した本文と座標を返す。

        UTF-8 バイト列 (`<0xE8>` や絵文字帯と重なる `<0xF0>` 等) がパス 1 に残ると、
        LoRA OFF の Duration Predictor が発話長を過小予測したり、直後トークンの文脈表現が
        乱れてスパン飛びやアクセント崩れが起きるため、該当スパンのみカナ表記へ差し替える。

        Args:
            plain_text (str): 元の原文
            plain_ids (Sequence[int]): 元の原文トークン ID 列
            snapped (Sequence[SnappedReadingSpan]): 元の境界スナップ済みスパン一覧

        Returns:
            tuple[str, list[ReadingSpan]] | None: 置換が発生した場合は `(pass1_text, shifted_spans)`、
                バイトフォールバックを含むスパンが無い場合は `None`
        """

        byte_span_indices = {
            idx
            for idx, span in enumerate(snapped)
            if self._contains_byte_fallback_tokens(plain_ids[span.tok_start : span.tok_end]) is True
        }
        if len(byte_span_indices) == 0:
            return None

        pieces: list[str] = []
        shifted_spans: list[ReadingSpan] = []
        cursor = 0
        delta = 0
        for idx, span in enumerate(snapped):
            if idx in byte_span_indices:
                pieces.append(plain_text[cursor : span.char_start])
                replacement = "".join(span.reading_moras)
                new_start = span.char_start + delta
                new_end = new_start + len(replacement)
                pieces.append(replacement)
                cursor = span.char_end
                delta += len(replacement) - (span.char_end - span.char_start)
                shifted_spans.append(
                    ReadingSpan(
                        char_start=new_start,
                        char_end=new_end,
                        reading_moras=span.reading_moras,
                        hl=span.hl,
                        has_final_drop=span.has_final_drop,
                    )
                )
            else:
                shifted_spans.append(
                    ReadingSpan(
                        char_start=span.char_start + delta,
                        char_end=span.char_end + delta,
                        reading_moras=span.reading_moras,
                        hl=span.hl,
                        has_final_drop=span.has_final_drop,
                    )
                )
        pieces.append(plain_text[cursor:])
        return "".join(pieces), shifted_spans

    def encode_two_pass_spliced(
        self,
        plain_text: str,
        spans: Sequence[ReadingSpan],
        *,
        max_length: int = 256,
        pad_to_length: int | None = None,
        use_rare_token_split: bool | None = None,
        snap_same_mora_boundary: bool = True,
        snap_l2_case_particle: bool | None = None,
        coencode_contiguous_spans: bool | None = None,
        extra_text_to_moras: ExtraTextToMorasFn = _default_extra_text_to_moras,
        extra_text_hl: ExtraTextHLFn = _default_extra_text_hl,
        encode_base_fn: TextEncodeCallback | None = None,
        encode_lora_fn: TextEncodeCallback | None = None,
        device: torch.device | str | None = None,
    ) -> TwoPassEncodedText:
        """
        原文パス1 (LoRA OFF) とスパン別独立並列バッチパス2 (LoRA ON) を結合してテキスト状態を返す。

        離れたスパン同士は独立した単一スパン系列として並列符号化するため RoPE の累積ずれが起きず、
        スパン外トークンは原文と完全一致する。`coencode_contiguous_spans` が有効な場合は、
        間に原文トークンを1つも挟まない隣接スパン組 (`prev.tok_end == curr.tok_start`) だけを
        同一パス2行へ直列配置して境界文脈を共有し、`max_length` 超過時のみクラスタを分割する。
        UTF-8 バイトフォールバックを含むスパンだけはパス1原文側の該当箇所を読みカナへ置換し、
        Duration Predictor の尺崩れと直後文脈の劣化を防ぐ。
        `encode_base_fn` / `encode_lora_fn` へ CUDA Graph 再生関数を渡すことで、
        モデル本体と同じ出力を保ったまま固定長バケット上で高速に実行できる。

        Args:
            plain_text (str): タグを含まない原文
            spans (Sequence[ReadingSpan]): 読み・アクセント指定スパン群 (空ならパス1のみ実行)
            max_length (int): 最大テキストトークン長
            pad_to_length (int | None): 返却テンソルを右ゼロパディングする固定長 (None なら実長)
            use_rare_token_split (bool | None): 低頻度長トークン分割の明示指定 (None ならトークナイザ設定に従う)
            snap_same_mora_boundary (bool): 語末同音・尾高・格助詞の直後仮名トークンを自動スナップするか
            snap_l2_case_particle (bool | None): レベル2スパン直後の1文字格助詞取り込みを行うか (None ならアダプタ設定に従う)
            coencode_contiguous_spans (bool | None): 隙間ゼロ隣接スパンを同一パス2行へ共符号化するか (None ならアダプタ設定に従う)
            extra_text_to_moras (ExtraTextToMorasFn): 境界はみ出し文字をモーラ列へ変換する関数
            extra_text_hl (ExtraTextHLFn): 右端はみ出し文字の High/Low を補完する関数
            encode_base_fn (TextEncodeCallback | None): パス1 (LoRA OFF) のテキスト符号化コールバック (`text_norm` 適用済み状態を返す)
            encode_lora_fn (TextEncodeCallback | None): パス2 (LoRA ON) のテキスト符号化コールバック (`text_norm` 適用済み状態を返す)
            device (torch.device | str | None): 出力テンソルの配置デバイス (省略時はモデル配置先)

        Returns:
            TwoPassEncodedText: スパン結合済み状態・原文状態・適用スパン一覧

        Raises:
            InputLimitExceededError: 原文、タグ展開、またはスプライス後の系列が上限を超えた場合
        """

        target_device = (
            torch.device(device)
            if device is not None
            else next(self.model.text_encoder.parameters()).device
        )
        use_coencode = (
            self.coencode_contiguous_spans
            if coencode_contiguous_spans is None
            else bool(coencode_contiguous_spans)
        )
        output_limit = min(max_length, pad_to_length) if pad_to_length is not None else max_length
        plain_ids, char_offsets = self.tokenizer.encode_with_offsets(
            plain_text,
            use_rare_token_split=use_rare_token_split,
        )
        if len(plain_ids) > output_limit:
            raise InputLimitExceededError(
                name="text_tokens", actual=len(plain_ids), limit=output_limit
            )

        snapped = self.snap_spans_to_plain_tokens(
            plain_text,
            spans,
            char_offsets,
            extra_text_to_moras=extra_text_to_moras,
            extra_text_hl=extra_text_hl,
            snap_same_mora_boundary=snap_same_mora_boundary,
            snap_l2_case_particle=snap_l2_case_particle,
        )

        # バイトフォールバックを含むスパンがあれば、パス1を符号化する前に該当スパンだけ読みカナへ差し替える
        substituted = self._substitute_byte_fallback_spans_for_pass1(
            plain_text,
            plain_ids,
            snapped,
        )
        if substituted is not None:
            pass1_text, shifted_spans = substituted
            plain_ids, char_offsets = self.tokenizer.encode_with_offsets(
                pass1_text,
                use_rare_token_split=use_rare_token_split,
            )
            if len(plain_ids) > output_limit:
                raise InputLimitExceededError(
                    name="reading_text_tokens", actual=len(plain_ids), limit=output_limit
                )
            # 語末同音・尾高・格助詞の境界延長は初回スナップで適用済みのため、再整列では二重取り込みを防ぐ
            snapped = self.snap_spans_to_plain_tokens(
                pass1_text,
                shifted_spans,
                char_offsets,
                extra_text_to_moras=extra_text_to_moras,
                extra_text_hl=extra_text_hl,
                snap_same_mora_boundary=False,
                snap_l2_case_particle=False,
            )

        plain_len = len(plain_ids)
        # タグを展開した実際のトークン列で、符号化前に全スパンを配置する
        raw_clusters = (
            self._group_contiguous_span_clusters(snapped)
            if use_coencode is True
            else [[span] for span in snapped]
        )
        cluster_sequences: list[tuple[list[int], list[tuple[SnappedReadingSpan, list[int]]]]] = []

        for cluster in raw_clusters:
            built = self._build_cluster_sequence(plain_ids, cluster, max_length=max_length)
            if built is not None:
                tagged_ids, _, per_span_visible = built
                cluster_sequences.append((tagged_ids, per_span_visible))
                continue
            # タグへの置換で短くなるスパンもあるため、全スパンを収められる境界を末尾から求める
            token_deltas = [0]
            for span in cluster:
                tag_ids, visible_mask = self._build_span_tokens(plain_ids, span)
                if any(visible_mask) is False:
                    raise ValueError("A reading span must encode to at least one visible token.")
                token_deltas.append(
                    token_deltas[-1] + len(tag_ids) - (span.tok_end - span.tok_start)
                )
            required_limits = [plain_len] * (len(cluster) + 1)
            split_ends = [0] * len(cluster)
            for start in range(len(cluster) - 1, -1, -1):
                required_limits[start] = plain_len + token_deltas[-1] - token_deltas[start]
                for end in range(len(cluster), start, -1):
                    row_length = plain_len + token_deltas[end] - token_deltas[start]
                    required = max(row_length, required_limits[end])
                    required_limits[start] = min(required_limits[start], required)
                    if split_ends[start] == 0 and required <= max_length:
                        split_ends[start] = end
            if split_ends[0] == 0:
                raise InputLimitExceededError(
                    name="reading_text_tokens",
                    actual=required_limits[0],
                    limit=max_length,
                )

            # 後続も収まる候補のうち最も長い区間を選び、隣接スパンの文脈をできるだけ共有する
            start = 0
            while start < len(cluster):
                end = split_ends[start]
                built = self._build_cluster_sequence(
                    plain_ids, cluster[start:end], max_length=max_length
                )
                assert built is not None
                tagged_ids, _, per_span_visible = built
                cluster_sequences.append((tagged_ids, per_span_visible))
                start = end

        # 読みの差し込みで増減するトークン数を集計し、全文が入ることを確かめる
        spliced_length = plain_len + sum(
            len(visible_indices) - (span.tok_end - span.tok_start)
            for _, per_span_visible in cluster_sequences
            for span, visible_indices in per_span_visible
        )
        if spliced_length > output_limit:
            raise InputLimitExceededError(
                name="reading_text_tokens", actual=spliced_length, limit=output_limit
            )

        plain_input_ids = torch.tensor([plain_ids], dtype=torch.long, device=target_device)
        plain_input_mask = torch.ones((1, plain_len), dtype=torch.bool, device=target_device)

        # パス1は必ず LoRA OFF で符号化し、スパン外表現と Duration Predictor 入力を確定する
        if encode_base_fn is not None:
            plain_state_active = encode_base_fn(plain_input_ids, plain_input_mask)
        else:
            plain_state_active = self._encode_eager(
                plain_input_ids,
                plain_input_mask,
                enable_lora=False,
            )

        if len(cluster_sequences) == 0:
            padded_plain, padded_plain_mask = self._pad_state_and_mask(
                plain_state_active,
                plain_input_mask,
                pad_to_length=pad_to_length,
            )
            return TwoPassEncodedText(
                spliced_state=padded_plain,
                spliced_mask=padded_plain_mask,
                plain_state=padded_plain,
                plain_mask=padded_plain_mask,
                applied_spans=(),
            )

        # 全クラスタを右パディングで1バッチへまとめ、パス2 (LoRA ON) を一括実行する
        batch_size = len(cluster_sequences)
        batch_max_len = max(len(seq_ids) for seq_ids, _ in cluster_sequences)
        pad_id = self.tokenizer.pad_token_id
        batch_ids = torch.full(
            (batch_size, batch_max_len),
            fill_value=pad_id,
            dtype=torch.long,
            device=target_device,
        )
        batch_mask = torch.zeros(
            (batch_size, batch_max_len), dtype=torch.bool, device=target_device
        )
        for row_index, (seq_ids, _) in enumerate(cluster_sequences):
            seq_len = len(seq_ids)
            batch_ids[row_index, :seq_len] = torch.tensor(
                seq_ids, dtype=torch.long, device=target_device
            )
            batch_mask[row_index, :seq_len] = True

        if encode_lora_fn is not None:
            batch_states = encode_lora_fn(batch_ids, batch_mask)
        else:
            batch_states = self._encode_eager(batch_ids, batch_mask, enable_lora=True)

        # パス2から各スパンの可視カナ表現だけを取り出す
        span_inner_map: dict[int, tuple[SnappedReadingSpan, torch.Tensor]] = {}
        for row_index, (_, per_span_visible) in enumerate(cluster_sequences):
            for span, visible_indices in per_span_visible:
                if len(visible_indices) == 0:
                    continue
                index_tensor = torch.tensor(visible_indices, dtype=torch.long, device=target_device)
                inner_state = batch_states[row_index].index_select(dim=0, index=index_tensor)
                span_inner_map[span.tok_start] = (span, inner_state)

        chunks: list[torch.Tensor] = []
        applied_spans: list[SnappedReadingSpan] = []
        tok_index = 0
        while tok_index < plain_len:
            entry = span_inner_map.get(tok_index)
            if entry is not None:
                span, inner_state = entry
                chunks.append(inner_state)
                applied_spans.append(span)
                tok_index = span.tok_end
                continue

            chunks.append(plain_state_active[0, tok_index : tok_index + 1, :])
            tok_index += 1

        spliced_active = torch.cat(chunks, dim=0).unsqueeze(0)
        spliced_active_mask = torch.ones(
            (1, int(spliced_active.shape[1])),
            dtype=torch.bool,
            device=target_device,
        )
        spliced_state, spliced_mask = self._pad_state_and_mask(
            spliced_active,
            spliced_active_mask,
            pad_to_length=pad_to_length,
        )
        plain_state, plain_mask = self._pad_state_and_mask(
            plain_state_active,
            plain_input_mask,
            pad_to_length=pad_to_length,
        )
        return TwoPassEncodedText(
            spliced_state=spliced_state,
            spliced_mask=spliced_mask,
            plain_state=plain_state,
            plain_mask=plain_mask,
            applied_spans=tuple(applied_spans),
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
            pad_to_length (int | None): パディング先の固定長 (None または現在長以下ならそのまま返す)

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
