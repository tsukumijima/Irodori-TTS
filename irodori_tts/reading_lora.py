"""
テキストエンコーダ向けの読み・アクセント制御 LoRA と2パス結合エンコード。

原文をそのまま符号化するパス1 (LoRA OFF) と、各読みスパンを1つずつタグで展開して符号化する
パス2 (LoRA ON) を結合し、スパン外の表現と Duration Predictor の尺を無指定の原文と一致させたまま、
指定したスパンの読みとアクセントを制御する。
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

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
# 隣接トークンのレベル1スパン同士を1タグへ統合する際の合体後モーラ数上限
## 「日出」+「IC」(6モーラ) や「小規模」+「事業者」(8モーラ) のような短い複合語境界は統合しつつ、
## 連続する地名スパンなどが10〜20モーラ超の1タグへ癒着して読み崩れを起こすのを防ぐ
_MAX_ADJACENT_L1_MERGE_MORAS = 8
_KANA_ONLY_RE = re.compile(r"^[ぁ-ゖァ-ヶー]+$")
_KANJI_RE = re.compile(r"[㐀-䶿一-鿿豈-﫿\U00020000-\U000323AF々〆]")
_BYTE_FALLBACK_TOKEN_RE = re.compile(r"^<0x[0-9A-Fa-f]{2}>$")
_ACCENT_MARK_RE = re.compile(r"([\[\]])")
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
        applied_spans (tuple[SnappedReadingSpan, ...]): 結合へ採用したスパン一覧
    """

    spliced_state: torch.Tensor
    spliced_mask: torch.Tensor
    plain_state: torch.Tensor
    plain_mask: torch.Tensor
    applied_spans: tuple[SnappedReadingSpan, ...]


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

    隣り合うモーラの間で Low から High へ上がる位置に `[`、High から Low へ下がる位置に `]` を置く。
    1モーラの語は High なら核を表す `]` を付け、尾高型 (`has_final_drop=True`) は語末へ `]` を付けて
    平板型と区別する。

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

        super().__init__()
        self.base = base
        scale = float(alpha) / float(lora_a.shape[0])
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
        return out + (x @ self.lora_a_t) @ self.lora_b_t_scaled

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
    ) -> None:
        """
        学習済み読み・アクセント制御 LoRA を読み込み、対象層へ装着する。

        バックボーン各層の `attn.Wqkv` / `attn.Wo` / `mlp.Wi` / `mlp.Wo` (`backbone.{i}`) と、
        テキスト射影層の `projector` / `residual_up` / `residual_down` (`projector.{i}`) に
        `lora_a` / `lora_b` の組を持つアダプタを受け付ける。
        LoRA は既定で OFF とし、パス2または明示的なスコープ内でのみ有効化するため、
        同じバックボーンを共有するキャプションエンコーダの表現へは影響しない。

        Args:
            model (TextToLatentRFDiT): 事前学習済みテキストバックボーンを持つモデル
            tokenizer (PretrainedTextTokenizer): 本文用トークナイザ
            adapter_path (str | Path): `adapter.safetensors` のパス

        Raises:
            FileNotFoundError: アダプタファイルが見つからない場合
            RuntimeError: 事前学習済みテキストバックボーンを持たないモデルの場合
            ValueError: 特殊トークン・メタデータ・重みキー・行列形状のいずれかがモデルと合わない場合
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

        with safe_open(str(resolved_path), framework="pt", device="cpu") as adapter_file:
            metadata = dict(adapter_file.metadata() or {})
            state_dict = {key: adapter_file.get_tensor(key) for key in adapter_file.keys()}

        if "alpha" not in metadata:
            raise ValueError("Reading LoRA adapter metadata is missing alpha.")

        hf_backbone = getattr(backbone, "backbone", backbone)
        targets: list[tuple[str, nn.Module, str]] = []
        for layer in hf_backbone.layers:
            for parent, attr_name in (
                (layer.attn, "Wqkv"),
                (layer.attn, "Wo"),
                (layer.mlp, "Wi"),
                (layer.mlp, "Wo"),
            ):
                targets.append((f"backbone.{len(targets)}", parent, attr_name))
        for index, attr_name in enumerate(("projector", "residual_up", "residual_down")):
            targets.append((f"projector.{index}", model.text_encoder, attr_name))

        expected_keys = {f"{prefix}.lora_{side}" for prefix, _, _ in targets for side in "ab"}
        if set(state_dict) != expected_keys:
            raise ValueError(
                "Reading LoRA weight keys do not match the model: "
                f"missing={sorted(expected_keys - set(state_dict))}, "
                f"unexpected={sorted(set(state_dict) - expected_keys)}."
            )

        # 全件の検証に通過してから差し替え、失敗時にモデルが途中まで書き換わるのを防ぐ
        planned_wraps: list[tuple[nn.Module, str, nn.Linear, torch.Tensor, torch.Tensor]] = []
        for prefix, parent, attr_name in targets:
            base_layer = getattr(parent, attr_name, None)
            lora_a = state_dict[f"{prefix}.lora_a"]
            lora_b = state_dict[f"{prefix}.lora_b"]
            if not isinstance(base_layer, nn.Linear):
                raise ValueError(
                    f"Expected nn.Linear at {type(parent).__name__}.{attr_name}, "
                    f"got {type(base_layer).__name__}."
                )
            if (
                lora_a.ndim != 2
                or lora_b.ndim != 2
                or lora_a.shape[1] != base_layer.in_features
                or lora_b.shape[0] != base_layer.out_features
                or lora_a.shape[0] != lora_b.shape[1]
            ):
                raise ValueError(
                    f"LoRA shape mismatch for {type(parent).__name__}.{attr_name}: "
                    f"base=({base_layer.out_features}, {base_layer.in_features}), "
                    f"lora_a={tuple(lora_a.shape)}, lora_b={tuple(lora_b.shape)}."
                )
            planned_wraps.append((parent, attr_name, base_layer, lora_a, lora_b))

        alpha = float(metadata["alpha"])
        self.model = model
        self.tokenizer = tokenizer
        self.prefix_id, self.middle_id, self.suffix_id = (int(token_id) for token_id in tag_ids)
        self._mora_token_cache: dict[str, tuple[int, ...]] = {}
        self._lora_modules: list[InferenceLoRALinear] = []
        for parent, attr_name, base_layer, lora_a, lora_b in planned_wraps:
            wrapped = InferenceLoRALinear(base_layer, lora_a, lora_b, alpha=alpha)
            setattr(parent, attr_name, wrapped)
            self._lora_modules.append(wrapped)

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
        for module in self._lora_modules:
            module.enabled = enabled
        try:
            yield
        finally:
            for module, previous in zip(self._lora_modules, previous_states, strict=True):
                module.enabled = previous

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

        原文の Unigram トークンを分断せずに差し替えられるよう、重なるトークン列全体へ
        左右の境界を拡張してはみ出した文字の読みを補完する。
        さらに直後の仮名トークンのうち、語末と同音で始まるもの・尾高型の直後のもの・
        レベル2スパン直後の1文字格助詞を取り込み、直後助詞の High/Low を東京式接続規則で補完する。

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

        # 1. 同一トークンを共有する重複 (例: 「東京大学」の「東京」+「大学」) は必ず1つへまとめる
        # 2. 隣接トークン同士は、元文字上で隙間なく直結し両方ともレベル1で、
        #    トークン境界のはみ出し補完を含めた合体後モーラ数が上限以内のときだけまとめる
        #    例: 「日出」+「IC」はまとめて境界脱落を防ぎ、連続地名やレベル1とレベル2の別句同士は分ける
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
    ) -> TwoPassEncodedText:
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
            use_rare_token_split (bool | None): 低頻度長トークン分割の明示指定 (None ならトークナイザ設定に従う)
            extra_text_to_moras (ExtraTextToMorasFn | None): 境界はみ出し文字をモーラ列へ変換する関数 (None なら組み込みの仮名変換)
            extra_text_hl (ExtraTextHLFn | None): 境界はみ出し文字の High/Low を補完する関数 (None なら直前の高さを引き継ぐ)
            encode_base_fn (TextEncodeCallback | None): パス1 (LoRA OFF) のテキスト符号化コールバック (`text_norm` 適用済み状態を返す)
            encode_lora_fn (TextEncodeCallback | None): パス2 (LoRA ON) のテキスト符号化コールバック (`text_norm` 適用済み状態を返す)
            device (torch.device | str | None): 出力テンソルの配置デバイス (省略時はモデル配置先)

        Returns:
            TwoPassEncodedText: スパン結合済み状態・原文状態・適用スパン一覧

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
            extra_text_to_moras=to_moras,
            extra_text_hl=to_hl,
        )

        # UTF-8 バイト列 (`<0xE8>` など) がパス1に残ると、LoRA OFF の Duration Predictor が尺を過小予測したり、
        # 直後トークンの文脈表現が乱れたりするため、該当スパンだけ読みカナへ差し替えて符号化し直す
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
            plain_ids, char_offsets = self.tokenizer.encode_with_offsets(
                pass1_text,
                use_rare_token_split=use_rare_token_split,
            )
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
            # 外部コールバック (CUDA Graph 等) がパス2で出力バッファを再利用してもパス1の結果が上書きされないよう複製する
            plain_state_active = encode_base_fn(plain_input_ids, plain_input_mask).clone()
        else:
            plain_state_active = self._encode_eager(
                plain_input_ids, plain_input_mask, enable_lora=False
            )
        plain_state, plain_mask = self._pad_state_and_mask(
            plain_state_active, plain_input_mask, pad_to_length=pad_to_length
        )
        if len(rows) == 0:
            return TwoPassEncodedText(
                spliced_state=plain_state,
                spliced_mask=plain_mask,
                plain_state=plain_state,
                plain_mask=plain_mask,
                applied_spans=(),
            )

        # 全行を右パディングで1バッチへまとめ、パス2 (LoRA ON) を一括実行する
        batch_max_len = max(len(row_ids) for row_ids, _, _ in rows)
        batch_ids = torch.full(
            (len(rows), batch_max_len),
            fill_value=self.tokenizer.pad_token_id,
            dtype=torch.long,
            device=target_device,
        )
        batch_mask = torch.zeros((len(rows), batch_max_len), dtype=torch.bool, device=target_device)
        for row_index, (row_ids, _, _) in enumerate(rows):
            batch_ids[row_index, : len(row_ids)] = torch.tensor(
                row_ids, dtype=torch.long, device=target_device
            )
            batch_mask[row_index, : len(row_ids)] = True
        if encode_lora_fn is not None:
            batch_states = encode_lora_fn(batch_ids, batch_mask)
        else:
            batch_states = self._encode_eager(batch_ids, batch_mask, enable_lora=True)

        # パス1のスパン位置を、パス2で得た各スパンの可視カナ表現へ置き換える
        chunks: list[torch.Tensor] = []
        cursor = 0
        for row_index, (_, span, visible_indices) in enumerate(rows):
            chunks.append(plain_state_active[0, cursor : span.tok_start, :])
            index_tensor = torch.tensor(visible_indices, dtype=torch.long, device=target_device)
            chunks.append(batch_states[row_index].index_select(dim=0, index=index_tensor))
            cursor = span.tok_end
        chunks.append(plain_state_active[0, cursor:plain_len, :])
        spliced_active = torch.cat(chunks, dim=0).unsqueeze(0)
        spliced_active_mask = torch.ones(
            (1, int(spliced_active.shape[1])), dtype=torch.bool, device=target_device
        )
        spliced_state, spliced_mask = self._pad_state_and_mask(
            spliced_active, spliced_active_mask, pad_to_length=pad_to_length
        )
        return TwoPassEncodedText(
            spliced_state=spliced_state,
            spliced_mask=spliced_mask,
            plain_state=plain_state,
            plain_mask=plain_mask,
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
