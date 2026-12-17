"""
低頻度長トークン分割と読み・アクセント制御 LoRA の2パス結合エンコードを検証する。
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
import torch
import torch.nn as nn
from safetensors.torch import save_file
from tokenizers import Tokenizer, models
from transformers import PreTrainedTokenizerFast

from irodori_tts.checkpoint import InferenceDefaults
from irodori_tts.config import V4ModelConfig
from irodori_tts.inference_runtime import InferenceRuntime, SamplingRequest
from irodori_tts.limits import InputLimitExceededError
from irodori_tts.reading_lora import (
    TAG_MIDDLE,
    TAG_PREFIX,
    TAG_SUFFIX,
    EncodedTwoPassText,
    ReadingSpan,
    V4ScopedTextLoRAController,
    V4ScopedTextLoRALinear,
    V5ScopedTextLoRAController,
    V5ScopedTextLoRALinear,
    encode_v5_two_pass_text,
    format_accent_moras,
    split_katakana_moras,
    strip_control_tags,
)
from irodori_tts.text_normalization import normalize_text_with_char_spans
from irodori_tts.token_split import RareTokenSplitter, _is_disabled_piece
from irodori_tts.tokenizer import PretrainedTextTokenizer


def _build_unigram_tokenizer() -> PretrainedTextTokenizer:
    """
    低頻度長トークンと強制分割トークンを含む最小の Unigram トークナイザを構築する。

    Returns:
        PretrainedTextTokenizer: テスト用トークナイザラッパー
    """

    vocab = [
        ("<pad>", 0.0),
        ("<s>", 0.0),
        ("<unk>", 0.0),
        (TAG_PREFIX, -1.0),
        (TAG_MIDDLE, -1.0),
        (TAG_SUFFIX, -1.0),
        ("[", -2.0),
        ("]", -2.0),
        ("政", -6.0),
        ("府", -6.0),
        ("は", -4.0),
        ("、", -4.0),
        ("新型コロナウイル", -10.9),
        ("コロナウイルス", -12.4),
        ("新型コロナ", -11.5),
        ("コロナ", -10.9),
        ("ウイルス", -11.4),
        ("ス", -8.9),
        ("ス感染拡大", -13.7),
        ("感染拡大", -12.9),
        ("小規模事業者", -14.2),
        ("小規模", -12.4),
        ("事業者", -11.4),
        ("茗荷", -11.0),
        ("が", -4.0),
        ("好き", -6.0),
        ("ミョ", -5.0),
        ("ウ", -5.0),
        ("ガ", -5.0),
        ("シン", -5.0),
        ("コ", -5.0),
        ("ロ", -5.0),
        ("ナ", -5.0),
        ("イ", -5.0),
        ("ル", -5.0),
        ("東京大学", -9.5),
        ("東京", -9.0),
        ("大学", -9.0),
        ("トウ", -5.0),
        ("キョ", -5.0),
        ("ダ", -5.0),
        ("ク", -5.0),
        ("花", -6.0),
        ("ハ", -5.0),
        ("です", -4.0),
        ("デ", -5.0),
        ("▁送料無料", -12.0),
        ("送料", -10.0),
        ("無料", -10.0),
        (" ", -3.0),
        ("雨", -5.0),
        ("と", -5.0),
        ("雪", -5.0),
        ("ア", -5.0),
        ("メ", -5.0),
    ]
    backend = Tokenizer(models.Unigram(vocab, unk_id=2))
    hf_tok = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        pad_token="<pad>",
        bos_token="<s>",
        unk_token="<unk>",
    )
    return PretrainedTextTokenizer(hf_tok, add_bos=True)


class _DummyLayer(nn.Module):
    """ModernBERT の1層ぶんの線形層構造だけを模した最小モジュール。"""

    def __init__(self, hidden: int = 8) -> None:
        """
        各線形層を初期化する。

        Args:
            hidden (int): 隠れ次元数
        """

        super().__init__()
        self.attn = SimpleNamespace(
            Wqkv=nn.Linear(hidden, hidden, bias=False),
            Wo=nn.Linear(hidden, hidden, bias=False),
        )
        self.mlp = SimpleNamespace(
            Wi=nn.Linear(hidden, hidden, bias=False),
            Wo=nn.Linear(hidden, hidden, bias=False),
        )


class _DummyTextBackbone(nn.Module):
    """トークン埋め込みとダミー層を通す最小テキストバックボーン。"""

    def __init__(self, vocab_size: int, hidden: int = 8) -> None:
        """
        埋め込みと1層分の重みを初期化する。

        Args:
            vocab_size (int): 語彙数
            hidden (int): 隠れ次元数
        """

        super().__init__()
        self.embed = nn.Embedding(vocab_size, hidden)
        self.layers = nn.ModuleList([_DummyLayer(hidden)])
        self.backbone = self

    def forward(self, input_ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """
        トークン列へ線形変換を順に適用し、無効位置をゼロにする。

        Args:
            input_ids (torch.Tensor): トークン ID `(B, L)`
            mask (torch.Tensor): 有効マスク `(B, L)`

        Returns:
            torch.Tensor: 隠れ状態 `(B, L, hidden)`
        """

        hidden = self.embed(input_ids)
        for layer in self.layers:
            hidden = layer.attn.Wo(layer.attn.Wqkv(hidden)) + layer.mlp.Wo(layer.mlp.Wi(hidden))
        return hidden * mask.unsqueeze(-1).to(dtype=hidden.dtype)


class _DummyTextEncoder(nn.Module):
    """テキスト射影層を模した最小モジュール。"""

    def __init__(self, hidden: int = 8, out_dim: int = 6) -> None:
        """
        射影層を初期化する。

        Args:
            hidden (int): 入力次元
            out_dim (int): 出力次元
        """

        super().__init__()
        self.projector = nn.Linear(hidden, out_dim)
        self.residual_up = nn.Linear(hidden, hidden)
        self.residual_down = nn.Linear(hidden, out_dim)

    def forward(
        self,
        backbone: _DummyTextBackbone,
        input_ids: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        バックボーン出力へ射影と残差分岐を適用する。

        Args:
            backbone (_DummyTextBackbone): テキストバックボーン
            input_ids (torch.Tensor): トークン ID `(B, L)`
            mask (torch.Tensor): 有効マスク `(B, L)`

        Returns:
            torch.Tensor: 射影済み状態 `(B, L, out_dim)`
        """

        state = backbone(input_ids, mask)
        projected = self.projector(state) + self.residual_down(self.residual_up(state))
        return projected * mask.unsqueeze(-1).to(dtype=projected.dtype)


# 現行の推論実装が受け付けるアダプタの最小メタデータ
_ADAPTER_METADATA = {
    "alpha": "4.0",
}


def _build_dummy_model(tokenizer: PretrainedTextTokenizer) -> SimpleNamespace:
    """
    テスト用の最小モデルを組み立てる。

    Args:
        tokenizer (PretrainedTextTokenizer): テスト用トークナイザ

    Returns:
        SimpleNamespace: テキストバックボーン・テキスト射影層・正規化層を持つモデル
    """

    return SimpleNamespace(
        pretrained_text_backbone=_DummyTextBackbone(tokenizer.vocab_size),
        text_encoder=_DummyTextEncoder(),
        text_norm=nn.Identity(),
    )


def _build_adapter_tensors(*, scale: float = 0.25) -> dict[str, torch.Tensor]:
    """
    最小モデル (1層) に対応する LoRA 重みを作る。

    Args:
        scale (float): 乱数重みへ掛ける係数

    Returns:
        dict[str, torch.Tensor]: `adapter.safetensors` に保存する重み
    """

    hidden = 8
    out_dim = 6
    rank = 2
    tensors: dict[str, torch.Tensor] = {}
    for index in range(4):
        tensors[f"backbone.{index}.lora_a"] = torch.randn(rank, hidden) * scale
        tensors[f"backbone.{index}.lora_b"] = torch.randn(hidden, rank) * scale
    for index, out_features in ((0, out_dim), (1, hidden), (2, out_dim)):
        tensors[f"projector.{index}.lora_a"] = torch.randn(rank, hidden) * scale
        tensors[f"projector.{index}.lora_b"] = torch.randn(out_features, rank) * scale
    return tensors


def _build_dummy_model_and_adapter(
    tmp_path: Path,
    tokenizer: PretrainedTextTokenizer,
    *,
    metadata: dict[str, str] | None = None,
) -> tuple[SimpleNamespace, V4ScopedTextLoRAController]:
    """
    テスト用の最小モデルと LoRA アダプタファイルを組み立てて装着する。

    Args:
        tmp_path (Path): 一時ファイル出力先ディレクトリ
        tokenizer (PretrainedTextTokenizer): テスト用トークナイザ
        metadata (dict[str, str] | None): 既定のメタデータへ上書きする項目

    Returns:
        tuple[SimpleNamespace, V4ScopedTextLoRAController]: モデルとコントローラー
    """

    torch.manual_seed(42)
    model = _build_dummy_model(tokenizer)
    adapter_path = tmp_path / "adapter.safetensors"
    save_file(
        _build_adapter_tensors(),
        str(adapter_path),
        metadata={**_ADAPTER_METADATA, **(metadata or {})},
    )
    adapter = V4ScopedTextLoRAController(
        model,  # type: ignore[arg-type]
        tokenizer,
        adapter_path=adapter_path,
    )
    return model, adapter


def _capture_pass2_rows(
    adapter: V4ScopedTextLoRAController,
    text: str,
    spans: list[ReadingSpan],
    **kwargs: Any,
) -> tuple[EncodedTwoPassText, list[list[int]]]:
    """
    2パス結合エンコードを実行し、パス2で符号化した各行のトークン ID 列を記録する。

    Args:
        adapter (V4ScopedTextLoRAController): 対象のコントローラー
        text (str): 原文
        spans (list[ReadingSpan]): 読み指定
        **kwargs (Any): `encode_two_pass_spliced()` へ渡す追加の引数

    Returns:
        tuple[EncodedTwoPassText, list[list[int]]]: 符号化結果と2パス目の各行の有効な ID 列
    """

    rows: list[list[int]] = []

    def capture_lora(input_ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """
        パス2の入力を記録してから LoRA ON で符号化する。

        Args:
            input_ids (torch.Tensor): トークン ID `(B, L)`
            mask (torch.Tensor): 有効マスク `(B, L)`

        Returns:
            torch.Tensor: テキスト状態 `(B, L, D)`
        """

        for row_index in range(int(input_ids.shape[0])):
            valid_length = int(mask[row_index].sum().item())
            rows.append(input_ids[row_index, :valid_length].tolist())
        return adapter.encode_text_state(input_ids, mask, enable_lora=True)

    result = adapter.encode_two_pass_spliced(
        text, spans, encode_lora_fn=capture_lora, device="cpu", **kwargs
    )
    return result, rows


def _build_planning_runtime(adapter: V4ScopedTextLoRAController) -> Any:
    """
    v4.1 のチェックポイントを読み込んだ状態の、要求の計画段階だけを動かすランタイムを組み立てる。

    Args:
        adapter (V4ScopedTextLoRAController): ランタイムへ装着する読み・アクセント制御 LoRA

    Returns:
        Any: `_plan_request()` を呼べるランタイム
    """

    runtime = cast(Any, InferenceRuntime.__new__(InferenceRuntime))
    runtime.key = SimpleNamespace(
        model_device="cpu", model_precision="fp32", codec_device="cpu", codec_precision="fp32"
    )
    runtime.model_cfg = V4ModelConfig()
    runtime.train_cfg = None
    runtime.defaults = InferenceDefaults.from_train_config(None, v4=True)
    runtime.codec = SimpleNamespace(sample_rate=25, model=SimpleNamespace(hop_length=1))
    runtime.watermarker = None
    runtime.reading_lora = adapter
    return runtime


@pytest.mark.parametrize("text", ["「雨と雪」", "  「雨と雪」  ", "\t【雨と雪】", "[n]　雨と雪"])
def test_synthesize_maps_reading_to_the_original_character(text: str, tmp_path: Path) -> None:
    tokenizer = _build_unigram_tokenizer()
    _, adapter = _build_dummy_model_and_adapter(tmp_path, tokenizer)
    runtime = _build_planning_runtime(adapter)
    start = text.index("雨")
    plan = runtime._plan_request(
        SamplingRequest(text=text, reading_spans=(ReadingSpan(start, start + 1, ("ア", "メ")),)),
        log_fn=lambda _message: None,
    )
    # ランタイムが LoRA へ渡す本文と読み指定で、実トークナイザが読みを原文の文字へ当てる
    encoded = adapter.encode_two_pass_spliced(
        plan.normalized_text, plan.reading_spans, device="cpu"
    )
    [span] = encoded.applied_spans
    assert plan.normalized_text[span.char_start : span.char_end] == "雨"
    assert span.reading_moras == ("ア", "メ")


@pytest.mark.parametrize(
    "text",
    [
        "「雨と雪」",
        "  「雨と雪」  ",
        "\t【雨と雪】",
        "[n]　雨と雪",
        "（雨と雪）？",
        "雨と雪…...",
        "ﾃｽﾄの雨",
    ],
)
def test_char_span_normalization_matches_inference_runtime(text: str, tmp_path: Path) -> None:
    tokenizer = _build_unigram_tokenizer()
    _, adapter = _build_dummy_model_and_adapter(tmp_path, tokenizer)
    runtime = _build_planning_runtime(adapter)
    start = text.index("雨")
    plan = runtime._plan_request(
        SamplingRequest(text=text, reading_spans=(ReadingSpan(start, start + 1, ("ア", "メ")),)),
        log_fn=lambda _message: None,
    )

    # 学習データの整形に使う関数が、推論時と同じ本文と文字範囲を返すことを確認する
    normalized_text, mapped_spans = normalize_text_with_char_spans(
        text, [(start, start + 1)], v4=True
    )
    assert normalized_text == plan.normalized_text
    assert mapped_spans == [(span.char_start, span.char_end) for span in plan.reading_spans]
    assert (
        normalized_text[plan.reading_spans[0].char_start : plan.reading_spans[0].char_end] == "雨"
    )


def test_char_span_normalization_drops_removed_span_and_rejects_outside_span() -> None:
    normalized_text, mapped_spans = normalize_text_with_char_spans(
        "雨▼と雪", [(1, 2), (2, 4)], v4=True
    )
    assert normalized_text == "雨と雪"
    assert mapped_spans == [None, (1, 3)]
    with pytest.raises(ValueError, match="outside the original text"):
        normalize_text_with_char_spans("雨と雪", [(2, 4)], v4=True)


@pytest.mark.parametrize("unknown_id", [0, 1])
def test_adapter_rejects_missing_tag_resolved_as_unknown(tmp_path: Path, unknown_id: int) -> None:
    reserved = ["<unk>", "<pad>"] if unknown_id == 0 else ["<pad>", "<unk>"]
    vocab = [(token, 0.0) for token in (*reserved, "<s>", TAG_PREFIX, TAG_MIDDLE)]
    hf_tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(models.Unigram(vocab, unk_id=unknown_id)),
        pad_token="<pad>",
        bos_token="<s>",
        unk_token="<unk>",
    )
    assert hf_tokenizer.convert_tokens_to_ids(TAG_SUFFIX) == unknown_id
    tokenizer = PretrainedTextTokenizer(hf_tokenizer)
    with pytest.raises(ValueError, match="missing required reading control special tokens"):
        _build_dummy_model_and_adapter(tmp_path, tokenizer)


def test_partial_kanji_control_requires_context_when_snapped(tmp_path: Path) -> None:
    """漢字を含むトークンを丸ごと取り込む場合、指定外の漢字を読みタグへ混入させない。"""

    tokenizer = _build_unigram_tokenizer()
    _, adapter = _build_dummy_model_and_adapter(tmp_path, tokenizer)
    text = "東京大学"
    _, offsets = tokenizer.encode_with_offsets(text)
    with pytest.raises(ValueError):
        adapter.snap_spans_to_plain_tokens(text, [ReadingSpan(1, 2, ("キョ", "ウ"))], offsets)

    whole_word = ReadingSpan(0, 4, ("ト", "ウ", "キョ", "ウ", "ダ", "イ", "ガ", "ク"))
    snapped = adapter.snap_spans_to_plain_tokens(text, [whole_word], offsets)
    assert snapped[0].reading_moras == whole_word.reading_moras


def test_reading_tag_budget_is_checked_before_encoding(tmp_path: Path) -> None:
    tokenizer = _build_unigram_tokenizer()
    _, adapter = _build_dummy_model_and_adapter(tmp_path, tokenizer)
    text = "東京大学です"
    span = ReadingSpan(0, 4, ("トウ", "キョ", "ダ", "イ", "ガ", "ク"))
    plain_ids, offsets = tokenizer.encode_with_offsets(text)
    snapped = adapter.snap_spans_to_plain_tokens(text, [span], offsets)
    _, [tagged] = _capture_pass2_rows(adapter, text, [span])
    length = len(tagged)
    assert length > len(plain_ids)

    def fail_on_encode(_ids: torch.Tensor, _mask: torch.Tensor) -> torch.Tensor:
        """入力上限を検査する前に符号化された場合に失敗する。"""

        pytest.fail("The text encoder was called before checking the reading token budget.")

    with pytest.raises(
        InputLimitExceededError, match=f"reading_text_tokens={length}, limit={length - 1}"
    ):
        adapter.encode_two_pass_spliced(
            text,
            [span],
            max_length=length - 1,
            device="cpu",
            encode_base_fn=fail_on_encode,
        )
    result = adapter.encode_two_pass_spliced(text, [span], max_length=length, device="cpu")
    assert result.applied_spans == tuple(snapped)

    with pytest.raises(InputLimitExceededError, match="reading_text_tokens"):
        adapter.encode_two_pass_spliced(
            text,
            [span],
            max_length=length,
            pad_to_length=len(plain_ids),
            device="cpu",
            encode_base_fn=fail_on_encode,
        )

    # 2パス目の各行が上限に収まっても、すべての読みを結合した結果が上限を超える場合がある
    long_reading = ("ア", "メ") * 6
    text = "東京大学です東京大学"
    spans = [ReadingSpan(0, 4, long_reading), ReadingSpan(6, 10, long_reading)]
    _, rows = _capture_pass2_rows(adapter, text, spans)
    assert len(rows) == 2
    row_limit = max(len(row) for row in rows)
    with pytest.raises(InputLimitExceededError, match="reading_text_tokens"):
        adapter.encode_two_pass_spliced(
            text,
            spans,
            max_length=row_limit,
            device="cpu",
            encode_base_fn=fail_on_encode,
        )


def test_rare_token_splitter_splits_covid_and_small_business_with_exact_offsets() -> None:
    """新型コロナウイルス・コロナウイルス・小規模事業者が正確なオフセットで分割されること。"""

    tokenizer = _build_unigram_tokenizer()
    splitter = RareTokenSplitter(tokenizer.tokenizer.backend_tokenizer)

    text = "新型コロナウイルス感染拡大、小規模事業者"
    ids, offsets = splitter.encode_with_offsets(text)
    pieces = [text[start:end] for start, end in offsets]

    assert pieces == ["新型コロナ", "ウイルス", "感染拡大", "、", "小規模", "事業者"]
    assert len(ids) == len(offsets)

    solo_text = "コロナウイルス"
    solo_ids, solo_offsets = splitter.encode_with_offsets(solo_text)
    assert [solo_text[start:end] for start, end in solo_offsets] == ["コロナ", "ウイルス"]
    assert len(solo_ids) == 2


def test_long_token_two_stage_policy() -> None:
    """6文字以上の2段階規制で漢字複合・低頻度長トークンを弾き、頻出語・ひらがな・英語を保護すること。"""

    # 6文字以上の漢字複合 (ひらがななし) と途中切れ語はスコアを問わず無効化する
    assert _is_disabled_piece("緊急事態宣言", -11.9) is True
    assert _is_disabled_piece("新型コロナウイル", -10.9) is True
    assert _is_disabled_piece("コミュニケーショ", -10.7) is True
    # 6文字以上の非ASCII・非ひらがなは -11.5 以下を無効化し、超頻出語は残す
    assert _is_disabled_piece("番組の途中ですが", -12.9) is True
    assert _is_disabled_piece("スーパーコピー", -12.4) is False  # FORCE_SPLITS 対象は展開側で処理
    assert _is_disabled_piece("インターネット", -10.5) is False
    assert _is_disabled_piece("だと思います", -10.4) is False
    # ひらがなのみと英語 (ASCII) の6文字以上は6文字規制の対象外とする
    assert _is_disabled_piece("ありがとうござい", -10.0) is False
    assert _is_disabled_piece("かもしれませんね", -11.6) is False
    assert _is_disabled_piece("business", -12.5) is False
    assert _is_disabled_piece("superrareword", -13.5) is True


def test_rare_token_splitter_disables_cross_boundary_ward_and_keeps_yokkaichi() -> None:
    """境界破壊トークン市南区を無効化して横浜市|南区を復元し、四日市などの保護対象を維持すること。"""

    vocab = [
        ("<pad>", 0.0),
        ("<s>", 0.0),
        ("<unk>", 0.0),
        ("横浜市南区", -14.50),
        ("横浜市", -12.26),
        ("横浜", -10.80),
        ("市南区", -13.87),
        ("南区", -12.90),
        ("四日市", -13.10),
        ("四日", -12.50),
        ("市", -9.02),
        ("、", -4.0),
    ]
    backend = Tokenizer(models.Unigram(vocab, unk_id=2))
    splitter = RareTokenSplitter(backend)

    # 境界破壊トークン `市南区` は無効化され、`横浜市|南区` へ復元される
    text_ward = "横浜市南区"
    ids_ward, offs_ward = splitter.encode_with_offsets(text_ward)
    assert [text_ward[s:e] for s, e in offs_ward] == ["横浜市", "南区"]
    assert len(ids_ward) == 2

    # 保護対象の `四日市` と高頻度市名 `横浜市` はそのまま残る
    for keep_text in ("四日市", "横浜市"):
        _, offs = splitter.encode_with_offsets(keep_text)
        assert [keep_text[s:e] for s, e in offs] == [keep_text]


def test_rare_token_splitter_generic_unigram_guards() -> None:
    """汎用 Unigram での強制分割ピース欠落・先頭空白優先・正規化展開オフセットを安全に扱うこと。"""

    from tokenizers import normalizers

    # 1. 分割先ピースが語彙にない Unigram では <unk> へ落とさず元のトークンをそのまま保持する
    vocab_missing_piece = [
        ("<pad>", 0.0),
        ("<s>", 0.0),
        ("<unk>", 0.0),
        ("送料無料", -12.0),
        ("送料", -10.5),
    ]
    splitter_missing = RareTokenSplitter(Tokenizer(models.Unigram(vocab_missing_piece, unk_id=2)))
    ids_missing, offs_missing = splitter_missing.encode_with_offsets("送料無料")
    assert ids_missing == [3]
    assert offs_missing == [(0, 4)]

    # 2. 先頭 `▁` 付き強制分割語は先頭 `▁` 付きのピース ID を優先選択する
    vocab_with_space = [
        ("<pad>", 0.0),
        ("<s>", 0.0),
        ("<unk>", 0.0),
        ("▁送料無料", -12.0),
        ("▁送料", -10.0),
        ("送料", -13.8),
        ("無料", -9.5),
    ]
    splitter_space = RareTokenSplitter(Tokenizer(models.Unigram(vocab_with_space, unk_id=2)))
    ids_space, offs_space = splitter_space.encode_with_offsets("▁送料無料")
    assert ids_space == [4, 6]
    assert offs_space == [(0, 3), (3, 5)]

    # 3. 1文字が正規化で強制分割語へ展開される場合でも空オフセットを生まない
    vocab_norm = [
        ("<pad>", 0.0),
        ("<s>", 0.0),
        ("<unk>", 0.0),
        ("送料無料", -12.0),
        ("送料", -10.5),
        ("無料", -9.5),
    ]
    backend_norm = Tokenizer(models.Unigram(vocab_norm, unk_id=2))
    backend_norm.normalizer = normalizers.Replace("★", "送料無料")
    splitter_norm = RareTokenSplitter(backend_norm)
    ids_norm, offs_norm = splitter_norm.encode_with_offsets("★")
    assert ids_norm == [4, 5]
    assert offs_norm == [(0, 1), (0, 1)]


def test_split_katakana_moras_and_format_accent() -> None:
    """小書き文字結合と東京式アクセント記号の整形を確認する。"""

    assert split_katakana_moras("みょうが") == ["ミョ", "ウ", "ガ"]
    assert format_accent_moras(["ミョ", "ウ", "ガ"], [False, True, True]) == "ミョ[ウガ"
    assert format_accent_moras(["ア", "メ"], [True, False]) == "ア]メ"
    assert format_accent_moras(["ヨ", "コ", "ハ", "マ"], [False, True, True, False]) == "ヨ[コハ]マ"
    assert strip_control_tags("あ<|prefix|>い<|middle|>う<|suffix|>え") == "あいうえ"


def test_two_pass_splice_preserves_outer_tokens_bit_exact_and_extends_same_mora(
    tmp_path: Path,
) -> None:
    """スパン外がパス1と完全一致し、語末同音の助詞「が」が自動統合されること。"""

    tokenizer = _build_unigram_tokenizer().with_rare_token_split()
    model, adapter = _build_dummy_model_and_adapter(tmp_path, tokenizer)

    # 内側の符号化が失敗しても、外側の読み指定と次の通常合成の両方に正しい重みを使う
    projector = model.text_encoder.projector
    inputs = torch.randn(2, 8)
    baseline = projector(inputs)
    with adapter.text_lora_scope(True):
        enabled = projector(inputs)
        assert not torch.equal(enabled, baseline)
        with pytest.raises(RuntimeError), adapter.text_lora_scope(False):
            assert torch.equal(projector(inputs), baseline)
            raise RuntimeError
        assert torch.equal(projector(inputs), enabled)
    assert torch.equal(projector(inputs), baseline)

    text = "政府は、茗荷が好き"
    # スパンなしなら LoRA OFF とビット単位で完全一致する
    no_span = adapter.encode_two_pass_spliced(
        text, [], max_length=32, pad_to_length=32, device="cpu"
    )
    assert len(no_span.applied_spans) == 0
    assert torch.equal(no_span.spliced_state, no_span.plain_state)
    assert torch.equal(no_span.spliced_mask, no_span.plain_mask)

    # 茗荷 (ミョ ウ ガ) の直後に同音「が」が続くため、自動で「茗荷が」まで統合される
    span_start = text.index("茗荷")
    span = ReadingSpan(
        char_start=span_start,
        char_end=span_start + 2,
        reading_moras=("ミョ", "ウ", "ガ"),
        hl=None,
    )
    with_span = adapter.encode_two_pass_spliced(
        text,
        [span],
        max_length=32,
        pad_to_length=32,
        device="cpu",
    )
    assert len(with_span.applied_spans) == 1
    applied = with_span.applied_spans[0]
    assert text[applied.char_start : applied.char_end] == "茗荷が"
    assert applied.reading_moras == ("ミョ", "ウ", "ガ", "ガ")

    # スパンより前のトークン (BOS + 政 + 府 + は + 、) は無指定パス1とビット単位で完全一致する
    assert torch.equal(
        with_span.spliced_state[0, : applied.tok_start, :],
        no_span.plain_state[0, : applied.tok_start, :],
    )
    # スパン直後の末尾トークン (好き) もパス1とビット単位で完全一致する
    spliced_valid_len = int(with_span.spliced_mask.sum().item())
    plain_valid_len = int(no_span.plain_mask.sum().item())
    assert torch.equal(
        with_span.spliced_state[0, spliced_valid_len - 1, :],
        no_span.plain_state[0, plain_valid_len - 1, :],
    )
    # パス1用の plain_state は無指定原文と完全一致する
    assert torch.equal(with_span.plain_state, no_span.plain_state)


def test_adjacent_spans_inside_single_token_and_odaka_vs_heiban(tmp_path: Path) -> None:
    """同一トークン内の隣接2スパンが両方維持され、尾高と平板が区別されること。"""

    tokenizer = _build_unigram_tokenizer()
    # 分割しないトークナイザと、そこから作った分割用の複製で分割の有無が変わる
    assert len(tokenizer.encode("小規模事業者")) == 2
    assert len(tokenizer.with_rare_token_split().encode("小規模事業者")) == 3

    _, adapter = _build_dummy_model_and_adapter(tmp_path, tokenizer)

    # 同一トークン「東京大学」に対して「東京」「大学」を別指定しても後者が消えない
    text_uni = "東京大学"
    _, offsets_uni = tokenizer.encode_with_offsets(text_uni)
    snapped_uni = adapter.snap_spans_to_plain_tokens(
        text_uni,
        [
            ReadingSpan(char_start=0, char_end=2, reading_moras=("ト", "ウ", "キョ", "ウ")),
            ReadingSpan(char_start=2, char_end=4, reading_moras=("ダ", "イ", "ガ", "ク")),
        ],
        offsets_uni,
    )
    assert len(snapped_uni) == 1
    assert snapped_uni[0].reading_moras == ("ト", "ウ", "キョ", "ウ", "ダ", "イ", "ガ", "ク")

    # 尾高 (ハ[ナ]) と平板 (ハ[ナ) はパス2トークン列が異なる (直後「です」も尾高側で Low 取り込みされる)
    text_hana = "花です"
    _, offsets_hana = tokenizer.encode_with_offsets(text_hana)
    odaka_snapped = adapter.snap_spans_to_plain_tokens(
        text_hana,
        [
            ReadingSpan(
                char_start=0,
                char_end=1,
                reading_moras=("ハ", "ナ"),
                hl=(False, True),
                has_final_drop=True,
            )
        ],
        offsets_hana,
    )
    heiban_snapped = adapter.snap_spans_to_plain_tokens(
        text_hana,
        [
            ReadingSpan(
                char_start=0,
                char_end=1,
                reading_moras=("ハ", "ナ"),
                hl=(False, True),
                has_final_drop=False,
            )
        ],
        offsets_hana,
    )
    assert odaka_snapped[0].reading_moras != heiban_snapped[0].reading_moras
    _, odaka_rows = _capture_pass2_rows(
        adapter, text_hana, [ReadingSpan(0, 1, ("ハ", "ナ"), (False, True), True)]
    )
    _, heiban_rows = _capture_pass2_rows(
        adapter, text_hana, [ReadingSpan(0, 1, ("ハ", "ナ"), (False, True), False)]
    )
    assert odaka_rows != heiban_rows
    assert format_accent_moras(("ハ", "ナ"), (False, True), has_final_drop=True) == "ハ[ナ]"
    assert format_accent_moras(("ハ", "ナ"), (False, True), has_final_drop=False) == "ハ[ナ"


def test_adapter_rejects_mismatched_weights_without_modifying_model(tmp_path: Path) -> None:
    """重みキーや行列形状がモデルと合わないアダプタを拒否し、モデルを書き換えないこと。"""

    tokenizer = _build_unigram_tokenizer()

    # MLP の重みを持たないアダプタは、対応する線形層の重みが欠けているため拒否する
    attention_only = {
        key: tensor
        for key, tensor in _build_adapter_tensors().items()
        if key
        not in {"backbone.2.lora_a", "backbone.2.lora_b", "backbone.3.lora_a", "backbone.3.lora_b"}
    }
    attention_only_path = tmp_path / "attention_only.safetensors"
    save_file(attention_only, str(attention_only_path), metadata=_ADAPTER_METADATA)
    model = _build_dummy_model(tokenizer)
    with pytest.raises(ValueError, match="weight keys do not match"):
        V4ScopedTextLoRAController(model, tokenizer, adapter_path=attention_only_path)  # type: ignore[arg-type]

    # 最後の層だけ形状が合わない場合も、検証前に差し替えた層を残さない
    bad_tensors = _build_adapter_tensors()
    bad_tensors["projector.2.lora_a"] = torch.randn(2, 9)
    bad_path = tmp_path / "bad.safetensors"
    save_file(bad_tensors, str(bad_path), metadata=_ADAPTER_METADATA)
    with pytest.raises(ValueError, match="LoRA shape mismatch"):
        V4ScopedTextLoRAController(model, tokenizer, adapter_path=bad_path)  # type: ignore[arg-type]
    assert not isinstance(
        model.pretrained_text_backbone.layers[0].attn.Wqkv, V4ScopedTextLoRALinear
    )
    assert not isinstance(model.text_encoder.projector, V4ScopedTextLoRALinear)


def test_adjacent_spans_without_plain_gap_merge_into_single_cluster(tmp_path: Path) -> None:
    """間に原文トークンを挟まない隣接2スパンが1クラスタへ統合され前側脱落を防ぐこと。"""

    tokenizer = _build_unigram_tokenizer()
    _, adapter = _build_dummy_model_and_adapter(tmp_path, tokenizer)

    text = "小規模事業者"
    _, offsets = tokenizer.encode_with_offsets(text)
    # 隣接する別トークン列 (`小規模` + `事業者`) を別スパンとして渡す
    snapped = adapter.snap_spans_to_plain_tokens(
        text,
        [
            ReadingSpan(char_start=0, char_end=3, reading_moras=("ショ", "ウ", "キ", "ボ")),
            ReadingSpan(char_start=3, char_end=6, reading_moras=("ジ", "ギョ", "ウ", "シャ")),
        ],
        offsets,
    )
    assert len(snapped) == 1
    assert snapped[0].char_start == 0
    assert snapped[0].char_end == 6
    assert snapped[0].reading_moras == ("ショ", "ウ", "キ", "ボ", "ジ", "ギョ", "ウ", "シャ")
    assert snapped[0].hl is None


def test_long_adjacent_level1_spans_stay_separate_across_token_boundaries(tmp_path: Path) -> None:
    """結合後のモーラ数が上限を超える場合は、隣接するレベル1の指定を別々に扱う。"""

    tokenizer = _build_unigram_tokenizer()
    _, adapter = _build_dummy_model_and_adapter(tmp_path, tokenizer)

    # 1. 北九州市 (7モーラ) + 八幡西区 (6モーラ) + 黒崎 (4モーラ) は合計上限超えで3スパン分離を維持する
    text_addr = "北九州市八幡西区黒崎"
    offsets_addr = [(-1, 0), (0, 4), (4, 8), (8, 10)]
    snapped_addr = adapter.snap_spans_to_plain_tokens(
        text_addr,
        [
            ReadingSpan(
                char_start=0,
                char_end=4,
                reading_moras=("キ", "タ", "キュ", "ウ", "シュ", "ウ", "シ"),
            ),
            ReadingSpan(
                char_start=4,
                char_end=8,
                reading_moras=("ヤ", "ハ", "タ", "ニ", "シ", "ク"),
            ),
            ReadingSpan(
                char_start=8,
                char_end=10,
                reading_moras=("ク", "ロ", "サ", "キ"),
            ),
        ],
        offsets_addr,
    )
    assert len(snapped_addr) == 3
    assert [text_addr[sp.char_start : sp.char_end] for sp in snapped_addr] == [
        "北九州市",
        "八幡西区",
        "黒崎",
    ]

    # 2. 境界を左へ広げて補った「札幌市」の5モーラを含めて上限を超える場合も結合しない
    text_snap = "札幌市中央区北一条西"
    offsets_snap = [(-1, 0), (0, 6), (6, 10)]
    snapped_with_prefix = adapter.snap_spans_to_plain_tokens(
        text_snap,
        [
            ReadingSpan(
                char_start=3,
                char_end=6,
                reading_moras=("チュ", "ウ", "オ", "ウ", "ク"),
            ),
            ReadingSpan(
                char_start=6,
                char_end=10,
                reading_moras=("キ", "タ", "イ", "チ", "ジョ", "ウ", "ニ", "シ"),
            ),
        ],
        offsets_snap,
        extra_text_to_moras=lambda extra, _full, _start: (
            ["サ", "ッ", "ポ", "ロ", "シ"] if extra == "札幌市" else list(extra)
        ),
    )
    assert len(snapped_with_prefix) == 2
    assert [text_snap[sp.char_start : sp.char_end] for sp in snapped_with_prefix] == [
        "札幌市中央区",
        "北一条西",
    ]


def test_adjacent_token_spans_with_gap_or_mixed_level_stay_separate(tmp_path: Path) -> None:
    """助詞を挟む別句や Level 1 + Level 2 の隣接トークン指定が1クラスタへ癒着しないこと。"""

    tokenizer = _build_unigram_tokenizer()
    _, adapter = _build_dummy_model_and_adapter(tmp_path, tokenizer)

    # トークンが隣接しても、間に助詞がある場合や指定レベルが異なる場合は別の範囲として扱う
    text = "今日も1日"
    offsets = [(-1, 0), (0, 3), (3, 4), (4, 5)]
    snapped = adapter.snap_spans_to_plain_tokens(
        text,
        [
            ReadingSpan(char_start=0, char_end=2, reading_moras=("キョ", "ウ")),
            ReadingSpan(
                char_start=3,
                char_end=5,
                reading_moras=("イ", "チ", "ニ", "チ"),
                hl=(False, True, True, True),
                has_final_drop=True,
            ),
        ],
        offsets,
    )
    assert len(snapped) == 2
    assert snapped[0].tok_start == 1 and snapped[0].tok_end == 2
    assert snapped[0].hl is None
    assert snapped[1].tok_start == 2 and snapped[1].tok_end == 4
    assert snapped[1].hl == (False, True, True, True)
    assert snapped[1].has_final_drop is True

    # 先頭2モーラがともに Low の複数句連結を単一平板句と誤認しないこと
    multi_hl = (False, False, False, True, True)
    assert format_accent_moras(("キョ", "ウ", "モ", "イ", "チ"), multi_hl) == "キョウモ[イチ"


def test_byte_fallback_spans_substitute_pass1_to_katakana(tmp_path: Path) -> None:
    """UTF-8 バイトフォールバックを含むスパンがパス1で読みカナへ置換され、非バイトスパンと共存すること。"""

    vocab: list[tuple[str, float]] = [
        ("<pad>", 0.0),
        ("<s>", 0.0),
        ("<unk>", 0.0),
        (TAG_PREFIX, -1.0),
        (TAG_MIDDLE, -1.0),
        (TAG_SUFFIX, -1.0),
        ("[", -2.0),
        ("]", -2.0),
        ("ホ", -5.0),
        ("ッ", -5.0),
        ("ケ", -5.0),
        ("ホッ", -4.5),
        ("ミ", -5.0),
        ("ョ", -5.0),
        ("ー", -5.0),
        ("ガ", -5.0),
        ("荷", -6.0),
        ("って", -4.0),
        ("と", -4.0),
        ("花", -5.0),
        ("ハ", -5.0),
        ("ナ", -5.0),
        ("が", -4.0),
        ("好き", -5.0),
    ]
    # ByteFallback トークナイザ互換の <0x00>..<0xFF> を語彙へ追加する
    for byte_value in range(256):
        vocab.append((f"<0x{byte_value:02X}>", -15.0))
    backend = Tokenizer(models.Unigram(vocab, unk_id=2, byte_fallback=True))
    hf_tok = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        pad_token="<pad>",
        bos_token="<s>",
        unk_token="<unk>",
    )
    tokenizer = PretrainedTextTokenizer(hf_tok, add_bos=True)
    _, adapter = _build_dummy_model_and_adapter(tmp_path, tokenizer)

    captured_base_tokens: list[list[str]] = []
    captured_lora_tokens: list[list[str]] = []

    def capture_base(input_ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        captured_base_tokens.append(list(hf_tok.convert_ids_to_tokens(input_ids[0].tolist())))
        return adapter.encode_text_state(input_ids, mask, enable_lora=False)

    def capture_lora(input_ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        for row_idx in range(int(input_ids.shape[0])):
            valid_len = int(mask[row_idx].sum().item())
            captured_lora_tokens.append(
                list(hf_tok.convert_ids_to_tokens(input_ids[row_idx, :valid_len].tolist()))
            )
        return adapter.encode_text_state(input_ids, mask, enable_lora=True)

    # 1. 4バイト文字 (𩸽) のレベル2指定と通常の漢字 (花) のレベル1指定が混在する文
    text = "𩸽って花が好き"
    result = adapter.encode_two_pass_spliced(
        text,
        [
            ReadingSpan(
                char_start=0,
                char_end=1,
                reading_moras=("ホ", "ッ", "ケ"),
                hl=(False, True, True),
            ),
            ReadingSpan(
                char_start=3,
                char_end=4,
                reading_moras=("ハ", "ナ"),
                hl=None,
            ),
        ],
        max_length=64,
        pad_to_length=64,
        encode_base_fn=capture_base,
        encode_lora_fn=capture_lora,
        device="cpu",
    )
    assert len(result.applied_spans) == 2
    assert len(captured_base_tokens) == 1
    # パス1にバイトトークンが残らず、読みカナ「ホッケ」へ置換されていること
    assert not any(tok.startswith("<0x") for tok in captured_base_tokens[0])
    assert "ホッ" in captured_base_tokens[0] and "ケ" in captured_base_tokens[0]
    assert "花" in captured_base_tokens[0]
    # パス2のいずれの行にもバイトトークンが混入しないこと
    assert len(captured_lora_tokens) == 2
    assert all(not any(tok.startswith("<0x") for tok in row) for row in captured_lora_tokens)

    # 2. 3バイト文字 (茗) を含む語の読みを補う際、語末と同じ音の「が」を二重に取り込まない
    captured_base_tokens.clear()
    captured_lora_tokens.clear()
    text_myoga = "茗荷が好き"
    result_myoga = adapter.encode_two_pass_spliced(
        text_myoga,
        [
            ReadingSpan(
                char_start=0,
                char_end=2,
                reading_moras=("ミョ", "ー", "ガ"),
                hl=None,
            ),
        ],
        max_length=64,
        pad_to_length=64,
        encode_base_fn=capture_base,
        encode_lora_fn=capture_lora,
        device="cpu",
    )
    assert len(result_myoga.applied_spans) == 1
    assert result_myoga.applied_spans[0].reading_moras == ("ミョ", "ー", "ガ", "ガ")
    assert not any(tok.startswith("<0x") for tok in captured_base_tokens[0])
    assert "好き" in captured_base_tokens[0]
    assert all(not any(tok.startswith("<0x") for tok in row) for row in captured_lora_tokens)


def test_adapter_rejects_metadata_without_alpha(tmp_path: Path) -> None:
    """alpha を記録していないアダプタを拒否すること。"""

    tokenizer = _build_unigram_tokenizer()
    adapter_path = tmp_path / "adapter.safetensors"
    save_file(_build_adapter_tensors(), str(adapter_path))
    with pytest.raises(ValueError, match="missing alpha"):
        V4ScopedTextLoRAController(
            _build_dummy_model(tokenizer),  # type: ignore[arg-type]
            tokenizer,
            adapter_path=adapter_path,
        )


def test_level2_span_absorbs_following_case_particle(tmp_path: Path) -> None:
    """レベル2スパン直後の1文字格助詞を取り込み、東京式接続規則で助詞の高さを補うこと。"""

    vocab = [
        ("<pad>", 0.0),
        ("<s>", 0.0),
        ("<unk>", 0.0),
        (TAG_PREFIX, -1.0),
        (TAG_MIDDLE, -1.0),
        (TAG_SUFFIX, -1.0),
        ("[", -2.0),
        ("]", -2.0),
        ("みずうみ", -6.0),
        ("を", -4.0),
        ("見る", -5.0),
        ("ミ", -5.0),
        ("ズ", -5.0),
        ("ウ", -5.0),
        ("オ", -5.0),
        ("が", -4.0),
        ("ガ", -5.0),
        ("雨", -6.0),
        ("ア", -5.0),
        ("メ", -5.0),
    ]
    backend = Tokenizer(models.Unigram(vocab, unk_id=2))
    hf_tok = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        pad_token="<pad>",
        bos_token="<s>",
        unk_token="<unk>",
    )
    tokenizer = PretrainedTextTokenizer(hf_tok, add_bos=True)
    _, adapter = _build_dummy_model_and_adapter(tmp_path, tokenizer)

    text = "みずうみを見る"
    _, offsets = tokenizer.encode_with_offsets(text)
    moras = ("ミ", "ズ", "ウ", "ミ")

    # 中高 (語末 Low) -> 助詞「を」は Low
    snapped_naka = adapter.snap_spans_to_plain_tokens(
        text, [ReadingSpan(0, 4, moras, (False, True, True, False))], offsets
    )
    assert snapped_naka[0].reading_moras == ("ミ", "ズ", "ウ", "ミ", "オ")
    assert snapped_naka[0].hl == (False, True, True, False, False)

    # 平板 (語末 High, has_final_drop=False) -> 助詞「を」は High
    snapped_heiban = adapter.snap_spans_to_plain_tokens(
        text, [ReadingSpan(0, 4, moras, (False, True, True, True))], offsets
    )
    assert snapped_heiban[0].reading_moras == ("ミ", "ズ", "ウ", "ミ", "オ")
    assert snapped_heiban[0].hl == (False, True, True, True, True)

    # 尾高 (語末 High, has_final_drop=True) -> 助詞「を」は Low
    snapped_odaka = adapter.snap_spans_to_plain_tokens(
        text, [ReadingSpan(0, 4, moras, (False, True, True, True), True)], offsets
    )
    assert snapped_odaka[0].reading_moras == ("ミ", "ズ", "ウ", "ミ", "オ")
    assert snapped_odaka[0].hl == (False, True, True, True, False)

    # 頭高 (ア]メ) + が -> 助詞「が」は Low
    text_ame = "雨が"
    _, offsets_ame = tokenizer.encode_with_offsets(text_ame)
    snapped_atama = adapter.snap_spans_to_plain_tokens(
        text_ame, [ReadingSpan(0, 1, ("ア", "メ"), (True, False))], offsets_ame
    )
    assert snapped_atama[0].reading_moras == ("ア", "メ", "ガ")
    assert snapped_atama[0].hl == (True, False, False)

    # レベル1スパンは格助詞を取り込まない
    snapped_level1 = adapter.snap_spans_to_plain_tokens(text, [ReadingSpan(0, 4, moras)], offsets)
    assert text[snapped_level1[0].char_start : snapped_level1[0].char_end] == "みずうみ"


def test_each_span_is_encoded_in_its_own_pass2_row(tmp_path: Path) -> None:
    """隣接するスパンも1つずつ別のパス2行で展開され、スパン外トークンがパス1と一致すること。"""

    vocab = [
        ("<pad>", 0.0),
        ("<s>", 0.0),
        ("<unk>", 0.0),
        (TAG_PREFIX, -1.0),
        (TAG_MIDDLE, -1.0),
        (TAG_SUFFIX, -1.0),
        ("[", -2.0),
        ("]", -2.0),
        ("総武", -6.0),
        ("快速", -6.0),
        ("線", -5.0),
        ("の", -4.0),
        ("東京", -6.0),
        ("駅", -5.0),
        ("ソ", -5.0),
        ("ウ", -5.0),
        ("ブ", -5.0),
        ("カ", -5.0),
        ("イ", -5.0),
        ("ク", -5.0),
        ("ト", -5.0),
        ("キョ", -5.0),
    ]
    backend = Tokenizer(models.Unigram(vocab, unk_id=2))
    hf_tok = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        pad_token="<pad>",
        bos_token="<s>",
        unk_token="<unk>",
    )
    tokenizer = PretrainedTextTokenizer(hf_tok, add_bos=True)
    _, adapter = _build_dummy_model_and_adapter(tmp_path, tokenizer)

    text = "総武快速線の東京駅"
    spans = [
        ReadingSpan(
            char_start=0, char_end=2, reading_moras=("ソ", "ウ", "ブ"), hl=(True, False, False)
        ),
        ReadingSpan(char_start=2, char_end=4, reading_moras=("カ", "イ", "ソ", "ク"), hl=None),
        ReadingSpan(char_start=6, char_end=8, reading_moras=("ト", "ウ", "キョ", "ウ"), hl=None),
    ]
    result, rows = _capture_pass2_rows(adapter, text, spans, max_length=64)
    assert len(result.applied_spans) == 3
    level2_row = ["<s>", TAG_PREFIX, "ソ", "]", "ウ", "ブ", TAG_SUFFIX, "快速", "線", "の"]
    level1_row = ["<s>", "総武", TAG_PREFIX, "快速", TAG_MIDDLE, "カ", "イ", "ソ", "ク", TAG_SUFFIX]
    distant_row = ["<s>", "総武", "快速", "線", "の", TAG_PREFIX, "東京", TAG_MIDDLE, "ト", "ウ"]
    assert [hf_tok.convert_ids_to_tokens(row) for row in rows] == [
        [*level2_row, "東京", "駅"],
        [*level1_row, "線", "の", "東京", "駅"],
        [*distant_row, "キョ", "ウ", TAG_SUFFIX, "駅"],
    ]

    # スパン外トークン (BOS / 線 / の / 駅) はパス1とビット単位で一致する
    no_span = adapter.encode_two_pass_spliced(text, [], max_length=64, device="cpu")
    assert torch.equal(result.spliced_state[0, 0, :], no_span.plain_state[0, 0, :])
    assert torch.equal(result.spliced_state[0, 8:10, :], no_span.plain_state[0, 3:5, :])
    assert torch.equal(result.spliced_state[0, 14, :], no_span.plain_state[0, 6, :])

    # 隙間なく続く短いレベル1スパン (古い + 図書館) はスナップ時に1つへまとめ、
    # 助詞を取り込んだ「東京の」とは別の行で展開する
    vocab_l1 = [
        ("<pad>", 0.0),
        ("<s>", 0.0),
        ("<unk>", 0.0),
        (TAG_PREFIX, -1.0),
        (TAG_MIDDLE, -1.0),
        (TAG_SUFFIX, -1.0),
        ("東京の", -5.0),
        ("古い", -5.0),
        ("図書館", -5.0),
        ("ト", -4.0),
        ("ウ", -4.0),
        ("キョ", -4.0),
        ("ノ", -4.0),
        ("フ", -4.0),
        ("ル", -4.0),
        ("イ", -4.0),
        ("ショ", -4.0),
        ("カ", -4.0),
        ("ン", -4.0),
    ]
    hf_tok_l1 = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(models.Unigram(vocab_l1, unk_id=2)),
        pad_token="<pad>",
        bos_token="<s>",
        unk_token="<unk>",
    )
    tok_l1 = PretrainedTextTokenizer(hf_tok_l1, add_bos=True)
    l1_dir = tmp_path / "l1"
    l1_dir.mkdir()
    _, adapter_l1 = _build_dummy_model_and_adapter(l1_dir, tok_l1)
    result_l1, rows_l1 = _capture_pass2_rows(
        adapter_l1,
        "東京の古い図書館",
        [
            ReadingSpan(char_start=0, char_end=2, reading_moras=("ト", "ウ", "キョ", "ウ")),
            ReadingSpan(char_start=3, char_end=5, reading_moras=("フ", "ル", "イ")),
            ReadingSpan(char_start=5, char_end=8, reading_moras=("ト", "ショ", "カ", "ン")),
        ],
        max_length=64,
        extra_text_to_moras=lambda piece, _plain, _pos: ["ノ"] if piece == "の" else [],
    )
    assert len(result_l1.applied_spans) == 2
    assert len(rows_l1) == 2


def test_reading_span_rejects_mismatched_hl_length(tmp_path: Path) -> None:
    """ReadingSpan の hl 長が reading_moras 長と一致しない場合はエラーにする。"""

    tok = _build_unigram_tokenizer()
    _, adapter = _build_dummy_model_and_adapter(tmp_path, tok)
    _, offsets = tok.encode_with_offsets("茗荷が好き")
    bad_span = ReadingSpan(
        char_start=0, char_end=2, reading_moras=("ミョ", "ウ", "ガ"), hl=(False,)
    )
    with pytest.raises(ValueError, match="hl length"):
        adapter.snap_spans_to_plain_tokens("茗荷が好き", [bad_span], offsets)


def test_encode_two_pass_spliced_clones_reused_pass1_callback_buffer(tmp_path: Path) -> None:
    """パス1とパス2の外部コールバックが同一バッファを再利用してもパス1出力を壊さない。"""

    tok = _build_unigram_tokenizer()
    _, adapter = _build_dummy_model_and_adapter(tmp_path, tok)
    shared = torch.zeros((1, 32, 8), dtype=torch.float32)

    def base_fn(ids: torch.Tensor, _mask: torch.Tensor) -> torch.Tensor:
        shared[:, : ids.shape[1], :].fill_(1.0)
        return shared[:, : ids.shape[1], :]

    def lora_fn(ids: torch.Tensor, _mask: torch.Tensor) -> torch.Tensor:
        shared[:, : ids.shape[1], :].fill_(9.0)
        return torch.full((ids.shape[0], ids.shape[1], 8), 2.0, dtype=torch.float32)

    span = ReadingSpan(
        char_start=0, char_end=2, reading_moras=("ミョ", "ウ", "ガ"), hl=(False, True, False)
    )
    encoded = adapter.encode_two_pass_spliced(
        "茗荷が好き",
        [span],
        max_length=32,
        device="cpu",
        encode_base_fn=base_fn,
        encode_lora_fn=lora_fn,
    )
    assert torch.all(encoded.plain_state[0, :4, :] == 1.0)
    assert torch.all(encoded.spliced_state[0, 0, :] == 1.0)


def test_v4_conditions_take_the_text_state_override_before_dropout() -> None:
    """v4.1 のモデルは本文の状態の上書きをエンコード済みとして使い、ドロップアウトはマスクだけを落とす。"""

    from tests.support import tiny_v4_model

    model = tiny_v4_model().eval()
    rows = 2
    override = torch.ones((rows, 3, model.cfg.text_dim))
    override_mask = torch.ones((rows, 3), dtype=torch.bool)
    batch = {
        "text_ids": torch.ones((rows, 5), dtype=torch.long),
        "text_mask": torch.ones((rows, 5), dtype=torch.bool),
        "voice_ids": torch.ones((rows, 2), dtype=torch.long),
        "voice_mask": torch.zeros((rows, 2), dtype=torch.bool),
        "ref_latent": torch.zeros((rows, 4, model.cfg.latent_dim)),
        "ref_mask": torch.zeros((rows, 4), dtype=torch.bool),
        "text_state_override": override,
        "text_mask_override": override_mask,
        "text_drop": torch.tensor([False, True]),
    }
    with torch.no_grad():
        conditions = model.encode_conditions(batch, include_prefix=False).drop_rows(batch)
    assert torch.equal(conditions.text, override)
    assert conditions.text_mask[0].all()
    assert not conditions.text_mask[1].any()


# v5 の読み・アクセント制御 LoRA のテストで使うランクとスケール係数
_V5_RANK = 4
_V5_ALPHA = 8.0


def _v5_lora_linears(model: Any) -> list[tuple[str, nn.Linear]]:
    """
    v5 の小型モデルで読み・アクセント制御 LoRA の注入先になる線形層を、アダプターのテンソル名の順に返す。

    Args:
        model (Any): v5 の小型モデル

    Returns:
        list[tuple[str, nn.Linear]]: `(テンソル名の接頭辞, 線形層)` の列
    """

    linears: list[tuple[str, nn.Linear]] = []
    for layer in model.pretrained_text_backbone.backbone.layers:
        for submodule, attr in (("attn", "Wqkv"), ("attn", "Wo"), ("mlp", "Wi"), ("mlp", "Wo")):
            linears.append((f"backbone.{len(linears)}", getattr(getattr(layer, submodule), attr)))
    for index, attr in enumerate(("projector", "residual_up", "residual_down")):
        linears.append((f"projector.{index}", getattr(model.text_encoder, attr)))
    return linears


def _save_v5_adapter(
    path: Path,
    model: Any,
    *,
    seed: int = 0,
    rank: int = _V5_RANK,
    metadata: dict[str, str] | None = None,
    drop_key: str | None = None,
) -> dict[str, torch.Tensor]:
    """
    v5 の小型モデルに対応する乱数の LoRA アダプターを保存する。

    Args:
        path (Path): 保存先
        model (Any): v5 の小型モデル (注入前)
        seed (int): 乱数のシード
        rank (int): 保存する LoRA のランク
        metadata (dict[str, str] | None): 既定のメタデータへ上書きする項目
        drop_key (str | None): 保存から除くテンソル名

    Returns:
        dict[str, torch.Tensor]: 保存したテンソル
    """

    generator = torch.Generator().manual_seed(seed)
    tensors: dict[str, torch.Tensor] = {}
    for prefix, linear in _v5_lora_linears(model):
        tensors[f"{prefix}.lora_a"] = (
            torch.randn(rank, linear.in_features, generator=generator) * 0.3
        )
        tensors[f"{prefix}.lora_b"] = (
            torch.randn(linear.out_features, rank, generator=generator) * 0.3
        )
    if drop_key is not None:
        del tensors[drop_key]
    save_file(
        tensors,
        str(path),
        metadata={"model_generation": "v5-Small", "alpha": str(_V5_ALPHA), **(metadata or {})},
    )
    return tensors


def _merged_reference(model: Any, tensors: dict[str, torch.Tensor]) -> Any:
    """
    LoRA の差分 `alpha / rank * B @ A` を線形層の重みへ足し込んだモデルの複製を作る。

    Args:
        model (Any): 注入前の v5 の小型モデル
        tensors (dict[str, torch.Tensor]): アダプターのテンソル

    Returns:
        Any: 重みを足し込んだ複製
    """

    reference = copy.deepcopy(model)
    with torch.no_grad():
        for prefix, linear in _v5_lora_linears(reference):
            delta = tensors[f"{prefix}.lora_b"] @ tensors[f"{prefix}.lora_a"]
            linear.weight.add_(delta * (_V5_ALPHA / _V5_RANK))
    return reference


def _scoped_lora_names(model: Any) -> list[str]:
    """
    v5 の読み指定用に LoRA を適用した層の名前を返す。

    Args:
        model (Any): 対象のモデル

    Returns:
        list[str]: モジュール名の列
    """

    return [
        name for name, module in model.named_modules() if isinstance(module, V5ScopedTextLoRALinear)
    ]


def test_v5_scoped_lora_is_bit_exact_when_off_and_adds_the_scaled_delta_when_on(
    tmp_path: Path,
) -> None:
    """
    LoRA を無効にしたときは元の出力とビット単位で一致することを検証する。
    有効にしたときは、差分を `alpha / rank` 倍して重みに加えたモデルと比較する。

    Args:
        tmp_path (Path): アダプターの保存先
    """

    from tests.support import tiny_model

    torch.manual_seed(1)
    model = tiny_model().eval()
    ids = torch.randint(1, 30, (2, 7))
    mask = torch.ones(2, 7, dtype=torch.bool)
    mask[1, 5:] = False
    with torch.no_grad():
        before = model.encode_text(ids, mask)
    tensors = _save_v5_adapter(tmp_path / "adapter.safetensors", model)
    reference = _merged_reference(model, tensors)

    controller = V5ScopedTextLoRAController(
        model, tmp_path / "adapter.safetensors", rank=_V5_RANK, alpha=_V5_ALPHA
    )
    assert len(controller.backbone_loras) == 4 * len(model.pretrained_text_backbone.backbone.layers)
    assert len(controller.projector_loras) == 3
    with torch.no_grad():
        off = controller.encode_text_state(ids, mask, enable_lora=False)
        on = controller.encode_text_state(ids, mask, enable_lora=True)
        after = model.encode_text(ids, mask)
        expected = reference.encode_text(ids, mask)
    assert torch.equal(off, before)
    # スコープを抜けると LoRA は元の無効状態へ戻る
    assert torch.equal(after, before)
    assert not torch.equal(on, before)
    torch.testing.assert_close(on, expected, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize(
    ("adapter_options", "controller_options", "message"),
    [
        ({"metadata": {"model_generation": "v4.1-Small"}}, {}, "model_generation"),
        ({}, {"expected_metadata": {"token_split_sha256": "0123"}}, "token_split_sha256"),
        ({"metadata": {"alpha": "16.0"}}, {}, "alpha must be"),
        ({"drop_key": "projector.2.lora_b"}, {}, "weight keys do not match"),
        ({"rank": 2}, {}, "LoRA shape mismatch"),
    ],
)
def test_v5_scoped_lora_rejects_mismatched_adapter_without_touching_the_model(
    tmp_path: Path,
    adapter_options: dict[str, Any],
    controller_options: dict[str, Any],
    message: str,
) -> None:
    """
    メタデータ・スケール・重みの名前・ランクが合わない場合に、元のモデルが変わらないことを検証する。

    Args:
        tmp_path (Path): アダプターの保存先
        adapter_options (dict[str, Any]): `_save_v5_adapter()` へ渡す崩し方
        controller_options (dict[str, Any]): コントローラーへ渡す追加の引数
        message (str): 例外のメッセージに含まれる語
    """

    from tests.support import tiny_model

    model = tiny_model().eval()
    state_before = {key: value.clone() for key, value in model.state_dict().items()}
    _save_v5_adapter(tmp_path / "adapter.safetensors", model, **adapter_options)
    with pytest.raises(ValueError, match=message):
        V5ScopedTextLoRAController(
            model,
            tmp_path / "adapter.safetensors",
            rank=_V5_RANK,
            alpha=_V5_ALPHA,
            **controller_options,
        )
    assert _scoped_lora_names(model) == []
    state_after = model.state_dict()
    assert state_after.keys() == state_before.keys()
    assert all(torch.equal(state_after[key], value) for key, value in state_before.items())


def test_v5_scoped_lora_reinjection_replaces_the_weights_without_wrapping_twice(
    tmp_path: Path,
) -> None:
    """
    アダプターを入れ替えても線形層が二重にラップされないことを検証する。

    Args:
        tmp_path (Path): アダプターの保存先
    """

    from tests.support import tiny_model

    torch.manual_seed(2)
    model = tiny_model().eval()
    fresh = copy.deepcopy(model)
    _save_v5_adapter(tmp_path / "first.safetensors", model, seed=1)
    _save_v5_adapter(tmp_path / "second.safetensors", model, seed=2)
    first = V5ScopedTextLoRAController(
        model, tmp_path / "first.safetensors", rank=_V5_RANK, alpha=_V5_ALPHA
    )
    names = _scoped_lora_names(model)
    second = V5ScopedTextLoRAController(
        model, tmp_path / "second.safetensors", rank=_V5_RANK, alpha=_V5_ALPHA
    )
    assert _scoped_lora_names(model) == names
    assert all(isinstance(module.base, nn.Linear) for module in second.backbone_loras)
    assert [id(module) for module in second.backbone_loras] == [
        id(module) for module in first.backbone_loras
    ]

    only_second = V5ScopedTextLoRAController(
        fresh, tmp_path / "second.safetensors", rank=_V5_RANK, alpha=_V5_ALPHA
    )
    ids = torch.randint(1, 30, (1, 6))
    mask = torch.ones(1, 6, dtype=torch.bool)
    with torch.no_grad():
        assert torch.equal(
            second.encode_text_state(ids, mask, enable_lora=True),
            only_second.encode_text_state(ids, mask, enable_lora=True),
        )


def test_v5_scoped_lora_leaves_captions_and_the_dit_untouched(tmp_path: Path) -> None:
    """
    本文用の LoRA を有効にしても、キャプションと DiT に影響しないことを検証する。

    Args:
        tmp_path (Path): アダプターの保存先
    """

    from tests.support import batch, tiny_model

    torch.manual_seed(3)
    model = tiny_model().eval()
    b = batch()
    with torch.no_grad():
        voice = model.encode_caption("voice", b["voice_ids"], b["voice_mask"])
        style = model.encode_caption("style", b["style_ids"], b["style_mask"])
    _save_v5_adapter(tmp_path / "adapter.safetensors", model)
    controller = V5ScopedTextLoRAController(
        model, tmp_path / "adapter.safetensors", rank=_V5_RANK, alpha=_V5_ALPHA
    )
    names = _scoped_lora_names(model)
    assert len(names) == len(controller.backbone_loras) + len(controller.projector_loras)
    assert all(name.startswith(("pretrained_text_backbone.", "text_encoder.")) for name in names)
    with torch.no_grad(), controller.text_lora_scope(True):
        assert torch.equal(model.encode_caption("voice", b["voice_ids"], b["voice_mask"]), voice)
        assert torch.equal(model.encode_caption("style", b["style_ids"], b["style_mask"]), style)


@dataclass(frozen=True)
class _Span:
    """2パス目で置き換える原文のトークン範囲 (テスト用の計画)。"""

    tok_start: int
    tok_end: int


@dataclass(frozen=True)
class _SpanSequence:
    """1スパン分の2パス目の入力列 (テスト用の計画)。"""

    span: _Span
    tagged_ids: tuple[int, ...]
    dit_visible: tuple[bool, ...]
    is_outer: tuple[bool, ...]


@dataclass(frozen=True)
class _Plan:
    """2パス結合符号化の計画 (テスト用)。"""

    plain_ids: tuple[int, ...]
    pad_id: int
    span_sequences: tuple[_SpanSequence, ...]


def _span_sequence(
    plain_ids: tuple[int, ...], start: int, end: int, moras: tuple[int, ...]
) -> _SpanSequence:
    """
    原文の [start, end) をタグで囲んだ読みのトークンへ置き換えた2パス目の入力列を作る。

    Args:
        plain_ids (tuple[int, ...]): 原文のトークン ID 列
        start (int): 置き換える開始位置
        end (int): 置き換える終了位置 (この位置は含まない)
        moras (tuple[int, ...]): 読みのモーラのトークン ID 列

    Returns:
        _SpanSequence: 入力列と位置ごとのフラグ
    """

    inner = (31, *moras, 32)
    tagged = (*plain_ids[:start], *inner, *plain_ids[end:])
    outer = (True,) * start + (False,) * len(inner) + (True,) * (len(plain_ids) - end)
    visible = tuple(
        flag or (start <= index < start + len(inner) and tagged[index] not in (31, 32))
        for index, flag in enumerate(outer)
    )
    return _SpanSequence(_Span(start, end), tagged, visible, outer)


def test_v5_two_pass_text_splices_the_lora_states_of_each_span(tmp_path: Path) -> None:
    """
    読みを指定した範囲だけが2パス目のモーラの状態に置き換わることを検証する。
    範囲外のトークンは1パス目の状態と比較する。

    Args:
        tmp_path (Path): アダプターの保存先
    """

    from tests.support import tiny_model

    torch.manual_seed(4)
    model = tiny_model().eval()
    _save_v5_adapter(tmp_path / "adapter.safetensors", model)
    controller = V5ScopedTextLoRAController(
        model, tmp_path / "adapter.safetensors", rank=_V5_RANK, alpha=_V5_ALPHA
    )
    plain_ids = (1, 5, 6, 7, 8, 9, 10)
    plan = _Plan(
        plain_ids=plain_ids,
        pad_id=0,
        span_sequences=(
            _span_sequence(plain_ids, 2, 4, (12, 13)),
            _span_sequence(plain_ids, 5, 6, (15, 16, 17)),
        ),
    )
    encoded = encode_v5_two_pass_text(controller, plan)

    def encode(ids: tuple[int, ...], enable_lora: bool) -> torch.Tensor:
        """
        1行だけを指定の LoRA の有効状態で符号化する。

        Args:
            ids (tuple[int, ...]): トークン ID 列
            enable_lora (bool): True なら LoRA ON

        Returns:
            torch.Tensor: 本文の状態 (1, S, D)
        """

        tensor = torch.tensor([ids])
        with torch.no_grad():
            return controller.encode_text_state(
                tensor, torch.ones_like(tensor, dtype=torch.bool), enable_lora=enable_lora
            )

    plain = encode(plain_ids, False)
    first = encode(plan.span_sequences[0].tagged_ids, True)
    second = encode(plan.span_sequences[1].tagged_ids, True)
    expected = torch.cat(
        (plain[:, :2], first[:, 3:5], plain[:, 4:5], second[:, 6:9], plain[:, 6:]), dim=1
    )
    assert torch.equal(encoded.plain_state, plain)
    assert torch.equal(encoded.plain_ids, torch.tensor([plain_ids]))
    assert encoded.spliced_state.shape == (1, 9, plain.shape[-1])
    assert bool(encoded.spliced_mask.all())
    torch.testing.assert_close(encoded.spliced_state, expected)
    # スパン外の位置は 1パス目の状態をそのまま使う
    assert torch.equal(encoded.spliced_state[:, :2], plain[:, :2])
    assert torch.equal(encoded.spliced_state[:, -1:], plain[:, -1:])

    without_lora = encode_v5_two_pass_text(controller, plan, enable_lora=False)
    assert torch.equal(without_lora.spliced_state, plain)
    assert torch.equal(without_lora.spliced_mask, without_lora.plain_mask)


def test_v5_two_pass_text_rejects_inconsistent_plans(tmp_path: Path) -> None:
    """
    指定範囲の重複、読みの欠落、トークン数とフラグ数の不一致を検出できることを検証する。

    Args:
        tmp_path (Path): アダプターの保存先
    """

    from tests.support import tiny_model

    model = tiny_model().eval()
    _save_v5_adapter(tmp_path / "adapter.safetensors", model)
    controller = V5ScopedTextLoRAController(
        model, tmp_path / "adapter.safetensors", rank=_V5_RANK, alpha=_V5_ALPHA
    )
    plain_ids = (1, 5, 6, 7, 8, 9)
    overlapping = _Plan(
        plain_ids,
        0,
        (_span_sequence(plain_ids, 2, 4, (12,)), _span_sequence(plain_ids, 3, 5, (13,))),
    )
    with pytest.raises(ValueError, match="non-overlapping"):
        encode_v5_two_pass_text(controller, overlapping)
    hidden = _span_sequence(plain_ids, 2, 4, (12,))
    hidden = _SpanSequence(hidden.span, hidden.tagged_ids, hidden.is_outer, hidden.is_outer)
    with pytest.raises(ValueError, match="no visible inner token"):
        encode_v5_two_pass_text(controller, _Plan(plain_ids, 0, (hidden,)))
    short = _span_sequence(plain_ids, 2, 4, (12,))
    short = _SpanSequence(short.span, short.tagged_ids, short.dit_visible[:-1], short.is_outer)
    with pytest.raises(ValueError):
        encode_v5_two_pass_text(controller, _Plan(plain_ids, 0, (short,)))


def test_v5_scoped_lora_rejects_v4_model_and_keeps_fp32_delta_under_autocast(
    tmp_path: Path,
) -> None:
    """
    v4 系への誤装着を拒否することを検証する。
    BF16 の自動混合精度を使う場合も、LoRA の差分は FP32 の計算結果と比較する。

    Args:
        tmp_path (Path): アダプターの保存先
    """

    from tests.support import tiny_v4_model

    v4_model = tiny_v4_model().eval()
    _save_v5_adapter(tmp_path / "adapter.safetensors", v4_model)
    with pytest.raises(ValueError, match="separate caption backbone"):
        V5ScopedTextLoRAController(
            v4_model, tmp_path / "adapter.safetensors", rank=_V5_RANK, alpha=_V5_ALPHA
        )

    torch.manual_seed(11)
    base = torch.nn.Linear(16, 16)
    wrapped = V5ScopedTextLoRALinear(base, rank=4, alpha=8.0)
    wrapped.lora_a.data.normal_(std=0.5)
    wrapped.lora_b.data.normal_(std=0.5)
    wrapped.enabled = True
    x = torch.randn(4, 16, dtype=torch.bfloat16)
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        actual = wrapped(x)
        base_out = base(x)
    expected_delta = ((x.float() @ wrapped.lora_a.t()) @ wrapped.lora_b.t()) * wrapped.scale
    expected = base_out + expected_delta.to(dtype=base_out.dtype)
    assert torch.equal(actual, expected)
