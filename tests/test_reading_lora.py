"""
低頻度長トークン分割と読み・アクセント制御 LoRA の2パス結合エンコードを検証する。
"""

from __future__ import annotations

import hashlib
import inspect
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any, NoReturn, cast

import pytest
import torch
import torch.nn as nn
from safetensors.torch import save_file
from tokenizers import Tokenizer, models
from transformers import PreTrainedTokenizerFast

from irodori_tts.inference_runtime import InferenceRuntime, SamplingRequest
from irodori_tts.limits import InputLimitExceededError
from irodori_tts.reading_lora import (
    TAG_MIDDLE,
    TAG_PREFIX,
    TAG_SUFFIX,
    InferenceLoRALinear,
    ReadingAccentLoRAAdapter,
    ReadingSpan,
    TwoPassEncodedText,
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


def _build_dummy_model_and_adapter(
    tmp_path: Path,
    tokenizer: PretrainedTextTokenizer,
    *,
    metadata: dict[str, str] | None = None,
) -> tuple[SimpleNamespace, ReadingAccentLoRAAdapter]:
    """
    テスト用の最小モデルと LoRA アダプタファイルを組み立てて装着する。

    Args:
        tmp_path (Path): 一時ファイル出力先ディレクトリ
        tokenizer (PretrainedTextTokenizer): テスト用トークナイザ
        metadata (dict[str, str] | None): アダプタへ保存するメタデータ

    Returns:
        tuple[SimpleNamespace, ReadingAccentLoRAAdapter]: `(model, adapter)`
    """

    torch.manual_seed(42)
    hidden = 8
    out_dim = 6
    rank = 2
    backbone = _DummyTextBackbone(tokenizer.vocab_size, hidden=hidden)
    text_encoder = _DummyTextEncoder(hidden=hidden, out_dim=out_dim)
    model = SimpleNamespace(
        pretrained_text_backbone=backbone,
        text_encoder=text_encoder,
        text_norm=nn.Identity(),
    )
    tensors: dict[str, torch.Tensor] = {}
    for index in range(4):
        tensors[f"backbone.{index}.lora_a"] = torch.randn(rank, hidden) * 0.25
        tensors[f"backbone.{index}.lora_b"] = torch.randn(hidden, rank) * 0.25
    tensors["projector.0.lora_a"] = torch.randn(rank, hidden) * 0.25
    tensors["projector.0.lora_b"] = torch.randn(out_dim, rank) * 0.25
    tensors["projector.1.lora_a"] = torch.randn(rank, hidden) * 0.25
    tensors["projector.1.lora_b"] = torch.randn(hidden, rank) * 0.25
    tensors["projector.2.lora_a"] = torch.randn(rank, hidden) * 0.25
    tensors["projector.2.lora_b"] = torch.randn(out_dim, rank) * 0.25

    adapter_path = tmp_path / "adapter.safetensors"
    save_file(tensors, str(adapter_path), metadata=metadata)
    adapter = ReadingAccentLoRAAdapter(
        model,  # type: ignore[arg-type]
        tokenizer,
        adapter_path=adapter_path,
        alpha=4.0,
    )
    return model, adapter


@pytest.mark.parametrize("text", ["「雨と雪」", "  「雨と雪」  ", "\t【雨と雪】", "[n]　雨と雪"])
def test_synthesize_maps_reading_to_the_original_character(
    text: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tokenizer = _build_unigram_tokenizer()
    model, adapter = _build_dummy_model_and_adapter(tmp_path, tokenizer)
    runtime = cast(Any, InferenceRuntime.__new__(InferenceRuntime))
    runtime.key = SimpleNamespace(
        model_device="cpu", model_precision="fp32", codec_device="cpu", codec_precision="fp32"
    )
    runtime.model_cfg = SimpleNamespace(
        use_caption_condition=False, use_speaker_condition_resolved=False
    )
    runtime.model = model
    runtime.model_device = runtime.codec_device = torch.device("cpu")
    runtime.watermarker = None
    runtime.tokenizer = tokenizer
    runtime.default_text_max_len = runtime.default_caption_max_len = 32
    runtime._infer_lock = threading.Lock()
    runtime._text_base_encoder_fn = runtime._text_lora_encoder_fn = None
    runtime.reading_lora = adapter
    original_encode = adapter.encode_two_pass_spliced
    captured: list[tuple[str, TwoPassEncodedText]] = []

    def capture_encoding(
        plain_text: str, spans: tuple[ReadingSpan, ...], **kwargs: Any
    ) -> TwoPassEncodedText:
        """
        実トークナイザで読みを適用した状態を記録し、音声生成前に停止する。

        Args:
            plain_text (str): ランタイムが正規化した本文
            spans (tuple[ReadingSpan, ...]): 正規化後の読み指定
            **kwargs (Any): LoRA へ渡す符号化条件

        Raises:
            RuntimeError: テキスト符号化の結果を記録した場合
        """

        captured.append((plain_text, original_encode(plain_text, spans, **kwargs)))
        raise RuntimeError("text encoding recorded")

    monkeypatch.setattr(adapter, "encode_two_pass_spliced", capture_encoding)
    start = text.index("雨")
    with pytest.raises(RuntimeError, match="text encoding recorded"):
        runtime.synthesize(
            SamplingRequest(
                text=text, no_ref=True, reading_spans=(ReadingSpan(start, start + 1, ("ア", "メ")),)
            )
        )

    [(normalized, encoded)] = captured
    [span] = encoded.applied_spans
    assert normalized[span.char_start : span.char_end] == "雨"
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
def test_char_span_normalization_matches_inference_runtime(
    text: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tokenizer = _build_unigram_tokenizer()
    model, adapter = _build_dummy_model_and_adapter(tmp_path, tokenizer)
    runtime = cast(Any, InferenceRuntime.__new__(InferenceRuntime))
    runtime.key = SimpleNamespace(
        model_device="cpu", model_precision="fp32", codec_device="cpu", codec_precision="fp32"
    )
    runtime.model_cfg = SimpleNamespace(
        use_caption_condition=False, use_speaker_condition_resolved=False
    )
    runtime.model = model
    runtime.model_device = runtime.codec_device = torch.device("cpu")
    runtime.watermarker = None
    runtime.tokenizer = tokenizer
    runtime.default_text_max_len = runtime.default_caption_max_len = 32
    runtime._infer_lock = threading.Lock()
    runtime._text_base_encoder_fn = runtime._text_lora_encoder_fn = None
    runtime.reading_lora = adapter
    captured: list[tuple[str, tuple[ReadingSpan, ...]]] = []

    def capture_inputs(plain_text: str, spans: tuple[ReadingSpan, ...], **_kwargs: Any) -> NoReturn:
        """
        ランタイムが LoRA へ渡す正規化後の本文と読み指定を記録し、音声生成前に停止する。

        Args:
            plain_text (str): ランタイムが正規化した本文
            spans (tuple[ReadingSpan, ...]): 正規化後の位置へ移した読み指定
            **_kwargs (Any): LoRA へ渡す符号化条件

        Raises:
            RuntimeError: 入力を記録した場合
        """

        captured.append((plain_text, tuple(spans)))
        raise RuntimeError("text encoding recorded")

    monkeypatch.setattr(adapter, "encode_two_pass_spliced", capture_inputs)
    start = text.index("雨")
    with pytest.raises(RuntimeError, match="text encoding recorded"):
        runtime.synthesize(
            SamplingRequest(
                text=text, no_ref=True, reading_spans=(ReadingSpan(start, start + 1, ("ア", "メ")),)
            )
        )

    # 学習データの整形に使う関数が、推論時と同じ本文と文字範囲を返すことを確認する
    [(runtime_text, runtime_spans)] = captured
    normalized_text, mapped_spans = normalize_text_with_char_spans(text, [(start, start + 1)])
    assert normalized_text == runtime_text
    assert mapped_spans == [(span.char_start, span.char_end) for span in runtime_spans]
    assert normalized_text[runtime_spans[0].char_start : runtime_spans[0].char_end] == "雨"


def test_char_span_normalization_drops_removed_span_and_rejects_outside_span() -> None:
    normalized_text, mapped_spans = normalize_text_with_char_spans("雨▼と雪", [(1, 2), (2, 4)])
    assert normalized_text == "雨と雪"
    assert mapped_spans == [None, (1, 3)]
    with pytest.raises(ValueError, match="outside the original text"):
        normalize_text_with_char_spans("雨と雪", [(2, 4)])


@pytest.mark.parametrize("fingerprint_length", [None, 16, 64])
def test_adapter_accepts_matching_or_legacy_split_fingerprint(
    tmp_path: Path,
    fingerprint_length: int | None,
) -> None:
    tokenizer = _build_unigram_tokenizer()
    fingerprint = hashlib.sha256(Path(inspect.getfile(RareTokenSplitter)).read_bytes()).hexdigest()
    if fingerprint_length is None:
        _, adapter = _build_dummy_model_and_adapter(tmp_path, tokenizer)
        assert adapter.token_split_sha256 is None
    else:
        tokenizer.enable_rare_token_split(default_enabled=False)
        recorded = fingerprint[:fingerprint_length]
        _, adapter = _build_dummy_model_and_adapter(
            tmp_path, tokenizer, metadata={"token_split_sha256": recorded}
        )
        assert adapter.token_split_sha256 == recorded


def test_adapter_rejects_missing_or_mismatched_splitter(tmp_path: Path) -> None:
    tokenizer = _build_unigram_tokenizer()
    metadata = {"token_split_sha256": "0" * 16}
    with pytest.raises(ValueError, match="requires a rare token splitter"):
        _build_dummy_model_and_adapter(tmp_path, tokenizer, metadata=metadata)
    tokenizer.enable_rare_token_split()
    with pytest.raises(ValueError, match="token_split_sha256 mismatch"):
        _build_dummy_model_and_adapter(tmp_path, tokenizer, metadata=metadata)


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
    tagged = adapter._build_single_span_sequence(plain_ids, snapped[0], max_length=256)
    assert tagged is not None
    length = len(tagged[0])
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

    # 各パス2行に収まっても、読みを全て差し込んだ出力が上限を超える場合を検査する
    long_reading = ("ア", "メ") * 6
    text = "東京大学です東京大学"
    spans = [ReadingSpan(0, 4, long_reading), ReadingSpan(6, 10, long_reading)]
    plain_ids, offsets = tokenizer.encode_with_offsets(text)
    snapped = adapter.snap_spans_to_plain_tokens(text, spans, offsets)
    rows = [
        adapter._build_single_span_sequence(plain_ids, span, max_length=256) for span in snapped
    ]
    assert len(rows) == 2 and all(row is not None for row in rows)
    row_limit = max(len(row[0]) for row in rows if row is not None)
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

    tokenizer = _build_unigram_tokenizer()
    tokenizer.enable_rare_token_split()
    model, adapter = _build_dummy_model_and_adapter(tmp_path, tokenizer)

    assert adapter.num_wrapped_layers == 7
    assert isinstance(model.text_encoder.projector, InferenceLoRALinear)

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
    tokenizer.enable_rare_token_split(default_enabled=False)
    # 起動時既定 OFF でも要求単位の use_rare_token_split=True で分割が有効になる
    assert len(tokenizer.encode("小規模事業者")) == 2
    assert len(tokenizer.encode("小規模事業者", use_rare_token_split=True)) == 3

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
    plain_ids, offsets_hana = tokenizer.encode_with_offsets(text_hana)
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
    odaka_seq = adapter._build_single_span_sequence(plain_ids, odaka_snapped[0], max_length=64)
    heiban_seq = adapter._build_single_span_sequence(plain_ids, heiban_snapped[0], max_length=64)
    assert odaka_seq is not None and heiban_seq is not None
    assert odaka_seq[0] != heiban_seq[0]
    assert format_accent_moras(("ハ", "ナ"), (False, True), has_final_drop=True) == "ハ[ナ]"
    assert format_accent_moras(("ハ", "ナ"), (False, True), has_final_drop=False) == "ハ[ナ"


def test_attn_only_multilayer_lora_and_validation_atomicity(tmp_path: Path) -> None:
    """アテンション層のみの複数層 LoRA が正常装着でき、形状不一致では元モデルが変更されないこと。"""

    tokenizer = _build_unigram_tokenizer()
    hidden = 8
    out_dim = 6
    rank = 2
    backbone = _DummyTextBackbone(tokenizer.vocab_size, hidden=hidden)
    backbone.layers = nn.ModuleList([_DummyLayer(hidden), _DummyLayer(hidden)])
    text_encoder = _DummyTextEncoder(hidden=hidden, out_dim=out_dim)
    model = SimpleNamespace(
        pretrained_text_backbone=backbone,
        text_encoder=text_encoder,
        text_norm=nn.Identity(),
    )

    # 2層 × Attn 2層 = 4キーのみの LoRA が正常に装着できること
    tensors: dict[str, torch.Tensor] = {}
    for index in range(4):
        tensors[f"backbone.{index}.lora_a"] = torch.randn(rank, hidden) * 0.1
        tensors[f"backbone.{index}.lora_b"] = torch.randn(hidden, rank) * 0.1
    attn_only_path = tmp_path / "attn_only.safetensors"
    save_file(tensors, str(attn_only_path))
    adapter = ReadingAccentLoRAAdapter(model, tokenizer, adapter_path=attn_only_path)  # type: ignore[arg-type]
    assert adapter.num_wrapped_layers == 4
    assert isinstance(backbone.layers[0].attn.Wqkv, InferenceLoRALinear)
    assert not isinstance(backbone.layers[0].mlp.Wi, InferenceLoRALinear)

    # 形状不一致のアダプタでは例外を送出し、既存レイヤーを書き換えないこと
    backbone2 = _DummyTextBackbone(tokenizer.vocab_size, hidden=hidden)
    backbone2.layers = nn.ModuleList([_DummyLayer(hidden), _DummyLayer(hidden)])
    model2 = SimpleNamespace(
        pretrained_text_backbone=backbone2,
        text_encoder=_DummyTextEncoder(hidden=hidden, out_dim=out_dim),
        text_norm=nn.Identity(),
    )
    bad_tensors = dict(tensors)
    bad_tensors["backbone.3.lora_a"] = torch.randn(rank, hidden + 1)
    bad_path = tmp_path / "bad.safetensors"
    save_file(bad_tensors, str(bad_path))
    try:
        ReadingAccentLoRAAdapter(model2, tokenizer, adapter_path=bad_path)  # type: ignore[arg-type]
        raise AssertionError("Expected ValueError for shape mismatch")
    except ValueError:
        pass
    assert not isinstance(backbone2.layers[0].attn.Wqkv, InferenceLoRALinear)


def test_adjacent_spans_without_plain_gap_merge_into_single_cluster(tmp_path: Path) -> None:
    """間に原文トークンを挟まない隣接2スパンが1クラスタへ統合され前側脱落を防ぐこと。"""

    tokenizer = _build_unigram_tokenizer()
    _, adapter = _build_dummy_model_and_adapter(tmp_path, tokenizer)

    text = "小規模事業者"
    _, offsets = tokenizer.encode_with_offsets(text, use_rare_token_split=False)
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
    """合体後モーラ数が上限を超える隣接レベル1スパン群が1タグへ癒着せず分離されること。"""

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
    # 独立したレベル1スパン同士は長い連鎖を防ぐため別々のパス2クラスタへ分離される
    assert len(adapter._group_contiguous_span_clusters(snapped_addr)) == 3

    # 2. 左側のトークン境界はみ出し補完 (`札幌市` 5モーラ) を含めて上限を超える場合も合体しない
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

    # 原文トークン境界が隣接していても (`今日も`=[0,3), `1日`=[3,5))、助詞ギャップや異レベル (L1 + L2) は独立クラスタを保つ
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
        return adapter._encode_eager(input_ids, mask, enable_lora=False)

    def capture_lora(input_ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        for row_idx in range(int(input_ids.shape[0])):
            valid_len = int(mask[row_idx].sum().item())
            captured_lora_tokens.append(
                list(hf_tok.convert_ids_to_tokens(input_ids[row_idx, :valid_len].tolist()))
            )
        return adapter._encode_eager(input_ids, mask, enable_lora=True)

    # 1. 4バイト文字 (𩸽) の L2 と通常漢字 (花) の L1 が同居する文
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

    # 2. 3バイト文字 (茗) を含む L1 + 語末同音「が」の自動スナップが二重取り込みしないこと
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


def test_metadata_defaults_and_l2_case_particle_snap(tmp_path: Path) -> None:
    """メタデータ未記載時は後方互換の既定値となり、snap_l2_case_particle=True で全アクセント型の直後格助詞を取り込むこと。"""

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

    # 1. メタデータなし (既存アダプタ互換) は両フラグ False でロードされる
    legacy_dir = tmp_path / "legacy"
    legacy_dir.mkdir(parents=True, exist_ok=True)
    _, legacy_adapter = _build_dummy_model_and_adapter(legacy_dir, tokenizer)
    assert legacy_adapter.schema_version is None
    assert legacy_adapter.coencode_contiguous_spans is False
    assert legacy_adapter.snap_l2_case_particle is False

    text = "みずうみを見る"
    _, offsets = tokenizer.encode_with_offsets(text)
    span_nakadaka = ReadingSpan(
        char_start=0,
        char_end=4,
        reading_moras=("ミ", "ズ", "ウ", "ミ"),
        hl=(False, True, True, False),
        has_final_drop=False,
    )
    span_heiban = ReadingSpan(
        char_start=0,
        char_end=4,
        reading_moras=("ミ", "ズ", "ウ", "ミ"),
        hl=(False, True, True, True),
        has_final_drop=False,
    )
    span_odaka = ReadingSpan(
        char_start=0,
        char_end=4,
        reading_moras=("ミ", "ズ", "ウ", "ミ"),
        hl=(False, True, True, True),
        has_final_drop=True,
    )

    # 後方互換モードでは平板・中高は直後格助詞「を」を取り込まない
    legacy_heiban = legacy_adapter.snap_spans_to_plain_tokens(text, [span_heiban], offsets)
    assert len(legacy_heiban) == 1
    assert text[legacy_heiban[0].char_start : legacy_heiban[0].char_end] == "みずうみ"

    # 2. メタデータ付きアダプタは schema_version / alpha / 両フラグを自動で有効化する
    meta_dir = tmp_path / "meta_v4"
    meta_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(7)
    hidden = 8
    out_dim = 6
    rank = 2
    backbone = _DummyTextBackbone(tokenizer.vocab_size, hidden=hidden)
    text_encoder = _DummyTextEncoder(hidden=hidden, out_dim=out_dim)
    model = SimpleNamespace(
        pretrained_text_backbone=backbone,
        text_encoder=text_encoder,
        text_norm=nn.Identity(),
    )
    tensors: dict[str, torch.Tensor] = {}
    for index in range(4):
        tensors[f"backbone.{index}.lora_a"] = torch.randn(rank, hidden) * 0.2
        tensors[f"backbone.{index}.lora_b"] = torch.randn(hidden, rank) * 0.2
    for index, out_f in ((0, out_dim), (1, hidden), (2, out_dim)):
        tensors[f"projector.{index}.lora_a"] = torch.randn(rank, hidden) * 0.2
        tensors[f"projector.{index}.lora_b"] = torch.randn(out_f, rank) * 0.2
    meta_path = meta_dir / "adapter.safetensors"
    save_file(
        tensors,
        str(meta_path),
        metadata={
            "schema_version": "4",
            "alpha": "16.0",
            "coencode_contiguous_spans": "true",
            "snap_l2_case_particle": "true",
        },
    )
    v4_adapter = ReadingAccentLoRAAdapter(model, tokenizer, adapter_path=meta_path)  # type: ignore[arg-type]
    assert v4_adapter.schema_version == "4"
    assert v4_adapter.alpha == 16.0
    assert v4_adapter.coencode_contiguous_spans is True
    assert v4_adapter.snap_l2_case_particle is True

    # 中高 (語末 Low) -> 助詞「を」は Low
    snapped_naka = v4_adapter.snap_spans_to_plain_tokens(text, [span_nakadaka], offsets)
    assert snapped_naka[0].reading_moras == ("ミ", "ズ", "ウ", "ミ", "オ")
    assert snapped_naka[0].hl == (False, True, True, False, False)

    # 平板 (語末 High, has_final_drop=False) -> 助詞「を」は High
    snapped_heib = v4_adapter.snap_spans_to_plain_tokens(text, [span_heiban], offsets)
    assert snapped_heib[0].reading_moras == ("ミ", "ズ", "ウ", "ミ", "オ")
    assert snapped_heib[0].hl == (False, True, True, True, True)

    # 尾高 (語末 High, has_final_drop=True) -> 助詞「を」は Low
    snapped_odaka = v4_adapter.snap_spans_to_plain_tokens(text, [span_odaka], offsets)
    assert snapped_odaka[0].reading_moras == ("ミ", "ズ", "ウ", "ミ", "オ")
    assert snapped_odaka[0].hl == (False, True, True, True, False)

    # 頭高 (ア]メ) + が -> 助詞「が」は Low
    text_ame = "雨が"
    _, offsets_ame = tokenizer.encode_with_offsets(text_ame)
    snapped_atama = v4_adapter.snap_spans_to_plain_tokens(
        text_ame,
        [ReadingSpan(char_start=0, char_end=1, reading_moras=("ア", "メ"), hl=(True, False))],
        offsets_ame,
    )
    assert snapped_atama[0].reading_moras == ("ア", "メ", "ガ")
    assert snapped_atama[0].hl == (True, False, False)


def test_coencode_contiguous_spans_and_max_length_split_guard(tmp_path: Path) -> None:
    """隙間ゼロ隣接スパン組のみ同一パス2行へ共符号化され、離れたスパン独立・外側完全一致・長さ分割ガードが機能すること。"""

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

    captured_off: list[list[str]] = []
    captured_on: list[list[str]] = []

    def capture_lora(target: list[list[str]]) -> Any:
        def _fn(input_ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
            for row_idx in range(int(input_ids.shape[0])):
                valid_len = int(mask[row_idx].sum().item())
                target.append(
                    list(hf_tok.convert_ids_to_tokens(input_ids[row_idx, :valid_len].tolist()))
                )
            return adapter._encode_eager(input_ids, mask, enable_lora=True)

        return _fn

    # 1. 共符号化 OFF (後方互換): 3スパンすべて独立してパス2は 3 行
    res_off = adapter.encode_two_pass_spliced(
        text,
        spans,
        max_length=64,
        coencode_contiguous_spans=False,
        encode_lora_fn=capture_lora(captured_off),
        device="cpu",
    )
    assert len(captured_off) == 3
    assert len(res_off.applied_spans) == 3

    # 2. 共符号化 ON: 隙間ゼロ隣接 (総武 L2 + 快速 L1) が 1 行へ統合され、離れた (東京 L1) は独立行で計 2 行
    res_on = adapter.encode_two_pass_spliced(
        text,
        spans,
        max_length=64,
        coencode_contiguous_spans=True,
        encode_lora_fn=capture_lora(captured_on),
        device="cpu",
    )
    assert len(captured_on) == 2
    assert len(res_on.applied_spans) == 3
    # 1行目に L2 タグと L1 タグ (元漢字「快速」併記) が直列配置されていること
    assert captured_on[0] == [
        "<s>",
        TAG_PREFIX,
        "ソ",
        "]",
        "ウ",
        "ブ",
        TAG_SUFFIX,
        TAG_PREFIX,
        "快速",
        TAG_MIDDLE,
        "カ",
        "イ",
        "ソ",
        "ク",
        TAG_SUFFIX,
        "線",
        "の",
        "東京",
        "駅",
    ]
    # 2行目は離れたスパン「東京」だけが独立展開されていること
    assert captured_on[1] == [
        "<s>",
        "総武",
        "快速",
        "線",
        "の",
        TAG_PREFIX,
        "東京",
        TAG_MIDDLE,
        "ト",
        "ウ",
        "キョ",
        "ウ",
        TAG_SUFFIX,
        "駅",
    ]
    # スパン外トークン (BOS / 線 / の / 駅) はパス1と完全ビット一致すること
    no_span = adapter.encode_two_pass_spliced(text, [], max_length=64, device="cpu")
    assert torch.equal(res_on.spliced_state[0, 0, :], no_span.plain_state[0, 0, :])
    assert torch.equal(res_on.spliced_state[0, 8:10, :], no_span.plain_state[0, 3:5, :])
    assert torch.equal(res_on.spliced_state[0, 14, :], no_span.plain_state[0, 6, :])

    # 3. max_length 超過時はクラスタを自動分割して各スパンを落とさず処理できること
    # 2スパン直列は 19 トークン、単一展開はそれぞれ 12 / 14 トークンなので max_length=16 で分割ガードが発動する
    captured_split: list[list[str]] = []
    res_split = adapter.encode_two_pass_spliced(
        text,
        spans[:2],
        max_length=16,
        coencode_contiguous_spans=True,
        encode_lora_fn=capture_lora(captured_split),
        device="cpu",
    )
    assert len(captured_split) == 2
    assert len(res_split.applied_spans) == 2
    assert len(res_split.skipped_spans) == 0

    # 4. 助詞スナップ経由でトークン隣接した別文節 L1 同士は、共符号化 ON でも長い連鎖へ束ねず独立行を維持すること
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
    backend_l1 = Tokenizer(models.Unigram(vocab_l1, unk_id=2))
    hf_tok_l1 = PreTrainedTokenizerFast(
        tokenizer_object=backend_l1,
        pad_token="<pad>",
        bos_token="<s>",
        unk_token="<unk>",
    )
    tok_l1 = PretrainedTextTokenizer(hf_tok_l1, add_bos=True)
    l1_sep_dir = tmp_path / "l1_sep"
    l1_sep_dir.mkdir(parents=True, exist_ok=True)
    _, adapter_l1 = _build_dummy_model_and_adapter(l1_sep_dir, tok_l1)

    text_l1 = "東京の古い図書館"
    spans_l1 = [
        ReadingSpan(char_start=0, char_end=2, reading_moras=("ト", "ウ", "キョ", "ウ"), hl=None),
        ReadingSpan(char_start=3, char_end=5, reading_moras=("フ", "ル", "イ"), hl=None),
        ReadingSpan(char_start=5, char_end=8, reading_moras=("ト", "ショ", "カ", "ン"), hl=None),
    ]
    captured_l1: list[list[str]] = []

    def capture_l1(input_ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        for row_idx in range(int(input_ids.shape[0])):
            valid_len = int(mask[row_idx].sum().item())
            captured_l1.append(
                list(hf_tok_l1.convert_ids_to_tokens(input_ids[row_idx, :valid_len].tolist()))
            )
        return adapter_l1._encode_eager(input_ids, mask, enable_lora=True)

    res_l1 = adapter_l1.encode_two_pass_spliced(
        text_l1,
        spans_l1,
        max_length=64,
        coencode_contiguous_spans=True,
        extra_text_to_moras=lambda piece, _plain, _pos: ["ノ"] if piece == "の" else [],
        encode_lora_fn=capture_l1,
        device="cpu",
    )
    # 「古い」と「図書館」(合計7モーラ) は元文字上で隙間ゼロの短い L1+L1 のためスナップ時に 1 スパンへ統合され、
    # 「東京の」(助詞スナップ後) と「古い図書館」は別文節 L1 同士のため 2 行へ独立分離されること
    assert len(res_l1.applied_spans) == 2
    assert len(captured_l1) == 2
