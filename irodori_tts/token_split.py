"""Avoid rare multi-character tokens of the v4 Small text tokenizer at inference.

Ported from Aratako/Irodori-TTS (commit 82c9980):
https://github.com/Aratako/Irodori-TTS/commit/82c9980

Copyright (c) 2025-2026 Aratako and Irodori-TTS contributors (Rose3a).
Licensed under the MIT License:
Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:
The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

The modernbert-ja Unigram vocabulary keeps many long phrases as a single token
(e.g. "浦和レッズ", "ゼルダの伝説"). Such tokens are rare in the TTS training
data, so the model often misreads or skips them. At inference we encode with a
copy of the tokenizer in which those tokens are effectively disabled
(score -1e9); Unigram then falls back to shorter, well-trained pieces
("浦和|レッ|ズ"). The input text itself is never rewritten.

Rule (threshold measured on the modernbert-ja-310m score scale, so it is only
applied to models that use that tokenizer):
- disable tokens with >= 4 characters and log-prob score <= -13,
- disable non-ASCII, non-hiragana tokens with >= 6 characters when score <= -11.5,
  and always disable >= 6-char kanji-containing tokens with no hiragana,
- disable tokens listed in FORCE_DISABLE_TOKENS so Unigram re-segments across
  their boundary into shorter, well-trained pieces (e.g. "新型コロナウイル"
  inside "新型コロナウイルス" -> "新型コロナ|ウイルス"),
- except hiragana-only tokens (splitting them does not change the reading but
  breaks prosody) and KEEP_TOKENS,
- FORCE_SPLITS lists frequent tokens above the threshold that are still misread,
  with the split that was confirmed to be read correctly.
"""

from __future__ import annotations

import json
import re
from typing import Any


SPLIT_TOKENIZER_REPO = "sbintuitions/modernbert-ja-310m"
SCORE_THRESHOLD = -13.0
MIN_SPLIT_CHARS = 4
LONG_TOKEN_MIN_CHARS = 6
LONG_TOKEN_SCORE_THRESHOLD = -11.5

# Below the threshold, but misread once split (or the split breaks prosody).
KEEP_TOKENS = frozenset(
    {
        "心筋梗塞",
        "日常茶飯事",
        "瀬戸内海",
        "老若男女",
        "興味津々",
        "高田馬場",
        "アクリル板",
        "年モデル",
        "オフショア",
        "モスクワ",
        "テラス席",
        "缶バッジ",
        "ジュリー",
        "ッチャー",
        "ティーン",
        "トゥルー",
        "マリッジ",
        "リフィル",
        "リベット",
        "デパート",
        "カリウム",
        "タピオカ",
        "ボーイズ",
        "フレックス",
        "フリース",
        "ファブリック",
        "ユナイテッド",
        "ブルース",
        "ミスター",
        "タイムズ",
        "ソケット",
        "コスチューム",
        "プレビュー",
        "リーズナブル",
        "プロダクション",
        "ファイト",
        "アバター",
        "産婦人科",
        "行方不明",
        "直射日光",
        "四日市",
    }
)

# Above the threshold, but cut across a word boundary so disabling them lets Unigram
# recover clean frequent sub-words (e.g. "新型コロナ|ウイルス" instead of "新型コロナウイル|ス").
# "市南区" splits municipality-ward boundaries like "横浜市南区" into "横浜|市南区", so disabling it
# restores "横浜市|南区".
FORCE_DISABLE_TOKENS = frozenset(
    {
        "新型コロナウイル",
        "コミュニケーショ",
        "市南区",
    }
)

# Above the threshold, but misread as one token; split exactly like this.
FORCE_SPLITS: dict[str, tuple[str, ...]] = {
    "コロナウイルス": ("コロナ", "ウイルス"),
    "セブンイレブン": ("セブン", "イレブン"),
    "楽天市場": ("楽天", "市場"),
    "外壁塗装": ("外壁", "塗装"),
    "イベルメクチン": ("イベルメ", "クチン"),
    "ミノキシジル": ("ミノ", "キシ", "ジル"),
    "送料無料": ("送料", "無料"),
    "ヴィンテージ": ("ヴィン", "テージ"),
    "点セット": ("点", "セット"),
    "フォルダ": ("フォル", "ダ"),
    "消費者金融": ("消費者", "金融"),
    "代表取締役": ("代表", "取締役"),
    "本セット": ("本", "セット"),
    "厚生労働省": ("厚生", "労働", "省"),
    "オンラインカジノ": ("オンライン", "カジノ"),
    "当サイト": ("当", "サイト"),
    "プロペシア": ("プロ", "ペ", "シア"),
    "リノベーション": ("リノベ", "ー", "ション"),
    "メール便": ("メール", "便"),
    "不動産投資": ("不動産", "投資"),
    "ティック": ("ティ", "ック"),
    "フジテレビ": ("フジ", "テレビ"),
    "東日本大震災": ("東日本", "大震災"),
    "新品未使用": ("新品", "未使用"),
    "ネクスガード": ("ネ", "クス", "ガード"),
    "全身脱毛": ("全身", "脱毛"),
    "債務整理": ("債務", "整理"),
    "ス感染症": ("ス", "感染症"),
    "代表取締役社長": ("代表", "取締役", "社長"),
    "枚セット": ("枚", "セット"),
    "フィナステリド": ("フィ", "ナス", "テリ", "ド"),
    "クチコミ": ("クチ", "コミ"),
    "ブロガー": ("ブロ", "ガー"),
    "ルイヴィトン": ("ルイ", "ヴィ", "トン"),
    "転職エージェント": ("転職", "エージェント"),
    "数量限定": ("数量", "限定"),
    "ホワイトニング": ("ホワイト", "ニング"),
    "無料ダウンロード": ("無料", "ダウンロード"),
    "スーパーコピー": ("スーパー", "コピー"),
    "一般社団法人": ("一般", "社", "団", "法人"),
    "日本語版": ("日本語", "版"),
    "ペット用品": ("ペット", "用品"),
    "投資信託": ("投資", "信託"),
    "脱毛サロン": ("脱毛", "サロン"),
    "東京都港区": ("東京都", "港区"),
    "注文住宅": ("注文", "住宅"),
    "マイナビ": ("マイ", "ナビ"),
    "行政書士": ("行政", "書", "士"),
    "無料相談": ("無料", "相談"),
    "市区町村": ("市", "区", "町", "村"),
    "ザガーロ": ("ザ", "ガー", "ロ"),
    "リハビリテーショ": ("リハビリ", "テーショ"),
    "株主優待": ("株主", "優待"),
    "オンラインストア": ("オンライン", "ストア"),
    "プレゼンテーショ": ("プレゼン", "テーショ"),
    "個人事業主": ("個人", "事業主"),
    "社会福祉法人": ("社会", "福祉", "法人"),
    "カルティエ": ("カル", "ティエ"),
    "イオンモール": ("イオン", "モール"),
    "ピーター": ("ピー", "ター"),
    "銀行振込": ("銀行", "振込"),
    "スタッフ一同": ("スタッフ", "一同"),
    "即日融資": ("即日", "融資"),
    "プラセンタ": ("プラ", "センタ"),
    "大学大学院": ("大学", "大学院"),
    "モンクレール": ("モン", "ク", "レール"),
    "賃貸物件": ("賃貸", "物件"),
    "協同組合": ("協同", "組合"),
    "年以上前": ("年", "以上", "前"),
    "土日祝日": ("土日", "祝日"),
    "ウェイト": ("ウェ", "イト"),
}

_HIRAGANA_ONLY = re.compile(r"[ぁ-ゖゝゞー]+")
_HAS_HIRAGANA = re.compile(r"[ぁ-ゖゝゞ]")
_HAS_KANJI = re.compile(r"[\u4e00-\u9fff々〆ヵヶ]")


def _is_disabled_piece(piece: str, score: float) -> bool:
    """
    Unigram 語彙の1要素を推論時の分割対象として無効化すべきか判定する。

    4文字以上の低頻度語彙 (`score <= -13.0`) に加え、Web コーパス由来の長大トークンが
    音声学習データの分布から外れて発音崩れを起こすのを防ぐため、非 ASCII・非ひらがなの
    6文字以上の語彙は `-11.5` 以下、ひらがなを含まない漢字複合の6文字以上はスコアを問わず無効化する。

    Args:
        piece (str): 語彙の表記文字列 (先頭 `▁` を含む場合がある)
        score (float): Unigram の対数確率スコア

    Returns:
        bool: スコアを `-1e9` に落として再分割させる場合は True
    """

    text = piece.replace("▁", "")
    if text in KEEP_TOKENS or text in FORCE_SPLITS:
        return False
    if text in FORCE_DISABLE_TOKENS:
        return True
    if _HIRAGANA_ONLY.fullmatch(text) is not None:
        return False
    if len(text) >= LONG_TOKEN_MIN_CHARS and not text.isascii():
        # ひらがなを含まない6文字以上の漢字複合語はニュース・法人系の低出現語が大半のため常に分割する
        if _HAS_KANJI.search(text) is not None and _HAS_HIRAGANA.search(text) is None:
            return True
        if score <= LONG_TOKEN_SCORE_THRESHOLD:
            return True
    return score <= SCORE_THRESHOLD and len(text) >= MIN_SPLIT_CHARS


class RareTokenSplitter:
    """
    Unigram トークナイザの低頻度な長トークンを避けて符号化するラッパー。

    推論時に低頻度トークンのスコアを下げた複製トークナイザで再分割し、
    強制分割テーブルの対象語は確定済みの部分トークン列と文字オフセットへ展開する。
    """

    def __init__(self, backend_tokenizer: Any) -> None:
        """
        既存の `tokenizers.Tokenizer` から低頻度トークンを無効化した複製を構築する。

        Args:
            backend_tokenizer (Any): Fast Tokenizer の `backend_tokenizer` インスタンス

        Raises:
            ValueError: 対象トークナイザが Unigram モデルまたは語彙を持たない場合
        """

        from tokenizers import Tokenizer

        data = json.loads(backend_tokenizer.to_str())
        model = data.get("model", {})
        if model.get("type") != "Unigram" or not model.get("vocab"):
            raise ValueError("Rare token splitting requires a Unigram tokenizer.")

        # 学習データで発音を獲得しにくい長トークンだけを推論用コピー側で無効化する
        for item in model["vocab"]:
            if _is_disabled_piece(item[0], float(item[1])) is True:
                item[1] = -1e9

        self.tokenizer = Tokenizer.from_str(json.dumps(data, ensure_ascii=False))
        self.tokenizer.no_padding()
        self.tokenizer.no_truncation()

        # 強制分割の対象語について、部分トークン ID 列と各部分トークンの文字長を事前解決する
        ## 先頭 `▁` 付き語彙は先頭ピースにも `▁` 付き ID を優先解決し、空白情報の欠落と低スコア ID 誤選択を防ぐ
        unk_id_raw = model.get("unk_id")
        unk_id: int | None = int(unk_id_raw) if isinstance(unk_id_raw, int) else None
        self.forced: dict[int, tuple[int, ...]] = {}
        self.forced_piece_lengths: dict[int, tuple[int, ...]] = {}
        for word, pieces in FORCE_SPLITS.items():
            for surface_key in (word, f"▁{word}"):
                word_id_raw = self.tokenizer.token_to_id(surface_key)
                if word_id_raw is None:
                    continue
                word_id = int(word_id_raw)
                if word_id in self.forced:
                    continue
                has_leading_space = surface_key.startswith("▁")
                ids: list[int] = []
                piece_lengths: list[int] = []
                total_length = 0
                valid = True
                for piece_index, piece in enumerate(pieces):
                    piece_id = (
                        self.tokenizer.token_to_id(f"▁{piece}")
                        if has_leading_space is True and piece_index == 0
                        else None
                    )
                    if piece_id is None:
                        piece_id = self.tokenizer.token_to_id(piece)
                    if piece_id is not None:
                        piece_id_int = int(piece_id)
                        if unk_id is not None and piece_id_int == unk_id:
                            valid = False
                            break
                        ids.append(piece_id_int)
                        piece_lengths.append(len(piece))
                        total_length += len(piece)
                        continue
                    encoding = self.tokenizer.encode(piece, add_special_tokens=False)
                    piece_added = 0
                    for token_id, (start, end) in zip(encoding.ids, encoding.offsets, strict=True):
                        token_id_int = int(token_id)
                        if unk_id is not None and token_id_int == unk_id:
                            valid = False
                            break
                        if start != end:
                            ids.append(token_id_int)
                            piece_len = int(end) - int(start)
                            piece_lengths.append(piece_len)
                            total_length += piece_len
                            piece_added += 1
                    if valid is False or piece_added == 0:
                        valid = False
                        break
                if valid is True and total_length == len(word):
                    self.forced[word_id] = tuple(ids)
                    self.forced_piece_lengths[word_id] = tuple(piece_lengths)

    def encode(self, text: str) -> list[int]:
        """
        低頻度長トークンを避けたトークン ID 列を返す。

        Args:
            text (str): 符号化対象の本文

        Returns:
            list[int]: BOS を含まないトークン ID 列
        """

        ids: list[int] = []
        for token_id in self.tokenizer.encode(text, add_special_tokens=False).ids:
            ids.extend(self.forced.get(int(token_id), (int(token_id),)))
        return ids

    def encode_with_offsets(self, text: str) -> tuple[list[int], list[tuple[int, int]]]:
        """
        低頻度長トークンを避けたトークン ID 列と、入力文字列上の文字オフセット列を返す。

        強制分割テーブルで展開したトークンも各部分トークンの文字長に従って
        半開区間 `(start, end)` を割り当て、読みスパンの境界スナップと整合させる。

        Args:
            text (str): 符号化対象の本文

        Returns:
            tuple[list[int], list[tuple[int, int]]]: `(token_ids, char_offsets)` のタプル
        """

        encoding = self.tokenizer.encode(text, add_special_tokens=False)
        ids: list[int] = []
        offsets: list[tuple[int, int]] = []
        for raw_id, (raw_start, raw_end) in zip(encoding.ids, encoding.offsets, strict=True):
            token_id = int(raw_id)
            start = int(raw_start)
            end = int(raw_end)
            forced_ids = self.forced.get(token_id)
            if forced_ids is None:
                ids.append(token_id)
                offsets.append((start, end))
                continue

            piece_lengths = self.forced_piece_lengths[token_id]
            expected_length = sum(piece_lengths)
            actual_span_length = max(0, end - start)
            # 正規化で1文字が複数文字トークンへ展開された場合などは、空オフセットを避けるため元の区間を共有する
            if actual_span_length < expected_length:
                for piece_id in forced_ids:
                    ids.append(piece_id)
                    offsets.append((start, end))
                continue
            # 先頭に空白 (`▁`) を含む語彙では先頭の余白長を最初の部分トークンへ寄せ、後半オフセットのずれを防ぐ
            leading_extra = actual_span_length - expected_length
            cursor = start
            for piece_index, (piece_id, piece_len) in enumerate(
                zip(forced_ids, piece_lengths, strict=True)
            ):
                if piece_index == len(forced_ids) - 1:
                    piece_end = end
                else:
                    step = piece_len + (leading_extra if piece_index == 0 else 0)
                    piece_end = min(end, cursor + step)
                ids.append(piece_id)
                offsets.append((cursor, piece_end))
                cursor = piece_end
        return ids, offsets
