"""Opt-in: avoid rare multi-character tokens of the text tokenizer at inference.

The modernbert-ja Unigram vocabulary keeps many long phrases as a single token
(e.g. "浦和レッズ", "ゼルダの伝説"). Such tokens are rare in the TTS training
data, so the model can misread or skip them. With ``RuntimeKey.split_rare_tokens`` the
reading text is encoded with a copy of the tokenizer in which those tokens are
effectively disabled (score -1e9); Unigram then falls back to shorter, well-trained
pieces ("浦和|レッ|ズ"). The input text itself is never rewritten.

Rule (threshold measured on the modernbert-ja-310m score scale, so it is only
available for models that use that tokenizer):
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

Annotation tags are not reading text and keep their ordinary tokens: scoped tags
(``<whisper>``) stay single tokens, and a ``[...]`` description is tokenized as in
training, including a token that joins a bracket with a neighboring character.

The threshold and both word lists were tuned by listening tests on v4.1 Small
(sentences with hard words went from 41% to 75% read correctly; on ordinary sentences
tokens +8%, audio length +3%, no new misreadings). They have not been evaluated on v5
yet, which is why the option is off by default.
"""

from __future__ import annotations

import json
import re
from typing import Any

from .text_normalization import ANNOTATION_TAG_PATTERN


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

    音声の学習データにほとんど現れない長いトークンは、短く分割した方が発音が安定する。
    通常は4文字以上でスコアが -13.0 以下の語を分割し、ひらがなだけの語は残す。
    ASCII 以外の文字を含む6文字以上の語では、分割の閾値を -11.5 に引き上げる。
    このうち漢字を含み、ひらがなを含まない語はスコアにかかわらず分割する。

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
    注釈タグは読み上げる本文ではないため、変更前のトークナイザと同じトークンを保つ。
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

        serialized = backend_tokenizer.to_str()
        data = json.loads(serialized)
        model = data.get("model", {})
        if model.get("type") != "Unigram" or not model.get("vocab"):
            raise ValueError("Rare token splitting requires a Unigram tokenizer.")

        # Lower scores only in the copy used to split rare tokens at inference.
        for item in model["vocab"]:
            if _is_disabled_piece(item[0], float(item[1])) is True:
                item[1] = -1e9
        # Private copies: the caller's tokenizer keeps its own padding and truncation state.
        self.plain = Tokenizer.from_str(serialized)
        self.tokenizer = Tokenizer.from_str(json.dumps(data, ensure_ascii=False))
        for tokenizer in (self.plain, self.tokenizer):
            tokenizer.no_padding()
            tokenizer.no_truncation()

        # Cache the IDs and lengths of forced splits. Prefer the first piece with
        # a leading ▁ when the original token has one, preserving the word boundary.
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
                        # A standalone ▁ added by the pre-tokenizer has no source characters.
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
            list[int]: BOS を含まないトークン ID 列 (注釈タグは変更前のトークナイザの ID を保つ)
        """

        return self.encode_with_offsets(text)[0]

    def encode_with_offsets(self, text: str) -> tuple[list[int], list[tuple[int, int]]]:
        """
        出現頻度の低い長いトークンを分割し、トークン ID と原文での文字位置を返す。

        注釈タグにかかる区間は変更前のトークナイザのトークンとオフセットをそのまま使う。
        読みの指定範囲を分割後のトークン境界に合わせられるように、
        強制分割した各トークンにも文字数に応じて半開区間 `(start, end)` を割り当てる。

        Args:
            text (str): 符号化対象の本文

        Returns:
            tuple[list[int], list[tuple[int, int]]]: `(token_ids, char_offsets)` のタプル

        Raises:
            RuntimeError: 2つのトークン列が入力文字列全体を覆わない場合
        """

        plain = self.plain.encode(text, add_special_tokens=False)
        split = self.tokenizer.encode(text, add_special_tokens=False)
        in_tag = [False] * (len(text) + 1)
        for match in ANNOTATION_TAG_PATTERN.finditer(text):
            in_tag[match.start() : match.end()] = [True] * (match.end() - match.start())
        # Both encodings cover the same characters. Where a token ends in both, the text
        # before it is covered by whole tokens in both, so either side can supply them.
        shared_ends = sorted({end for _, end in plain.offsets} & {end for _, end in split.offsets})
        ids: list[int] = []
        offsets: list[tuple[int, int]] = []
        plain_index = split_index = 0
        for boundary in shared_ends:
            plain_start, split_start = plain_index, split_index
            while plain_index < len(plain.ids) and plain.offsets[plain_index][1] <= boundary:
                plain_index += 1
            while split_index < len(split.ids) and split.offsets[split_index][1] <= boundary:
                split_index += 1
            if any(any(in_tag[start:end]) for start, end in plain.offsets[plain_start:plain_index]):
                for token_id, (start, end) in zip(
                    plain.ids[plain_start:plain_index],
                    plain.offsets[plain_start:plain_index],
                    strict=True,
                ):
                    ids.append(int(token_id))
                    offsets.append((int(start), int(end)))
                continue
            for token_id, (start, end) in zip(
                split.ids[split_start:split_index],
                split.offsets[split_start:split_index],
                strict=True,
            ):
                self._append_split_token(int(token_id), int(start), int(end), ids, offsets)
        if plain_index != len(plain.ids) or split_index != len(split.ids):
            raise RuntimeError("Tokenizer offsets do not cover the text")
        return ids, offsets

    def _append_split_token(
        self,
        token_id: int,
        start: int,
        end: int,
        ids: list[int],
        offsets: list[tuple[int, int]],
    ) -> None:
        """
        分割用トークナイザの1トークンを、強制分割を展開してトークン列とオフセット列へ追加する。

        Args:
            token_id (int): 分割用トークナイザが返したトークン ID
            start (int): トークンの開始文字位置
            end (int): トークンの終了文字位置 (排他的)
            ids (list[int]): 追加先のトークン ID 列
            offsets (list[tuple[int, int]]): 追加先の文字オフセット列
        """

        forced_ids = self.forced.get(token_id)
        if forced_ids is None:
            ids.append(token_id)
            offsets.append((start, end))
            return

        piece_lengths = self.forced_piece_lengths[token_id]
        expected_length = sum(piece_lengths)
        actual_span_length = max(0, end - start)
        # 正規化で1文字が複数のトークンに展開されると、空の区間ができてしまう
        # この場合は分割後の各トークンに元の区間を割り当てる
        if actual_span_length < expected_length:
            for piece_id in forced_ids:
                ids.append(piece_id)
                offsets.append((start, end))
            return
        # 後続のトークンの文字位置がずれないよう、先頭の空白 (`▁`) は最初のトークンに含める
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
