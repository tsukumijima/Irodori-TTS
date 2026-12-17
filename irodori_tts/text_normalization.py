"""Normalization of reading text before tokenization.

:func:`normalize_text` applies the v5 rules; :func:`normalize_v4_text` applies the rules a
v4.1 model was trained with. :func:`normalize_text_with_char_spans` applies either and maps
character spans of the original text onto the normalized text.
"""

from __future__ import annotations

import re
import unicodedata
from bisect import bisect_left
from collections.abc import Callable, Iterable, Mapping, Sequence
from itertools import accumulate


SIMPLE_REPLACE_MAP: dict[str, str] = {
    "\t": " ",
    r"\[n\]": "",
    "[n]": "",
    "　": " ",
    "？": "?",
    "！": "!",
    "♥": "♡",
    "●": "○",
    "◯": "○",
    "〇": "○",
}

REGEX_REPLACE_MAP = {
    re.compile(r"[▼♀♂《》≪≫①②③④⑤⑥]"): "",
    # Keep word boundaries and punctuation in English instead of joining words.
    re.compile(r"[\u02d7\u2010-\u2012\u2043\u2212]"): "-",
    re.compile(r"[\u2015\u2e3a\u2e3b]"): "—",
    re.compile(r"[\u23af\u23e4\u2500\u2501]"): "",
    re.compile(r"[\uff5e\u301C]"): "ー",
    re.compile(r"…{3,}"): "……",
}

# v4 discards tabs, full-width spaces, semicolons, dashes and box-drawing lines.
V4_SIMPLE_REPLACE_MAP: dict[str, str] = {
    "\t": "",
    "[n]": "",
    r"\[n\]": "",
    "　": "",
    "？": "?",
    "！": "!",
    "♥": "♡",
    "●": "○",
    "◯": "○",
    "〇": "○",
}

V4_REGEX_REPLACE_MAP = {
    re.compile(r"[;▼♀♂《》≪≫①②③④⑤⑥]"): "",
    re.compile(r"[\u02d7\u2010-\u2015\u2043\u2212\u23af\u23e4\u2500\u2501\u2e3a\u2e3b]"): "",
    re.compile(r"[\uff5e\u301C]"): "ー",
    re.compile(r"…{3,}"): "……",
}

# A complete [description] or <tag>, as written in the text.
ANNOTATION_TAG_PATTERN = re.compile(r"\[[^\[\]]*\]|<[^<>]*>")

SCOPED_ANNOTATION_TAGS = ("whisper", "emphasis", "soft", "fast", "slow", "stress", "forceful")
SCOPED_ANNOTATION_TOKENS = tuple(
    token for name in SCOPED_ANNOTATION_TAGS for token in (f"<{name}>", f"</{name}>")
)


def strip_annotation_tags(text: str) -> str:
    """Remove annotation syntax/descriptions, retaining the enclosed spoken text."""
    return ANNOTATION_TAG_PATTERN.sub("", text)


def tag_dropout_text(text: str) -> str | None:
    """Return the training tag-drop variant only when spoken text remains."""
    stripped = strip_annotation_tags(text)
    return stripped if stripped != text and stripped.strip() else None


def strip_outer_brackets(text: str) -> str:
    pairs = {"「": "」", "『": "』", "（": "）", "【": "】", "(": ")"}

    while True:
        if len(text) < 2:
            break

        start_char = text[0]
        end_char = text[-1]

        if start_char in pairs and pairs[start_char] == end_char:
            depth = 0
            is_enclosing_all = True

            for i, char in enumerate(text):
                if char == start_char:
                    depth += 1
                elif char == end_char:
                    depth -= 1

                if depth == 0 and i < len(text) - 1:
                    is_enclosing_all = False
                    break

            if is_enclosing_all and depth == 0:
                text = text[1:-1]
                continue

        break

    return text


def normalize_text(text: str, *, preserve_tags: bool = False) -> str:
    """Normalize reading text, optionally preserving complete annotation tags verbatim.

    Protect tags before whole-text normalization so bracket stripping keeps its
    original scope instead of stripping brackets around each text fragment.
    Tag names and descriptions are not interpreted or restricted here.
    """
    return _normalize_text(
        text,
        None,
        simple_replace_map=SIMPLE_REPLACE_MAP,
        regex_replace_map=REGEX_REPLACE_MAP,
        preserve_tags=preserve_tags,
    )


def normalize_v4_text(text: str) -> str:
    """
    v4 系の学習時と同じ規則で本文を正規化する。
    語彙に注釈タグの制御トークンがないため、タグも含めて本文全体を正規化する。

    Args:
        text (str): 正規化前の本文

    Returns:
        str: 正規化した本文
    """

    return _normalize_text(
        text,
        None,
        simple_replace_map=V4_SIMPLE_REPLACE_MAP,
        regex_replace_map=V4_REGEX_REPLACE_MAP,
        preserve_tags=False,
    )


def _normalize_text(
    text: str,
    source_boundaries: list[int] | None,
    *,
    simple_replace_map: Mapping[str, str],
    regex_replace_map: Mapping[re.Pattern[str], str],
    preserve_tags: bool,
) -> str:
    """
    本文を正規化し、指定時は原文の各文字境界の移動先を記録する。

    Args:
        text (str): 正規化前の本文
        source_boundaries (list[int] | None): 原文の各文字境界に対応する位置の記録先
        simple_replace_map (Mapping[str, str]): 文字列の置換表
        regex_replace_map (Mapping[re.Pattern[str], str]): 正規表現の置換表
        preserve_tags (bool): 完全な注釈タグを正規化の対象から外してそのまま残すなら True

    Returns:
        str: 正規化した本文
    """

    def map_edits(edits: Iterable[tuple[int, int, int]]) -> None:
        """
        現在の本文に対する置換を原文の境界へ適用する。

        Args:
            edits (Iterable[tuple[int, int, int]]): 置換前の開始・終了位置と置換後の文字数の列
        """

        if source_boundaries is None:
            return
        edit_iterator = iter(edits)
        edit = next(edit_iterator, None)
        if edit is None:
            return
        shift = 0
        for index, boundary in enumerate(source_boundaries):
            while edit is not None and edit[1] <= boundary:
                start, end, replacement_length = edit
                shift += replacement_length - (end - start)
                edit = next(edit_iterator, None)
            if edit is not None and edit[0] < boundary:
                boundary = edit[0] + min(boundary - edit[0], edit[2])
            source_boundaries[index] = boundary + shift

    def substitute(pattern: re.Pattern[str], replacement: str | Callable[[re.Match[str]], str]):
        """
        正規表現の置換を本文へ適用し、同じ置換を原文の境界へ反映する。

        Args:
            pattern (re.Pattern[str]): 置換対象の正規表現
            replacement (str | Callable[[re.Match[str]], str]): 置換文字列または置換関数
        """

        nonlocal text
        matches = list(pattern.finditer(text))
        pieces = [
            replacement if isinstance(replacement, str) else replacement(match) for match in matches
        ]
        map_edits(
            (match.start(), match.end(), len(piece))
            for match, piece in zip(matches, pieces, strict=True)
        )
        result: list[str] = []
        position = 0
        for match, piece in zip(matches, pieces, strict=True):
            result.append(text[position : match.start()])
            result.append(piece)
            position = match.end()
        result.append(text[position:])
        text = "".join(result)

    if source_boundaries is not None:
        source_boundaries[:] = range(len(text) + 1)

    # 注釈タグを私用領域の文字と番号からなる目印へ置き換え、全体の正規化から保護する
    tags: list[str] = []
    marker = "\ue000"
    if preserve_tags:
        while marker in text:
            marker = chr(ord(marker) + 1)

        def protect(match: re.Match[str]) -> str:
            tags.append(match.group())
            return f"{marker}{len(tags) - 1}{marker}"

        substitute(ANNOTATION_TAG_PATTERN, protect)

    # 同じ置換を本文と文字境界へ適用する
    for old, new in simple_replace_map.items():
        substitute(re.compile(re.escape(old)), new)

    for pattern, replacement in regex_replace_map.items():
        substitute(pattern, replacement)

    stripped = strip_outer_brackets(text)
    if len(stripped) != len(text):
        removed = (len(text) - len(stripped)) // 2
        map_edits(((0, removed, 0), (len(text) - removed, len(text), 0)))

    text = unicodedata.normalize("NFKC", stripped)
    if source_boundaries is not None and text != stripped:
        # 互換分解後の累積文字数を介し、合成や展開を含む NFKC の境界を対応付ける
        source_lengths = list(
            accumulate((len(unicodedata.normalize("NFKD", char)) for char in stripped), initial=0)
        )
        normalized_lengths = list(
            accumulate((len(unicodedata.normalize("NFKD", char)) for char in text), initial=0)
        )
        for index, boundary in enumerate(source_boundaries):
            source_boundaries[index] = bisect_left(normalized_lengths, source_lengths[boundary])

    for period_sequence in ("...", ".."):
        substitute(re.compile(re.escape(period_sequence)), "…")

    for index, tag in enumerate(tags):
        substitute(re.compile(re.escape(f"{marker}{index}{marker}")), tag)

    return text


def normalize_text_with_char_spans(
    text: str,
    char_spans: Sequence[tuple[int, int]],
    *,
    v4: bool,
) -> tuple[str, list[tuple[int, int] | None]]:
    """
    読みを指定した範囲を、推論時と同じ規則で正規化した本文の文字位置に変換する。
    本文の前後の空白を除き、正規化で消えた範囲には None を返す。

    Args:
        text (str): 正規化前の本文
        char_spans (Sequence[tuple[int, int]]): 原文上の半開区間 `(start, end)` の列
        v4 (bool): v4.1 のモデルの正規化を使うなら True、v5 のモデルの正規化を使うなら False

    Returns:
        tuple[str, list[tuple[int, int] | None]]: 正規化した本文と変換後の各範囲

    Raises:
        ValueError: 文字範囲が原文の外にある、または空の場合
    """

    for start, end in char_spans:
        if not 0 <= start < end <= len(text):
            raise ValueError("Reading span is outside the original text.")

    source_boundaries: list[int] = []
    untrimmed_text = _normalize_text(
        text,
        source_boundaries,
        simple_replace_map=V4_SIMPLE_REPLACE_MAP if v4 else SIMPLE_REPLACE_MAP,
        regex_replace_map=V4_REGEX_REPLACE_MAP if v4 else REGEX_REPLACE_MAP,
        preserve_tags=not v4,
    )
    normalized_text = untrimmed_text.strip()
    left_trim = len(untrimmed_text) - len(untrimmed_text.lstrip())

    mapped_spans: list[tuple[int, int] | None] = []
    for start, end in char_spans:
        mapped_start = max(0, source_boundaries[start] - left_trim)
        mapped_end = min(len(normalized_text), source_boundaries[end] - left_trim)
        mapped_spans.append((mapped_start, mapped_end) if mapped_end > mapped_start else None)
    return normalized_text, mapped_spans
