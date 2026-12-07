from __future__ import annotations

import re
import unicodedata
from bisect import bisect_left
from collections.abc import Iterable, Sequence
from itertools import accumulate


SIMPLE_REPLACE_MAP: dict[str, str] = {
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

REGEX_REPLACE_MAP = {
    re.compile(r"[;▼♀♂《》≪≫①②③④⑤⑥]"): "",
    re.compile(r"[\u02d7\u2010-\u2015\u2043\u2212\u23af\u23e4\u2500\u2501\u2e3a\u2e3b]"): "",
    re.compile(r"[\uff5e\u301C]"): "ー",
    re.compile(r"…{3,}"): "……",
}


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


def normalize_text(text: str) -> str:
    """
    モデルに渡す本文を正規化する。

    Args:
        text (str): 正規化前の本文

    Returns:
        str: 正規化した本文
    """

    return _normalize_text(text, None)


def _normalize_text(text: str, source_boundaries: list[int] | None) -> str:
    """
    モデルに渡す本文を正規化し、指定時は原文の各文字境界の移動先を記録する。

    Args:
        text (str): 正規化前の本文
        source_boundaries (list[int] | None): 原文の先頭から末尾までの対応境界を書き込むリスト (記録しない場合は None)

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

    if source_boundaries is not None:
        source_boundaries[:] = range(len(text) + 1)

    # 同じ置換を本文と文字境界へ適用する
    for old, new in SIMPLE_REPLACE_MAP.items():
        if source_boundaries is not None and len(old) != len(new):
            map_edits(
                (match.start(), match.end(), len(new))
                for match in re.finditer(re.escape(old), text)
            )
        text = text.replace(old, new)

    for pattern, replacement in REGEX_REPLACE_MAP.items():
        if source_boundaries is not None:
            map_edits(
                (match.start(), match.end(), len(replacement)) for match in pattern.finditer(text)
            )
        text = pattern.sub(replacement, text)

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
        if source_boundaries is not None:
            map_edits(
                (match.start(), match.end(), 1)
                for match in re.finditer(re.escape(period_sequence), text)
            )
        text = text.replace(period_sequence, "…")

    return text


def normalize_text_with_char_spans(
    text: str,
    char_spans: Sequence[tuple[int, int]],
) -> tuple[str, list[tuple[int, int] | None]]:
    """
    推論時と同じ正規化と前後の空白除去を本文へ適用し、原文上の文字範囲を正規化後の位置へ移す。

    読み指定付きの学習データを推論時の入力と同じ文字列・文字範囲へそろえるために使う。
    正規化で文字範囲の中身がすべて消えた場合は、その範囲に None を返す。

    Args:
        text (str): 正規化前の本文
        char_spans (Sequence[tuple[int, int]]): 原文上の半開区間 `(start, end)` の列

    Returns:
        tuple[str, list[tuple[int, int] | None]]: 空白除去後の正規化本文と、各範囲の移動先 (消えた範囲は None)

    Raises:
        ValueError: 文字範囲が原文の外にある、または空の場合
    """

    for start, end in char_spans:
        if not 0 <= start < end <= len(text):
            raise ValueError("Reading span is outside the original text.")

    source_boundaries: list[int] = []
    untrimmed_text = _normalize_text(text, source_boundaries)
    normalized_text = untrimmed_text.strip()
    left_trim = len(untrimmed_text) - len(untrimmed_text.lstrip())

    mapped_spans: list[tuple[int, int] | None] = []
    for start, end in char_spans:
        mapped_start = max(0, source_boundaries[start] - left_trim)
        mapped_end = min(len(normalized_text), source_boundaries[end] - left_trim)
        mapped_spans.append((mapped_start, mapped_end) if mapped_end > mapped_start else None)
    return normalized_text, mapped_spans
