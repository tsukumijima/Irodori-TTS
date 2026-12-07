from __future__ import annotations

import re
import unicodedata
from bisect import bisect_left
from collections.abc import Iterable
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


def normalize_text(text: str, *, source_boundaries: list[int] | None = None) -> str:
    """
    モデルに渡す本文を正規化し、指定時は原文の各文字境界の移動先を記録する。

    Args:
        text (str): 正規化前の本文
        source_boundaries (list[int] | None): 原文の先頭から末尾までの対応境界を書き込むリスト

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
