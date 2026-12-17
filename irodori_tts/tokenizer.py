"""The text tokenizer of the model: a Hugging Face tokenizer plus the model's control
tokens, used for the transcript and for the voice and style captions."""

import copy
from collections.abc import Sequence
from typing import cast

import torch
from torch.nn.utils.rnn import pad_sequence

from .limits import InputLimitExceededError
from .text_normalization import tag_dropout_text


def register_special_tokens(tokenizer, tokens: Sequence[str], *, base_vocab_size: int) -> None:
    """Append control tokens with stable IDs, or verify an exported tokenizer."""
    if not tokens:
        return
    from tokenizers import AddedToken

    if len(set(tokens)) != len(tokens) or any(
        not isinstance(t, str) or not t for t in cast(Sequence[object], tokens)
    ):
        raise ValueError("Special tokens must be unique nonempty strings")
    if len(tokenizer) not in (base_vocab_size, base_vocab_size + len(tokens)):
        raise ValueError(
            "Tokenizer size does not match the configured base vocabulary and special tokens"
        )
    tokenizer.add_special_tokens(
        {"extra_special_tokens": [AddedToken(t, normalized=False, special=True) for t in tokens]},
        replace_extra_special_tokens=False,
    )
    ids = [tokenizer.convert_tokens_to_ids(t) for t in tokens]
    if ids != list(range(base_vocab_size, base_vocab_size + len(tokens))):
        raise ValueError("Special token IDs do not match checkpoint token order/base vocabulary")
    if len(tokenizer) != base_vocab_size + len(tokens):
        raise ValueError("Unexpected tokenizer vocabulary after special token registration")


class PretrainedTextTokenizer:
    """
    Hugging Face tokenizer wrapper for text conditioning.
    - right-padding for stable positional behavior
    - optional explicit BOS prepend
    """

    def __init__(self, tokenizer, add_bos: bool = True) -> None:
        self.tokenizer = tokenizer
        self.add_bos = bool(add_bos)
        # TTS collator uses fixed-length right-padding; enforce this regardless of pretrained defaults.
        self.tokenizer.padding_side = "right"

        if self.tokenizer.pad_token_id is None:
            if self.tokenizer.eos_token_id is not None and self.tokenizer.eos_token is not None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            else:
                raise ValueError(
                    "Tokenizer has no pad_token_id (and no eos_token fallback). "
                    "Set a pad token before training/inference."
                )

        if self.add_bos and self.tokenizer.bos_token_id is None:
            raise ValueError("Tokenizer has no bos_token_id but add_bos=True.")
        self.rare_token_splitter = None

    def with_rare_token_split(self) -> "PretrainedTextTokenizer":
        """This tokenizer for reading text at inference, without rare long tokens.

        See token_split.py. The result shares the Hugging Face tokenizer; this object keeps
        encoding as before (captions, and everything in training).
        """
        from .token_split import RareTokenSplitter

        splitting = copy.copy(self)
        splitting.rare_token_splitter = RareTokenSplitter(self.tokenizer.backend_tokenizer)
        return splitting

    @classmethod
    def from_pretrained(
        cls,
        repo_id: str,
        add_bos: bool = True,
        local_files_only: bool = False,
        revision: str | None = None,
        special_tokens: Sequence[str] = (),
        base_vocab_size: int | None = None,
    ) -> "PretrainedTextTokenizer":
        """Load the tokenizer ``repo_id`` (a Hugging Face repository or a local directory).

        ``special_tokens`` are the model's control tokens, registered after the
        ``base_vocab_size`` tokens of the tokenizer itself, in the given order.
        """
        try:
            from transformers import AutoTokenizer
        except ImportError as exc:
            raise RuntimeError(
                "transformers is required for pretrained text tokenization. "
                "Install with `pip install transformers sentencepiece`."
            ) from exc

        tokenizer = AutoTokenizer.from_pretrained(
            repo_id,
            use_fast=True,
            trust_remote_code=False,
            local_files_only=local_files_only,
            revision=revision,
        )
        if special_tokens:
            if base_vocab_size is None:
                raise ValueError("base_vocab_size is required when registering special tokens")
            register_special_tokens(tokenizer, special_tokens, base_vocab_size=base_vocab_size)
        return cls(tokenizer=tokenizer, add_bos=add_bos)

    @property
    def vocab_size(self) -> int:
        return len(self.tokenizer)

    @property
    def bos_token_id(self) -> int | None:
        return self.tokenizer.bos_token_id

    @property
    def pad_token_id(self) -> int:
        pad_id = self.tokenizer.pad_token_id
        if pad_id is None:
            raise RuntimeError("pad_token_id is unexpectedly None.")
        return int(pad_id)

    def encode(self, text: str, add_bos: bool | None = None) -> torch.Tensor:
        """Token ids of ``text``, (tokens,) int64, without truncation; BOS is prepended if
        ``add_bos`` (default: the tokenizer's setting) says so."""
        if self.rare_token_splitter is not None:
            token_ids = self.rare_token_splitter.encode(text)
        else:
            token_ids = self.tokenizer.encode(text, add_special_tokens=False)
        use_bos = self.add_bos if add_bos is None else bool(add_bos)
        if use_bos:
            bos_id = self.bos_token_id
            if bos_id is None:
                raise ValueError("Tokenizer has no bos_token_id but BOS prepend was requested.")
            token_ids.insert(0, int(bos_id))
        return torch.tensor(token_ids, dtype=torch.long)

    def encode_with_offsets(
        self, text: str, add_bos: bool | None = None
    ) -> tuple[list[int], list[tuple[int, int]]]:
        """
        :meth:`encode` と同じトークン ID 列と、各トークンの原文での文字位置を返す。
        :meth:`with_rare_token_split` を使う場合は、分割後の各トークンに文字位置を割り当てる。

        Args:
            text (str): 符号化対象の本文
            add_bos (bool | None): BOS トークンを先頭へ付けるか (None の場合はインスタンス既定に従う)

        Returns:
            tuple[list[int], list[tuple[int, int]]]: トークン ID 列と文字位置の列
                BOS の文字位置は `(-1, 0)`
        """

        if self.rare_token_splitter is not None:
            raw_ids, raw_offsets = self.rare_token_splitter.encode_with_offsets(text)
        else:
            encoded = self.tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
            raw_ids = [int(token_id) for token_id in encoded["input_ids"]]
            raw_offsets = [(int(start), int(end)) for start, end in encoded["offset_mapping"]]
        use_bos = self.add_bos if add_bos is None else bool(add_bos)
        if use_bos:
            bos_id = self.bos_token_id
            if bos_id is None:
                raise ValueError("Tokenizer has no bos_token_id but BOS prepend was requested.")
            return [int(bos_id), *raw_ids], [(-1, 0), *raw_offsets]
        return raw_ids, raw_offsets


def encode_strict(
    tokenizer: PretrainedTextTokenizer,
    texts: Sequence[str],
    limit: int,
    name: str,
    *,
    pad_to_limit: bool = False,
    present: Sequence[bool] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Token ids (B, S), right-padded, and their mask (B, S) for a batch of strings.

    Nothing is truncated: a row with no token or with more than ``limit`` tokens is an
    error, reported under ``name``. A row over the limit raises
    :class:`~irodori_tts.limits.InputLimitExceededError` (a ``ValueError``), which names the
    limit and the actual count.
    """
    if limit <= 0:
        raise ValueError(f"{name} token limit must be positive")
    encoded = [tokenizer.encode(text) for text in texts]
    for row, ids in enumerate(encoded):
        if ids.numel() > limit and (present is None or present[row]):
            raise InputLimitExceededError(name=f"{name}_tokens", actual=ids.numel(), limit=limit)
        if ids.numel() == 0:
            raise ValueError(
                f"{name} row {row}: {ids.numel()} tokens outside [1,{limit}]; truncation is disabled"
            )
    ids = pad_sequence(encoded, batch_first=True, padding_value=tokenizer.pad_token_id)
    if pad_to_limit:
        # v4 used fixed widths for both attention and dropout.
        ids = torch.nn.functional.pad(ids, (0, limit - ids.shape[1]), value=tokenizer.pad_token_id)
    mask = torch.arange(ids.shape[1])[None] < torch.tensor([len(x) for x in encoded])[:, None]
    return ids, mask


def caption_input_text(kind: str, caption: str) -> str:
    """
    v5 のキャプションを、学習時と同じ枠の接頭辞 (`"Voice: "` / `"Style: "`) 付きの入力文字列にする。

    Args:
        kind (str): キャプションの枠 (`"voice"` または `"style"`)
        caption (str): キャプション

    Returns:
        str: トークナイザーへ渡す文字列
    """

    return kind.title() + ": " + caption


def encode_text_conditions(
    tokenizer: PretrainedTextTokenizer,
    texts: Sequence[str],
    voices: Sequence[str],
    styles: Sequence[str],
    *,
    max_text_len: int,
    max_voice_len: int,
    max_style_len: int,
    caption_tokenizer: PretrainedTextTokenizer | None = None,
    include_untagged_text: bool = False,
    tags_already_dropped: Sequence[bool] | None = None,
) -> dict[str, torch.Tensor]:
    """Tokenize the text conditions of a batch the way the model is trained on them.

    ``texts`` are the transcripts, ``voices`` and ``styles`` the captions of each row (an
    empty caption means the row has none). Returns ``text_ids`` / ``text_mask``,
    ``voice_ids`` / ``voice_mask`` and ``style_ids`` / ``style_mask``: ids (B, S) with
    their bool masks, on the CPU. A caption is encoded behind its ``"Voice: "`` or
    ``"Style: "`` prefix, and the mask row of a missing caption is all False. Lengths are
    checked strictly against the ``max_*_len`` token limits (see :func:`encode_strict`).

    ``caption_tokenizer`` encodes the captions when it is not ``tokenizer`` (inference
    with rare-token splitting, which applies to reading text only).

    ``include_untagged_text`` adds ``untagged_ids`` / ``untagged_mask``: each transcript
    with its annotation tags removed, for the tag-drop branch of guidance. The mask row is
    all False for a transcript without tags, and for rows flagged in
    ``tags_already_dropped`` (tag dropout has removed the tags from ``texts`` itself).
    """
    text_ids, text_mask = encode_strict(tokenizer, texts, max_text_len, "text")
    out = {"text_ids": text_ids, "text_mask": text_mask}
    if include_untagged_text:
        skipped = tags_already_dropped or [False] * len(texts)
        stripped = [
            None if skip else tag_dropout_text(text)
            for text, skip in zip(texts, skipped, strict=True)
        ]
        rows = [i for i, text in enumerate(stripped) if text is not None]
        ids, mask = text_ids[:, :0], text_mask[:, :0]
        if rows:
            encoded, valid = encode_strict(
                tokenizer, [stripped[i] for i in rows], max_text_len, "untagged text"
            )
            ids = encoded.new_full((len(texts), encoded.shape[1]), tokenizer.pad_token_id)
            mask = valid.new_zeros(ids.shape)
            ids[rows], mask[rows] = encoded, valid
        out.update(untagged_ids=ids, untagged_mask=mask)
    caption_tokenizer = caption_tokenizer or tokenizer
    for name, captions, limit in (
        ("voice", voices, max_voice_len),
        ("style", styles, max_style_len),
    ):
        # Keep the trained prefix width even on masked rows. An absent caption
        # contributes no tokens to the requested limit.
        present = [bool(caption.strip()) for caption in captions]
        ids, mask = encode_strict(
            caption_tokenizer,
            [caption_input_text(name, caption) for caption in captions],
            limit,
            name,
            present=present,
        )
        mask &= torch.tensor(present)[:, None]
        out[name + "_ids"], out[name + "_mask"] = ids, mask
    return out


def encode_v4_text_conditions(
    tokenizer: PretrainedTextTokenizer,
    texts: Sequence[str],
    captions: Sequence[str],
    *,
    max_text_len: int,
    max_caption_len: int,
    caption_tokenizer: PretrainedTextTokenizer | None = None,
) -> dict[str, torch.Tensor]:
    """
    v4 系の学習時と同じ固定長で本文とキャプションを符号化する。

    キャプションには接頭辞を付けず、結果を `voice_ids` と `voice_mask` に格納する。
    キャプションが空の行では、すべてのトークンをマスクで無効にする。
    スタイル用の `style_ids` と `style_mask` には無効なトークンを1つだけ入れる。
    本文もキャプションも、上限を超えた場合は切り詰めずにエラーにする。

    Args:
        tokenizer (PretrainedTextTokenizer): 本文を符号化するトークナイザ
        texts (Sequence[str]): 各行の本文
        captions (Sequence[str]): 各行のキャプション (空文字列はキャプションなし)
        max_text_len (int): 本文のトークン上限
        max_caption_len (int): キャプションのトークン上限
        caption_tokenizer (PretrainedTextTokenizer | None): キャプション用のトークナイザー
            None の場合は本文用のトークナイザーを使う

    Returns:
        dict[str, torch.Tensor]: `text_*`・`voice_*`・`style_*` の ID (B, S) と bool マスク (B, S)
    """

    if len(texts) != len(captions):
        raise ValueError("texts and captions must have the same number of rows")
    text_ids, text_mask = encode_strict(tokenizer, texts, max_text_len, "text", pad_to_limit=True)
    caption_tokenizer = caption_tokenizer or tokenizer
    rows = [index for index, caption in enumerate(captions) if caption.strip()]
    voice_ids = torch.full(
        (len(texts), max_caption_len), caption_tokenizer.pad_token_id, dtype=torch.long
    )
    voice_mask = torch.zeros_like(voice_ids, dtype=torch.bool)
    if rows:
        encoded, valid = encode_strict(
            caption_tokenizer,
            [captions[index].strip() for index in rows],
            max_caption_len,
            "caption",
            pad_to_limit=True,
        )
        voice_ids[rows], voice_mask[rows] = encoded, valid
    return {
        "text_ids": text_ids,
        "text_mask": text_mask,
        "voice_ids": voice_ids,
        "voice_mask": voice_mask,
        "style_ids": torch.full((len(texts), 1), tokenizer.pad_token_id, dtype=torch.long),
        "style_mask": torch.zeros((len(texts), 1), dtype=torch.bool),
    }
