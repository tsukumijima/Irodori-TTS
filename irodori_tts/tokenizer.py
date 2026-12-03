from collections.abc import Iterable

import torch

from .token_split import RareTokenSplitter


class PretrainedTextTokenizer:
    """
    Hugging Face tokenizer wrapper for text conditioning.
    - right-padding for stable positional behavior
    - optional explicit BOS prepend
    - optional rare long-token splitting at inference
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
        self.rare_token_splitter: RareTokenSplitter | None = None
        self.use_rare_token_split_default: bool = False

    def enable_rare_token_split(self, *, default_enabled: bool = True) -> None:
        """
        推論時に低頻度な長トークンを分割するラッパーを初期化し、既定の有効状態を設定する。

        `default_enabled=False` で初期化した場合は既定では通常符号化のままにしつつ、
        呼び出し単位の `use_rare_token_split=True` で分割を有効化できる。

        Args:
            default_enabled (bool): `use_rare_token_split=None` 時に既定で分割を有効にするか
        """

        if self.rare_token_splitter is None:
            self.rare_token_splitter = RareTokenSplitter(self.tokenizer.backend_tokenizer)
        self.use_rare_token_split_default = bool(default_enabled)

    def disable_rare_token_split(self) -> None:
        """
        低頻度長トークン分割の既定動作を無効化する。
        """

        self.use_rare_token_split_default = False

    @classmethod
    def from_pretrained(
        cls,
        repo_id: str,
        add_bos: bool = True,
        local_files_only: bool = False,
        revision: str | None = None,
    ) -> "PretrainedTextTokenizer":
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

    def _should_use_rare_token_split(self, use_rare_token_split: bool | None) -> bool:
        """
        呼び出し時の指定とインスタンス設定から低頻度長トークン分割を使うか決める。

        Args:
            use_rare_token_split (bool | None): 明示指定 (None の場合は `use_rare_token_split_default` に従う)

        Returns:
            bool: `rare_token_splitter` を使って符号化する場合は True
        """

        if self.rare_token_splitter is None:
            return False
        if use_rare_token_split is None:
            return self.use_rare_token_split_default
        return bool(use_rare_token_split)

    def encode(
        self,
        text: str,
        add_bos: bool | None = None,
        *,
        use_rare_token_split: bool | None = None,
    ) -> torch.Tensor:
        if self._should_use_rare_token_split(use_rare_token_split) is True:
            assert self.rare_token_splitter is not None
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
        self,
        text: str,
        add_bos: bool | None = None,
        *,
        use_rare_token_split: bool | None = None,
    ) -> tuple[list[int], list[tuple[int, int]]]:
        """
        本文を符号化し、BOS 込みのトークン ID 列と入力文字列上の文字オフセット列を返す。

        Args:
            text (str): 符号化対象の本文
            add_bos (bool | None): BOS トークンを先頭へ付けるか (None の場合はインスタンス既定に従う)
            use_rare_token_split (bool | None): 低頻度長トークン分割を使うか (None の場合は有効設定に従う)

        Returns:
            tuple[list[int], list[tuple[int, int]]]: `(token_ids, char_offsets)` (BOS のオフセットは `(-1, 0)`)
        """

        if self._should_use_rare_token_split(use_rare_token_split) is True:
            assert self.rare_token_splitter is not None
            raw_ids, raw_offsets = self.rare_token_splitter.encode_with_offsets(text)
        else:
            encoded = self.tokenizer(
                text,
                add_special_tokens=False,
                return_offsets_mapping=True,
            )
            raw_ids = [int(tid) for tid in encoded["input_ids"]]
            raw_offsets = [(int(start), int(end)) for start, end in encoded["offset_mapping"]]

        use_bos = self.add_bos if add_bos is None else bool(add_bos)
        if use_bos is True:
            bos_id = self.bos_token_id
            if bos_id is None:
                raise ValueError("Tokenizer has no bos_token_id but BOS prepend was requested.")
            return [int(bos_id), *raw_ids], [(-1, 0), *raw_offsets]
        return raw_ids, raw_offsets

    def batch_encode(
        self,
        texts: Iterable[str],
        max_length: int | None = None,
        *,
        use_rare_token_split: bool | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        texts = list(texts)
        if not texts:
            raise ValueError("texts must contain at least one item.")
        use_splitter = self._should_use_rare_token_split(use_rare_token_split)
        split_encoded_rows: list[list[int]] | None = None
        encoded_batch = None
        if max_length is None:
            if use_splitter is True:
                assert self.rare_token_splitter is not None
                split_encoded_rows = [self.rare_token_splitter.encode(text) for text in texts]
                max_length = max(max(len(token_ids), 1) for token_ids in split_encoded_rows)
            else:
                encoded_batch = self.tokenizer(
                    texts,
                    add_special_tokens=False,
                    padding=False,
                    truncation=False,
                    return_attention_mask=True,
                )
                max_length = max(max(len(token_ids), 1) for token_ids in encoded_batch["input_ids"])
            if self.add_bos:
                max_length += 1
        if max_length <= 0:
            raise ValueError(f"max_length must be > 0, got {max_length}")

        bos_id = self.bos_token_id
        if self.add_bos:
            if bos_id is None:
                raise ValueError("Tokenizer has no bos_token_id but BOS prepend was requested.")
            if max_length == 1:
                batch = torch.full(
                    (len(texts), 1),
                    fill_value=int(bos_id),
                    dtype=torch.long,
                )
                mask = torch.ones((len(texts), 1), dtype=torch.bool)
                return batch, mask
            body_max_length = max_length - 1
        else:
            body_max_length = max_length

        if use_splitter is True:
            assert self.rare_token_splitter is not None
            if split_encoded_rows is None:
                split_encoded_rows = [self.rare_token_splitter.encode(text) for text in texts]
            body_ids = torch.full(
                (len(texts), body_max_length),
                fill_value=self.pad_token_id,
                dtype=torch.long,
            )
            body_mask = torch.zeros((len(texts), body_max_length), dtype=torch.bool)
            for row_index, ids in enumerate(split_encoded_rows):
                truncated = ids[:body_max_length]
                if len(truncated) > 0:
                    body_ids[row_index, : len(truncated)] = torch.tensor(
                        truncated,
                        dtype=torch.long,
                    )
                    body_mask[row_index, : len(truncated)] = True
        else:
            if encoded_batch is None:
                encoded_batch = self.tokenizer(
                    texts,
                    add_special_tokens=False,
                    padding="max_length",
                    truncation=True,
                    max_length=body_max_length,
                    return_tensors="pt",
                    return_attention_mask=True,
                )
            else:
                encoded_batch = self.tokenizer.pad(
                    encoded_batch,
                    padding="max_length",
                    max_length=body_max_length,
                    return_tensors="pt",
                )
            body_ids = encoded_batch["input_ids"].to(dtype=torch.long)
            body_mask = encoded_batch["attention_mask"].to(dtype=torch.bool)

        if not self.add_bos:
            return body_ids, body_mask
        if bos_id is None:
            raise RuntimeError("BOS token validation was bypassed unexpectedly.")

        batch = torch.full(
            (len(texts), max_length),
            fill_value=self.pad_token_id,
            dtype=torch.long,
        )
        mask = torch.zeros((len(texts), max_length), dtype=torch.bool)
        batch[:, 0] = bos_id
        mask[:, 0] = True
        batch[:, 1:] = body_ids
        mask[:, 1:] = body_mask
        return batch, mask
