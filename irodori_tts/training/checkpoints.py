"""Checkpoint files of a training run: what is saved, under which name, and what is kept.

A run saves one of three forms, chosen by the config:

- full training: one ``.pt`` file with model, optimizer and scheduler state;
- LoRA: an adapter directory (PEFT files, config, trainer state);
- Speaker Inversion: the learned embedding, as ``.speaker.safetensors``, with the state that
  ``--resume`` continues from in a ``.speaker.trainer.pt`` file beside it (see
  :mod:`irodori_tts.training.speaker_inversion_resume`).
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist

from irodori_tts.config import AnyModelConfig, TrainConfig, dump_configs
from irodori_tts.lora import (
    LORA_METADATA_NAME,
    LORA_TRAINER_STATE_NAME,
    train_config_uses_lora,
)
from irodori_tts.speaker_inversion import (
    SPEAKER_EMBEDDING_KEY,
    SPEAKER_INVERSION_SAFETENSORS_SUFFIX,
    SpeakerInversionEmbedding,
    save_speaker_inversion_checkpoint,
    speaker_inversion_state_dict,
)
from irodori_tts.training.speaker_inversion_resume import (
    RNG_STATE_KEY,
    SPEAKER_INVERSION_MODULE_STATE_KEY,
    SPEAKER_INVERSION_RESUME_CONTRACT_KEY,
    speaker_inversion_trainer_state_path,
)


CHECKPOINT_STEP_RE = re.compile(
    rf"^checkpoint_(\d+)(?:\.pt|{re.escape(SPEAKER_INVERSION_SAFETENSORS_SUFFIX)})?$"
)
CHECKPOINT_BEST_VAL_LOSS_RE = re.compile(
    rf"^checkpoint_best_val_loss_(\d+)_(-?\d+(?:\.\d+)?)"
    rf"(?:\.pt|{re.escape(SPEAKER_INVERSION_SAFETENSORS_SUFFIX)})?$"
)
DATALOADER_STATE_KEY = "dataloader_state"
RUNTIME_STATE_KEY = "runtime_state"


def build_lora_metadata(
    train_cfg: TrainConfig, *, base_init: dict[str, Any] | None
) -> dict[str, Any]:
    """
    LoRA アダプターと一緒に保存する `irodori_lora_metadata.json` の内容を作る。

    基準チェックポイントと学習データの対応を追跡できるように、
    マニフェストのパスと SHA-256 を記録する。
    メタデータやラベルの絞り込み条件を指定した場合は、その内容も保存する。

    Args:
        train_cfg (TrainConfig): 学習設定
        base_init (dict | None): 基準チェックポイントの記録 (なければ None)

    Returns:
        dict[str, Any]: `irodori_lora_metadata.json` へ書き込む内容

    Raises:
        ValueError: `manifest_metadata_path` の内容が JSON オブジェクトでない場合
    """

    manifest_metadata: dict[str, Any] = {}
    if train_cfg.manifest_metadata_path is not None and train_cfg.manifest_metadata_path.strip():
        payload = json.loads(Path(train_cfg.manifest_metadata_path).read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError(
                f"Metadata file must contain a JSON object: {train_cfg.manifest_metadata_path}"
            )
        manifest_metadata = payload
    manifest_sha256 = None
    if train_cfg.manifest_path:
        with Path(train_cfg.manifest_path).open("rb") as handle:
            manifest_sha256 = hashlib.file_digest(handle, "sha256").hexdigest()
    return {
        "base_init": base_init,
        "manifest": {
            "path": train_cfg.manifest_path,
            "sha256": manifest_sha256,
            "metadata": manifest_metadata,
        },
        "label_filter": train_cfg.manifest_label_filter,
    }


def save_checkpoint(
    path: str | Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler,
    step: int,
    model_cfg: AnyModelConfig,
    train_cfg: TrainConfig,
    *,
    base_init: dict[str, Any] | None = None,
    dataloader_state: dict[str, Any] | None = None,
    runtime_state: dict[str, Any] | None = None,
    lora_metadata: dict[str, Any] | None = None,
    rng_state: dict[str, Any] | None = None,
    speaker_inversion_resume_contract: dict[str, Any] | None = None,
) -> None:
    """Write a checkpoint in the form the config asks for (see the module docstring).

    ``base_init`` records the base checkpoint of a LoRA or Speaker Inversion run,
    ``dataloader_state`` and ``runtime_state`` the position in the data for ``--resume``.
    A LoRA checkpoint writes ``lora_metadata`` (:func:`build_lora_metadata`) beside the
    adapter. A Speaker Inversion checkpoint also writes its resume state, with the random
    state of every rank (``rng_state``) and the conditions under which it may be resumed
    (``speaker_inversion_resume_contract``).
    """
    path = Path(path)
    if train_cfg.speaker_inversion_enabled:
        if speaker_inversion_resume_contract is None or rng_state is None:
            raise ValueError(
                "Speaker Inversion checkpoints require the random state and the exact-resume "
                "contract."
            )
        save_speaker_inversion_checkpoint(path, model=model)
        speaker_inversion_module = getattr(model, "speaker_inversion", None)
        if not isinstance(speaker_inversion_module, SpeakerInversionEmbedding):
            raise RuntimeError("Speaker Inversion checkpoint requires an enabled embedding module.")
        # Keep optimizer and loader state out of the portable inference embedding.
        trainer_state_path = speaker_inversion_trainer_state_path(path)
        temporary_trainer_state_path = trainer_state_path.with_name(
            f".{trainer_state_path.name}.tmp"
        )
        torch.save(
            {
                "step": step,
                SPEAKER_EMBEDDING_KEY: speaker_inversion_state_dict(model)[SPEAKER_EMBEDDING_KEY],
                SPEAKER_INVERSION_MODULE_STATE_KEY: speaker_inversion_module.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": None if scheduler is None else scheduler.state_dict(),
                "model_config": asdict(model_cfg),
                "train_config": asdict(train_cfg),
                "base_init": base_init,
                DATALOADER_STATE_KEY: dataloader_state,
                RUNTIME_STATE_KEY: runtime_state,
                RNG_STATE_KEY: rng_state,
                SPEAKER_INVERSION_RESUME_CONTRACT_KEY: speaker_inversion_resume_contract,
            },
            temporary_trainer_state_path,
        )
        # A partial write must never become a resume candidate.
        temporary_trainer_state_path.replace(trainer_state_path)
        return

    if train_config_uses_lora(train_cfg):
        if path.exists():
            _safe_unlink(path)
        path.mkdir(parents=True, exist_ok=True)
        if not hasattr(model, "save_pretrained"):
            raise RuntimeError(
                "LoRA checkpoint saving requires a PEFT model with save_pretrained()."
            )
        model.save_pretrained(path)
        dump_configs(path / "config.json", model_cfg, train_cfg)

        metadata = {"base_init": base_init} if lora_metadata is None else lora_metadata
        (path / LORA_METADATA_NAME).write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        torch.save(
            {
                "step": step,
                "optimizer": optimizer.state_dict(),
                "scheduler": None if scheduler is None else scheduler.state_dict(),
                "model_config": asdict(model_cfg),
                "train_config": asdict(train_cfg),
                "base_init": base_init,
                DATALOADER_STATE_KEY: dataloader_state,
                RUNTIME_STATE_KEY: runtime_state,
            },
            path / LORA_TRAINER_STATE_NAME,
        )
        return

    text_encoder_config = None
    pretrained_backbone = getattr(model, "pretrained_text_backbone", None)
    if pretrained_backbone is not None:
        raw_config = getattr(pretrained_backbone, "config_dict", None)
        if isinstance(raw_config, dict):
            text_encoder_config = dict(raw_config)

    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "step": step,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": None if scheduler is None else scheduler.state_dict(),
            "model_config": asdict(model_cfg),
            "train_config": asdict(train_cfg),
            "text_encoder_config": text_encoder_config,
            DATALOADER_STATE_KEY: dataloader_state,
            RUNTIME_STATE_KEY: runtime_state,
        },
        path,
    )


def runtime_state_for_checkpoint(
    *, epoch: int, sampler_epoch: int, epoch_step: int, cumulative_target_frames=None
) -> dict[str, int]:
    """Loop counters stored next to the dataloader state: the number of epochs the loop
    has started (``epoch``), the sampler epoch to restore (``sampler_epoch``: the one in
    progress) and the batches of it already trained (``epoch_step``).
    ``cumulative_target_frames`` is this rank's count; the stored value is the sum over
    ranks."""
    result = {
        "epoch": int(epoch),
        "sampler_epoch": int(sampler_epoch),
        "epoch_step": int(epoch_step),
    }
    if cumulative_target_frames is not None:
        total = cumulative_target_frames.clone()
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(total)
        result["cumulative_target_frames"] = int(total.item())
    return result


def _safe_unlink(path: Path) -> None:
    try:
        if path.is_dir():
            shutil.rmtree(path)
        else:
            path.unlink()
    except FileNotFoundError:
        pass
    # Retain the embedding and its trainer state as a pair.
    if path.name.endswith(SPEAKER_INVERSION_SAFETENSORS_SUFFIX):
        speaker_inversion_trainer_state_path(path).unlink(missing_ok=True)


def list_periodic_checkpoints(output_dir: Path) -> list[tuple[int, Path]]:
    """``(step, path)`` of the periodic checkpoints in ``output_dir``, newest first."""
    checkpoints: list[tuple[int, Path]] = []
    for path in output_dir.glob("checkpoint_*"):
        match = CHECKPOINT_STEP_RE.match(path.name)
        if match is None:
            continue
        checkpoints.append((int(match.group(1)), path))
    checkpoints.sort(key=lambda item: item[0], reverse=True)
    return checkpoints


def enforce_periodic_checkpoint_limit(output_dir: Path, keep_count: int) -> None:
    """Delete all but the newest ``keep_count`` periodic checkpoints (0: keep all)."""
    if keep_count <= 0:
        return
    checkpoints = list_periodic_checkpoints(output_dir)
    for _, stale_path in checkpoints[keep_count:]:
        _safe_unlink(stale_path)


def list_best_val_loss_checkpoints(output_dir: Path) -> list[tuple[float, int, Path]]:
    """``(validation loss, step, path)`` of the best checkpoints in ``output_dir``, best
    first, read from the file names."""
    checkpoints: list[tuple[float, int, Path]] = []
    for path in output_dir.glob("checkpoint_best_val_loss_*"):
        match = CHECKPOINT_BEST_VAL_LOSS_RE.match(path.name)
        if match is None:
            continue
        step = int(match.group(1))
        score = float(match.group(2))
        checkpoints.append((score, step, path))
    checkpoints.sort(key=lambda item: (item[0], item[1]))
    return checkpoints


def prune_best_val_loss_checkpoints(
    checkpoints: list[tuple[float, int, Path]],
    keep_best_n: int,
) -> list[tuple[float, int, Path]]:
    """Delete the worst checkpoints beyond ``keep_best_n`` and return the kept ones."""
    if keep_best_n <= 0:
        return checkpoints
    checkpoints = sorted(checkpoints, key=lambda item: (item[0], item[1]))
    while len(checkpoints) > keep_best_n:
        _, _, stale_path = checkpoints.pop()
        _safe_unlink(stale_path)
    return checkpoints


def checkpoint_path(output_dir: Path, name: str, train_cfg: TrainConfig) -> Path:
    """``output_dir/checkpoint_<name>`` in the form the run saves: a Speaker Inversion
    embedding file, a LoRA adapter directory, or a ``.pt`` training checkpoint."""
    if train_cfg.speaker_inversion_enabled:
        suffix = SPEAKER_INVERSION_SAFETENSORS_SUFFIX
    elif train_config_uses_lora(train_cfg):
        suffix = ""
    else:
        suffix = ".pt"
    return output_dir / f"checkpoint_{name}{suffix}"


def periodic_checkpoint_path(output_dir: Path, step: int, train_cfg: TrainConfig) -> Path:
    """Path of the checkpoint saved every ``save_every`` steps."""
    return checkpoint_path(output_dir, f"{step:07d}", train_cfg)


def best_checkpoint_path(
    output_dir: Path, *, step: int, val_loss: float, train_cfg: TrainConfig
) -> Path:
    """Path of a best-validation-loss checkpoint; the name carries step and loss."""
    return checkpoint_path(output_dir, f"best_val_loss_{step:07d}_{val_loss:.6f}", train_cfg)


def final_checkpoint_path(output_dir: Path, train_cfg: TrainConfig) -> Path:
    """Path of the checkpoint saved when training ends."""
    return checkpoint_path(output_dir, "final", train_cfg)


class CheckpointRetention:
    """Which checkpoints of a run are kept (``checkpoint_best_n``).

    With validation: the latest periodic checkpoint plus the N with the lowest validation
    loss. Without: the latest N+1 periodic checkpoints. ``checkpoint_best_n=0`` keeps every
    periodic checkpoint and saves no best checkpoint. The final checkpoint is never pruned.
    """

    def __init__(
        self,
        output_dir: Path,
        train_cfg: TrainConfig,
        *,
        has_validation: bool,
        is_main_process: bool,
    ) -> None:
        self.output_dir = output_dir
        self.train_cfg = train_cfg
        self.best_n = int(train_cfg.checkpoint_best_n)
        self.enabled = self.best_n > 0
        self.periodic_keep = 0
        if self.enabled:
            self.periodic_keep = 1 if has_validation else self.best_n + 1
        # (validation loss, step, path) of the best checkpoints on disk, best first.
        self.best: list[tuple[float, int, Path]] = []
        if not is_main_process:
            return
        if self.enabled and has_validation:
            # Best checkpoints of an earlier run in the same directory keep competing.
            self.best = prune_best_val_loss_checkpoints(
                list_best_val_loss_checkpoints(output_dir), self.best_n
            )
            print(f"Checkpoint retention: latest=1 + best_val_loss={self.best_n}.")
        elif self.enabled:
            print(
                f"Checkpoint retention: validation disabled, keep latest {self.periodic_keep} periodic checkpoints."
            )

    def prune_periodic(self) -> None:
        """Delete the periodic checkpoints beyond the newest ``periodic_keep``."""
        enforce_periodic_checkpoint_limit(self.output_dir, self.periodic_keep)

    def save_if_best(
        self, *, val_loss: float, step: int, save: Callable[[Path], None]
    ) -> Path | None:
        """Save a checkpoint through ``save(path)`` if ``val_loss`` ranks among the best N,
        and delete the one it displaces. Returns the saved path, or None."""
        if not self.enabled:
            return None

        checkpoints = sorted(self.best, key=lambda item: (item[0], item[1]))
        if len(checkpoints) >= self.best_n:
            worst_score = checkpoints[-1][0]
            if val_loss >= worst_score:
                self.best = checkpoints
                return None

        # A checkpoint already saved for this step is replaced, not ranked against itself.
        kept: list[tuple[float, int, Path]] = []
        for score, saved_step, path in checkpoints:
            if saved_step == step:
                _safe_unlink(path)
                continue
            kept.append((score, saved_step, path))

        path = best_checkpoint_path(
            self.output_dir, step=step, val_loss=val_loss, train_cfg=self.train_cfg
        )
        save(path)
        kept.append((float(val_loss), int(step), path))
        self.best = prune_best_val_loss_checkpoints(kept, self.best_n)
        return path
