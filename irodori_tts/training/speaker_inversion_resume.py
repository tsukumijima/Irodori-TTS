"""
Speaker Inversion の学習を中断時のデータ順と乱数状態から再開する。

定期保存では、推論用の話者埋め込みを ``.speaker.safetensors`` に書き出す。
同時に、オプティマイザー・スケジューラー・ステップ数・乱数・データローダーの状態を
学習再開用の ``.speaker.trainer.pt`` に保存する。

後者を ``--resume`` に指定すると、基準チェックポイントと話者埋め込みを復元する。
学習結果に影響する設定・マニフェスト・分散プロセス数が保存時と一致する場合に限り、
残りのステップを実行する (:func:`validate_speaker_inversion_resume_contract`)。
"""

from __future__ import annotations

import hashlib
import random
import warnings
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist

from irodori_tts.config import TrainConfig
from irodori_tts.speaker_inversion import SPEAKER_INVERSION_SAFETENSORS_SUFFIX


# 学習再開用の状態ファイルの接尾辞と、その中の項目名
SPEAKER_INVERSION_TRAINER_STATE_SUFFIX = ".speaker.trainer.pt"
RNG_STATE_KEY = "rng_state"
SPEAKER_INVERSION_MODULE_STATE_KEY = "speaker_inversion_module_state"
SPEAKER_INVERSION_RESUME_CONTRACT_KEY = "speaker_inversion_resume_contract"

# 更新結果を変えないため、再開時に変更してよい学習設定
SPEAKER_INVERSION_RESUME_MUTABLE_TRAIN_FIELDS = frozenset(
    {
        "checkpoint_best_n",
        "log_every",
        "max_steps",
        "output_dir",
        "progress",
        "progress_all_ranks",
        "save_every",
        "speaker_inversion_init_embedding",
        "valid_every",
        "wandb_enabled",
        "wandb_entity",
        "wandb_mode",
        "wandb_project",
        "wandb_run_name",
    }
)


def speaker_inversion_trainer_state_path(path: str | Path) -> Path:
    """
    Speaker Inversion の埋め込みファイルに対応する学習再開用の状態ファイルのパスを返す。

    Args:
        path (str | Path): `.speaker.safetensors` のパス

    Returns:
        Path: 同じディレクトリの `.speaker.trainer.pt` のパス

    Raises:
        ValueError: パスが `.speaker.safetensors` で終わらない場合
    """

    embedding_path = Path(path)
    suffix = SPEAKER_INVERSION_SAFETENSORS_SUFFIX
    if not embedding_path.name.endswith(suffix):
        raise ValueError(f"Speaker Inversion checkpoint must end with {suffix}: {embedding_path}")
    stem = embedding_path.name[: -len(suffix)]
    return embedding_path.with_name(f"{stem}{SPEAKER_INVERSION_TRAINER_STATE_SUFFIX}")


def capture_rng_state() -> dict[str, Any]:
    """
    厳密な再開に必要な現在のプロセスの乱数状態を取得する。

    Returns:
        dict[str, Any]: `weights_only=True` で読める Python・NumPy・PyTorch の乱数状態
    """

    numpy_state = np.random.get_state()
    return {
        "python": random.getstate(),
        # weights_only=True で安全に読める基本型と Tensor だけへ変換する
        "numpy": {
            "bit_generator": numpy_state[0],
            "state": torch.from_numpy(numpy_state[1].copy()),
            "position": int(numpy_state[2]),
            "has_gauss": int(numpy_state[3]),
            "cached_gaussian": float(numpy_state[4]),
        },
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def restore_rng_state(payload: dict[str, Any]) -> None:
    """
    :func:`capture_rng_state` が取得した乱数状態を現在のプロセスへ戻す。

    Args:
        payload (dict[str, Any]): :func:`capture_rng_state` の戻り値

    Raises:
        ValueError: NumPy の乱数状態の形式が不正な場合
    """

    random.setstate(payload["python"])
    numpy_state = payload["numpy"]
    if not isinstance(numpy_state, dict):
        raise ValueError("Checkpoint NumPy rng_state must be a dictionary.")
    np.random.set_state(
        (
            str(numpy_state["bit_generator"]),
            numpy_state["state"].cpu().numpy(),
            int(numpy_state["position"]),
            int(numpy_state["has_gauss"]),
            float(numpy_state["cached_gaussian"]),
        )
    )
    torch.set_rng_state(payload["torch"])
    cuda_state = payload["cuda"]
    if cuda_state is not None and torch.cuda.is_available():
        # 保存時と現在の CUDA デバイス数が違うと set_rng_state_all が失敗するため戻さない
        saved_device_count = len(cuda_state)
        current_device_count = int(torch.cuda.device_count())
        if saved_device_count != current_device_count:
            warnings.warn(
                "Skipping CUDA RNG restore because device count changed: "
                f"checkpoint={saved_device_count} current={current_device_count}",
                stacklevel=2,
            )
        else:
            torch.cuda.set_rng_state_all(cuda_state)


def collect_rng_state(*, distributed: bool, rank: int, world_size: int) -> dict[str, Any]:
    """
    全 rank の乱数状態を集める。DDP では全 rank が呼ぶ集団通信である。

    Args:
        distributed (bool): 分散学習か
        rank (int): 現在の rank
        world_size (int): 分散プロセス数

    Returns:
        dict[str, Any]: rank ごとの乱数状態を持つ辞書
    """

    local_state = capture_rng_state()
    if not distributed:
        return {"version": 1, "world_size": 1, "rank_states": [local_state]}
    rank_states: list[dict[str, Any] | None] = [None for _ in range(world_size)]
    dist.all_gather_object(rank_states, local_state)
    return {
        "version": 1,
        "world_size": int(world_size),
        "rank_states": rank_states,
        "saved_by_rank": int(rank),
    }


def select_rng_state_for_rank(
    payload: dict[str, Any], *, distributed: bool, rank: int, world_size: int
) -> dict[str, Any] | None:
    """
    保存された状態から現在の rank の乱数状態を取り出す。

    Args:
        payload (dict[str, Any]): 学習再開用の状態ファイルの内容
        distributed (bool): 分散学習か
        rank (int): 現在の rank
        world_size (int): 分散プロセス数

    Returns:
        dict[str, Any] | None: 現在の rank の乱数状態 (保存されていなければ None)

    Raises:
        ValueError: 保存された乱数状態の形式が不正な場合、または分散プロセス数が異なる場合
    """

    state = payload.get(RNG_STATE_KEY)
    if state is None:
        return None
    if not isinstance(state, dict):
        raise ValueError("Checkpoint rng_state must be a dictionary when present.")
    rank_states = state.get("rank_states")
    if not isinstance(rank_states, list):
        raise ValueError("Checkpoint rng_state.rank_states must be a list.")
    expected_world_size = int(world_size) if distributed else 1
    if len(rank_states) != expected_world_size:
        raise ValueError(
            "Cannot restore rng_state with a different world_size: "
            f"checkpoint={len(rank_states)} current={expected_world_size}"
        )
    rank_state = rank_states[int(rank) if distributed else 0]
    if rank_state is not None and not isinstance(rank_state, dict):
        raise ValueError("Checkpoint rng_state for this rank must be a dictionary.")
    return rank_state


def build_speaker_inversion_resume_contract(
    train_cfg: TrainConfig, *, world_size: int
) -> dict[str, Any]:
    """
    Speaker Inversion の学習を同じ条件で再開するための条件を作る。

    Args:
        train_cfg (TrainConfig): 保存対象の学習設定
        world_size (int): 分散プロセス数

    Returns:
        dict[str, Any]: 学習再開用の状態ファイルへ保存する再開条件
    """

    # 保存間隔や出力先は更新結果を変えないため、再開後の変更を許可する
    train_contract = {
        field: value
        for field, value in asdict(train_cfg).items()
        if field not in SPEAKER_INVERSION_RESUME_MUTABLE_TRAIN_FIELDS and field != "manifest_path"
    }
    manifest_path = None
    manifest_sha256 = None
    if str(train_cfg.manifest_path).strip() != "":
        manifest_path = str(Path(train_cfg.manifest_path).expanduser().resolve())
        with Path(manifest_path).open("rb") as handle:
            manifest_sha256 = hashlib.file_digest(handle, "sha256").hexdigest()
    return {
        "manifest_path": manifest_path,
        "manifest_sha256": manifest_sha256,
        "train_config": train_contract,
        "world_size": int(world_size),
    }


def validate_speaker_inversion_resume_contract(
    payload: dict[str, Any], *, train_cfg: TrainConfig, world_size: int
) -> dict[str, Any]:
    """
    学習再開用の状態ファイルの再開条件と、現在の学習条件が一致することを検査する。

    Args:
        payload (dict[str, Any]): 学習再開用の状態ファイルの内容
        train_cfg (TrainConfig): 現在の学習設定
        world_size (int): 現在の分散プロセス数

    Raises:
        ValueError: 再開条件がない場合、または再現性に関わる条件が異なる場合

    Returns:
        dict[str, Any]: 次の保存にも使う検証済みの再開条件

    """

    saved_contract = payload.get(SPEAKER_INVERSION_RESUME_CONTRACT_KEY)
    if not isinstance(saved_contract, dict):
        raise ValueError(
            "Speaker Inversion resume checkpoint is missing its exact-resume contract."
        )
    current_contract = build_speaker_inversion_resume_contract(train_cfg, world_size=world_size)
    if saved_contract.get("world_size") != current_contract["world_size"]:
        raise ValueError(
            "Speaker Inversion resume world_size mismatch: "
            f"expected {saved_contract.get('world_size')!r}, "
            f"got {current_contract['world_size']!r}."
        )
    if saved_contract.get("manifest_sha256") != current_contract["manifest_sha256"]:
        raise ValueError(
            "Speaker Inversion resume manifest mismatch: "
            f"saved path {saved_contract.get('manifest_path')!r}, "
            f"current path {current_contract['manifest_path']!r}."
        )
    saved_train_config = saved_contract.get("train_config")
    if not isinstance(saved_train_config, dict):
        raise ValueError("Speaker Inversion resume contract has no train_config dictionary.")
    current_train_config: dict[str, Any] = current_contract["train_config"]
    if "sampling" not in saved_train_config:
        # v4 always trained on entire clips and stored the limit in max_latent_steps.
        saved_train_config = dict(saved_train_config)
        current_train_config = {
            **current_train_config,
            "caption_warmup": False,
            "caption_warmup_steps": 0,
            "fixed_target_full_mask": False,
            "fixed_target_latent_steps": None,
            "latent_length_bucket_size": 0,
            "pretrained_projector_warmup_steps": 0,
            "rf_loss_mode": "utterance_mean",
            "timestep_stratified": True,
        }
        sampling = current_train_config.pop("sampling")
        current_train_config["max_latent_steps"] = sampling["max_clip_frames"]
        saved_train_config["full_probability"] = 1.0
        current_train_config["full_probability"] = sampling["full_probability"]
        saved_train_config["tag_dropout"] = 0.0
        if saved_train_config.get("lr_scheduler") == "none":
            saved_train_config["min_lr_scale"] = current_train_config["min_lr_scale"]
        defaults = asdict(TrainConfig())
        for field in current_train_config.keys() - saved_train_config.keys():
            if field in defaults:
                saved_train_config[field] = defaults[field]
    else:
        # Earlier v5 trainers always detached duration conditions.
        saved_train_config = {"duration_backprop_to_condition": False, **saved_train_config}
    mismatches = sorted(
        field
        for field in saved_train_config.keys() | current_train_config.keys()
        if field not in saved_train_config
        or field not in current_train_config
        or saved_train_config[field] != current_train_config[field]
    )
    if mismatches:
        details = ", ".join(
            f"{field}: saved={saved_train_config.get(field)!r} "
            f"current={current_train_config.get(field)!r}"
            for field in mismatches
        )
        raise ValueError(f"Speaker Inversion resume train config mismatch: {details}.")
    return current_contract
