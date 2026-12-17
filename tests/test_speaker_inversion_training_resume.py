from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
import torch

from irodori_tts.config import TrainConfig
from irodori_tts.training.checkpoints import enforce_periodic_checkpoint_limit
from irodori_tts.training.speaker_inversion_resume import (
    SPEAKER_INVERSION_RESUME_CONTRACT_KEY,
    build_speaker_inversion_resume_contract,
    capture_rng_state,
    restore_rng_state,
    speaker_inversion_trainer_state_path,
    validate_speaker_inversion_resume_contract,
)


def _saved_contract(train_cfg: TrainConfig, *, world_size: int = 1) -> dict[str, Any]:
    """
    学習再開用の状態ファイルに保存される再開条件だけを持つ内容を作る。

    Args:
        train_cfg (TrainConfig): 保存時の学習設定
        world_size (int): 保存時の分散プロセス数

    Returns:
        dict[str, Any]: 再開条件を持つ状態ファイルの内容
    """

    return {
        SPEAKER_INVERSION_RESUME_CONTRACT_KEY: build_speaker_inversion_resume_contract(
            train_cfg, world_size=world_size
        )
    }


def _speaker_inversion_config(manifest_path: Path) -> TrainConfig:
    """
    再開条件の検査に使う Speaker Inversion の学習設定を作る。

    Args:
        manifest_path (Path): 学習マニフェストのパス

    Returns:
        TrainConfig: Speaker Inversion を有効にした学習設定
    """

    return TrainConfig(
        manifest_path=str(manifest_path),
        speaker_inversion_enabled=True,
        speaker_inversion_tokens=4,
        learning_rate=0.05,
        output_dir=str(manifest_path.parent / "run"),
    )


def test_exact_resume_contract_rejects_manifest_and_training_changes(tmp_path: Path) -> None:
    """データと更新内容を変える変更は、学習状態を復元する前に拒否する。"""

    manifest_path = tmp_path / "manifest.jsonl"
    manifest_path.write_text('{"latent_path":"a.pt","text":"a"}\n', encoding="utf-8")
    train_cfg = _speaker_inversion_config(manifest_path)
    payload = _saved_contract(train_cfg)

    validate_speaker_inversion_resume_contract(payload, train_cfg=train_cfg, world_size=1)
    for changed in (
        replace(train_cfg, learning_rate=0.01),
        replace(train_cfg, speaker_inversion_tokens=8),
        replace(train_cfg, seed=1),
        replace(train_cfg, batch_size=train_cfg.batch_size * 2),
    ):
        with pytest.raises(ValueError, match="train config mismatch"):
            validate_speaker_inversion_resume_contract(payload, train_cfg=changed, world_size=1)

    # 同じパスでも内容が変わったマニフェストは、データの順序と抽選が変わるため拒否する
    manifest_path.write_text('{"latent_path":"b.pt","text":"b"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="manifest mismatch"):
        validate_speaker_inversion_resume_contract(payload, train_cfg=train_cfg, world_size=1)


def test_exact_resume_contract_allows_operational_changes(tmp_path: Path) -> None:
    """出力先・ログ・保存間隔・学習の長さは、再開後に変更できる。"""

    manifest_path = tmp_path / "manifest.jsonl"
    manifest_path.write_text('{"latent_path":"a.pt","text":"a"}\n', encoding="utf-8")
    train_cfg = _speaker_inversion_config(manifest_path)
    payload = _saved_contract(train_cfg)

    # 同じ内容のマニフェストを別の場所へ置いても再開できる
    moved_manifest = tmp_path / "moved.jsonl"
    moved_manifest.write_bytes(manifest_path.read_bytes())
    validate_speaker_inversion_resume_contract(
        payload,
        train_cfg=replace(
            train_cfg,
            manifest_path=str(moved_manifest),
            output_dir=str(tmp_path / "resumed"),
            log_every=1,
            save_every=7,
            max_steps=train_cfg.max_steps * 2,
            checkpoint_best_n=1,
        ),
        world_size=1,
    )


def test_exact_resume_contract_checks_duration_backprop_to_condition(tmp_path: Path) -> None:
    """持続時間の損失を話者トークンへ流すかは更新内容を変えるため、保存時の値でだけ再開できる。"""

    manifest_path = tmp_path / "manifest.jsonl"
    manifest_path.write_text('{"latent_path":"a.pt","text":"a"}\n', encoding="utf-8")
    train_cfg = _speaker_inversion_config(manifest_path)
    backprop_cfg = replace(train_cfg, duration_backprop_to_condition=True)
    for saved_cfg, other_cfg in ((train_cfg, backprop_cfg), (backprop_cfg, train_cfg)):
        payload = _saved_contract(saved_cfg)
        validate_speaker_inversion_resume_contract(payload, train_cfg=saved_cfg, world_size=1)
        with pytest.raises(ValueError):
            validate_speaker_inversion_resume_contract(payload, train_cfg=other_cfg, world_size=1)

    # この設定を持たない契約は、持続時間の損失を常に切り離していた学習の記録である
    payload = _saved_contract(train_cfg)
    del payload[SPEAKER_INVERSION_RESUME_CONTRACT_KEY]["train_config"][
        "duration_backprop_to_condition"
    ]
    validate_speaker_inversion_resume_contract(payload, train_cfg=train_cfg, world_size=1)
    with pytest.raises(ValueError):
        validate_speaker_inversion_resume_contract(payload, train_cfg=backprop_cfg, world_size=1)


def test_exact_resume_contract_rejects_world_size_change(tmp_path: Path) -> None:
    """プロセス数の変更は、データの分割と乱数の系列を変えるため拒否する。"""

    manifest_path = tmp_path / "manifest.jsonl"
    manifest_path.write_text('{"latent_path":"a.pt","text":"a"}\n', encoding="utf-8")
    train_cfg = _speaker_inversion_config(manifest_path)
    with pytest.raises(ValueError, match="world_size mismatch"):
        validate_speaker_inversion_resume_contract(
            _saved_contract(train_cfg, world_size=2), train_cfg=train_cfg, world_size=1
        )
    with pytest.raises(ValueError, match="exact-resume contract"):
        validate_speaker_inversion_resume_contract({}, train_cfg=train_cfg, world_size=1)


def test_rng_state_round_trip_restores_all_cpu_generators() -> None:
    """Python・NumPy・PyTorch の乱数を、保存した位置から再開する。"""

    import random

    import numpy as np

    torch.manual_seed(42)
    random.seed(42)
    np.random.seed(42)
    state = capture_rng_state()
    expected = (random.random(), float(np.random.rand()), torch.rand(3))

    random.random()
    np.random.rand()
    torch.rand(3)
    restore_rng_state(state)
    actual = (random.random(), float(np.random.rand()), torch.rand(3))

    assert actual[:2] == expected[:2]
    torch.testing.assert_close(actual[2], expected[2], rtol=0, atol=0)


def test_speaker_inversion_retention_removes_matching_trainer_state(tmp_path: Path) -> None:
    """古い埋め込みを世代整理で消すときは、対応する学習再開用の状態ファイルも消す。"""

    for step in (1, 2, 3):
        embedding_path = tmp_path / f"checkpoint_{step:07d}.speaker.safetensors"
        embedding_path.write_bytes(b"embedding")
        speaker_inversion_trainer_state_path(embedding_path).write_bytes(b"state")

    enforce_periodic_checkpoint_limit(tmp_path, keep_count=1)

    assert sorted(path.name for path in tmp_path.iterdir()) == [
        "checkpoint_0000003.speaker.safetensors",
        "checkpoint_0000003.speaker.trainer.pt",
    ]
