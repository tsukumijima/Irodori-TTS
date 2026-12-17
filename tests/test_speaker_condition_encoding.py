from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from irodori_tts.inference_runtime import InferenceRuntime, RuntimeKey, SamplingRequest
from tests.support import make_nonzero, tiny_model


class _Tokens:
    """空白区切りの単語数だけトークンを返すテスト用トークナイザー。"""

    pad_token_id = 0

    def encode(self, text: str) -> torch.Tensor:
        """
        単語数に応じた固定 ID のトークン列を返す。

        Args:
            text (str): トークン化する文字列

        Returns:
            torch.Tensor: 長さが単語数 (最低1) のトークン ID 列
        """

        return torch.ones(max(1, len(text.split())), dtype=torch.long)


def _build_runtime(model: nn.Module) -> InferenceRuntime:
    """
    小型モデルと波形を latent の1チャンネル目から作るコーデックで推論ランタイムを作る。

    Args:
        model (nn.Module): 推論に使う小型の v5 モデル

    Returns:
        InferenceRuntime: 公開コンストラクターで作成したランタイム
    """

    return InferenceRuntime(
        key=RuntimeKey(checkpoint="unused", model_device="cpu"),
        model_cfg=model.cfg,
        train_cfg={"sampling": {"max_clip_frames": 200, "max_prefix_frames": 7}},
        model=model,
        tokenizer=_Tokens(),
        codec=SimpleNamespace(
            sample_rate=50,
            model=SimpleNamespace(hop_length=2),
            decode_latent=lambda z: z[:, :, :1].transpose(1, 2).repeat_interleave(2, -1),
        ),
    )


def test_precomputed_speaker_condition_reproduces_reference_synthesis(tmp_path: Path) -> None:
    """
    `encode_speaker_condition()` の結果を `speaker_condition_override` へ渡した合成が、
    同じ参照音声から合成した結果と一致することを検証する。

    話者状態の再利用は、呼び出し側が参照音声の再処理を省くための API であり、
    CFG の無条件側を含めて参照音声を渡した場合と同じ条件にならなければならない。

    Args:
        tmp_path (Path): 参照 latent を保存する一時ディレクトリ
    """

    torch.manual_seed(5)
    # 出力側のゼロ初期化を埋め、話者条件が生成結果へ届くモデルにする
    model = tiny_model().eval()
    make_nonzero(model)
    runtime = _build_runtime(model)
    reference_path = tmp_path / "reference.pt"
    torch.save(torch.randn(24, 4), reference_path)
    request = SamplingRequest(
        text="hello world",
        ref_latent=str(reference_path),
        seconds=1,
        num_steps=2,
        seed=3,
        trim_tail=False,
    )

    condition = runtime.encode_speaker_condition(request)
    assert condition.state.shape[0] == 1
    assert condition.mask.shape == condition.state.shape[:2]

    from_reference = runtime.synthesize(request, log_fn=lambda _: None)
    from_condition = runtime.synthesize(
        replace(request, ref_latent=None, speaker_condition_override=condition),
        log_fn=lambda _: None,
    )
    torch.testing.assert_close(from_condition.audio, from_reference.audio, rtol=0, atol=0)

    # 話者状態を持たない要求とは結果が異なる (話者条件が実際に効いている)
    without_speaker = runtime.synthesize(replace(request, ref_latent=None), log_fn=lambda _: None)
    assert not torch.equal(without_speaker.audio, from_reference.audio)


def test_encode_speaker_condition_uses_requested_lora_adapter_independent_of_order(
    tmp_path: Path,
) -> None:
    """
    話者条件の計算に要求ごとの LoRA が適用されることを検証する。
    続けてアダプターを指定せずに計算した結果は、ベースモデルの出力と比較する。

    Args:
        tmp_path (Path): LoRA アダプターを保存する一時ディレクトリ
    """

    from peft import LoraConfig, get_peft_model

    torch.manual_seed(7)
    base_model = tiny_model().eval()
    adapter_path = tmp_path / "speaker"
    adapted_model = get_peft_model(
        tiny_model(),
        LoraConfig(
            r=2,
            target_modules=r"speaker_encoder\.blocks\.\d+\.attention\.(wq|wk|wv|wo)",
            init_lora_weights=False,
        ),
    )
    adapted_model.save_pretrained(adapter_path)

    reference_path = tmp_path / "reference.pt"
    torch.save(torch.randn(24, 4), reference_path)
    runtime = _build_runtime(base_model)
    request = SamplingRequest(text="", ref_latent=str(reference_path))
    adapted_request = replace(request, lora_adapter=str(adapter_path))

    base_before = runtime.encode_speaker_condition(request)
    adapted_first = runtime.encode_speaker_condition(adapted_request)
    base_after = runtime.encode_speaker_condition(request)
    adapted_again = runtime.encode_speaker_condition(adapted_request)

    assert not torch.equal(adapted_first.state, base_before.state)
    torch.testing.assert_close(base_after.state, base_before.state, rtol=0, atol=0)
    torch.testing.assert_close(adapted_again.state, adapted_first.state, rtol=0, atol=0)


def test_validate_lora_adapter_targets_rejects_descendant_of_fixed_module(tmp_path: Path) -> None:
    """固定モジュールとして親を登録した場合、子孫層を対象とする LoRA も拒否する。"""

    from safetensors.torch import save_file

    from irodori_tts.lora import validate_lora_adapter_targets

    adapter_dir = tmp_path / "child_adapter"
    adapter_dir.mkdir()
    (adapter_dir / "adapter_config.json").write_text("{}", encoding="utf-8")
    save_file(
        {"base_model.model.blocks.0.attention.wq.lora_A.weight": torch.zeros(2, 4)},
        str(adapter_dir / "adapter_model.safetensors"),
    )

    fixed_block = nn.Module()
    with pytest.raises(ValueError, match=r"blocks\.0\.attention\.wq"):
        validate_lora_adapter_targets(str(adapter_dir), {"blocks.0": fixed_block})
    # 似た接頭辞でも別のモジュール (blocks.1 / blocks.00) は許可する
    validate_lora_adapter_targets(
        str(adapter_dir), {"blocks.1": fixed_block, "blocks.00": fixed_block}
    )


def test_speaker_inversion_embedding_above_reference_limit_is_rejected(tmp_path: Path) -> None:
    """
    学習時の参照音声の上限から作れる長さを超える Speaker Inversion 埋め込みを、切り詰めずに拒否する。

    Args:
        tmp_path (Path): 埋め込みを保存する一時ディレクトリ
    """

    from irodori_tts.limits import InputLimitExceededError
    from irodori_tts.speaker_inversion import save_speaker_inversion_safetensors

    torch.manual_seed(11)
    model = tiny_model().eval()
    runtime = _build_runtime(model)
    runtime.defaults = replace(runtime.defaults, max_ref_seconds=0.5)
    limit = runtime.max_speaker_tokens
    assert limit is not None
    request = SamplingRequest(text="hello", seconds=1, num_steps=1, seed=1, trim_tail=False)

    accepted_path = tmp_path / "accepted.speaker.safetensors"
    save_speaker_inversion_safetensors(
        accepted_path, {"speaker_embedding": torch.randn(limit, model.cfg.speaker_dim)}
    )
    runtime.synthesize(replace(request, ref_embed=str(accepted_path)), log_fn=lambda _: None)

    rejected_path = tmp_path / "rejected.speaker.safetensors"
    save_speaker_inversion_safetensors(
        rejected_path, {"speaker_embedding": torch.randn(limit + 1, model.cfg.speaker_dim)}
    )
    with pytest.raises(InputLimitExceededError, match=f"speaker_tokens={limit + 1}, limit={limit}"):
        runtime.synthesize(replace(request, ref_embed=str(rejected_path)), log_fn=lambda _: None)
