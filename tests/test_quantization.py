"""The Linear layers each quantization profile selects on the model.

The expected sets are spelled out here, independently of the profile filters: a module
that is renamed or added drops out of a profile silently otherwise.
"""

import unittest
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file
from torchao.utils import is_MI300, is_sm_at_least_89

from irodori_tts.checkpoint import read_safetensors_metadata
from irodori_tts.quantization import (
    FLOAT8_DYNAMIC_ACTIVATION_VALUE_LB,
    INT4_CUDA_PACKING_FORMAT,
    QUANTIZATION_PROFILES,
    QUANTIZATION_TYPE_FLOAT8_DYNAMIC,
    QUANTIZATION_TYPE_INT4_WEIGHT_ONLY,
    QUANTIZATION_TYPE_INT8_WEIGHT_ONLY,
    flatten_quantized_state_dict,
    is_torchao_quantized_state_dict,
    normalize_quantization_type,
    quantize_model,
    unflatten_quantized_state_dict,
)
from tests.support import tiny_model, tiny_t5gemma2_model


# The tiny model has two diffusion blocks, one block per latent encoder and two backbone
# layers.
SELF_ATTENTION = [f"attention.{name}" for name in ("wq", "wk", "wv", "wo", "gate")]
MLP = [f"mlp.{name}" for name in ("w1", "w2", "w3")]
CONDITION_KV = [
    f"attention.w{kind}_{condition}"
    for condition in ("text", "speaker", "voice", "style", "latent")
    for kind in "kv"
]
CORE = [
    *(
        f"pretrained_{condition}_backbone.backbone.layers.{layer}.{name}"
        for condition in ("text", "caption")
        for layer in range(2)
        for name in ("attn.Wqkv", "attn.Wo", "mlp.Wi", "mlp.Wo")
    ),
    *(
        f"{encoder}_encoder.blocks.0.{name}"
        for encoder in ("speaker", "prefix")
        for name in SELF_ATTENTION + MLP
    ),
    *(
        f"blocks.{block}.{name}"
        for block in range(2)
        for name in SELF_ATTENTION + CONDITION_KV + MLP
    ),
]
# What `core` keeps in the compute precision: projectors, input/output projections, the
# timestep embeddings, AdaLN and the Duration Predictor.
KEPT_BY_CORE = (
    "text_encoder.",
    "caption_encoder.",
    "style_encoder.",
    "speaker_encoder.in_proj",
    "prefix_encoder.in_proj",
    "duration_predictor.",
    "cond_module.",
    "delta_cond_module.",
    "in_proj",
    "out_proj",
    "blocks.0.attention_adaln.",
    "blocks.0.mlp_adaln.",
    "blocks.1.attention_adaln.",
    "blocks.1.mlp_adaln.",
)


class QuantizationProfileTests(unittest.TestCase):
    def quantize(self, profile, flow):
        """(quantized module names, names of all Linear layers) of a tiny model."""
        model = tiny_model(use_duration_predictor=True, flow_parameterization=flow)
        linear = {
            name for name, module in model.named_modules() if isinstance(module, torch.nn.Linear)
        }
        model = model.eval().to(torch.bfloat16)
        return set(quantize_model(model, profile=profile)), linear

    def test_every_profile_is_pinned(self):
        self.assertEqual(QUANTIZATION_PROFILES, ("core", "all-linear"))

    def test_core_quantizes_the_transformer_stacks(self):
        self.assertEqual(len(CORE), len(set(CORE)))
        for flow in ("rf_velocity", "meanflow"):
            with self.subTest(flow=flow):
                quantized, linear = self.quantize("core", flow)
                self.assertEqual(quantized, set(CORE))
                kept = linear - quantized
                self.assertEqual(
                    {name for name in kept if not name.startswith(KEPT_BY_CORE)}, set()
                )
                self.assertEqual("delta_cond_module.0" in kept, flow == "meanflow")

    def test_core_quantizes_the_layers_of_a_t5gemma2_backbone(self):
        model = tiny_t5gemma2_model(use_duration_predictor=True)
        linear = {
            name for name, module in model.named_modules() if isinstance(module, torch.nn.Linear)
        }
        quantized = set(quantize_model(model.eval().to(torch.bfloat16), profile="core"))
        backbone = {
            f"pretrained_{condition}_backbone.backbone.layers.{layer}.{name}"
            for condition in ("text", "caption")
            for layer in range(2)
            for name in (
                *(f"self_attn.{projection}_proj" for projection in "qkvo"),
                *(f"mlp.{projection}_proj" for projection in ("gate", "up", "down")),
            )
        }
        self.assertEqual({name for name in quantized if "_backbone." in name}, backbone)
        # These are all the Linear layers of the backbones, and the rest is as with ModernBERT.
        self.assertEqual({name for name in linear if "_backbone." in name}, backbone)
        self.assertEqual(quantized - backbone, {name for name in CORE if "_backbone." not in name})

    def test_all_linear_quantizes_every_linear_layer(self):
        for flow in ("rf_velocity", "meanflow"):
            with self.subTest(flow=flow):
                quantized, linear = self.quantize("all-linear", flow)
                self.assertEqual(quantized, linear)
                self.assertIn("duration_predictor.token_out_proj", quantized)
                self.assertEqual("delta_cond_module.0" in quantized, flow == "meanflow")


class LinearModel(torch.nn.Module):
    """
    torchao の直列化試験に使う全結合層を提供する。
    """

    def __init__(
        self,
        *,
        device: torch.device,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        self.projection = torch.nn.Linear(128, 128, device=device, dtype=dtype)


def _round_trip_quantized_state(
    tmp_path: Path,
    *,
    model: LinearModel,
    quantization_type: str,
    packing_format: str | None = None,
) -> None:
    """
    1層の state dictionary を量子化して保存し、復元する。

    Args:
        tmp_path (Path): safetensors の保存先ディレクトリ。
        model (LinearModel): 量子化対象デバイス上のモデル。
        quantization_type (str): 検証する torchao の量子化形式。
        packing_format (str | None): デバイス固有の INT4 パッキング形式。
    """

    quantized_modules = quantize_model(
        model,
        quantization_type=quantization_type,
        profile="all-linear",
        target_device=next(model.parameters()).device,
    )
    flattened, metadata = flatten_quantized_state_dict(
        model.state_dict(),
        base_metadata={},
        quantization_type=quantization_type,
        profile="all-linear",
        compute_dtype=next(model.parameters()).dtype,
        quantized_modules=len(quantized_modules),
        int4_packing_format=packing_format,
    )
    checkpoint_path = tmp_path / "quantized.safetensors"
    save_file(flattened, checkpoint_path, metadata=metadata)

    restored, payload = unflatten_quantized_state_dict(
        load_file(checkpoint_path),
        metadata=read_safetensors_metadata(checkpoint_path),
    )

    assert payload["quantization_type"] == quantization_type
    assert is_torchao_quantized_state_dict(restored) is True
    if quantization_type == QUANTIZATION_TYPE_FLOAT8_DYNAMIC:
        assert payload["activation_value_lb"] == FLOAT8_DYNAMIC_ACTIVATION_VALUE_LB


def test_int8_quantized_state_round_trip(tmp_path: Path) -> None:
    """
    CPU の INT8 テンソルをチェックポイント経由で復元できることを確認する。
    """

    _round_trip_quantized_state(
        tmp_path,
        model=LinearModel(device=torch.device("cpu")),
        quantization_type=QUANTIZATION_TYPE_INT8_WEIGHT_ONLY,
    )


def test_dynamic_float8_quantized_state_round_trip(tmp_path: Path) -> None:
    if is_sm_at_least_89() or is_MI300():
        device = torch.device("cuda")
    elif torch.xpu.is_available():
        device = torch.device("xpu")
    else:
        pytest.skip("Dynamic FP8 requires CUDA compute capability 8.9+, MI300 or XPU")

    _round_trip_quantized_state(
        tmp_path,
        model=LinearModel(device=device, dtype=torch.bfloat16),
        quantization_type=normalize_quantization_type("float8-dynamic"),
    )


@pytest.mark.skipif(torch.cuda.is_available() is False, reason="CUDA is required for INT4 packing")
def test_cuda_int4_quantized_state_round_trip(tmp_path: Path) -> None:
    """
    CUDA の INT4 テンソルを指定のタイル形式で復元できることを確認する。
    """

    _round_trip_quantized_state(
        tmp_path,
        model=LinearModel(device=torch.device("cuda"), dtype=torch.bfloat16),
        quantization_type=QUANTIZATION_TYPE_INT4_WEIGHT_ONLY,
        packing_format=INT4_CUDA_PACKING_FORMAT,
    )
