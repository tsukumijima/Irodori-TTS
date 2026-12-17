"""Speaker Inversion: only the embedding is trained, on the model it will be used with."""

import tempfile
import unittest
from pathlib import Path

import torch
from safetensors.torch import save_file

from irodori_tts.checkpoint import build_export_config, build_export_metadata
from irodori_tts.codec import FRAMES_PER_SECOND
from irodori_tts.config import TrainConfig
from irodori_tts.model import TextToLatentRFDiT
from irodori_tts.training.checkpoint_init import load_run_base
from irodori_tts.training.cli import RunConfig
from irodori_tts.training.condition_dropout import draw_condition_dropout
from irodori_tts.training.freezing import freeze_for_speaker_inversion
from irodori_tts.training.step import StepContext, training_step
from tests.support import (
    batch,
    make_nonzero,
    save_base,
    save_v41_checkpoint,
    tiny_config,
    tiny_model,
    tiny_v4_model,
)


class SpeakerInversionTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(17)

    def test_speaker_inversion_updates_only_the_embedding(self):
        b = batch()
        model = TextToLatentRFDiT(tiny_config())
        make_nonzero(model)
        model.enable_speaker_inversion(num_tokens=2, init_std=0.01)
        freeze_for_speaker_inversion(model)
        b = draw_condition_dropout(
            b,
            "cpu",
            TrainConfig(speaker_inversion_enabled=True, voice_probability_with_reference=1),
        )
        y = model(batch=b, x_t=b["latent"], t=torch.full((2,), 0.5), latent_mask=b["latent_mask"])
        y.square().mean().backward()
        self.assertIsNotNone(model.speaker_inversion.embedding.grad)
        self.assertTrue(torch.isfinite(model.speaker_inversion.embedding.grad).all())
        gradient = model.speaker_inversion.embedding.grad
        assert gradient is not None
        self.assertGreater(gradient.abs().max().item(), 0)
        self.assertTrue(
            all(
                p.grad is None
                for name, p in model.named_parameters()
                if not name.startswith("speaker_inversion.")
            )
        )
        direct = {
            **b,
            "speaker_state_override": model.speaker_inversion.embedding.detach()[None],
            "speaker_mask_override": torch.ones(1, 2, dtype=torch.bool),
        }
        encoded = model.encode_conditions(direct)
        self.assertEqual(encoded.speaker.shape, (2, 2, model.cfg.speaker_dim))

    def test_duration_loss_contributes_to_the_speaker_update(self):
        for build in (tiny_model, tiny_v4_model):
            model = build(use_duration_predictor=True)
            make_nonzero(model)
            assert model.duration_predictor is not None
            # The predictor's zero-initialized layers block all gradients until trained.
            with torch.no_grad():
                for parameter in model.duration_predictor.parameters():
                    parameter.normal_(std=0.1)
            model.enable_speaker_inversion(num_tokens=2, init_std=0.02)
            freeze_for_speaker_inversion(model)
            embedding = model.speaker_inversion.embedding
            examples = batch()
            gradients = []
            duration_gradient = None
            for enabled in (False, True):
                config = TrainConfig(
                    precision="fp32",
                    speaker_inversion_enabled=True,
                    speaker_condition_dropout=0.0,
                    duration_speaker_dropout=0.0,
                    duration_backprop_to_condition=enabled,
                    duration_loss_weight=2.0,
                )
                context = StepContext(
                    train_cfg=config,
                    device=torch.device("cpu"),
                    use_bf16=False,
                    use_duration_predictor=True,
                    v4=model.is_v4,
                )
                model.zero_grad(set_to_none=True)
                torch.manual_seed(42)
                output = training_step(model, examples, context)
                if enabled:
                    (duration_gradient,) = torch.autograd.grad(
                        output.duration_loss, embedding, retain_graph=True
                    )
                    self.assertGreater(duration_gradient.abs().max().item(), 0)
                output.loss.backward()
                self.assertTrue(
                    all(p.grad is None for p in model.parameters() if p is not embedding)
                )
                assert embedding.grad is not None
                gradients.append(embedding.grad.clone())
            assert duration_gradient is not None
            torch.testing.assert_close(
                gradients[1] - gradients[0], config.duration_loss_weight * duration_gradient
            )


class SpeakerInversionBaseTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)

    def test_training_respects_the_base_reference_capacity(self):
        # A partial final patch contributes a token only on v5.
        frames = 9
        base = self.root / "base.safetensors"
        for model in (tiny_v4_model(), tiny_model()):
            config = build_export_config(model.cfg, {"ref_max_seconds": frames / FRAMES_PER_SECOND})
            save_file(model.state_dict(), str(base), metadata=build_export_metadata(config, None))
            _, mask = model.encode_speaker_condition(
                torch.randn(1, frames, model.cfg.latent_dim),
                torch.ones(1, frames, dtype=torch.bool),
            )
            capacity = int(mask.sum())
            for tokens in (capacity, capacity + 1):
                run = RunConfig(
                    model_cfg=model.cfg,
                    train_cfg=TrainConfig(
                        speaker_inversion_enabled=True, speaker_inversion_tokens=tokens
                    ),
                    init_checkpoint=str(base),
                    resume=None,
                    optimizer_explicit=False,
                )
                if tokens == capacity:
                    load_run_base(run)
                else:
                    with self.assertRaises(ValueError):
                        load_run_base(run)

    def test_speaker_inversion_refuses_the_v41_weights(self):
        def start(base, **model):
            run = RunConfig(
                model_cfg=tiny_config(**model),
                train_cfg=TrainConfig(speaker_inversion_enabled=True),
                init_checkpoint=str(self.root / base),
                resume=None,
                optimizer_explicit=False,
            )
            return load_run_base(run)

        save_base(self.root / "duration.pt", tiny_model(use_duration_predictor=True))
        save_v41_checkpoint(self.root / "v41.safetensors")
        # Only the embedding is saved: the v5 model made from the v4.1 weights would be lost.
        with self.assertRaisesRegex(ValueError, "Speaker Inversion needs a v5 base checkpoint"):
            start("v41.safetensors", text_special_tokens=[])
        start("duration.pt", use_duration_predictor=True)

    def test_speaker_inversion_refuses_to_add_a_duration_predictor(self):
        def start(base, **model):
            run = RunConfig(
                model_cfg=tiny_config(**model),
                train_cfg=TrainConfig(speaker_inversion_enabled=True),
                init_checkpoint=str(self.root / base),
                resume=None,
                optimizer_explicit=False,
            )
            return load_run_base(run)

        save_base(self.root / "rf.pt", tiny_model())
        save_base(self.root / "duration.pt", tiny_model(use_duration_predictor=True))
        # The predictor would be untrained and frozen, and the embedding file has no place
        # for it.
        with self.assertRaisesRegex(
            ValueError, "has no Duration Predictor.*use_duration_predictor to match the base"
        ):
            start("rf.pt", use_duration_predictor=True)
        start("rf.pt")
        start("duration.pt", use_duration_predictor=True)
        # The embedding is then trained without the predictor of the base, which it does
        # not need.
        start("duration.pt")
