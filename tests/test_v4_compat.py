"""The v4.1 compatibility: v4.1 checkpoints load as v4.1 models with their own tensor names,
behave as the v4.1 code did, and train, export and resume with the current code.

The expected tensor layout comes from :func:`tests.support.v41_layout`, written by hand after
the released v4.1-Small file and independently of the model code.
"""

import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from contextlib import nullcontext
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace

import torch
import yaml
from safetensors import safe_open
from safetensors.torch import save_file
from tokenizers import Tokenizer, models, pre_tokenizers
from torchdata.stateful_dataloader import StatefulDataLoader
from transformers import PreTrainedTokenizerFast

from irodori_tts.checkpoint import (
    V4_MAX_CLIP_FRAMES,
    InferenceDefaults,
    build_export_config,
    build_export_metadata,
    build_model,
    load_checkpoint,
    read_model_config,
)
from irodori_tts.config import TrainConfig, V4ModelConfig, merge_model_config_overrides
from irodori_tts.guidance import CfgGuidance
from irodori_tts.inference_runtime import InferenceRuntime, RuntimeKey, SamplingRequest
from irodori_tts.lora import apply_lora
from irodori_tts.model import TextToLatentRFDiT
from irodori_tts.request import check_model_family_inputs
from irodori_tts.rf import compute_time_schedule, sample_euler_rf_cfg
from irodori_tts.text_normalization import normalize_text, normalize_v4_text
from irodori_tts.tokenizer import encode_v4_text_conditions
from irodori_tts.training.condition_dropout import draw_condition_dropout
from irodori_tts.training.step import StepContext, training_step
from tests.support import (
    V41_INFERENCE_CONFIG,
    make_nonzero,
    save_tiny_backbone,
    save_v41_checkpoint,
    tiny_backbone_config,
    tiny_config,
    tiny_v4_model,
    v4_duration_predictor,
    v41_config,
    v41_layout,
)


def v4_batch(rows=2, *, caption=True, frames=12):
    """A collated batch of a tiny v4.1 model: text, caption (voice slot), reference."""
    voice_mask = torch.ones(rows, 3, dtype=torch.bool)
    if not caption:
        voice_mask.zero_()
    return {
        "text_ids": torch.tensor([[1, 2, 3, 4, 5]] * rows),
        "text_mask": torch.ones(rows, 5, dtype=torch.bool),
        "voice_ids": torch.tensor([[1, 10, 11]] * rows),
        "voice_mask": voice_mask,
        "style_ids": torch.zeros(rows, 1, dtype=torch.long),
        "style_mask": torch.zeros(rows, 1, dtype=torch.bool),
        "ref_latent": torch.randn(rows, 9, 4),
        "ref_mask": torch.ones(rows, 9, dtype=torch.bool),
        "prefix_latent": torch.zeros(rows, 1, 4),
        "prefix_mask": torch.zeros(rows, 1, dtype=torch.bool),
        "target_start": torch.zeros(rows, dtype=torch.long),
        "latent": torch.randn(rows, frames, 4),
        "latent_mask": torch.ones(rows, frames, dtype=torch.bool),
        "num_frames": torch.full((rows,), frames, dtype=torch.long),
    }


class V4ModelTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)

    def test_tensors_have_the_names_and_shapes_of_the_v4_weights(self):
        config = v41_config()
        layout = v41_layout(config, tiny_backbone_config(config["text_vocab_size"]).to_dict())
        model = tiny_v4_model()
        state = {name: tuple(tensor.shape) for name, tensor in model.state_dict().items()}
        self.assertEqual(state, {name: tuple(shape) for name, shape in layout.items()})
        self.assertTrue(model.is_v4)

    def test_parameters_are_registered_in_the_order_of_the_v4_code(self):
        # Optimizer state of a v4.1 training checkpoint is matched by position.
        model = tiny_v4_model()
        self.assertEqual(
            [name for name, _ in model.named_children()],
            [
                "pretrained_text_backbone",
                "text_encoder",
                "caption_encoder",
                "caption_norm",
                "speaker_encoder",
                "text_norm",
                "speaker_norm",
                "duration_predictor",
                "cond_module",
                "in_proj",
                "blocks",
                "out_norm",
                "out_proj",
            ],
        )
        self.assertEqual(
            [name for name, _ in model.blocks[0].attention.named_children()],
            [
                "wq",
                "wk",
                "wv",
                "wk_text",
                "wv_text",
                "wk_speaker",
                "wv_speaker",
                "wk_caption",
                "wv_caption",
                "gate",
                "wo",
                "q_norm",
                "k_norm",
            ],
        )
        self.assertEqual(
            [name for name, _ in v4_duration_predictor(model).named_parameters(recurse=False)],
            ["null_speaker", "null_caption"],
        )

    @torch.inference_mode()
    def test_reference_and_caption_reproduce_v4_sampling(self):
        # CPU output of the pre-v5 fork (4dd74c7) on the same tiny checkpoint and noise.
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.safetensors"
            save_v41_checkpoint(
                path,
                text_vocab_size=6,
                caption_vocab_size=6,
                text_add_bos=False,
                caption_add_bos=False,
            )
            model = build_model(load_checkpoint(path)).eval()
        inputs = v4_batch(rows=1, frames=4)
        inputs["voice_ids"] = torch.tensor([[1, 3, 5]])
        inputs["ref_latent"] = torch.linspace(-1, 1, 36).reshape(1, 9, 4)
        generated = sample_euler_rf_cfg(
            model,
            model.encode_conditions(inputs),
            inputs["latent_mask"],
            guidance=CfgGuidance(scale_text=3, scale_speaker=5, scale_voice=3, min_t_voice=0.5),
            initial_noise=torch.linspace(-1, 1, 16).reshape(1, 4, 4),
            num_steps=4,
            t_schedule_mode="sway",
        )
        expected = torch.tensor(
            [
                [-1.05638766, -0.74641395, -0.28858179, -0.80072284],
                [-0.56585962, -0.51918918, 0.22895104, -0.13628633],
                [-0.02312795, -0.31546170, 0.53009146, 0.55108339],
                [0.55713654, 0.16578510, 0.85649788, 1.14849997],
            ]
        )
        torch.testing.assert_close(generated[0], expected, rtol=1e-5, atol=1e-5)

    @torch.inference_mode()
    def test_v4_bfloat16_sampling_preserves_the_flow_time(self):
        model = tiny_v4_model().eval()
        make_nonzero(model)
        model.bfloat16()
        inputs = v4_batch(rows=1, frames=4)
        inputs["ref_latent"] = inputs["ref_latent"].bfloat16()
        conditions = model.encode_conditions(inputs)
        mask = inputs["latent_mask"]
        noise = torch.zeros_like(inputs["latent"], dtype=torch.bfloat16)
        # In v4 the sinusoidal embedding sees the full schedule, even for BF16 weights.
        time = compute_time_schedule(1, "linear", 0.0, model.device)[:1]
        velocity = model.velocity(noise, time, conditions, mask)
        generated = sample_euler_rf_cfg(
            model,
            conditions,
            mask,
            guidance=CfgGuidance(scale_text=0, scale_speaker=0, scale_voice=0),
            initial_noise=noise,
            num_steps=1,
        )
        torch.testing.assert_close(generated, noise - velocity * time[0])

    def test_v4_checkpoint_loads_exactly_and_exports_in_the_v4_format(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "v4.safetensors"
            state, config = save_v41_checkpoint(path)
            checkpoint = load_checkpoint(path)
            model = build_model(checkpoint)
            self.assertIsInstance(model.cfg, V4ModelConfig)
            for name, tensor in model.state_dict().items():
                torch.testing.assert_close(tensor, state[name], rtol=0, atol=0)
            self.assertEqual(checkpoint.train_config, V41_INFERENCE_CONFIG)
            # Written back in the format of the v4.1 code: its config keys, no v5 sections.
            exported = build_export_config(model.cfg, checkpoint.train_config)
            self.assertEqual(exported, {**config, **V41_INFERENCE_CONFIG})

    def test_v4_training_checkpoint_with_unset_limits_reads_the_defaults(self):
        # The v4.1 training config stored limits it did not set as null.
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "v4.pt"
            model = tiny_v4_model()
            torch.save(
                {
                    "model": model.state_dict(),
                    "model_config": asdict(model.cfg),
                    "train_config": {"max_text_len": 64, "max_caption_len": None},
                },
                path,
            )
            checkpoint = load_checkpoint(path)
            defaults = InferenceDefaults.from_train_config(checkpoint.train_config, v4=True)
            self.assertEqual((defaults.max_text_len, defaults.max_caption_len), (64, 512))
            self.assertEqual(defaults.max_clip_frames, 750)

    def test_model_sections_of_both_formats_are_told_apart(self):
        self.assertIsInstance(merge_model_config_overrides(v41_config(), "model"), V4ModelConfig)
        self.assertNotIsInstance(
            merge_model_config_overrides({"latent_dim": 4}, "model"), V4ModelConfig
        )
        with self.assertRaises(ValueError):
            merge_model_config_overrides({**v41_config(), "prefix_dim": 8}, "model")
        with self.assertRaises(ValueError):
            read_model_config({**v41_config(), "text_encoder_type": "scratch"})

    def test_reference_keeps_only_complete_patches_like_the_v4_encoder(self):
        # speaker_patch_size=4: frames past the last complete patch are not used.
        model = tiny_v4_model().eval()
        reference = torch.randn(1, 9, 4)
        with torch.no_grad():
            full, full_mask = model.encode_speaker_condition(
                reference, torch.ones(1, 9, dtype=torch.bool)
            )
            cut, cut_mask = model.encode_speaker_condition(
                reference[:, :8], torch.ones(1, 8, dtype=torch.bool)
            )
        torch.testing.assert_close(full, cut)
        torch.testing.assert_close(full_mask, cut_mask)

    @torch.inference_mode()
    def test_caption_is_encoded_in_the_voice_slot_with_the_shared_backbone(self):
        model = tiny_v4_model().eval()
        b = v4_batch()
        caption = model.encode_caption("voice", b["voice_ids"], b["voice_mask"])
        self.assertTrue(torch.equal(caption, model.encode_conditions(b).voice))
        # The v4.1 caption shares the backbone of the transcript.
        with torch.no_grad():
            model.pretrained_text_backbone.backbone.embeddings.tok_embeddings.weight.mul_(-1.0)
        changed = model.encode_caption("voice", b["voice_ids"], b["voice_mask"])
        self.assertFalse(torch.equal(changed, caption))
        with self.assertRaises(ValueError):
            model.encode_caption("style", b["voice_ids"], b["voice_mask"])

    def test_duration_predictor_uses_null_vectors_for_missing_conditions(self):
        model = tiny_v4_model().eval()
        # The conditioning starts at zero (adaRN zero init); fill it so conditions matter.
        with torch.no_grad():
            for parameter in v4_duration_predictor(model).parameters():
                parameter.normal_(std=0.2)
        batch = v4_batch(caption=False)
        other_caption = {**batch, "voice_ids": torch.tensor([[1, 20, 21]] * 2)}
        with torch.no_grad():
            first = model.duration_from_batch(batch)
            second = model.duration_from_batch(other_caption)
            with_caption = model.duration_from_batch(v4_batch(caption=True))
        # A masked caption is replaced by the learned null vector, whatever its tokens.
        torch.testing.assert_close(first, second)
        # A present caption is read and changes the prediction.
        self.assertTrue(torch.isfinite(with_caption).all())
        self.assertFalse(torch.equal(with_caption, first))
        # Token-sum: a longer text predicts more frames.
        longer = {**batch, "text_ids": torch.tensor([[1, 2, 3, 4, 5, 6, 7]] * 2)}
        longer["text_mask"] = torch.ones(2, 7, dtype=torch.bool)
        with torch.no_grad():
            self.assertTrue(bool((model.duration_from_batch(longer) > first).all()))

    def test_v4_normalization_differs_from_v5_where_v4_was_trained(self):
        text = "a　b;c—d"
        self.assertEqual(normalize_v4_text(text), "abcd")
        self.assertEqual(normalize_text(text), "a b;c—d")

    def test_v4_requests_take_one_caption_and_no_continuation(self):
        check_model_family_inputs(SamplingRequest(text="a", caption="low"), v4=True)
        with self.assertRaises(ValueError):
            check_model_family_inputs(SamplingRequest(text="a", voice_caption="low"), v4=True)
        with self.assertRaises(ValueError):
            check_model_family_inputs(
                SamplingRequest(text="a", original_text="b", continuation_latent="x.pt"),
                v4=True,
            )
        with self.assertRaises(ValueError):
            check_model_family_inputs(SamplingRequest(text="a", caption="low"), v4=False)
        # v4.1 guides its caption on the interval of the text and the speaker.
        guidance = SamplingRequest(text="a", cfg_scale_caption=2.5, cfg_min_t=0.4).v4_guidance()
        self.assertEqual((guidance.scale_voice, guidance.min_t_voice), (2.5, 0.4))
        self.assertEqual(guidance.scale_style, 0.0)

    def test_v4_captions_are_encoded_without_a_prefix(self):
        class Tokens:
            pad_token_id = 0

            def encode(self, text):
                return torch.tensor([1] + [len(word) for word in text.split()])

        out = encode_v4_text_conditions(
            Tokens(), ["a b", "c"], ["low voice", ""], max_text_len=8, max_caption_len=8
        )
        self.assertEqual(out["voice_ids"][0, out["voice_mask"][0]].tolist(), [1, 3, 5])
        self.assertFalse(out["voice_mask"][1].any())
        self.assertFalse(out["style_mask"].any())


class V4RuntimeTests(unittest.TestCase):
    def runtime(self):
        class Tokens:
            pad_token_id = 0

            def __init__(self):
                self.seen = []

            def encode(self, text):
                self.seen.append(text)
                return torch.ones(max(1, len(text.split())) + 1, dtype=torch.long)

        torch.manual_seed(0)
        model = tiny_v4_model().eval()
        runtime = object.__new__(InferenceRuntime)
        runtime._infer_lock = threading.RLock()
        runtime.key = RuntimeKey(checkpoint="unused", model_device="cpu")
        runtime.codec_device = runtime.model_device = torch.device("cpu")
        runtime._select_lora_adapter = lambda *args, **kwargs: nullcontext()
        runtime._load_speaker_embedding_condition = lambda **kwargs: (None, None)
        runtime.model = model
        runtime.model_cfg = model.cfg
        runtime._model_dtype = torch.float32
        runtime.train_cfg = dict(V41_INFERENCE_CONFIG)
        runtime.defaults = InferenceDefaults.from_train_config(runtime.train_cfg, v4=True)
        runtime.tokenizer = runtime.caption_tokenizer = Tokens()
        runtime.reading_lora = None
        runtime.watermarker = None
        runtime.codec = SimpleNamespace(
            sample_rate=50,
            model=SimpleNamespace(hop_length=2),
            decode_latent=lambda z: z[:, :, :1].transpose(1, 2).repeat_interleave(2, -1),
        )
        runtime._load_reference_latent = lambda *, batch_size, **kwargs: (
            torch.randn(batch_size, 10, 4),
            torch.ones(batch_size, 10, dtype=torch.bool),
        )
        return runtime

    def test_export_preserves_an_unlimited_v4_reference(self):
        runtime = self.runtime()
        config = build_export_config(runtime.model_cfg, {"ref_max_seconds": 0.0})
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.safetensors"
            save_file(
                runtime.model.state_dict(), str(path), metadata=build_export_metadata(config, None)
            )
            checkpoint = load_checkpoint(path)
        runtime.defaults = InferenceDefaults.from_train_config(checkpoint.train_config, v4=True)
        self.assertIsNone(runtime.max_speaker_tokens)

    def test_v4_synthesis_with_caption_reference_and_duration(self):
        runtime = self.runtime()
        seen = []
        encode_conditions = runtime.model.encode_conditions

        def record(batch, **options):
            seen.append(batch)
            return encode_conditions(batch, **options)

        runtime.model.encode_conditions = record
        request = SamplingRequest(
            text="雨　と雪",
            caption="low voice",
            ref_latent="ref.pt",
            num_steps=2,
            seed=1,
            num_candidates=2,
            trim_tail=False,
        )
        result = runtime.synthesize(request, log_fn=lambda _: None)
        self.assertEqual(len(result.audios), 2)
        self.assertTrue(all(torch.isfinite(audio).all() for audio in result.audios))
        # The text was normalized with the v4.1 rules; the caption has no "Voice: " prefix.
        self.assertIn("雨と雪", runtime.tokenizer.seen)
        self.assertIn("low voice", runtime.tokenizer.seen)
        self.assertFalse(any(text.startswith("Voice:") for text in runtime.tokenizer.seen))
        self.assertTrue(all(batch["voice_mask"].any() for batch in seen))
        # A shorter input to the predictor can change the rounded frame count in BF16.
        # Both passes must see the same padded transcript as in v4 training.
        self.assertEqual(seen[-1]["text_ids"].shape[1], runtime.defaults.max_text_len)
        for batch in seen[:-1]:
            torch.testing.assert_close(batch["text_ids"], seen[-1]["text_ids"])
            torch.testing.assert_close(batch["text_mask"], seen[-1]["text_mask"])
        # The speaker condition captured from the generated audio is reusable.
        captured = runtime.synthesize(
            replace(request, capture_generated_speaker_condition=True, num_candidates=1),
            log_fn=lambda _: None,
        ).speaker_condition
        self.assertIsNotNone(captured)
        reused = runtime.synthesize(
            replace(request, ref_latent=None, speaker_condition_override=captured),
            log_fn=lambda _: None,
        )
        self.assertTrue(torch.isfinite(reused.audio).all())

    def test_v4_runtime_rejects_v5_conditions(self):
        runtime = self.runtime()
        with self.assertRaises(ValueError):
            runtime.synthesize(SamplingRequest(text="a", voice_caption="low"), log_fn=None)

    def test_v4_input_limits_and_token_counts_follow_the_synthesis_rules(self):
        runtime = self.runtime()
        limits = runtime.input_limits
        self.assertEqual(
            (limits.max_text_tokens, limits.max_caption_tokens),
            (V41_INFERENCE_CONFIG["max_text_len"], V41_INFERENCE_CONFIG["max_caption_len"]),
        )
        self.assertEqual((limits.max_voice_tokens, limits.max_style_tokens), (0, 0))
        self.assertEqual(limits.max_speaker_tokens, runtime.max_speaker_tokens)
        self.assertEqual(limits.max_seconds, V4_MAX_CLIP_FRAMES * 2 / 50)

        counts = runtime.count_input_tokens("雨　と雪", " low voice ")
        # The text is normalized with the v4.1 rules; the caption keeps its spaces and has no
        # prefix, exactly as synthesis tokenizes it.
        self.assertEqual(runtime.tokenizer.seen, ["雨と雪", " low voice "])
        self.assertEqual((counts.text_tokens, counts.caption_tokens), (2, 3))
        self.assertEqual((counts.voice_tokens, counts.style_tokens), (0, 0))
        self.assertEqual(runtime.count_input_tokens("", "  ").caption_tokens, 0)
        with self.assertRaises(ValueError):
            runtime.count_input_tokens("a", voice_caption="low")

    def fixed_reference_runtime(self):
        runtime = self.runtime()
        reference = torch.randn(1, 10, 4)
        runtime._load_reference_latent = lambda *, batch_size, **kwargs: (
            reference.repeat(batch_size, 1, 1),
            torch.ones(batch_size, 10, dtype=torch.bool),
        )
        return runtime

    def test_v4_caption_condition_override_reproduces_the_caption(self):
        runtime = self.fixed_reference_runtime()
        make_nonzero(runtime.model)
        request = SamplingRequest(
            text="雨と雪",
            caption="low voice",
            ref_latent="ref.pt",
            num_steps=2,
            seed=1,
            trim_tail=False,
        )
        condition = runtime.encode_caption_condition("low voice")
        self.assertEqual(condition.state.shape[:2], condition.mask.shape)
        self.assertEqual(
            int(condition.mask.sum()),
            runtime.count_input_tokens("雨と雪", caption="low voice").caption_tokens,
        )

        def synthesize(**changes):
            return runtime.synthesize(replace(request, **changes), log_fn=lambda _: None).audio

        from_caption = synthesize()
        override = {
            "caption_state_override": condition.state,
            "caption_mask_override": condition.mask,
        }
        self.assertTrue(torch.equal(synthesize(caption=None, **override), from_caption))
        # The override replaces the encoded caption: an edited state changes the audio, and
        # without any caption the audio differs as well.
        edited = {**override, "caption_state_override": condition.state * 3.0}
        self.assertFalse(torch.equal(synthesize(**edited), from_caption))
        self.assertFalse(torch.equal(synthesize(caption=None), from_caption))

        with self.assertRaises(ValueError):
            synthesize(caption_state_override=condition.state)
        with self.assertRaises(ValueError):
            synthesize(
                caption_state_override=condition.state.repeat(2, 1, 1),
                caption_mask_override=condition.mask.repeat(2, 1),
            )
        with self.assertRaises(ValueError):
            runtime.encode_caption_condition("  ")

        # The token limit applies to the override, even if the unused caption is longer.
        from irodori_tts.limits import InputLimitExceededError

        one_token_state = condition.state[:, :1, :]
        one_token_mask = condition.mask[:, :1]
        self.assertGreater(
            synthesize(
                caption="low voice with extra words",
                caption_state_override=one_token_state,
                caption_mask_override=one_token_mask,
                max_caption_len=1,
            ).numel(),
            0,
        )
        with self.assertRaises(InputLimitExceededError):
            synthesize(
                caption=None,
                caption_state_override=condition.state,
                caption_mask_override=condition.mask,
                max_caption_len=max(1, condition.state.shape[1] - 1),
            )

    def test_v4_candidates_share_one_noise_stream_per_request(self):
        runtime = self.fixed_reference_runtime()
        make_nonzero(runtime.model)
        request = SamplingRequest(
            text="雨と雪",
            ref_latent="ref.pt",
            cfg_scale_speaker=0,
            seconds=1,
            num_candidates=2,
            num_steps=2,
            seed=7,
            trim_tail=False,
        )
        requests = [request, replace(request, seconds=2, num_candidates=3, seed=11)]
        results = runtime.synthesize_batch(requests)
        for req, result in zip(requests, results, strict=True):
            # With speaker guidance off, switching how the sampler drops the speaker must leave
            # every candidate on the same v4 noise stream, even in a padded batch.
            single = runtime.synthesize(replace(req, speaker_uncond_mode="noise"))
            torch.testing.assert_close(result.audios, single.audios)

    def test_v4_speaker_condition_override_reproduces_the_reference(self):
        runtime = self.fixed_reference_runtime()
        make_nonzero(runtime.model)
        request = SamplingRequest(
            text="雨と雪", ref_latent="ref.pt", num_steps=2, seed=1, trim_tail=False
        )
        condition = runtime.encode_speaker_condition(request)
        from_reference = runtime.synthesize(request, log_fn=lambda _: None).audio
        from_condition = runtime.synthesize(
            replace(request, ref_latent=None, speaker_condition_override=condition),
            log_fn=lambda _: None,
        ).audio
        self.assertTrue(torch.equal(from_condition, from_reference))
        edited = replace(condition, state=condition.state + 0.1)
        override = replace(request, speaker_condition_override=edited)
        adjusted = runtime.synthesize(override).audio
        self.assertFalse(torch.equal(adjusted, from_reference))
        from_embedding = replace(override, ref_latent=None, ref_embed="unused.speaker.safetensors")
        torch.testing.assert_close(runtime.synthesize(from_embedding).audio, adjusted)
        without_speaker = runtime.synthesize(
            replace(request, ref_latent=None), log_fn=lambda _: None
        )
        self.assertFalse(torch.equal(without_speaker.audio, from_reference))


class V4TrainingStepTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)

    def context(self, **changes):
        train_cfg = TrainConfig(precision="fp32", **changes)
        return StepContext(
            train_cfg=train_cfg,
            device=torch.device("cpu"),
            use_bf16=False,
            use_duration_predictor=True,
            v4=True,
        )

    def test_rf_step_trains_the_dit_and_the_duration_predictor_jointly(self):
        model = tiny_v4_model().train()
        output = training_step(model, v4_batch(), self.context())
        self.assertTrue(torch.isfinite(output.loss))
        self.assertGreater(output.duration_loss.item(), 0.0)
        output.loss.backward()
        attention = model.blocks[0].attention
        self.assertIsNotNone(attention.wk_caption.weight.grad)
        self.assertIsNotNone(v4_duration_predictor(model).token_out_proj.weight.grad)
        # The duration loss never reaches the condition encoders through the predictor.
        self.assertTrue(
            all(parameter.grad is not None for parameter in model.text_encoder.parameters())
        )

    def test_caption_and_reference_are_dropped_independently(self):
        batch = v4_batch(rows=64)
        kept = draw_condition_dropout(
            batch,
            "cpu",
            TrainConfig(caption_condition_dropout=0.0, speaker_condition_dropout=0.0),
            v4=True,
        )
        # Unlike a v5 voice caption, the v4.1 caption is used together with the reference.
        self.assertFalse(kept["voice_drop"].any())
        self.assertFalse(kept["speaker_drop"].any())
        dropped = draw_condition_dropout(
            batch,
            "cpu",
            TrainConfig(caption_condition_dropout=1.0, speaker_condition_dropout=0.0),
            v4=True,
        )
        self.assertTrue(dropped["voice_drop"].all())
        self.assertFalse(dropped["speaker_drop"].any())

    def test_lora_step_targets_the_caption_projections(self):
        model = tiny_v4_model()
        peft_model = apply_lora(
            model,
            TrainConfig(lora_enabled=True, lora_r=2, lora_alpha=2, lora_modules_to_save=None),
        )
        targeted = {name for name, _ in peft_model.named_modules() if name.endswith("lora_A")}
        self.assertTrue(any(".attention.wk_caption." in name for name in targeted))
        output = training_step(peft_model, v4_batch(), self.context(lora_enabled=True))
        output.loss.backward()
        lora_grads = [
            parameter.grad
            for name, parameter in peft_model.named_parameters()
            if "lora_" in name and parameter.requires_grad
        ]
        self.assertTrue(lora_grads)
        self.assertTrue(all(grad is not None for grad in lora_grads))


class V4CommandLineTests(unittest.TestCase):
    """train.py, convert_checkpoint_to_safetensors.py and inference on a tiny v4.1 model:
    RF training, export, LoRA, Duration Predictor training, Speaker Inversion and its exact
    resume from the .speaker.trainer.pt state."""

    def test_train_export_lora_duration_and_resumed_speaker_inversion(self):
        repository = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tokenizer = Tokenizer(
                models.WordLevel(
                    {"[PAD]": 0, "[UNK]": 1, "hello": 2, "world": 3, "low": 4, "calm": 5},
                    unk_token="[UNK]",
                )
            )
            tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
            PreTrainedTokenizerFast(
                tokenizer_object=tokenizer, pad_token="[PAD]", unk_token="[UNK]"
            ).save_pretrained(root / "tokenizer")
            save_tiny_backbone(root / "tokenizer", vocab_size=6)
            rows = []
            for index, frames in enumerate((30, 50, 90, 120)):
                torch.save(torch.randn(frames, 4), root / f"{index}.pt")
                rows.append(
                    {
                        "text": "hello world",
                        "caption": ["low", "calm"] if index % 2 else "low",
                        "latent_path": f"{index}.pt",
                        "num_frames": frames,
                        "speaker_id": "one",
                    }
                )
            del rows[3]["caption"]  # A row without a caption.
            manifest = root / "manifest.jsonl"
            manifest.write_text("\n".join(json.dumps(row) for row in rows) + "\n")
            model = v41_config(
                text_tokenizer_repo=str(root / "tokenizer"),
                caption_tokenizer_repo=str(root / "tokenizer"),
                text_vocab_size=6,
                caption_vocab_size=6,
                text_add_bos=False,
                caption_add_bos=False,
            )
            train = {
                "manifest_path": str(manifest),
                "batch_size": 2,
                "num_workers": 0,
                "max_steps": 1,
                "log_every": 1,
                "save_every": 1,
                "optimizer": "adamw",
                "precision": "fp32",
                "max_text_len": 16,
                "max_caption_len": 16,
                "tag_dropout": 0.0,
            }
            sampling = {"max_clip_frames": 120, "max_prefix_frames": 120, "full_probability": 1.0}

            def run(*args, check=True):
                result = subprocess.run(
                    [sys.executable, *args],
                    cwd=repository,
                    env={**os.environ, "OMP_NUM_THREADS": "2"},
                    text=True,
                    capture_output=True,
                    timeout=240,
                )
                if check:
                    self.assertEqual(result.returncode, 0, result.stdout + "\n" + result.stderr)
                return result

            def config(name, **changes):
                path = root / f"{name}.yaml"
                train_section = {**train, "output_dir": str(root / name), **changes}
                path.write_text(
                    yaml.safe_dump({"model": model, "train": train_section, "sampling": sampling})
                )
                return str(path)

            # RF training of the DiT and the Duration Predictor together, then export.
            run("train.py", "--config", config("rf"), "--device", "cpu")
            saved = torch.load(root / "rf/checkpoint_final.pt", map_location="cpu")
            self.assertEqual(saved["model_config"], model)
            run(
                "convert_checkpoint_to_safetensors.py",
                str(root / "rf/checkpoint_final.pt"),
                "--output",
                str(root / "export/model.safetensors"),
            )
            with safe_open(str(root / "export/model.safetensors"), "pt") as handle:
                header = json.loads(handle.metadata()["config_json"])
            self.assertEqual(
                header,
                {**model, "max_text_len": 16, "max_caption_len": 16, "ref_max_seconds": 120.0},
            )
            exported = str(root / "export/model.safetensors")

            run(
                "train.py",
                "--config",
                config("lora", lora_enabled=True, lora_r=2, lora_alpha=2),
                "--device",
                "cpu",
                "--init-checkpoint",
                exported,
            )
            run(
                "convert_checkpoint_to_safetensors.py",
                str(root / "lora/checkpoint_final"),
                "--output",
                str(root / "merged/model.safetensors"),
            )
            self.assertTrue(build_model(load_checkpoint(root / "merged/model.safetensors")).is_v4)
            run(
                "train.py",
                "--config",
                config("duration", train_mode="duration_only"),
                "--device",
                "cpu",
                "--init-checkpoint",
                exported,
            )

            # Resume before validation and cross an epoch boundary to exercise both RNGs.
            inversion = {
                "speaker_inversion_enabled": True,
                "speaker_inversion_tokens": 2,
                "batch_size": 1,
                "max_steps": 4,
                "valid_ratio": 0.25,
                "valid_every": 1,
                "learning_rate": 0.05,
            }
            run(
                "train.py",
                "--config",
                config("inversion", **inversion),
                "--device",
                "cpu",
                "--duration-backprop-to-condition",
                "--init-checkpoint",
                exported,
            )
            state = root / "inversion/checkpoint_0000001.speaker.trainer.pt"

            run(
                "train.py",
                "--config",
                config("resumed", **inversion),
                "--device",
                "cpu",
                "--resume",
                str(state),
            )

            def embedding(name):
                path = root / name / "checkpoint_final.speaker.safetensors"
                with safe_open(str(path), "pt") as handle:
                    return handle.get_tensor("speaker_embedding")

            torch.testing.assert_close(embedding("resumed"), embedding("inversion"), rtol=0, atol=0)
            # A resume that changes what the run optimizes is refused.
            rejected = run(
                "train.py",
                "--config",
                config("rejected", **{**inversion, "learning_rate": 0.01}),
                "--device",
                "cpu",
                "--resume",
                str(state),
                check=False,
            )
            self.assertNotEqual(rejected.returncode, 0)

            # Inference with the trained embedding and a caption.
            checkpoint = load_checkpoint(exported)
            v4_model = build_model(checkpoint).eval()
            self.assertIsInstance(v4_model, TextToLatentRFDiT)
            from irodori_tts.tokenizer import PretrainedTextTokenizer

            runtime = InferenceRuntime(
                key=RuntimeKey(checkpoint=exported, model_device="cpu"),
                model_cfg=v4_model.cfg,
                train_cfg=checkpoint.train_config,
                model=v4_model,
                tokenizer=PretrainedTextTokenizer.from_pretrained(
                    str(root / "tokenizer"), add_bos=False
                ),
                codec=SimpleNamespace(
                    sample_rate=50,
                    model=SimpleNamespace(hop_length=2),
                    decode_latent=lambda z: z[:, :, :1].transpose(1, 2).repeat_interleave(2, -1),
                ),
            )
            result = runtime.synthesize(
                SamplingRequest(
                    text="hello world",
                    caption="low",
                    ref_embed=str(root / "resumed/checkpoint_final.speaker.safetensors"),
                    seconds=1,
                    num_steps=2,
                    seed=3,
                    trim_tail=False,
                ),
                log_fn=lambda _: None,
            )
            self.assertEqual(result.audio.shape, (1, 50))
            self.assertTrue(torch.isfinite(result.audio).all())

    def test_legacy_v4_speaker_inversion_resume_contract(self):
        from irodori_tts.config import SamplingConfig, merge_dataclass_overrides
        from irodori_tts.training.speaker_inversion_resume import (
            SPEAKER_INVERSION_RESUME_CONTRACT_KEY,
            build_speaker_inversion_resume_contract,
            validate_speaker_inversion_resume_contract,
        )

        # 同梱の v4.1 Speaker Inversion レシピそのままの設定で旧契約と照合できることを検証する
        recipe_path = (
            Path(__file__).resolve().parents[1]
            / "configs"
            / "train_v4_small_speaker_inversion.yaml"
        )
        recipe = yaml.safe_load(recipe_path.read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as tmp:
            manifest = Path(tmp) / "manifest.jsonl"
            manifest.write_text('{"text": "hi", "latent_path": "a.pt", "num_frames": 10}\n')
            train_cfg = merge_dataclass_overrides(TrainConfig(), recipe["train"], "train")
            sampling = merge_dataclass_overrides(SamplingConfig(), recipe["sampling"], "sampling")
            train_cfg = replace(train_cfg, manifest_path=str(manifest), sampling=sampling)
            current = build_speaker_inversion_resume_contract(train_cfg, world_size=1)

            # 旧コードの同梱レシピが生成する実形式の契約 (v5 新設キーなし・min_lr_scale=0.1・旧固有キーあり)
            legacy_dropped_keys = {
                "sampling",
                "length_repeat",
                "tag_dropout",
                "voice_condition_dropout",
                "style_condition_dropout",
                "style_condition_dropout_tagged",
                "duration_voice_dropout",
                "duration_style_dropout",
                "max_voice_len",
                "max_style_len",
                "voice_probability_with_reference",
                "gradient_checkpointing_store_every",
                "pretrained_text_encoder_optimizer",
                "special_token_init",
                "teacher_checkpoint",
                "teacher_steps",
            }
            legacy_train = {
                key: value
                for key, value in current["train_config"].items()
                if key not in legacy_dropped_keys and not key.startswith("meanflow_")
            }
            legacy_train.update(
                {
                    "min_lr_scale": 0.1,
                    "max_latent_steps": 750,
                    "caption_warmup": False,
                    "caption_warmup_steps": 0,
                    "duration_backprop_to_condition": False,
                    "fixed_target_full_mask": False,
                    "fixed_target_latent_steps": None,
                    "latent_length_bucket_size": 0,
                    "pretrained_projector_warmup_steps": 0,
                    "rf_loss_mode": "utterance_mean",
                    "timestep_stratified": True,
                }
            )
            payload = {
                SPEAKER_INVERSION_RESUME_CONTRACT_KEY: {
                    "manifest_path": current["manifest_path"],
                    "manifest_sha256": current["manifest_sha256"],
                    "train_config": legacy_train,
                    "world_size": 1,
                }
            }
            # 同梱レシピの現行 TrainConfig で旧契約からの再開が受理される
            validate_speaker_inversion_resume_contract(payload, train_cfg=train_cfg, world_size=1)

            # max_latent_steps と max_clip_frames が食い違えば拒否される
            mismatched = replace(
                train_cfg,
                sampling=replace(train_cfg.sampling, max_clip_frames=500),
            )
            with self.assertRaises(ValueError):
                validate_speaker_inversion_resume_contract(
                    payload, train_cfg=mismatched, world_size=1
                )

            # 旧契約の duration_backprop_to_condition は、現行の設定と同じ値でだけ再開できる
            backprop_cfg = replace(train_cfg, duration_backprop_to_condition=True)
            with self.assertRaises(ValueError):
                validate_speaker_inversion_resume_contract(
                    payload, train_cfg=backprop_cfg, world_size=1
                )
            legacy_train["duration_backprop_to_condition"] = True
            validate_speaker_inversion_resume_contract(
                payload, train_cfg=backprop_cfg, world_size=1
            )
            with self.assertRaises(ValueError):
                validate_speaker_inversion_resume_contract(
                    payload, train_cfg=train_cfg, world_size=1
                )
            legacy_train["duration_backprop_to_condition"] = False

    def test_length_bucket_worker_seeds_and_training_noise(self):
        from irodori_tts.config import SamplingConfig
        from irodori_tts.tokenizer import PretrainedTextTokenizer
        from irodori_tts.training.data import build_training_data
        from irodori_tts.training.distributed import DistributedContext
        from tests.support import save_word_tokenizer, v41_config

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tok_dir = root / "tokenizer"
            save_word_tokenizer(tok_dir)
            rows = []
            for idx in range(4):
                latent_file = root / f"clip_{idx}.pt"
                torch.save(torch.randn(10 + idx, 4), latent_file)
                rows.append(
                    json.dumps(
                        {
                            "text": "hello world",
                            "caption": ["hello", "world"],
                            "latent_path": latent_file.name,
                            "num_frames": 10 + idx,
                            "speaker_id": "spk:0",
                        }
                    )
                )
            manifest = root / "manifest.jsonl"
            manifest.write_text("\n".join(rows) + "\n", encoding="utf-8")

            train_cfg = TrainConfig(
                manifest_path=str(manifest),
                batch_size=2,
                num_workers=1,
                length_bucket_enabled=True,
                length_bucket_window_batches=2,
                tag_dropout=0.0,
                valid_ratio=0.0,
                seed=123,
                sampling=SamplingConfig(
                    max_clip_frames=750,
                    max_prefix_frames=750,
                    min_frames=4,
                    full_probability=1.0,
                    start_probability=0.0,
                ),
            )
            tokenizer = PretrainedTextTokenizer.from_pretrained(str(tok_dir), add_bos=False)
            dist_ctx = DistributedContext(
                distributed=False,
                rank=0,
                local_rank=0,
                world_size=1,
                device=torch.device("cpu"),
            )
            for model_cfg in (read_model_config(v41_config()), tiny_config()):
                with self.subTest(model=type(model_cfg).__name__):
                    data = build_training_data(model_cfg, train_cfg, tokenizer, dist_ctx)
                    # Both trainers use the default worker seed stream with a grouped sampler
                    reference = StatefulDataLoader(
                        data.train_dataset,
                        sampler=data.train_sampler,
                        batch_size=train_cfg.batch_size,
                        num_workers=train_cfg.num_workers,
                        collate_fn=data.loader.collate_fn,
                    )
                    torch.manual_seed(999)
                    expected = next(iter(reference))
                    noise = torch.randn_like(expected["latent"])
                    torch.manual_seed(999)
                    actual = next(iter(data.loader))
                    for key in ("ref_latent", "voice_ids"):
                        torch.testing.assert_close(actual[key], expected[key])
                    torch.testing.assert_close(torch.randn_like(actual["latent"]), noise)

            # Recreating a Speaker Inversion iterator on resume must preserve training noise
            inversion = replace(train_cfg, speaker_inversion_enabled=True)
            data = build_training_data(
                read_model_config(v41_config()), inversion, tokenizer, dist_ctx
            )
            torch.manual_seed(999)
            before = torch.get_rng_state()
            next(iter(data.loader))
            self.assertTrue(torch.equal(before, torch.get_rng_state()))

    def test_v4_dataset_accepts_voice_captions_and_prepare_manifest_caption_column(self):
        import argparse

        import prepare_manifest
        from irodori_tts.config import SamplingConfig
        from irodori_tts.dataset import V4LatentTextDataset

        # prepare_manifest の --caption-column が caption フィールドを抽出することを確認する
        args = argparse.Namespace(
            text_column="text",
            text_normalize=True,
            model_family="v4",
            caption_column="caption",
            voice_caption_column=None,
            style_caption_column=None,
            speaker_columns=[],
            speaker_id_namespace="ds",
            audio_column="audio",
            min_sample_rate=0,
            max_seconds=None,
        )
        prepared = prepare_manifest._prepare_example(
            0,
            {
                "text": "「あれ――待って！　まだだよ」",
                "caption": "calm voice",
                "audio": {"array": torch.zeros(1600).numpy(), "sampling_rate": 16000},
            },
            args,
        )
        self.assertEqual(prepared.status, "ok")
        self.assertEqual(prepared.caption, "calm voice")
        self.assertEqual(prepared.text, "あれ待って!まだだよ")

        # v4.1 データセットは caption がない v5 形式の voice_captions 行からもキャプションを読み取れる
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            torch.save(torch.randn(10, 4), root / "a.pt")
            manifest = root / "manifest.jsonl"
            manifest.write_text(
                json.dumps(
                    {
                        "text": "hello",
                        "latent_path": "a.pt",
                        "num_frames": 10,
                        "voice_captions": ["warm tone"],
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            ds = V4LatentTextDataset(
                manifest_path=str(manifest),
                latent_dim=4,
                sampling=SamplingConfig(
                    max_clip_frames=750,
                    max_prefix_frames=750,
                    min_frames=4,
                    full_probability=1.0,
                    start_probability=0.0,
                ),
            )
            self.assertEqual(ds[0]["voice"], "warm tone")

    def test_reading_spans_inherit_runtime_split_rare_tokens(self):
        captured: dict[str, object] = {}

        class FakeReadingLoRA:
            def encode_two_pass_spliced(self, text, spans, **kwargs):
                captured["use_rare_token_split"] = kwargs["use_rare_token_split"]
                state = torch.zeros(1, 3, 4)
                mask = torch.ones(1, 3, dtype=torch.bool)
                return SimpleNamespace(
                    spliced_state=state,
                    spliced_mask=mask,
                    plain_state=state,
                    plain_mask=mask,
                    applied_spans=[],
                )

        runtime = InferenceRuntime.__new__(InferenceRuntime)
        runtime.key = RuntimeKey(checkpoint="unused", model_device="cpu", split_rare_tokens=True)
        runtime.model_device = torch.device("cpu")
        runtime._model_dtype = torch.float32
        runtime.reading_lora = FakeReadingLoRA()  # type: ignore[assignment]

        plan = SimpleNamespace(
            req=SamplingRequest(text="雨", use_rare_token_split=None),
            normalized_text="雨",
            reading_spans=[],
            max_text_len=64,
            num_candidates=1,
            condition_batch={},
            stage_timings=[],
        )
        runtime._encode_reading_spans(plan, log_fn=lambda _: None)  # type: ignore[arg-type]
        self.assertIs(captured["use_rare_token_split"], True)

    def test_gradio_v4_hides_and_drops_continuation_controls(self):
        import gradio_app

        values = {
            **gradio_app.REQUEST_DEFAULTS,
            "text": "hello",
            "seed": "",
            "duration_mode": gradio_app.DURATION_AUTO,
            "speaker_source": gradio_app.SPEAKER_NONE,
            "ref_wav": None,
            "ref_embed": None,
            "voice_caption": "",
            "style_caption": "",
            "caption": "calm",
            "continuation_enabled": True,
            "continuation_wav": "/tmp/original.wav",
            "original_text": "previous line",
        }

        req = gradio_app.build_request(values, is_v4=True)
        self.assertIsNone(req.continuation_wav)
        self.assertIsNone(req.original_text)

        updates = gradio_app.trait_updates(gradio_app.CheckpointTraits(is_v4=True), values)
        self.assertEqual(updates["continuation_enabled"]["visible"], False)
        self.assertEqual(updates["continuation_enabled"]["value"], False)
        self.assertEqual(updates["continuation_panel"]["visible"], False)
