"""TTS training: the Trainer/CLI path and every mlx-audio family.

Families are checked on small randomly initialized models with prepared
examples; nothing downloads.
"""

import math
from dataclasses import dataclass

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
import pytest
from mlx.utils import tree_flatten

from mlx_vlm.train import parse_args
from mlx_vlm.trainer import CoreTrainingArgs, Trainer
from mlx_vlm.trainer.asr.models import sft_example
from mlx_vlm.trainer.common.model import prepare_model_for_training
from mlx_vlm.trainer.datasets.loading import RawSplit
from mlx_vlm.trainer.tts.models import (
    FAMILIES,
    flow_pair,
    frames_example,
    normalize_model,
)

pytest.importorskip("mlx_audio")


def config(tmp_path, iters, batch_size=2):
    return CoreTrainingArgs(
        batch_size=batch_size,
        iters=iters,
        steps_per_report=iters,
        steps_per_eval=iters,
        adapter_file=str(tmp_path / "adapters.safetensors"),
    )


# Trainer and CLI, with models that define the interface themselves

SEEN = []  # (audio, text, language) a model was asked to prepare


def codes(path):
    seed = int(path.rsplit("/", 1)[-1].split(".")[0])
    return np.random.default_rng(seed).integers(1, 6, size=(3 + seed, 2))


class TinyCodecLM(nn.Module):
    """Text tokens, then frames of two codebooks."""

    training_objective = "sft"

    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(8, 16)
        self.heads = [nn.Linear(16, 8) for _ in range(2)]

    def prepare_example(self, audio, text, language="en"):
        SEEN.append((audio, text, language))
        prompt = [[int(token), 0] for token in text.split()]
        return frames_example(prompt, codes(audio))

    def __call__(self, frames):
        hidden = self.embedding(frames).sum(axis=2)
        steps = hidden.shape[1]
        # A causal running mean keeps the toy model autoregressive.
        hidden = mx.cumsum(hidden, axis=1) / mx.arange(1, steps + 1)[None, :, None]
        return [head(hidden) for head in self.heads]

    def forward_logits(self, input_ids):
        return self(input_ids)


class TinyFlow(nn.Module):
    training_objective = "flow"

    def __init__(self):
        super().__init__()
        self.text = nn.Embedding(8, 4)
        self.velocity = nn.Linear(9, 4)

    def prepare_example(self, audio, text, language="en"):
        latents = codes(audio).astype(np.float32).repeat(2, axis=1) / 5
        return {"input_ids": [int(token) for token in text.split()], "latents": latents}

    def forward_logits(self, input_ids, latents):
        x_t, t, velocity = flow_pair(latents[None])
        text = mx.broadcast_to(self.text(input_ids).mean(0), x_t.shape)
        time = mx.broadcast_to(t[:, None, None], x_t.shape[:2] + (1,))
        return self.velocity(mx.concatenate([x_t, text, time], axis=-1)), velocity


def rows(base_path=None):
    texts = ["1 2", "3", "2 1 3", "4"]
    return RawSplit(
        [{"audio": f"audio/{i}.wav", "text": text} for i, text in enumerate(texts)],
        base_path,
    )


def test_sft_trains_audio_frames_from_speech_rows(tmp_path):
    SEEN.clear()
    trainer = Trainer(
        TinyCodecLM(),
        config(tmp_path, 40),
        task="tts",
        train_dataset=rows(tmp_path),
        eval_dataset=rows(tmp_path),
        dataset_config={"language": "de"},
        optimizer=optim.Adam(learning_rate=0.05),
    )
    before = trainer.evaluate()
    assert trainer.train()["val_loss"] < before["val_loss"]
    # Every codebook entry of every audio frame is a target, prompts are not.
    assert before["val_num_tokens"] == 2 * sum(3 + i for i in range(4))
    assert SEEN[0] == (str(tmp_path / "audio/0.wav"), "1 2", "de")


def test_flow_is_selected_by_the_model(tmp_path):
    trainer = Trainer(
        TinyFlow(),
        config(tmp_path, 60),
        task="tts",
        train_dataset=rows(),
        eval_dataset=rows(),
        optimizer=optim.Adam(learning_rate=0.05),
    )
    mx.random.seed(0)
    before = trainer.evaluate()
    trainer.train()
    mx.random.seed(0)
    assert trainer.evaluate()["val_loss"] < before["val_loss"]
    assert before["val_num_frames"] == sum(3 + i for i in range(4))


def test_requested_algorithm_must_match_the_model():
    with pytest.raises(ValueError, match="trains with 'flow'"):
        Trainer(TinyFlow(), task="tts", algorithm="sft", train_dataset=rows())


def test_cli_leaves_the_objective_to_the_model():
    args, settings = parse_args(["--model", "unused", "--task", "tts"])
    assert args.algorithm is None and type(settings) is CoreTrainingArgs


def test_flow_pair_follows_either_direction():
    clean = mx.ones((2, 3, 4))
    x_t, t, velocity = flow_pair(clean)
    assert mx.allclose(x_t + (1 - t[:, None, None]) * velocity, clean).item()
    x_t, t, velocity = flow_pair(clean, noise_at_one=True)
    assert mx.allclose(x_t - t[:, None, None] * velocity, clean).item()


def test_unknown_and_untrainable_models_are_rejected():
    with pytest.raises(ValueError, match="no training normalization"):
        normalize_model(nn.Linear(2, 2))
    native = TinyFlow()
    assert normalize_model(native) is native
    reasons = {name for name, family in FAMILIES.items() if isinstance(family, str)}
    assert all(FAMILIES[name] for name in reasons)


# Every mlx-audio family, on a small random model


@dataclass
class Case:
    model: nn.Module  # as mlx-audio loads it
    example: dict  # prepare_example's output
    trained_prefix: str = ""  # a core parameter the loss must reach
    scored: int = 0  # codebook columns the heads score (0: one token stream)


def tokens(length, vocab, start=0, columns=0, seed=0):
    shape = (length, columns) if columns else (length,)
    return np.random.default_rng(seed).integers(start, vocab, size=shape)


def llama():
    from mlx_audio.lm.models.llama import Model, ModelArgs

    model = Model(
        ModelArgs(
            model_type="llama",
            hidden_size=16,
            num_hidden_layers=1,
            intermediate_size=32,
            num_attention_heads=2,
            rms_norm_eps=1e-5,
            vocab_size=32,
        )
    )
    return Case(model, sft_example(tokens(5, 16), tokens(9, 32, 16)), "model.layers")


def sesame():
    from mlx.nn import Module
    from mlx_audio.tts.models.sesame.sesame import Model, SesameModel

    llama = dict(
        attention_bias=False,
        attention_dropout=0.0,
        head_dim=8,
        hidden_act="silu",
        initializer_range=0.02,
        intermediate_size=32,
        max_position_embeddings=64,
        mlp_bias=False,
        num_attention_heads=2,
        num_hidden_layers=1,
        num_key_value_heads=2,
        rms_norm_eps=1e-5,
        rope_scaling={"factor": 1.0, "rope_type": "default"},
        rope_theta=10000,
        use_cache=True,
    )
    core = SesameModel(
        dict(
            llama,
            model_type="csm",
            backbone_flavor=None,
            decoder_flavor=None,
            text_vocab_size=32,
            audio_vocab_size=16,
            audio_num_codebooks=4,
            hidden_size=16,
            vocab_size=16,
            depth_decoder_config=dict(
                llama,
                backbone_hidden_size=16,
                hidden_size=16,
                model_type="csm_depth",
                num_codebooks=4,
                vocab_size=16,
            ),
        )
    )
    core.audio_head = mx.random.normal(core.audio_head.shape) * 0.1
    # The real constructor downloads Mimi and a tokenizer.
    model = Model.__new__(Model)
    Module.__init__(model)
    model.model = core
    text, audio = tokens(4, 32, columns=5), tokens(6, 16, columns=5)
    text[:, :4], audio[:, 4] = 0, 0
    frames = np.concatenate([text, audio])
    frame_mask = np.zeros(frames.shape, dtype=bool)
    frame_mask[:4, 4], frame_mask[4:, :4] = True, True
    completion = np.zeros(frames.shape, dtype=np.int32)
    completion[4:, :4] = 1
    example = dict(input_ids=frames, completion_mask=completion, frame_mask=frame_mask)
    return Case(model, example, "decoder.layers", scored=4)


def longcat_audiodit():
    from mlx_audio.tts.models.longcat_audiodit.config import (
        ModelConfig,
        TextEncoderConfig,
        VaeConfig,
    )
    from mlx_audio.tts.models.longcat_audiodit.longcat_audiodit import Model

    model = Model(
        ModelConfig(
            dit_dim=16,
            dit_depth=2,
            dit_heads=2,
            dit_ff_mult=2.0,
            dit_text_dim=8,
            repa_dit_layer=1,
            latent_dim=4,
            latent_hop=8,
            vae_config=VaeConfig(
                channels=4,
                c_mults=[1, 2],
                strides=[2, 4],
                latent_dim=4,
                encoder_latent_dim=8,
                downsampling_ratio=8,
            ),
            text_encoder_config=TextEncoderConfig(
                vocab_size=32,
                d_model=8,
                d_kv=4,
                d_ff=16,
                num_layers=1,
                num_heads=2,
                relative_attention_num_buckets=8,
                relative_attention_max_distance=16,
            ),
        )
    )
    # The VAE encodes a waveform the way prepare_example does.
    latents = model.encode_prompt_audio(mx.random.normal((1, 160)))[0][0]
    example = dict(input_ids=tokens(5, 32), latents=latents)
    return Case(model, example, "blocks")


CASES = {
    builder.__name__: builder
    for builder in (
        llama,
        sesame,
        longcat_audiodit,
    )
}


def test_every_trainable_family_has_a_random_model():
    trainable = {name for name, family in FAMILIES.items() if not isinstance(family, str)}
    # Families sharing one adapter (llama and qwen3) need one model.
    shared = {"qwen3"}
    assert set(CASES) == trainable - shared


def _arrays(example):
    return {key: mx.array(value) for key, value in example.items()}


@pytest.mark.parametrize("family", sorted(CASES))
def test_family_is_causal_reaches_the_core_and_trains_with_lora(family, tmp_path):
    mx.random.seed(0)
    check_family(CASES[family](), tmp_path)


def check_family(case, tmp_path):
    """Logits are causal, gradients reach the core, and LoRA lowers the loss."""
    model = normalize_model(case.model)
    example = _arrays(case.example)

    if model.training_objective == "sft":
        ids = example["input_ids"][None]
        inputs = {
            k: v for k, v in example.items() if k not in ("input_ids", "completion_mask")
        }
        logits = model.forward_logits(input_ids=ids, **inputs)
        heads = logits if isinstance(logits, list) else [logits]
        assert all(head.shape[:2] == ids.shape[:2] for head in heads)
        # Teacher forcing: the last scored entry of the last token or frame
        # must not change any earlier position's logits.
        index = (0, -1) if ids.ndim == 2 else (0, -1, case.scored - 1)
        changed = ids.at[index].add(1)
        again = model.forward_logits(input_ids=changed, **inputs)
        again = again if isinstance(again, list) else [again]
        for before, after in zip(heads, again):
            assert mx.allclose(before[:, :-1], after[:, :-1], atol=1e-4).item()

    inputs = {k: v for k, v in example.items() if k != "completion_mask"}
    if model.training_objective == "sft":
        inputs["input_ids"] = inputs["input_ids"][None]

    def total(m):
        output = m.forward_logits(**inputs)
        output = output[0] if isinstance(output, tuple) else output
        heads = output if isinstance(output, list) else [output]
        return sum(head.astype(mx.float32).sum() for head in heads)

    _, grads = nn.value_and_grad(model, total)(model)
    assert any(
        mx.abs(gradient).sum().item() > 0
        for name, gradient in tree_flatten(grads)
        if name.startswith(case.trained_prefix)
    )

    data = [case.example, case.example]
    model = prepare_model_for_training(model, train_type="lora")
    model.train()
    trainer = Trainer(
        model,
        config(tmp_path, 15),
        task="tts",
        train_dataset=data,
        eval_dataset=data,
        prepared=True,
        optimizer=optim.Adam(learning_rate=3e-3),
    )
    mx.random.seed(1)
    before = trainer.evaluate()["val_loss"]
    trainer.train()
    mx.random.seed(1)
    after = trainer.evaluate()["val_loss"]
    assert math.isfinite(after) and after < before
