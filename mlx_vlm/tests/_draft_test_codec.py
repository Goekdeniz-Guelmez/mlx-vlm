"""Draft: rumik-oss, Spark-TTS, Chatterbox (+ Turbo) and OuteTTS on tiny models."""

import mlx.core as mx
import numpy as np
import pytest
from mlx.nn import Module

from mlx_vlm.trainer.asr.models import sft_example
from mlx_vlm.trainer.tts._draft_codec import FAMILIES_CODEC
from mlx_vlm.trainer.tts.models import FAMILIES

pytest.importorskip("mlx_audio")

from mlx_vlm.tests.test_training_tts import Case, check_family, llama, tokens

FAMILIES.update(FAMILIES_CODEC)


def rumik_oss():
    from mlx_audio.tts.models.rumik_oss import Model, ModelConfig

    model = Model(
        ModelConfig(
            model_type="rumik_oss",
            hidden_size=16,
            head_dim=8,
            num_hidden_layers=2,
            intermediate_size=32,
            num_attention_heads=2,
            num_key_value_heads=1,
            vocab_size=48,
            logit_scale=1.0,
            sliding_window_pattern=2,
            codebook_size=4,
            first_unit_id=8,
            audio_end_token_id=40,
        )
    )
    units = 8 + tokens(5, 4, columns=8) * 8 + np.arange(8)
    return Case(model, sft_example(tokens(6, 8), [*units.reshape(-1), 40]), "model.layers")


def spark():
    from mlx_audio.tts.models.spark.spark import Model, ModelConfig

    model = Model(
        ModelConfig(
            hidden_size=16,
            num_hidden_layers=1,
            intermediate_size=32,
            num_attention_heads=2,
            num_key_value_heads=1,
            vocab_size=64,
        )
    )
    return Case(model, sft_example(tokens(40, 32), tokens(12, 64, 32)), "model.layers")


def t3_inputs(text_vocab, speech_vocab):
    # [BOS, speech tokens, EOS] with BOS and EOS the last two speech ids.
    speech = [speech_vocab - 2, *tokens(8, speech_vocab - 2), speech_vocab - 1]
    return sft_example(
        speech[:1],
        speech[1:],
        text_ids=tokens(6, text_vocab, seed=1),
        speaker=np.random.default_rng(2).normal(size=8).astype(np.float32),
        prompt_ids=tokens(4, speech_vocab - 2, seed=3),
    )


def chatterbox():
    from mlx_audio.tts.models.chatterbox.chatterbox import Model
    from mlx_audio.tts.models.chatterbox.config import LLAMA_CONFIGS, T3Config
    from mlx_audio.tts.models.chatterbox.t3 import T3

    LLAMA_CONFIGS["tiny"] = dict(
        LLAMA_CONFIGS["Llama_520M"],
        vocab_size=8,
        hidden_size=16,
        num_hidden_layers=1,
        intermediate_size=32,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=8,
    )
    hp = T3Config(
        text_tokens_dict_size=32,
        speech_tokens_dict_size=24,
        start_speech_token=22,
        stop_speech_token=23,
        max_text_tokens=16,
        max_speech_tokens=16,
        llama_config_name="tiny",
        speaker_embed_size=8,
        use_perceiver_resampler=False,  # the Perceiver hard-codes 1024 channels
    )
    # The real constructor builds the full S3Gen vocoder and voice encoder.
    model = Model.__new__(Model)
    Module.__init__(model)
    model.t3 = T3(hp)
    return Case(model, t3_inputs(32, 24), "tfmr.model.layers")


def chatterbox_turbo():
    import mlx_audio.tts.models.chatterbox_turbo.models.t3.t3 as t3
    from mlx_audio.tts.models.chatterbox_turbo import Model, T3Config
    from mlx_audio.tts.models.chatterbox_turbo.models.t3 import GPT2Config, t3_config

    # T3 always builds GPT-2 medium; shrink it while the tiny model is built.
    tiny = GPT2Config(vocab_size=8, n_positions=64, n_embd=16, n_layer=1, n_head=2)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(t3, "create_gpt2_config", lambda: tiny)
        patch.setitem(t3_config.GPT2_MEDIUM_CONFIG, "hidden_size", 16)
        core = t3.T3(
            T3Config(
                text_tokens_dict_size=32,
                speech_tokens_dict_size=24,
                start_speech_token=22,
                stop_speech_token=23,
                speaker_embed_size=8,
            )
        )
    model = Model.__new__(Model)
    Module.__init__(model)
    model.t3 = core
    return Case(model, t3_inputs(32, 24), "tfmr.h")


def outetts():
    from mlx_audio.tts.models.outetts.outetts import Model

    # The real constructor downloads the tokenizer.
    model = Model.__new__(Model)
    Module.__init__(model)
    model.model = llama().model
    return Case(model, sft_example(tokens(5, 16), tokens(9, 32, 16)), "model.layers")


CASES = {
    builder.__name__: builder
    for builder in (rumik_oss, spark, chatterbox, chatterbox_turbo, outetts)
}


def test_every_codec_family_has_a_random_model():
    assert set(CASES) == set(FAMILIES_CODEC)


@pytest.mark.parametrize("family", sorted(CASES))
def test_family_is_causal_reaches_the_core_and_trains_with_lora(family, tmp_path):
    mx.random.seed(0)
    check_family(CASES[family](), tmp_path)
