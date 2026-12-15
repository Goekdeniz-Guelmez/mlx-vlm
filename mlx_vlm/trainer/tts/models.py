"""Attach one training interface to loaded mlx-audio text-to-speech models.

The interface is the one speech recognition uses (``asr.models``):

- ``training_objective``: "sft" (next-token cross-entropy on audio tokens or
  frames of codebooks) or "flow" (velocity regression on continuous latents).
- ``prepare_example(audio, text, language)``: one utterance as arrays. For
  sft these are ``input_ids`` ([T] tokens or [T, K] frames) and a matching
  ``completion_mask`` beside any other ``forward_logits`` inputs.
- ``forward_logits(input_ids, **inputs)``: for sft, logits over the whole
  sequence where position t scores token t + 1 (see ``asr.runtime``); for
  flow, the predicted and target velocity of freshly noised latents.

Each family reuses its model's own prompt builder and audio codec, usually the
voice-cloning path, which encodes reference audio into exactly what the model
generates. A family's ``core`` is the part trained, which keeps adapters off
frozen codecs. A model that defines the interface itself is used unchanged.
"""

import contextlib
import io
from functools import lru_cache

import mlx.core as mx
import numpy as np

from mlx_vlm.trainer.asr.models import load_audio, sft_example
from mlx_vlm.trainer.asr.models import normalize_model as _normalize


def frames_example(prompt, target, **inputs) -> dict:
    """Join prompt and target frames [N, K]; only target frames are supervised."""
    prompt, target = np.asarray(prompt, np.int32), np.asarray(target, np.int32)
    return {
        "input_ids": np.concatenate([prompt, target]),
        "completion_mask": np.repeat([0, 1], [len(prompt), len(target)]),
        **inputs,
    }


def next_frames(frames: mx.array) -> mx.array:
    """The frame each position predicts; the last position repeats a frame.

    Depth decoders score a frame's codebooks from the previous position, so
    they need the frame after it. The repeated frame's logits are discarded.
    """
    return mx.concatenate([frames[:, 1:], frames[:, -1:]], axis=1)


def flow_pair(clean: mx.array, noise_at_one: bool = False, shape=None):
    """Noise ``clean`` on the straight path between data and Gaussian noise.

    Returns ``(x_t, t, velocity)`` with one t per batch row unless ``shape``
    is given. By default the path runs from noise at t=0 to data at t=1 (the
    velocity is data - noise); with ``noise_at_one`` it runs the other way.
    """
    t = mx.random.uniform(shape=shape or clean.shape[:1])
    weight = t.reshape(t.shape + (1,) * (clean.ndim - t.ndim)).astype(clean.dtype)
    noise = mx.random.normal(clean.shape, dtype=clean.dtype)
    if noise_at_one:
        return (1 - weight) * clean + weight * noise, t, noise - clean
    return (1 - weight) * noise + weight * clean, t, clean - noise


@lru_cache(maxsize=4)
def hub_tokenizer(name: str):
    """A Hugging Face tokenizer a model loads by name during generation."""
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(name)


def quietly(function, *args, **kwargs):
    """Call a model helper without its inference-time console notices."""
    with contextlib.redirect_stdout(io.StringIO()):
        return function(*args, **kwargs)


class CodecLM:
    """Language models whose vocabulary holds the audio codec's tokens."""

    objective = "sft"

    @staticmethod
    def forward_logits(model, input_ids):
        return model(input_ids)


class Orpheus(CodecLM):
    """Orpheus (llama) and VyvoTTS (qwen3) over SNAC tokens.

    The voice-cloning prompt of an utterance is its training sequence: the
    prompt for its text, then its audio tokens between the audio markers.
    """

    @staticmethod
    def prepare_example(model, audio, text: str, language: str = "en") -> dict:
        audio = load_audio(audio, model.sample_rate)
        ids = np.asarray(quietly(model.prepare_zeroprompt, audio, text))[0]
        prompt = model.prepare_input_ids(text).shape[1]
        return sft_example(ids[:prompt], ids[prompt:])


class Sesame:
    """CSM: a backbone scores codebook 0 and a depth decoder the rest.

    Frames hold 32 Mimi codebooks and a text column; the backbone sums the
    embeddings ``frame_mask`` keeps. The utterance's own segment (text frames,
    then audio frames and the all-zero end frame) is the training sequence.
    """

    objective = "sft"

    @staticmethod
    def core(model):
        return model.model

    @staticmethod
    def prepare_example(model, audio, text: str, language: str = "en") -> dict:
        from mlx_audio.tts.models.sesame.sesame import Segment

        audio = load_audio(audio, model.sample_rate)
        frames, frame_mask = model._tokenize_segment(Segment(0, text, audio))
        prompt = model._tokenize_text_segment(text, 0)[0].shape[0]
        completion = np.zeros(frames.shape, dtype=np.int32)
        completion[prompt:, :-1] = 1  # audio columns of the audio frames
        return {
            "input_ids": frames,
            "completion_mask": completion,
            "frame_mask": frame_mask,
        }

    @staticmethod
    def forward_logits(model, input_ids, frame_mask):
        core, codebooks = model.model, model.model.args.audio_num_codebooks
        embeddings = core._embed_tokens(input_ids) * frame_mask[..., None]
        hidden = core.backbone(embeddings.sum(axis=2))
        # The depth decoder sees the backbone state, then codebooks 0..K-2.
        codes = next_frames(input_ids)[0, :, : codebooks - 1]
        offsets = mx.arange(codebooks - 1) * core.args.audio_vocab_size
        depth = mx.concatenate(
            [hidden[0][:, None], core.audio_embeddings(codes + offsets)], axis=1
        )
        depth = core.decoder(core.projection(depth))[:, 1:]
        rest = mx.einsum("tkd,kdv->tkv", depth, core.audio_head)
        first = core.codebook0_head(hidden)[0][:, None]
        return mx.concatenate([first, rest], axis=1)[None]


class LongcatAudiodit:
    """LongCat-AudioDiT: a DiT denoises VAE latents given UMT5 text states."""

    objective = "flow"

    @staticmethod
    def core(model):
        return model.transformer

    @staticmethod
    def prepare_example(model, audio, text: str, language: str = "en") -> dict:
        from mlx_audio.tts.models.longcat_audiodit.longcat_audiodit import (
            _normalize_text,
        )

        tokenizer = hub_tokenizer(model.config.text_encoder_model)
        wav = load_audio(audio, model.sample_rate)[None]
        return {
            "input_ids": tokenizer(_normalize_text(text))["input_ids"],
            "latents": model.encode_prompt_audio(wav)[0][0],
        }

    @staticmethod
    def forward_logits(model, input_ids, latents):
        ids = input_ids[None]
        text = model.encode_text(ids, mx.ones(ids.shape))
        x_t, t, velocity = flow_pair(latents[None])
        prediction = model.transformer(
            x=x_t,
            text=text,
            text_len=mx.array([text.shape[1]]),
            time=t,
            mask=mx.ones(x_t.shape[:2], dtype=mx.bool_),
            cond_mask=mx.ones(text.shape[:2], dtype=mx.bool_),
            return_ith_layer=model.config.repa_dit_layer,
            latent_cond=mx.zeros_like(x_t),
        )["last_hidden_state"]
        return prediction, velocity


# Keyed by the package that defines the model class (...models.<family>).
# A string names why a family cannot be trained from (audio, text) rows.
FAMILIES = {
    "llama": Orpheus,
    "qwen3": Orpheus,
    "sesame": Sesame,
    "longcat_audiodit": LongcatAudiodit,
}


def normalize_model(model):
    """Return the trainable module with the training interface attached."""
    return _normalize(model, FAMILIES)
