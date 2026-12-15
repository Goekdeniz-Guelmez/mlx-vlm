"""Flow and diffusion TTS families: DiTs over whole utterances, and language
models that generate one latent patch per step with a local flow head."""

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from mlx_vlm.trainer.asr.models import load_audio
from mlx_vlm.trainer.tts.models import flow_pair


class EchoTts:
    """Echo-TTS: a DiT denoises PCA-reduced Fish S1 DAC latents given UTF-8 text.

    No speaker reference (an all-masked speaker latent, as generation without
    ``ref_audio`` uses); the path runs from data at t=0 to noise at t=1.
    """

    objective = "flow"

    @staticmethod
    def core(model):
        return model.model

    @staticmethod
    def prepare_example(model, audio, text: str, language: str = "en") -> dict:
        from mlx_audio.tts.models.echo_tts.audio import ae_encode

        ids, _, _ = model._prepare_text(text)
        wav = load_audio(audio, model.sample_rate)[None, None]
        return {
            "input_ids": ids[0],
            "latents": ae_encode(model.fish_ae, model.pca_state, wav)[0],
        }

    @staticmethod
    def forward_logits(model, input_ids, latents):
        dit, ids = model.model, input_ids[None]
        speaker = mx.zeros((1, dit.speaker_patch_size, latents.shape[-1]))
        x_t, t, velocity = flow_pair(latents[None], noise_at_one=True)
        prediction = dit(
            x=x_t,
            t=t,
            text_mask=mx.ones(ids.shape, dtype=mx.bool_),
            speaker_mask=mx.zeros(speaker.shape[:2], dtype=mx.bool_),
            kv_cache_text=dit.get_kv_cache_text(ids, None),
            kv_cache_speaker=dit.get_kv_cache_speaker(speaker),
        )
        return prediction, velocity


class IrodoriTts:
    """Irodori-TTS: a DiT denoises DACVAE latents given text.

    No speaker reference or caption (masked out, as generation without them
    does); data at t=0, noise at t=1. MeanFlow students learn their
    instantaneous velocity (interval delta_t = 0).
    """

    objective = "flow"

    @staticmethod
    def core(model):
        return model.model

    @staticmethod
    def prepare_example(model, audio, text: str, language: str = "en") -> dict:
        ids, mask = model._prepare_text(text)
        wav = load_audio(audio, model.sample_rate)[None]
        return {
            "input_ids": ids[0, : int(mask.sum())],
            "latents": model._encode_ref_audio(wav)[0][0],
        }

    @staticmethod
    def forward_logits(model, input_ids, latents):
        dit, config, ids = model.model, model.config.dit, input_ids[None]
        size = config.latent_patch_size
        latents = latents[: len(latents) // size * size]
        latents = latents.reshape(1, -1, config.patched_latent_dim)
        text, mask, speaker, speaker_mask, *_ = dit.encode_conditions_full(
            ids, mx.ones(ids.shape, dtype=mx.bool_)
        )
        x_t, t, velocity = flow_pair(latents, noise_at_one=True)
        prediction = dit.forward_with_conditions(
            x_t,
            t,
            text,
            mask,
            speaker,
            speaker_mask,
            delta_t=mx.zeros_like(t) if config.use_meanflow else None,
        )
        return prediction, velocity


class Dramabox:
    """DramaBox: an LTX audio DiT denoises mel-VAE latents given Gemma 3 text.

    Gemma 3 and the text conditioner stay frozen, so each prompt's context is
    computed once while preparing. Data at sigma=0, noise at sigma=1.
    """

    objective = "flow"

    @staticmethod
    def core(model):
        return model.transformer

    @staticmethod
    def prepare_example(model, audio, text: str, language: str = "en") -> dict:
        from mlx_audio.tts.models.dramabox.dramabox import _log_mel_spectrogram
        from mlx_audio.tts.models.dramabox.latent import AudioPatchifier

        rate, hop = model.config.audio.latent_sample_rate, model.config.audio.hop_length
        mel = _log_mel_spectrogram(np.asarray(load_audio(audio, rate)), rate, hop)
        # Both channels of the stereo VAE input carry the mono utterance.
        latents = model.audio_vae.encode(mx.stack([mel, mel])[None].astype(mx.bfloat16))
        context, _ = model._encode_prompt_contexts([text])[0]
        return {
            "context": context[0],
            "latents": AudioPatchifier().patchify(latents)[0],
        }

    @staticmethod
    def forward_logits(model, context, latents):
        from mlx_audio.tts.models.dramabox.latent import (
            AudioLatentShape,
            AudioPatchifier,
        )
        from mlx_audio.tts.models.dramabox.transformer import Modality

        x_t, sigma, velocity = flow_pair(latents[None], noise_at_one=True)
        shape = AudioLatentShape(1, 1, latents.shape[0], 1)
        prediction = model.transformer(
            Modality(
                latent=x_t,
                sigma=sigma,
                timesteps=mx.broadcast_to(sigma[:, None], x_t.shape[:2]),
                positions=AudioPatchifier().get_patch_grid_bounds(shape),
                context=context[None],
            )
        )
        return prediction, velocity


class Voxcpm:
    """VoxCPM and VoxCPM2: a MiniCPM LM over text, then VAE latent patches.

    Sequence: the zero-shot prompt (text, audio start 101), then the
    utterance's patches. The local DiT generates patch k from the base and
    residual LM states of the position before it and from patch k - 1 (noise
    at t=1); the stop head fires on the state that generates the last patch.
    """

    objective = "flow"

    @staticmethod
    def prepare_example(model, audio, text: str, language: str = "en") -> dict:
        wav = load_audio(audio, model.sample_rate)
        if hasattr(model, "fusion_concat_proj"):  # VoxCPM2
            ids, patches = model._tokenize(text), model._encode_wav(wav)
        else:
            ids, patches = model.tokenizer.encode(text), model._encode_prompt_audio(wav)
        return {"input_ids": [*ids, 101], "patches": patches}

    @staticmethod
    def forward_logits(model, input_ids, patches):
        v2, config = hasattr(model, "fusion_concat_proj"), model.args.lm_config
        prompt, count = input_ids.shape[0], patches.shape[0]
        # The last patch is only a target, never an input.
        ids = mx.concatenate([input_ids, mx.zeros(count - 1, dtype=input_ids.dtype)])
        feats = mx.concatenate([mx.zeros((prompt,) + patches.shape[1:]), patches[:-1]])
        audio = (mx.arange(ids.shape[0]) >= prompt)[None, :, None]
        feats = model.enc_to_lm_proj(model.feat_encoder(feats[None]))
        # VoxCPM scales text embeddings unless it uses muP; VoxCPM2 only with it.
        scale = config.scale_emb if config.use_mup == v2 else 1.0
        text = model.base_lm.embed_tokens(ids[None]) * scale
        hidden, _ = model.base_lm(mx.where(audio, feats, text))
        hidden = mx.where(audio, model.fsq_layer(hidden), hidden)
        feats = mx.where(audio, feats, 0)
        if v2:
            residual = model.fusion_concat_proj(mx.concatenate([hidden, feats], -1))
        else:
            residual = hidden + feats
        residual, _ = model.residual_lm(residual)
        hidden, residual = hidden[0, prompt - 1 :], residual[0, prompt - 1 :]
        mu = [model.lm_to_dit_proj(hidden), model.res_to_dit_proj(residual)]
        mu = mx.concatenate(mu, axis=-1) if v2 else mu[0] + mu[1]
        previous = mx.concatenate([mx.zeros_like(patches[:1]), patches[:-1]])
        x_t, t, velocity = flow_pair(patches, noise_at_one=True)
        prediction = model.feat_decoder.estimator(
            x_t.transpose(0, 2, 1),
            mu,
            t,
            previous.transpose(0, 2, 1),
            mx.zeros_like(t),
        ).transpose(0, 2, 1)
        stop = model.stop_head(nn.silu(model.stop_proj(hidden)))
        labels = (mx.arange(count) == count - 1).astype(mx.int32)
        return prediction, velocity, stop[None], labels[None]


class Bailingmm:
    """Ming-Omni TTS (BailingMoE, or Qwen2 for the dense variant).

    Sequence: the zero-shot prompt ending in ``<audio>``, then one aggregated
    embedding per VAE latent patch. The flow DiT generates patch k from the
    LM state before it and the latent frames preceding it (noise at t=0);
    the stop head fires on the state that generates the last patch.
    """

    objective = "flow"
    prompt = "Please generate speech based on the following description.\n"

    @classmethod
    def prepare_example(cls, model, audio, text: str, language: str = "en") -> dict:
        wav = model._pad_prompt_waveform(load_audio(audio, model.sample_rate))
        mean = mx.split(model.audio.encoder(wav), 2, axis=-1)[0][0]  # posterior mean
        size = model.patch_size
        ids, _ = model._prepare_input_embed(cls.prompt, text)
        return {
            "input_ids": ids[0],
            "patches": mean[: len(mean) // size * size].reshape(-1, size, mean.shape[-1]),
        }

    @staticmethod
    def forward_logits(model, input_ids, patches):
        from mlx_audio.lm.models.cache import KVCache

        count, size, history = patches.shape[0], model.patch_size, model.history_patch_size
        steps = model.linear_proj_audio(patches[:-1]).reshape(1, count - 1, -1)
        embeds = model.model.model.word_embeddings(input_ids[None])
        embeds = mx.concatenate([embeds, steps.astype(embeds.dtype)], axis=1)
        caches = [KVCache() for _ in model.layers]  # the helper needs fresh caches
        hidden = model._forward_llm_hidden(embeds, caches)[0, input_ids.shape[0] - 1 :]
        frames = mx.concatenate([mx.zeros((history, patches.shape[-1])), patches.reshape(-1, patches.shape[-1])])
        before = frames[mx.arange(count)[:, None] * size + mx.arange(history)]
        x_t, t, velocity = flow_pair(patches)
        prediction = model.flowloss.cfm.model(
            x=x_t, t=t, c=hidden[:, None], latent_history=before
        )[:, -size:]
        labels = (mx.arange(count) == count - 1).astype(mx.int32)
        return prediction, velocity, model.stop_head(hidden)[None], labels[None]


class Vibevoice:
    """VibeVoice: a Qwen2 LM with a diffusion head over acoustic VAE latents.

    Sequence: the single-speaker prompt ending in the speech start token, one
    slot per latent (its acoustic and semantic connector embeddings), speech
    end, EOS. The LM head learns those control tokens; the head denoises each
    latent from the LM state before its slot (v-prediction DDPM).
    """

    @staticmethod
    def objective(model):
        if not model.is_non_streaming:
            raise ValueError(
                "streaming VibeVoice has no acoustic encoder, so utterances cannot "
                "be encoded into the latents it generates"
            )
        return "flow"

    @staticmethod
    def prepare_example(model, audio, text: str, language: str = "en") -> dict:
        wav = load_audio(audio, model.sample_rate)[None, None]
        latents = model.acoustic_tokenizer.encode(wav).mean[0]
        semantic = model.semantic_tokenizer.encode(wav)[0]
        count = min(len(latents), len(semantic))
        script = model._parse_non_streaming_script(text)
        prompt, _ = model._build_non_streaming_prompt_tokens(script)
        speech = [model.speech_diffusion_id] * count
        latents = (latents[:count] + model.speech_bias_factor) * model.speech_scaling_factor
        return {
            "input_ids": [*prompt, *speech, model.speech_end_id, model.eos_id],
            "latents": latents,
            "semantic": semantic[:count],
        }

    @staticmethod
    def forward_logits(model, input_ids, latents, semantic):
        count = latents.shape[0]
        start = input_ids.shape[0] - count - 2  # the first speech slot
        speech = model.acoustic_connector(latents) + model.semantic_connector(semantic)
        embeds = model.language_model.embed_tokens(input_ids[None, :-1])
        speech = speech[None].astype(embeds.dtype)
        embeds = mx.concatenate(
            [embeds[:, :start], speech, embeds[:, start + count :]], axis=1
        )
        hidden, _ = model.language_model(inputs_embeds=embeds)
        positions = mx.arange(input_ids.shape[0] - 1)
        labels = mx.where(positions >= start - 1, input_ids[1:], -100)
        schedule = model.noise_scheduler
        t = mx.random.randint(0, schedule.alpha_t.shape[0], (count,))
        alpha, sigma = schedule.alpha_t[t][:, None], schedule.sigma_t[t][:, None]
        noise = mx.random.normal(latents.shape, dtype=latents.dtype)
        prediction = model.prediction_head(
            alpha * latents + sigma * noise,
            t.astype(mx.float32),
            hidden[0, start - 1 : start - 1 + count],
        )
        target = alpha * noise - sigma * latents
        return prediction, target, model.lm_head(hidden), labels[None]


FAMILIES_FLOW = {
    "echo_tts": EchoTts,
    "irodori_tts": IrodoriTts,
    "dramabox": Dramabox,
    "voxcpm": Voxcpm,
    "voxcpm2": Voxcpm,
    "bailingmm": Bailingmm,
    "vibevoice": Vibevoice,
}
