"""Draft adapters: rumik-oss, Spark-TTS, Chatterbox (+ Turbo) and OuteTTS."""

import mlx.core as mx
import numpy as np

from mlx_vlm.trainer.asr.models import load_audio, sft_example
from mlx_vlm.trainer.tts.models import CodecLM, quietly

S3_RATE = 16000  # Chatterbox's speech tokenizer and voice encoder


class RumikOss(CodecLM):
    """rumik-oss 1 (cohere2) over flattened Mimi tokens.

    The prompt for the text (default speaker), then the utterance's first 8
    Mimi codebooks frame by frame in codebook order as unit tokens, then
    ``</audio>``. The stop predictor head is not trained.
    """

    @staticmethod
    def prepare_example(model, audio, text: str, language: str = "en") -> dict:
        config, wav = model.config, load_audio(audio, model.sample_rate)
        quantizers = config.num_quantizers
        codes = np.asarray(model.mimi.encode(wav[None, None]))[0, :quantizers]
        # Inverse of the model's audio_tokens_to_codes: code-major, quantizer-minor.
        units = config.first_unit_id + codes.T * quantizers + np.arange(quantizers)
        return sft_example(
            np.asarray(model.encode_prompt(model.build_prompt(text))),
            [*units.reshape(-1), model.audio_end_id],
        )


class Spark(CodecLM):
    """Spark-TTS (qwen2) over BiCodec tokens.

    The voice-cloning prompt of the utterance (its text and its own 32 global
    tokens), then its semantic tokens between the semantic markers and
    ``<|im_end|>``; everything after ``<|end_global_token|>`` is supervised.
    """

    @staticmethod
    def core(model):
        return model.model

    @staticmethod
    def prepare_example(model, audio, text: str, language: str = "en") -> dict:
        tokenizer = model.tokenizer
        # Paths go to BiCodec's own loader, which also normalizes the volume.
        if not isinstance(audio, str):
            audio = load_audio(audio, model.sample_rate)
        # An empty reference transcript appends the utterance's semantic tokens.
        prompt, _ = model.process_prompt(text, audio, ref_text="")
        prompt += "<|end_semantic_token|>"
        ids = tokenizer.encode(prompt, add_special_tokens=False)
        start = ids.index(tokenizer.convert_tokens_to_ids("<|end_global_token|>")) + 1
        return sft_example(ids[:start], [*ids[start:], model.config.eos_token_id])

    @staticmethod
    def forward_logits(model, input_ids):
        return model.model(input_ids)


def t3_example(model, s3_tokenizer, wav, text_ids, voice) -> dict:
    """T3 speech tokens [BOS, S3 tokens, EOS] after the text tokens.

    The utterance conditions itself as voice cloning from it would: the voice
    encoder's embedding of ``voice`` and its first S3 tokens as speech prompt.
    """
    from mlx_audio.tts.models.chatterbox.s3tokenizer import log_mel_spectrogram

    def s3(wav):
        mel = log_mel_spectrogram(wav)[None]
        return np.asarray(s3_tokenizer(mel, mx.array([mel.shape[2]]))[0][0])

    hp = model.t3.hp
    speaker = model.ve.embeds_from_wavs([voice], sample_rate=S3_RATE)
    return sft_example(
        [hp.start_speech_token],
        [*s3(wav), hp.stop_speech_token],
        text_ids=text_ids,
        speaker=np.asarray(speaker).mean(0),
        prompt_ids=s3(wav[: model.ENC_COND_LEN])[: hp.speech_cond_prompt_len],
    )


class Chatterbox:
    """Chatterbox: T3 (llama) scores 25 Hz S3 tokens after [cond | text].

    The conditioning is the utterance's speaker embedding, its first 6 s of S3
    tokens and exaggeration 0.5; the text is wrapped in its start/stop tokens.
    """

    objective = "sft"

    @staticmethod
    def core(model):
        return model.t3

    @staticmethod
    def prepare_example(model, audio, text: str, language: str = "en") -> dict:
        hp, wav = model.t3.hp, load_audio(audio, S3_RATE)
        text = model._tokenize_text(text, language)[0].tolist()
        text = [hp.start_text_token, *text, hp.stop_text_token]
        return t3_example(model, model._s3_tokenizer, wav, text, wav)

    @staticmethod
    def forward_logits(model, input_ids, text_ids, speaker, prompt_ids):
        from mlx_audio.tts.models.chatterbox.t3.cond_enc import T3Cond

        t3, exaggeration = model.t3, mx.full((1, 1, 1), 0.5)
        cond = T3Cond(
            speaker[None],
            cond_prompt_speech_tokens=prompt_ids[None],
            emotion_adv=exaggeration,
        )
        embeds, start = t3.prepare_input_embeds(cond, text_ids[None], input_ids)
        hidden = t3.tfmr.model(None, input_embeddings=embeds)
        return t3.speech_head(hidden[:, start + text_ids.shape[0] :])


class ChatterboxTurbo(Chatterbox):
    """Chatterbox Turbo: a GPT-2 T3 over the same S3 tokens.

    As Chatterbox, but the text has no start/stop tokens, there is no
    exaggeration, and the voice comes from the first 15 s of the utterance.
    """

    @staticmethod
    def prepare_example(model, audio, text: str, language: str = "en") -> dict:
        from mlx_audio.tts.models.chatterbox_turbo import punc_norm

        wav = load_audio(audio, S3_RATE)
        text = model.tokenizer(punc_norm(text)).input_ids
        voice = wav[: model.ENC_COND_LEN]
        return t3_example(model, model._s3tokenizer, wav, text, voice)

    @staticmethod
    def forward_logits(model, input_ids, text_ids, speaker, prompt_ids):
        from mlx_audio.tts.models.chatterbox_turbo import T3Cond

        t3 = model.t3
        cond = T3Cond(speaker[None], cond_prompt_speech_tokens=prompt_ids[None])
        embeds, start = t3.prepare_input_embeds(cond, text_ids[None], input_ids)
        # Per-layer None caches skip the inference KV cache.
        hidden, _ = t3.tfmr(inputs_embeds=embeds, cache=[None] * len(t3.tfmr.h))
        return t3.speech_head(hidden[:, start + text_ids.shape[0] :])


class Outetts(CodecLM):
    """OuteTTS 1.0 (llama, qwen2, qwen3) over DAC codes grouped by word.

    The model's own training prompt for a Whisper-aligned speaker profile of
    the utterance, holding the row's text: after ``<|audio_start|>`` the global
    features, one block per word (features, c1/c2 code pairs), ``<|audio_end|>``
    and ``<|im_end|>``; everything after ``<|audio_start|>`` is supervised.
    """

    @staticmethod
    def prepare_example(model, audio, text: str, language: str = "en") -> dict:
        from mlx_audio.tts.models.outetts.audio_processor import AudioProcessor
        from mlx_audio.tts.models.outetts.prompt_processor import PromptProcessor

        if not hasattr(model, "audio_processor"):  # as generate() sets them up
            model.prompt_processor = PromptProcessor(model.tokenizer)
            model.audio_processor = AudioProcessor()
        wav = load_audio(audio, model.sample_rate)
        # Whisper (large-v3-turbo) word timestamps; a path input would fail here.
        speaker = quietly(model.audio_processor.create_speaker_from_whisper, wav)
        prompt = model.prompt_processor.get_training_prompt({**speaker, "text": text})
        ids = model.tokenizer.encode(prompt, add_special_tokens=False)
        start = ids.index(model.tokenizer.convert_tokens_to_ids("<|audio_start|>")) + 1
        return sft_example(ids[:start], ids[start:])


FAMILIES_CODEC = {
    "rumik_oss": RumikOss,
    "spark": Spark,
    "chatterbox": Chatterbox,
    "chatterbox_turbo": ChatterboxTurbo,
    "outetts": Outetts,
}
