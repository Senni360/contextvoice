"""Actual HF beam generation with sparse contextual search-score fusion.

Uses the existing official OpenAI checkpoint, mapped in memory without copying
or changing it. No prompt/hotwords, no network, no global monkey patches. GPU
ownership is the caller's responsibility; use only within util.gpu_lock().
"""

from __future__ import annotations

import copy
import time

from .bias import PrefixTrie, TrieLogitsProcessor, boundary_ids


def load_model(checkpoint):
    import torch
    from transformers import WhisperConfig, WhisperForConditionalGeneration

    source = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    dims, weights = source["dims"], source["model_state_dict"]
    replacements = (
        ("blocks", "layers"),
        ("mlp.0", "fc1"),
        ("mlp.2", "fc2"),
        ("mlp_ln", "final_layer_norm"),
        (".attn.query", ".self_attn.q_proj"),
        (".attn.key", ".self_attn.k_proj"),
        (".attn.value", ".self_attn.v_proj"),
        (".attn_ln", ".self_attn_layer_norm"),
        (".attn.out", ".self_attn.out_proj"),
        (".cross_attn.query", ".encoder_attn.q_proj"),
        (".cross_attn.key", ".encoder_attn.k_proj"),
        (".cross_attn.value", ".encoder_attn.v_proj"),
        (".cross_attn_ln", ".encoder_attn_layer_norm"),
        (".cross_attn.out", ".encoder_attn.out_proj"),
        ("decoder.ln.", "decoder.layer_norm."),
        ("encoder.ln.", "encoder.layer_norm."),
        ("token_embedding", "embed_tokens"),
        ("encoder.positional_embedding", "encoder.embed_positions.weight"),
        ("decoder.positional_embedding", "decoder.embed_positions.weight"),
        ("ln_post", "layer_norm"),
    )
    mapped = {}
    for key, tensor in weights.items():
        name = key
        for before, after in replacements:
            name = name.replace(before, after)
        mapped[name] = tensor
    config = WhisperConfig(
        vocab_size=dims["n_vocab"],
        num_mel_bins=dims["n_mels"],
        d_model=dims["n_audio_state"],
        max_source_positions=dims["n_audio_ctx"],
        max_target_positions=dims["n_text_ctx"],
        encoder_layers=dims["n_audio_layer"],
        encoder_attention_heads=dims["n_audio_head"],
        decoder_layers=dims["n_text_layer"],
        decoder_attention_heads=dims["n_text_head"],
        encoder_ffn_dim=mapped["encoder.layers.0.fc1.weight"].shape[0],
        decoder_ffn_dim=mapped["decoder.layers.0.fc1.weight"].shape[0],
        eos_token_id=50257 if dims["n_vocab"] >= 51865 else 50256,
        pad_token_id=50257 if dims["n_vocab"] >= 51865 else 50256,
        decoder_start_token_id=50258 if dims["n_vocab"] >= 51865 else 50257,
    )
    config._attn_implementation = "sdpa"
    with torch.device("meta"):
        model = WhisperForConditionalGeneration(config)
    model.model.load_state_dict(mapped, strict=True, assign=True)
    model.proj_out.weight = model.model.decoder.embed_tokens.weight
    del source, weights, mapped
    return model.half().to("cuda").eval(), dims


class HFTrieDecoder:
    def __init__(self, model, dims, tokenizer, *, beam_size=5, max_terms=64):
        if not 2 <= beam_size <= 16:
            raise ValueError("post-log-softmax fusion requires beam_size >= 2")
        self.model, self.dims, self.tokenizer = model, dims, tokenizer
        self.beam_size, self.max_terms = beam_size, max_terms
        self.boundaries = boundary_ids(tokenizer)

    def encode(self, audio):
        import numpy as np
        import torch
        import whisper

        audio = np.asarray(audio, dtype=np.float32)
        if audio.ndim != 1 or not 0 < len(audio) <= 480000 or not np.isfinite(audio).all():
            raise ValueError("single finite mono16k chunk must be in (0,30] seconds")
        mel = whisper.log_mel_spectrogram(whisper.pad_or_trim(audio), n_mels=self.dims["n_mels"])
        features = self.model.model.encoder(mel.unsqueeze(0).to("cuda").half()).last_hidden_state
        torch.cuda.synchronize()
        return features

    def language(self, features):
        import torch

        t = self.tokenizer
        ids = torch.tensor([[t.sot]], device=features.device)
        logits = self.model(encoder_outputs=(features,), decoder_input_ids=ids).logits[0, -1]
        index = logits[list(t.all_language_tokens)].argmax().item()
        return t.all_language_codes[index]

    def decode(
        self, features, context, *, completion=0.0, prefix=0.0, language="en", deadline=None
    ):
        import torch
        from transformers import GenerationConfig
        from transformers.generation.utils import GenerationMixin
        from transformers.modeling_outputs import BaseModelOutput
        from whisper.tokenizer import get_tokenizer

        t = get_tokenizer(
            True, num_languages=self.dims["n_vocab"] - 51766, language=language, task="transcribe"
        )
        initial = [*t.sot_sequence, t.no_timestamps]
        trie = PrefixTrie.from_context(
            context, t, completion=completion, prefix=prefix, max_terms=self.max_terms
        )
        processors = []
        if completion or prefix:
            processors.append(
                TrieLogitsProcessor(
                    trie,
                    sample_begin=len(initial),
                    eos=t.eot,
                    boundary_tokens=self.boundaries,
                    deadline=deadline,
                )
            )
        # Deadline also applies to zero-bias baseline, with a zero trie.
        elif deadline is not None:
            processors.append(
                TrieLogitsProcessor(
                    trie,
                    sample_begin=len(initial),
                    eos=t.eot,
                    boundary_tokens=(),
                    deadline=deadline,
                )
            )
        suppress = sorted(set(t.non_speech_tokens) | (set(range(t.eot + 1, self.dims["n_vocab"]))))
        cfg = GenerationConfig(
            num_beams=self.beam_size,
            do_sample=False,
            use_cache=True,
            max_new_tokens=self.dims["n_text_ctx"] - len(initial),
            eos_token_id=t.eot,
            pad_token_id=t.eot,
            bos_token_id=t.sot,
            decoder_start_token_id=t.sot,
            length_penalty=1.0,
            early_stopping=False,
            renormalize_logits=False,
            suppress_tokens=suppress,
            begin_suppress_tokens=[t.eot, *t.encode(" ")],
            return_dict_in_generate=True,
            output_scores=True,
        )
        start = time.perf_counter()
        result = GenerationMixin.generate(
            self.model,
            encoder_outputs=BaseModelOutput(last_hidden_state=features.clone()),
            decoder_input_ids=torch.tensor([initial], device=features.device),
            generation_config=copy.deepcopy(cfg),
            logits_processor=processors,
        )
        torch.cuda.synchronize()
        tokens = result.sequences[0, len(initial) :].tolist()
        ended = t.eot in tokens
        text_ids = tokens[: tokens.index(t.eot)] if ended else tokens
        return {
            "text": t.decode(text_ids).strip(),
            "decode_ms": (time.perf_counter() - start) * 1000,
            "status": "ok" if ended else "partial",
            "language_detected": language,
            "generated_tokens": len(text_ids),
            "form_count": trie.form_count,
            "fusion_bonus": trie.sequence_bonus(tokens, set(self.boundaries), t.eot),
            "sequence_search_score": float(result.sequences_scores[0]),
        }
