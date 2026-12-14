"""Greedy text inference using the pinned release's tokenizer and prompt format."""

import hashlib
import json
from pathlib import Path
from types import ModuleType, SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
from tokenizers import Tokenizer

from .snapshot import identify
from .kernels import DecodeMoE, NativeHead, WeightedSwiGLU


SERVING_PROFILES = ("reference", "native", "compiled", "verified2", "verified3", "adaptive", "verified5")
BENCHMARK_PROFILES = (*SERVING_PROFILES, "verified3_full_head", "verified3_phases", "verified3_attention_only",
                      "verified3_control", "verified3_ungrouped", "fused", "dspark1", "dspark3", "dspark5")
DRAFT_WIDTHS = {"dspark1": 1, "dspark3": 3, "dspark5": 5, "verified2": 2, "verified3": 3,
                "verified3_full_head": 3, "verified3_phases": 3, "verified3_attention_only": 3, "verified3_control": 3, "verified3_ungrouped": 3,
                "verified5": 5, "adaptive": 3}


def stop_drafting(accepted, width, *, row_parallel):
    """Estimate the break-even acceptance over recent completed verification rounds."""
    if row_parallel:
        # Ordinary four-rank decoding pays for 80 collectives per token. Give the
        # verifier three rounds before switching on a run of near-total rejection.
        return len(accepted) >= 3 and sum(accepted[-3:]) <= 1
    return accepted[-1] == 0 or (len(accepted) >= 2 and sum(accepted[-2:]) < width)


class TextDecoder:
    def __init__(self, model, root):
        self.model = model
        self.root = Path(root)
        self.reference_head = model.head
        self.hidden_only = nn.Identity()
        self.native_head = None
        self.draft = None
        self.draft_width = 0
        self.saved_prefix = None
        self.cached_tokens = 0
        self.expert_blocks = [layer.ffn for layer in model.layers]
        self.distributed = any(hasattr(block, "comm") or hasattr(block.switch_mlp, "comm")
                               for block in self.expert_blocks)
        self.row_parallel = hasattr(self.expert_blocks[0], "routed_rows")
        self.decode_blocks = None
        self.switches = [getattr(layer.ffn.switch_mlp, "local", layer.ffn.switch_mlp) for layer in model.layers]
        self.reference = [switch.activation for switch in self.switches]
        self.fused = [WeightedSwiGLU(a.limit) for a in self.reference]
        self.load_tokenizer(self.root)

    def load_tokenizer(self, root):
        snapshot = identify(root)
        self.model_id = snapshot.model_id
        tokenizer = (root / "tokenizer.json").read_bytes()
        if hashlib.sha256(tokenizer).hexdigest() != "c90dfa01249db1be4245780a052ede752e1361c612ac6d08e2bdada7d599476b":
            raise ValueError("Unrecognized DeepSeek V4.1 tokenizer")
        self.tokenizer = Tokenizer.from_buffer(tokenizer)
        self.eos = json.loads((root / "config.json").read_bytes())["eos_token_id"]
        path = root / "encoding" / "encoding.py"
        source = path.read_bytes()
        if hashlib.sha256(source).hexdigest() != snapshot.encoder_sha256:
            raise ValueError("Unrecognized DeepSeek V4.1 prompt encoder")
        encoding = ModuleType("pragmatik_pinned_deepseek_encoding")
        exec(compile(source, str(path), "exec"), encoding.__dict__)
        self.encode_messages = encoding.encode_messages
        self.tokenize_prompt = getattr(encoding, "tokenize_prompt", None)

    def set_profile(self, name):
        if name not in BENCHMARK_PROFILES:
            raise ValueError(f"Unknown generation profile {name}")
        self.profile = name
        enabled = name != "reference"
        mixed = name not in ("reference", "fused")
        if mixed and self.native_head is None:
            self.native_head = NativeHead(self.reference_head)
        self.model.head = self.native_head if mixed else self.reference_head
        self.draft_width = DRAFT_WIDTHS.get(name, 0)
        if self.draft_width and self.draft is None:
            from .draft import load_draft
            self.draft = load_draft(self.model, self.root)
        if self.draft_width:
            self.draft.use_grouped_head = name == "adaptive" or (name.startswith("verified") and name != "verified3_control")

        for switch, activation in zip(self.switches, self.fused if enabled else self.reference):
            switch.activation = activation
        compiled = not self.distributed and (name in ("compiled", "adaptive") or name.startswith("verified"))
        if compiled and self.decode_blocks is None:
            self.decode_blocks = [DecodeMoE(block) for block in self.expert_blocks]
        for layer, block in zip(self.model.layers, self.decode_blocks if compiled else self.expert_blocks):
            layer.ffn = block

    def prompt_ids(self, messages):
        prompt = self.encode_messages(messages, thinking_mode="chat")
        if self.tokenize_prompt is not None:
            # 1214 distinguishes template controls from identical text supplied by a user.
            return self.tokenize_prompt(prompt, SimpleNamespace(backend_tokenizer=self.tokenizer))
        return self.tokenizer.encode(prompt, add_special_tokens=False).ids

    def prefill_chunk(self, chunk, cache, capture, intermediate):
        # Only the final prompt position predicts the first output. Intermediate chunks
        # still evaluate all hidden states and update exactly the same attention caches.
        head = self.model.head
        if not intermediate or head is self.reference_head:
            return self.model(chunk, cache=cache, capture_layer_ids=capture)
        try:
            self.model.head = self.hidden_only
            return self.model(chunk, cache=cache, capture_layer_ids=capture)
        finally:
            self.model.head = head

    def tokens(self, ids, max_tokens, *, cache_key=None):
        if not ids or max_tokens < 1:
            return
        chunk_size = 256
        self.cached_tokens = 0
        cache = self.model.make_cache()
        self.proposed = self.accepted = ()
        self.phase_times = {"draft": [], "verify": []} if self.profile == "verified3_phases" else None
        width = self.draft_width
        if self.profile == "adaptive" and (cache_key or len(ids) > 8192):
            width = 0
        # A full chunk boundary preserves the same numerical path as a fresh prefill.
        # Leave at least one prompt token to produce the first output's logits.
        keep = ((len(ids) - 1) // chunk_size) * chunk_size if cache_key and not width and self.profile != "reference" else 0
        if keep and self.saved_prefix is not None:
            key, profile, prefix, state = self.saved_prefix
            if key == cache_key and self.profile == profile and len(prefix) <= keep and ids[:len(prefix)] == prefix:
                cache = [state.extract(0)]
                self.cached_tokens = len(prefix)
        capture = self.draft.config.target_layer_ids if width else None
        hidden = []
        for start in range(self.cached_tokens, len(ids), chunk_size):
            # Bound temporary attention and expert buffers for large prompts.
            chunk = mx.array([ids[start:start + chunk_size]], dtype=mx.int32)
            end = start + chunk.shape[1]
            output = self.prefill_chunk(chunk, cache, capture, end < len(ids))
            logits = output.logits
            if capture:
                hidden.append(mx.concatenate(output.hidden_states, axis=-1))
                mx.eval(hidden[-1])
            mx.eval(logits)
            if end == keep:
                state = cache[0].extract(0)
                mx.eval(state.state)
                self.saved_prefix = (cache_key, self.profile, ids[:keep], state)
        if width:
            from mlx_vlm.speculative.dflash import _dflash_rounds
            bonus = mx.argmax(logits[0, -1]).item()
            yield bonus
            if bonus == self.eos or max_tokens == 1:
                return
            target = self.model
            if self.profile == "adaptive" or self.profile.startswith("verified"):
                from .verify import VerifiedTarget, VocabParallelTarget
                supported = not self.distributed or self.row_parallel
                group_attention = supported and self.profile not in ("verified3_control", "verified3_ungrouped")
                split_head = (self.row_parallel and self.expert_blocks[0].comm.size == 4
                              and self.profile in ("adaptive", "verified2", "verified3", "verified5"))
                verifier = VocabParallelTarget if split_head else VerifiedTarget
                target = verifier(self.model, grouped_attention=group_attention,
                                  group_boundaries=group_attention and self.profile != "verified3_attention_only")
            draft = self.draft
            if self.phase_times is not None:
                from .phase_timing import TimedDraft, TimedVerifier
                draft = TimedDraft(draft, self.phase_times["draft"])
                target = TimedVerifier(target, self.phase_times["verify"])
            emitted, rounds, left_in_round = 1, 0, 0
            for token, _ in _dflash_rounds(
                target, draft, cache, mx.concatenate(hidden, axis=1),
                first_bonus=bonus, max_tokens=max_tokens, sampler=lambda a: mx.argmax(a, axis=-1),
                draft_block_size=width + 1, use_model_initial_block_size=False,
            ):
                self.proposed, self.accepted = self.draft.draft_lens, self.draft.accept_lens
                yield token
                emitted += 1
                if token == self.eos or emitted == max_tokens:
                    return
                if self.profile == "adaptive":
                    accepted = self.draft.accept_lens
                    if len(accepted) > rounds:
                        rounds = len(accepted)
                        left_in_round = accepted[-1] + 1
                    left_in_round -= 1
                    if left_in_round == 0 and stop_drafting(accepted, width, row_parallel=self.row_parallel):
                        # The verifier committed the anchor and accepted prefix. The last
                        # emitted bonus is the next ordinary input at this round boundary.
                        logits = self.model(mx.array([[token]], dtype=mx.int32), cache=cache).logits
                        yield from self.ordinary(logits, cache, max_tokens - emitted)
                        return
            return
        yield from self.ordinary(logits, cache, max_tokens)

    def ordinary(self, logits, cache, max_tokens):
        for step in range(max_tokens):
            token = mx.argmax(logits[0, -1]).item()
            yield token
            if token == self.eos or step + 1 == max_tokens:
                break
            logits = self.model(mx.array([[token]], dtype=mx.int32), cache=cache).logits
