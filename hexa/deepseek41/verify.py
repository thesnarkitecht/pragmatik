"""Verify DSpark proposals in layer order while retaining the target's token transitions."""
import mlx.core as mx
from mlx_vlm.models.base import LanguageModelOutput
from mlx_vlm.models.deepseek_v41.fakequant import fake_quant_fp8_ue8m0
from mlx_vlm.models.deepseek_v41.language import DeepseekV41Cache, hc_expand, make_identity_pre_mix

from .attention import attend_position, finish_attention, prepare_queries
from .kernels import head_logits
from .parallel import RowMoE


def copy_array(array):
    return None if array is None else mx.array(array)


def restore_position(entry, saved, position):
    entry.offset = position
    for name in entry.HANDOFF:
        setattr(entry, name, getattr(saved, name))


def save_position(entry, saved, layer):
    # A later update may replace the underlying rotating or compressed buffer.
    for source, dest in zip(entry._slots, saved._slots):
        dest[layer] = copy_array(source[layer])
    for name in entry.HANDOFF:
        setattr(saved, name, copy_array(getattr(entry, name)))


def attention_inputs(layer, h, mix, hashes, mask):
    if layer.engram is not None:
        h = layer.engram(h, hashes[:, :, layer.engram.layer_hash_index, :], ~mask)
    pre, post, comb = layer.hc_mixes(h, layer.hc_attn_fn, layer.hc_attn_scale, layer.hc_attn_base)
    return h, pre, post, comb, layer.attn_norm(layer.hc_pre(h, mix))


def grouped_positions(attn, frames, entry, snapshots, start, index):
    inputs = [frame[-1] for frame in frames]
    low, query = prepare_queries(attn, inputs)
    positions = []
    for i, (x, saved) in enumerate(zip(inputs, snapshots)):
        restore_position(entry, saved, start+i)
        positions.append(attend_position(attn, x, low[:, i:i+1], query[:, i:i+1], entry))
        save_position(entry, saved, index)
    return finish_attention(attn, positions)


class VerifiedTarget:
    """Batch independent expert projections and preserve a commit point after every token."""

    def __init__(self, target, grouped_attention=False):
        self.target = target
        self.grouped_attention = grouped_attention

    def __getattr__(self, name):
        return getattr(self.target, name)

    def __call__(self, tokens, cache, speculative_verify=False, capture_layer_ids=None, **kwargs):
        model = self.target
        if not speculative_verify:
            return model(tokens, cache=cache, capture_layer_ids=capture_layer_ids, **kwargs)
        entry = cache[0]
        start, count = entry.offset, tokens.shape[1]
        model._ensure_engram_hash()
        snapshots, hidden, mixes, hashes, masks = [], [], [], [], []
        for i in range(count):
            ids = tokens[:, i:i+1]
            mask = ids == model.config.image_token_id
            masks.append(mask)
            hashes.append(model.engram_hash(ids, start+i, entry, token_mask=~mask))
            saved = DeepseekV41Cache(len(model.layers))
            saved.offset = start+i+1
            saved.engram = copy_array(entry.engram)
            for name in entry.HANDOFF:
                setattr(saved, name, copy_array(getattr(entry, name)))
            snapshots.append(saved)
            h = model.embed_tokens(ids)
            hidden.append(mx.broadcast_to(h[..., None, :], (1, 1, model.config.hc_mult, h.shape[-1])))
            mixes.append(make_identity_pre_mix(1, 1, model.config.hc_mult))
        mx.eval(*hashes)

        captured = []
        wanted = set(capture_layer_ids or ())
        for index, layer in enumerate(model.layers):
            ffn = getattr(layer.ffn, "expert_block", layer.ffn)
            vectors, routes, scores, residuals, posts, combinations, taps = [], [], [], [], [], [], []
            if self.grouped_attention:
                frames = [attention_inputs(layer, *items) for items in zip(hidden, mixes, hashes, masks)]
                attended = grouped_positions(layer.attn, frames, entry, snapshots, start, index)
            for i, saved in enumerate(snapshots):
                if self.grouped_attention:
                    h, pre, post, comb, _ = frames[i]
                    value = attended[i]
                else:
                    restore_position(entry, saved, start+i)
                    h, pre, post, comb, x = attention_inputs(layer, hidden[i], mixes[i], hashes[i], masks[i])
                    value = layer.attn(x, entry)
                    save_position(entry, saved, index)
                if index in wanted:
                    taps.append(h.mean(axis=2))
                residual = hc_expand(value, h, post, comb)
                mixes[i], post, comb = layer.hc_mixes(residual, layer.hc_ffn_fn, layer.hc_ffn_scale, layer.hc_ffn_base)
                v = layer.ffn_norm(layer.hc_pre(residual, pre))
                ids, weights = ffn.gate(v, masks[i])
                vectors.append(v)
                routes.append(ids)
                scores.append(weights)
                residuals.append(residual)
                posts.append(post)
                combinations.append(comb)

            # Every selected expert still receives a one-row vector and its original route weight.
            inputs = fake_quant_fp8_ue8m0(mx.concatenate(vectors, axis=1))
            routes = mx.concatenate(routes, axis=1)
            scores = mx.concatenate(scores, axis=1)
            project = ffn.routed_rows if isinstance(ffn, RowMoE) else ffn.switch_mlp
            outputs = project(inputs, routes, scores)
            # These BF16 matrices belong to the shared expert. Read each weight tile once
            # for the block while keeping the singleton dot product and BF16 cast per row.
            shared = ffn.shared_experts
            up = head_logits(inputs, shared.up_proj.weight).astype(inputs.dtype)
            gate = head_logits(inputs, shared.gate_proj.weight).astype(inputs.dtype)
            units = mx.ones((*inputs.shape[:-1], 1), dtype=mx.float32)
            switch = getattr(ffn.switch_mlp, "local", ffn.switch_mlp)
            activated = switch.activation(up, gate, units)
            shared_output = head_logits(activated, shared.down_proj.weight).astype(inputs.dtype)
            if isinstance(ffn, RowMoE):
                result = ffn.finish_rows(outputs, shared_output, inputs.dtype)
            else:
                result = (outputs.astype(mx.float32).sum(-2) + shared_output.astype(mx.float32)).astype(inputs.dtype)
            for i in range(count):
                hidden[i] = hc_expand(result[:, i:i+1], residuals[i], posts[i], combinations[i])
            if taps:
                captured.append(mx.concatenate(taps, axis=1))

        entry.offset = start+count
        final = [model.norm(model.layers[-1].hc_pre(h, pre)) for h, pre in zip(hidden, mixes)]
        logits = head_logits(mx.concatenate(final, axis=1), model.head.packed)
        result = LanguageModelOutput(logits=logits, hidden_states=captured)
        result.gdn_states = snapshots
        return result

    def rollback_speculative_cache(self, cache, snapshots, accepted, block_size):
        length = accepted if isinstance(accepted, int) else accepted[0]
        # Snapshot zero contains the previously emitted anchor.
        cache[0] = snapshots[int(length)]
