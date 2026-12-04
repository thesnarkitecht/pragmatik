"""Greedy Ergo DSpark proposals from five target residual streams and the shared LM head."""
import json
from pathlib import Path

import mlx.core as mx

from target import MAX_VERIFY_ROWS, rms
from serving_policy import ANE_PROJECTION_ROWS


def heads(x, count):
    return x.reshape(1, x.shape[0], count, 128).transpose(0, 2, 1, 3)


class Draft:
    def __init__(self, root, stage):
        cfg = json.loads((Path(root) / "config.json").read_text())
        self.taps = tuple(cfg["dflash_config"]["target_layer_ids"])
        if cfg["architectures"] != ["DSparkDraftModel"] or self.taps != (1, 16, 31, 46, 61):
            raise ValueError("Expected the released Ergo DSpark drafter")
        self.model = stage
        self.theta = cfg["rope_theta"]
        self.window = cfg["sliding_window"]
        self.max_block = cfg["block_size"]
        self.mask = cfg["dflash_config"]["mask_token_id"]
        self.ane = None
        self.ane_enabled = False
        self.ane_failed = False
        self.weights = mx.load(str(Path(root) / "model.safetensors"))
        self.layers = []
        kv_weights = []
        for i in range(cfg["num_hidden_layers"]):
            prefix = f"layers.{i}."
            layer = {k[len(prefix):]: self.weights.pop(k) for k in list(self.weights) if k.startswith(prefix)}
            q, k, v = (layer.pop(f"self_attn.{name}_proj.weight") for name in "qkv")
            layer["qkv"] = mx.concatenate([q, k, v])
            kv_weights.extend([k, v])
            layer["gate_up"] = mx.concatenate([layer.pop("mlp.gate_proj.weight"), layer.pop("mlp.up_proj.weight")])
            mx.eval(list(layer.values()))
            self.layers.append(layer)
        self.context_kv = mx.concatenate(kv_weights)
        mx.eval(self.context_kv, list(self.weights.values()))
        self.reset()

    def reset(self):
        self.ane_blocks = 0
        self.offset = 0
        self.cache = [None] * len(self.layers)

    def trim(self, count):
        if count:
            self.cache = [(k[:, :, :-count], v[:, :, :-count]) for k, v in self.cache]
            self.offset -= count

    def rotary(self, x):
        return mx.fast.rope(x, 128, traditional=False, base=self.theta, scale=1, offset=self.offset)

    def observe(self, taps, eager=True, independent=()):
        features = mx.concatenate([taps[i] for i in self.taps], axis=-1)
        context = rms(features @ self.weights["fc.weight"].T, self.weights["hidden_norm.weight"])
        if self.ane_enabled and not self.ane_failed and independent and features.shape[0] in ANE_PROJECTION_ROWS:
            try:
                if self.ane is None:
                    from ane_runtime import ANEContext
                    self.ane=ANEContext(self.context_kv)
                output=self.ane.project(context,independent)
                self.ane_blocks+=1
            except (OSError,RuntimeError,ImportError,ValueError) as exc:
                import sys
                print(f"ANE draft projection unavailable: {exc}",file=sys.stderr,flush=True)
                self.ane_failed=True
                output=context @ self.context_kv.T
        else:
            output=context @ self.context_kv.T
        projected = mx.split(output, len(self.layers)*2, axis=-1)
        for i, w in enumerate(self.layers):
            k = heads(projected[2*i], 8)
            k = self.rotary(rms(k, w["self_attn.k_norm.weight"]))
            v = heads(projected[2*i + 1], 8)
            prev = self.cache[i]
            if prev:
                k = mx.concatenate([prev[0], k], axis=2)
                v = mx.concatenate([prev[1], v], axis=2)
            keep = self.window + min(features.shape[0], MAX_VERIFY_ROWS)
            self.cache[i] = (k[:, :, -keep:], v[:, :, -keep:])
        self.offset += features.shape[0]
        if eager:
            mx.eval(self.cache)

    def attend(self,q0,k0,v0,w,ck,cv):
        length=q0.shape[0]
        q = self.rotary(rms(heads(q0, 64), w["self_attn.q_norm.weight"]))
        k = self.rotary(rms(heads(k0, 8), w["self_attn.k_norm.weight"]))
        v = heads(v0, 8)
        k = mx.concatenate([ck[:, :, -(self.window-1):], k], axis=2)
        v = mx.concatenate([cv[:, :, -(self.window-1):], v], axis=2)
        mask = "causal"
        if k.shape[2] > self.window:
            qpos = mx.arange(self.offset, self.offset + length)[:, None]
            kpos = mx.arange(self.offset + length - k.shape[2], self.offset + length)[None, :]
            mask = (kpos <= qpos) & (kpos > qpos - self.window)
        att = mx.fast.scaled_dot_product_attention(q, k, v, scale=128**-0.5, mask=mask)
        return att

    def features(self, anchor, length):
        if not 1 <= length <= self.max_block or self.offset == 0:
            raise ValueError("A draft needs target context and one to eight query positions")
        x = self.model.embed([anchor] + [self.mask] * (length - 1)).astype(mx.bfloat16)
        for (ck, cv), w in zip(self.cache, self.layers):
            h = rms(x, w["input_layernorm.weight"])
            q0, k0, v0 = mx.split(h @ w["qkv"].T, [8192, 9216], axis=-1)
            att = self.attend(q0,k0,v0,w,ck,cv)
            x = x + att.transpose(0, 2, 1, 3).reshape(length, -1) @ w["self_attn.o_proj.weight"].T
            h = rms(x, w["post_attention_layernorm.weight"])
            gate, up = mx.split(h @ w["gate_up"].T, 2, axis=-1)
            x = x + ((gate * mx.sigmoid(gate)) * up) @ w["mlp.down_proj.weight"].T
        return rms(x, self.weights["norm.weight"])

    def features_packed(self, requests):
        """Run the shared draft weights once across independent conversations."""
        ids = []
        slices = []
        for draft,anchor,width in requests:
            start = len(ids)
            ids.extend([anchor]+[self.mask]*(width-1))
            slices.append((draft,slice(start,len(ids))))
        x = self.model.embed(ids).astype(mx.bfloat16)
        def project(value,weight):
            return self.model.project(value,weight).astype(mx.bfloat16)
        for i,w in enumerate(self.layers):
            h = rms(x,w["input_layernorm.weight"])
            q,k,v = mx.split(project(h,w["qkv"]),[8192,9216],axis=-1)
            contexts = []
            for draft,rows in slices:
                ck,cv = draft.cache[i]
                att = draft.attend(q[rows],k[rows],v[rows],w,ck,cv)
                contexts.append(att.transpose(0,2,1,3).reshape(rows.stop-rows.start,-1))
            x = x + project(mx.concatenate(contexts),w["self_attn.o_proj.weight"])
            h = rms(x,w["post_attention_layernorm.weight"])
            gate,up = mx.split(project(h,w["gate_up"]),2,axis=-1)
            x = x + project((gate*mx.sigmoid(gate))*up,w["mlp.down_proj.weight"])
        return rms(x,self.weights["norm.weight"])

    def propose(self, anchor, length):
        base = (self.features(anchor,length) @ self.model.head.T).astype(mx.float32)
        previous = mx.array([anchor], dtype=mx.uint32)
        result = []
        for i in range(length):
            markov = self.weights["markov_head.markov_w1.weight"][previous]
            bias = (markov @ self.weights["markov_head.markov_w2.weight"].T).astype(mx.float32)
            previous = mx.argmax(base[i] + bias, axis=-1)
            result.append(previous)
        return mx.concatenate(result).tolist()


class ShardedDraftHead:
    """Run the shared vocabulary projection and dependent Markov decisions on all GPUs."""

    def __init__(self, model):
        self.model = model
        path = Path.home()/"ergo-bench/draft-heads"/f"markov-{model.size}-{model.rank}.safetensors"
        arrays = mx.load(str(path))
        self.w1,self.w2 = arrays["w1"],arrays["w2"]
        if self.w2.shape != (model.local_head.shape[0],256):
            raise ValueError("Draft vocabulary slice disagrees with the target partition")
        mx.eval(self.w1,self.w2)

    def propose(self, draft, anchor, length):
        return self.propose_many([(draft, anchor, length)])[0]

    def propose_many(self, requests):
        model = self.model
        if model.rank == 0:
            draft,anchor,width = requests[0]
            features = draft.features(anchor,width) if len(requests)==1 else draft.features_packed(requests)
        else:
            features = mx.zeros((sum(width for _, _, width in requests), 8192), dtype=mx.bfloat16)
        features = model.comm.all_sum(features)
        base = model.project(features, model.local_head).astype(mx.bfloat16).astype(mx.float32)
        anchors = [anchor for _, anchor, _ in requests]
        widths = [width for _, _, width in requests]
        starts = []
        offset = 0
        for width in widths:
            starts.append(offset)
            offset += width
        previous = mx.array(anchors, dtype=mx.int32)
        steps = []
        for row in range(max(widths)):
            # Completed lanes are ignored after their requested width.
            markov = model.project(self.w1[mx.clip(previous, 0, self.w1.shape[0]-1)], self.w2).astype(mx.bfloat16)
            if len(requests) == 1:
                scores = base[row:row+1]
            else:
                indices = mx.array([start + min(row,width-1) for start,width in zip(starts,widths)])
                scores = base[indices]
            previous = model.select_vocab(scores + markov.astype(mx.float32))
            steps.append(previous)
        result = mx.stack(steps, axis=1).tolist()
        model.comm._last = None
        return [tokens[:width] for tokens,width in zip(result,widths)]
