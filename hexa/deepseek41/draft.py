"""Load the three trained DSpark stages from the same pinned snapshot."""

from pathlib import Path

import mlx.core as mx
from mlx_vlm.speculative.drafters.deepseek_v41_dspark.config import ModelConfig as DraftConfig
from mlx_vlm.speculative.drafters.deepseek_v41_dspark.deepseek_v41_dspark import DeepseekV41DsparkDraftModel

from hexa.ernie.st import Checkpoint
from .kernels import head_logits
from .model import dense_tensor, load_block


class NativeDraft(DeepseekV41DsparkDraftModel):
    """Use the grouped BF16 target head only for the drafter's proposed positions."""

    def _logits(self, hidden):
        if self.use_grouped_head:
            return head_logits(hidden, self._lm_head_fn.packed)
        return super()._logits(hidden)


def load_draft(model, root: Path):
    cfg = model.config
    draft_cfg = DraftConfig(text_config=cfg, n_mtp_layers=cfg.num_nextn_predict_layers,
                             block_size=cfg.dspark_block_size + 1, mask_token_id=cfg.dspark_noise_token_id,
                             markov_rank=cfg.dspark_markov_rank, target_layer_ids=cfg.dspark_target_layer_ids)
    draft = NativeDraft(draft_cfg)
    checkpoint = Checkpoint(root)
    for index, stage in enumerate(draft.stages):
        load_block(checkpoint, stage, f"mtp.{index}.", cfg, range(cfg.dspark_n_routed_experts))
    prefix = f"mtp.{len(draft.stages) - 1}.markov_head."
    draft.markov_head.load_weights([
        ("markov_w1.weight", dense_tensor(checkpoint, prefix+"embed.weight").astype(mx.float32)),
        ("markov_w2.weight", dense_tensor(checkpoint, prefix+"head.weight").astype(mx.float32))])
    mx.eval(draft.markov_head.parameters())
    return draft
