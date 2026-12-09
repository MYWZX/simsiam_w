"""Backward-compatible alignment auxiliary weights and pairwise-rank settings."""
import math


def alignment_aux_weights(train):
    shared=float(train.get('lambda_align_aux',.3))
    global_weight=float(train.get('lambda_align_global_aux',shared))
    local_weight=float(train.get('lambda_align_local_aux',shared))
    if any(not math.isfinite(x) or x<0 for x in (shared,global_weight,local_weight)):
        raise ValueError('Alignment auxiliary weights must be finite and nonnegative')
    return global_weight,local_weight


def alignment_pairwise_rank_settings(train):
    """Resolve alignment-only overrides without changing historical defaults."""
    margin = float(train.get('align_pairwise_rank_margin', train.get('rank_margin', .02)))
    ratio = float(train.get('align_pairwise_hard_ratio', train.get('hard_rank_ratio', .35)))
    if any(k in train for k in ('align_pairwise_rank_margin', 'align_pairwise_hard_ratio')):
        if not math.isfinite(margin) or margin < 0:
            raise ValueError('align_pairwise_rank_margin must be finite and nonnegative')
        if not math.isfinite(ratio) or not 0 < ratio <= 1:
            raise ValueError('align_pairwise_hard_ratio must be finite and in (0, 1]')
        if 'align_pairwise_hard_ratio' in train and not train.get('use_hard_rank', False):
            raise ValueError('align_pairwise_hard_ratio requires use_hard_rank=true')
    return margin, ratio
