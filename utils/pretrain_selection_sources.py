"""Validate auxiliary checkpoints against the SAME completed control pretrain."""
import hashlib
import json
import math

import torch

VERSION = 'projection_only_v1_v2_pretrain_selection_60_v1'
SPECS = {'align': ('val_align_proxy_SROCC', 'best_align_pretrain.pth'),
         'joint': ('val_joint_SROCC', 'best_joint_pretrain.pth')}


def selected(rows, policy):
    metric, _ = SPECS[policy]
    epochs = [r for r in rows if r['event'] == 'epoch']
    finals = [json.loads(r['metrics_json']) for r in rows if r['event'] == 'final']
    if ([int(r['epoch']) for r in epochs] != list(range(1, 61)) or len(finals) != 1
            or finals[0].get('last_epoch') != 60 or any(r['event'] in ('resume', 'early_stop') for r in rows)):
        raise ValueError('Require the complete fresh 60-epoch control pretraining history')
    values = []
    for row in epochs:
        m = json.loads(row['metrics_json'])
        q, a, j = (m[k] for k in ('val_quality_proxy_SROCC', 'val_align_proxy_SROCC', 'val_joint_SROCC'))
        if not all(math.isfinite(x) and -1 <= x <= 1 for x in (q, a, j)):
            raise ValueError('Missing/nonfinite pretraining validation correlations')
        if not math.isclose(j, (q+a)/2, rel_tol=0, abs_tol=1e-12):
            raise ValueError('Joint metric must be the arithmetic mean of quality and alignment')
        values.append(m[metric])
    index = max(range(60), key=values.__getitem__)
    final = finals[0]
    if (final.get('best_'+policy+'_epoch') != index+1
            or final.get('best_'+policy+'_selection_value') != values[index]):
        raise ValueError('Auxiliary selection summary differs from actual validation argmax')
    return index+1, values[index]


def tensor_fingerprint(state, anchor):
    if not state or set(state) != set(anchor):
        raise ValueError('Missing/foreign representation tensors; no random fallback allowed')
    h = hashlib.sha256()
    for name in sorted(state):
        value, expected = state[name], anchor[name]
        if (not isinstance(value, torch.Tensor) or value.shape != expected.shape
                or value.dtype != expected.dtype or not torch.isfinite(value).all()):
            raise ValueError('Invalid representation tensor: '+name)
        header = json.dumps([name, str(value.dtype), list(value.shape)], separators=(',', ':')).encode()
        h.update(len(header).to_bytes(8, 'big')); h.update(header)
        h.update(value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def validate_payload(payload, anchor_payload, cfg, rows, policy):
    epoch, value = selected(rows, policy)
    metric, _ = SPECS[policy]
    if (payload.get('run_id') != cfg['run_id'] or payload.get('cfg') != anchor_payload['cfg']
            or payload.get('checkpoint_scope') != 'representation' or payload.get('selection_metric') != metric
            or payload.get('epoch') != epoch or payload.get('selection_value') != value):
        raise ValueError('Wrong pretraining run/config/scope/epoch/selection identity')
    return dict(selected_epoch=epoch, selection_metric=metric, selection_value=value,
                tensor_sha256=tensor_fingerprint(payload.get('model', {}), anchor_payload['model']),
                tensor_count=len(payload['model']), schema_matches_anchor=True)


def aliases(sources):
    same = sources['align']['tensor_sha256'] == sources['joint']['tensor_sha256']
    if sources['align']['selected_epoch'] == sources['joint']['selected_epoch'] and not same:
        raise ValueError('Same-epoch auxiliary checkpoints have different tensors; investigate before training')
    return dict(align='align', joint='align' if same else 'joint')
