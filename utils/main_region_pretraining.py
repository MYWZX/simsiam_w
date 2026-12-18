"""Explicit main-pretraining region projection contract; old defaults stay off."""
import hashlib
import json
from pathlib import Path

import torch

VERSION = 'main_pretrain_region_v1'
PROTOCOL = 'projection_only_v1_v2_main_region_v1'
PROTOCOL60 = 'projection_only_v1_v2_main_region_60_v1'
OPTION = 'region_projection_transfer'
PREFIX = 'align_region_word.'
SIGNATURE = 'main_region_pretraining_signature'


def validate(cfg):
    m, t = cfg.get('model', {}), cfg.get('train', {})
    if OPTION not in m:
        return False
    e = m.get('align_evidence', {})
    if (m[OPTION] != VERSION
            or m.get('align_region_word') != {'version': 'clip_region_word_v1'}
            or m.get('fusion', {}).get('mode') != 'projection_only_v1'
            or e.get('version') != 'align_evidence_v1'
            or e.get('temperature') != {'mode': 'fixed', 'initial': .1}
            or e.get('coverage') != {'mode': 'mean', 'lexical_mask': True}
            or e.get('native_reference', {}).get('enabled', False)
            or not t.get('two_output_only') or t.get('quality_only')
            or any(t.get(k) for k in ('local_warm_start', 'semantic_pair_rank',
                                      'fair_40plus20', 'refit_plan', 'quality_stage_checkpoint'))
            or t.get('pretraining_phase', 'joint') != 'joint'
            or m.get('align_match_residual')):
        raise ValueError('Main region transfer requires the versioned joint/60-epoch tau=.1 lexical-mean path')
    if t.get('use_joint_iqa_pretraining'):
        if (t.get('human_supervision_view') != 'three_view'
                or any(t.get(k) for k in ('pretrained_checkpoint', 'resume'))
                or not t.get('disable_negative_relations')
                or any(float(t.get(k, 0)) != 0 for k in ('lambda_neg', 'lambda_hard_neg', 'lambda_quality_text_ce'))
                or float(t.get('lambda_align_pretrain_reg', 0)) <= 0):
            raise ValueError('Main region pretraining requires fresh joint Clean View supervision; no warmup/project source')
    return True


def tensor_sha(value):
    return hashlib.sha256(value.detach().float().cpu().contiguous().numpy().tobytes()).hexdigest()


def check_transfer(model, checkpoint, source, scope):
    """Validate before ANY load. A declared transfer may never fall back to random."""
    source_keys = {k for k in source if k.startswith(PREFIX) or k == SIGNATURE}
    enabled = getattr(model, 'main_region_transfer', False)
    source_declared = SIGNATURE in source or checkpoint.get('cfg', {}).get('model', {}).get(OPTION) == VERSION
    if not enabled and source_declared:
        raise RuntimeError('Main-pretrained region weights require explicit region_projection_transfer; refusing silent discard')
    if not enabled:
        return
    expected = {k for k in model.state_dict() if k.startswith(PREFIX) or k == SIGNATURE}
    origin = checkpoint.get('cfg', {})
    if (scope != 'representation' or not origin.get('train', {}).get('use_joint_iqa_pretraining')
            or not validate(origin) or checkpoint.get('checkpoint_scope') != 'representation'
            or checkpoint.get('selection_metric') != 'val_component_anchor_SROCC'
            or source_keys != expected or not source_keys):
        raise RuntimeError('Incomplete/wrong-origin main-pretrained region projection transfer')
    target = model.state_dict()
    for key in expected:
        if source[key].shape != target[key].shape or source[key].dtype != target[key].dtype or not torch.isfinite(source[key]).all():
            raise RuntimeError('Invalid main-pretrained region tensor: ' + key)
    if int(source[SIGNATURE]) != 1:
        raise RuntimeError('Unknown main region pretraining signature')


def record_transfer(model, source):
    if not getattr(model, 'main_region_transfer', False):
        return
    for key, value in model.state_dict().items():
        if key.startswith(PREFIX) or key == SIGNATURE:
            if not torch.equal(value, source[key].to(value.device)):
                raise RuntimeError('Main-pretrained region tensor was not restored: ' + key)
    model._region_projection_initialization = 'inherited_main_pretraining'


def record_initialization(model, optimizer, cfg):
    protocol = cfg.get('train', {}).get('main_pretraining_protocol')
    from utils.relation_module_ablation import PROTOCOL as RELATION_PROTOCOL, NO_AT_PROTOCOL, record as relation_record
    from utils.parallel_local_pretraining import PROTOCOL as PARALLEL_PROTOCOL
    from utils.alignment_gate_inputs import PRETRAIN_PROTOCOL as GLA_PROTOCOL, initialization_record as gate_record
    from utils.score_fusion_swap import PROTOCOL as FUSION_SWAP_PROTOCOL, record as fusion_swap_record
    from utils.simsiam_ratio_search import PROTOCOLS as RATIO_PROTOCOLS, record as relation_ratio_record
    if protocol not in (PROTOCOL, PROTOCOL60, RELATION_PROTOCOL, NO_AT_PROTOCOL, PARALLEL_PROTOCOL, GLA_PROTOCOL, FUSION_SWAP_PROTOCOL, *RATIO_PROTOCOLS):
        return
    from utils.task_gradient_probe import new_region_parameter_record
    names = {id(p): n for n, p in model.named_parameters()}
    record = dict(version=protocol, original_pretrained_encoders=True,
                  project_checkpoint_loaded=False, additional_warmup_epochs=0,
                  region=new_region_parameter_record(model.iqa),
                  optimizer=[dict(name=g['name'], lr=g['lr'],
                                  parameters=[names[id(p)] for p in g['params']])
                             for g in optimizer.param_groups])
    relation = relation_record(model.iqa)
    if relation is not None:
        record['relation_module_ablation'] = relation
    if protocol == GLA_PROTOCOL:
        record['gla_gate'] = gate_record(model.iqa)
    if protocol == FUSION_SWAP_PROTOCOL:
        record['score_fusion_swap'] = fusion_swap_record(model.iqa)
    if protocol in RATIO_PROTOCOLS:
        record['simsiam_relation_weights'] = relation_ratio_record(cfg['train'])
    with (Path(cfg['output_dir']) / 'main_pretraining_initialization.json').open('x') as stream:
        json.dump(record, stream, indent=2)
