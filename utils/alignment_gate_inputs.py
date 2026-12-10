"""Explicit downstream-only alignment-gate input ablations; old defaults unchanged."""
import hashlib
import torch
from torch import nn

DEFAULT = 'global_text_scores'
MODES = {DEFAULT: 0, 'global_local_text_scores': 1, 'scores_only': 2}


def configure(model, cfg):
    mode = cfg['model'].get('align_gate', {}).get('input_mode', DEFAULT)
    if mode not in MODES:
        raise ValueError('Unknown align_gate.input_mode: '+str(mode))
    model.align_gate_input_mode = mode
    if mode == DEFAULT:return
    m, t = cfg['model'], cfg.get('train', {})
    if (m.get('fusion', {}).get('mode') != 'projection_only_v1' or
            not t.get('two_output_only', False) or t.get('quality_only', False) or
            t.get('use_joint_iqa_pretraining', False) or
            model.align_output_mode != 'learned' or model.align_local_pool != 'text' or
            model.align_region_word is not None or model.align_evidence is not None or
            model.use_align_prompt_cross_attention or model.use_align_vmamba or
            m.get('main_region_pretraining') or m.get('parallel_local') or
            m.get('relation_module_ablation') or m.get('align_branch_control')):
        raise ValueError('Gate-input controls require original downstream two-task projection-only learned gate')
    if any(float(t.get(k, 0)) != 0 for k in ('lambda_align_gate_reg', 'lambda_dynamic_align_gate', 'lambda_fusion_gate')):
        raise ValueError('Gate-input controls cannot combine extra gate supervision')
    # Construct the historical model first, then replace only the first gate
    # layer inside an RNG fork. Every other initialization and RNG draw survives.
    width = model.backbone.fused_dim
    in_features = width*3+2 if mode == 'global_local_text_scores' else 2
    previous = model.align_gate[0]
    with torch.random.fork_rng(devices=[]):
        model.align_gate[0] = nn.Linear(in_features, previous.out_features,
                                       device=previous.weight.device, dtype=previous.weight.dtype)


def gate_input(model, global_feature, local_feature, text_feature, global_score, local_score):
    mode = model.align_gate_input_mode
    scores = [global_score.unsqueeze(-1), local_score.unsqueeze(-1)]
    if mode == 'scores_only':return torch.cat(scores, dim=-1)
    if mode == 'global_local_text_scores':
        return torch.cat([global_feature, local_feature, text_feature, *scores], dim=-1)
    return torch.cat([global_feature, text_feature, *scores], dim=-1)


def check_representation_transfer(model, loadable, scope):
    if getattr(model, 'align_gate_input_mode', DEFAULT) == DEFAULT:return
    if scope != 'representation' or any(k.startswith('align_gate.') for k in loadable):
        raise ValueError('Gate controls must reset the downstream gate and load only complete representation')


def initialization_record(model):
    mode = getattr(model, 'align_gate_input_mode', DEFAULT)
    if mode == DEFAULT:return None
    return dict(version='align_gate_inputs_v1', mode=mode,
                input_dim=model.align_gate[0].in_features,
                hidden_dim=model.align_gate[0].out_features,
                inputs=(['g_A', 'p_A', 't_A', 's_G', 's_L'] if mode == 'global_local_text_scores'
                        else ['s_G', 's_L']),
                local_feature='text_weighted_pool_of_AP_P0',
                initialization='seeded_new_downstream_gate_not_transferred',
                preserve_other_initialization_and_rng=True,
                parameters=[dict(name='align_gate.'+k, shape=list(p.shape),
                                 sha256=hashlib.sha256(p.detach().cpu().contiguous().numpy().tobytes()).hexdigest())
                            for k, p in model.align_gate.named_parameters()])
