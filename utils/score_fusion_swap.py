"""Independent quality-dynamic / alignment-scalar score fusion experiments."""
import copy
import hashlib
import torch
from torch import nn

VERSION='score_fusion_swap_v1'
PROTOCOL='projection_only_v1_v2_score_fusion_swap60_v1'
OPTION='score_fusion_swap'
SIGNATURE='score_fusion_swap_signature'
IDS={'quality_dynamic':1,'align_scalar':2}


def configure(model,cfg):
    spec=cfg['model'].get(OPTION)
    model.score_fusion_swap_variant=None
    if spec is None:return
    m,t=cfg['model'],cfg.get('train',{})
    if (not isinstance(spec,dict) or set(spec)!={'version','variant'} or spec.get('version')!=VERSION
            or spec.get('variant') not in IDS):raise ValueError('Unknown score fusion swap version/variant')
    variant=spec['variant'];pre=bool(t.get('use_joint_iqa_pretraining'))
    if (m.get('fusion',{}).get('mode')!='projection_only_v1' or not t.get('two_output_only')
            or t.get('quality_only') or not model.dual_quality_representation
            or model.quality_adapter_mode not in ('replace','residual_feature')
            or model.quality_no_local_branch or model.quality_global_only
            or model.quality_sample_gate is not None or model.quality_branch_use_text_gate
            or model.align_output_mode!='learned' or model.align_local_pool!='text'
            or model.align_region_word is not None or model.align_evidence is not None
            or model.use_align_vmamba or model.use_align_prompt_cross_attention
            or model.use_quality_local_attention or model.use_quality_text_bank or model.use_align_text_bank
            or m.get('align_gate',{}).get('input_mode','global_text_scores')!='global_text_scores'
            or m.get('align_gate',{}).get('pretrain_protocol') or m.get('relation_module_ablation')
            or m.get('parallel_local') or m.get('align_branch_control')):
        raise ValueError('Score fusion swap requires unmodified original two-task projection-only paths')
    if any(float(t.get(k,0))!=0 for k in ('lambda_align_gate_reg','lambda_dynamic_align_gate','lambda_fusion_gate')):
        raise ValueError('Extra gate supervision is unsupported')
    if pre and (t.get('main_pretraining_protocol')!=PROTOCOL or t.get('epochs')!=60
            or t.get('fixed_training_epochs')!=60 or t.get('human_supervision_view')!='three_view'
            or any(t.get(k) for k in ('resume','pretrained_checkpoint'))):
        raise ValueError('Score fusion swap requires fresh 60-epoch Clean View pretraining')
    model.score_fusion_swap_variant=variant
    model.score_fusion_swap_stage='pretrain' if pre else 'downstream'
    if variant=='quality_dynamic':
        # Same MLP architecture and seeded initial values as GLA, independent weights.
        model.quality_dynamic_gate=copy.deepcopy(model.align_gate)
        model.quality_mix_logit.requires_grad_(False)
    else:
        model.align_gate=nn.Identity()
        model.align_score_mix_logit=nn.Parameter(torch.tensor(0.0))
    model.register_buffer(SIGNATURE,torch.tensor(IDS[variant],dtype=torch.int64))


def scope(model):
    variant=getattr(model,'score_fusion_swap_variant',None)
    if variant=='quality_dynamic':return 'quality_dynamic_gate.'
    if variant=='align_scalar':return 'align_score_mix_logit'
    return None


def record(model):
    variant=getattr(model,'score_fusion_swap_variant',None)
    if variant is None:return None
    prefix=scope(model)
    params=[dict(name=k,shape=list(p.shape),sha256=hashlib.sha256(p.detach().cpu().contiguous().numpy().tobytes()).hexdigest())
            for k,p in model.named_parameters() if k.startswith(prefix)]
    return dict(version=VERSION,variant=variant,signature=IDS[variant],stage=model.score_fusion_swap_stage,
        inputs=['quality_global_head_feature','quality_local_feature','quality_global_score','quality_local_score'] if variant=='quality_dynamic' else [],
        formula='gamma_Q*s_QG+(1-gamma_Q)*s_QL' if variant=='quality_dynamic' else '(1-beta_A)*s_AG+beta_A*s_AL',
        architecture='MLP:2D+2->hidden->1; GELU,Dropout,sigmoid' if variant=='quality_dynamic' else 'one shared trainable logit; beta_A=sigmoid(logit)',
        initial_scalar_local_weight=None if variant=='quality_dynamic' else .5,
        reset_at_downstream=True,parameters=params,
        quality_uses_text=False,preserve_other_initialization_and_rng=True)


def check_transfer(model,checkpoint,source,scope_name):
    variant=getattr(model,'score_fusion_swap_variant',None)
    if variant is None:
        if SIGNATURE in source:raise ValueError('Fusion-swap source requires matched target variant')
        return
    sig=source.get(SIGNATURE);cfg=checkpoint.get('cfg',{})
    if (not isinstance(sig,torch.Tensor) or sig.dtype!=torch.int64 or sig.ndim!=0 or int(sig)!=IDS[variant]
            or cfg.get('model',{}).get(OPTION)!={'version':VERSION,'variant':variant}
            or cfg.get('train',{}).get('main_pretraining_protocol')!=PROTOCOL
            or not cfg['train'].get('use_joint_iqa_pretraining') or cfg['train'].get('fixed_training_epochs')!=60
            or checkpoint.get('checkpoint_scope')!='representation' or scope_name!='representation'
            or checkpoint.get('selection_metric')!='val_component_anchor_SROCC'):
        raise ValueError('Missing/wrong matched score-fusion pretraining source')
