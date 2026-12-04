"""Default-off PI/AG/AT removal with strict, variant-specific transfer."""
import torch
from torch import nn

VERSION = 'relation_modules_v1'
PROTOCOL = 'projection_only_v1_v2_relation_modules_60_v1'
NO_AT_PROTOCOL = 'projection_only_v1_v2_no_at_60_v1'
OPTION = 'relation_module_ablation'
SIGNATURE = 'relation_module_ablation_signature'
REMOVED = {'no_pi': ('shared_image_projector',),
           'no_ag': ('align_global_adapter',),
           'no_ag_at': ('align_global_adapter', 'align_text_adapter'),
           'no_at': ('align_text_adapter',)}
# Persistent IDs: never renumber historical checkpoint signatures.
IDS = {'no_pi': 1, 'no_ag': 2, 'no_ag_at': 3, 'no_at': 4}
MODULES = ('shared_image_projector', 'shared_text_projector', 'align_global_adapter', 'align_text_adapter')


def variant(cfg):
    m, t = cfg.get('model', {}), cfg.get('train', {})
    options = m.get(OPTION)
    if options is None:
        return None
    if (not isinstance(options, dict) or set(options) != {'version', 'variant'}
            or options['version'] != VERSION or options['variant'] not in REMOVED
            or m.get('fusion', {}).get('mode') != 'projection_only_v1'
            or not m.get('shared_simsiam_projection') or m.get('shared_projection_project_patches', True)
            or not m.get('align_adapter', {}).get('enabled') or not m['align_adapter'].get('adapt_text')
            or not t.get('two_output_only') or t.get('quality_only')
            or m.get('region_projection_transfer') or m.get('align_branch_control')
            or m.get('align_match_residual')
            or any(t.get(k) for k in ('local_warm_start', 'semantic_pair_rank', 'fair_40plus20', 'refit_plan', 'quality_stage_checkpoint'))
            or t.get('pretraining_phase', 'joint') != 'joint'):
        raise ValueError('PI/AG/AT ablation requires an explicit supported variant and unchanged projection-only shared routes')
    if t.get('use_joint_iqa_pretraining') and (m.get('align_region_word') or m.get('align_evidence')
            or t.get('human_supervision_view') != 'three_view' or not t.get('disable_negative_relations')
            or any(t.get(k) for k in ('resume', 'pretrained_checkpoint'))):
        raise ValueError('Relation ablation pretraining must start fresh on the original joint Clean View path')
    return options['variant']


def apply(model, cfg):
    name = variant(cfg)
    model.relation_ablation_variant = name
    if name is None:
        return
    # Construct then remove: surviving modules and later SimSiam predictors keep
    # the control's seeded initialization. No deleted weights enter state/optimizer.
    for module in REMOVED[name]:
        setattr(model, module, nn.Identity())
    model.register_buffer(SIGNATURE, torch.tensor(IDS[name], dtype=torch.int64))


def record(model):
    name = getattr(model, 'relation_ablation_variant', None)
    if name is None:
        return None
    for key in REMOVED[name]:
        if not isinstance(getattr(model, key), nn.Identity) or list(getattr(model, key).parameters()):
            raise RuntimeError('Removed relation module still has computation/parameters: '+key)
    return dict(version=VERSION, variant=name, removed=list(REMOVED[name]),
                replacement='parameter_free_identity', pi_l2_normalization_retained=True,
                surviving_modules=[k for k in MODULES if k not in REMOVED[name]],
                signature=IDS[name])


def validate_state(state, cfg):
    """Check compact checkpoints without constructing/downloading the encoders."""
    name = variant(cfg)
    source = {k.removeprefix('module.').removeprefix('iqa.'): v for k, v in state.items()}
    sig = source.get(SIGNATURE)
    if name is None:
        if sig is not None:
            raise RuntimeError('Ablated representation cannot initialize the full control')
        return
    if sig is None or sig.shape != torch.Size([]) or sig.dtype != torch.int64 or int(sig) != IDS[name]:
        raise RuntimeError('Missing/wrong relation ablation signature')
    for module in MODULES:
        keys = [k for k in source if k.startswith(module+'.')]
        if module in REMOVED[name]:
            if keys:
                raise RuntimeError('Deleted module weights must not be loaded or silently ignored: '+module)
        elif not keys:
            raise RuntimeError('Missing retained relation module: '+module)


def check_transfer(model, checkpoint, source, scope):
    name = getattr(model, 'relation_ablation_variant', None)
    if name is None:
        if SIGNATURE in source:
            raise RuntimeError('Relation ablation checkpoint cannot load into another architecture')
        return
    cfg = checkpoint.get('cfg', {})
    if scope != 'representation' or variant(cfg) != name or not cfg.get('train', {}).get('use_joint_iqa_pretraining'):
        raise RuntimeError('Wrong source/scope for relation ablation transfer')
    validate_state(source, cfg)
    if not torch.equal(source[SIGNATURE].cpu(), model.state_dict()[SIGNATURE].cpu()):
        raise RuntimeError('Cross-variant relation ablation transfer refused')
