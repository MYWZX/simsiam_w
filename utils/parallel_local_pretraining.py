"""Independent detached local optimizer; never registered in the main model."""
import copy
import hashlib
import json
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

VERSION = 'parallel_local_detached_v1'
PROTOCOL = 'projection_only_v1_v2_parallel_local_60_v1'
OPTION = 'parallel_local'
SIGNATURE = 'parallel_local_pretraining_signature'
PREFIX = 'align_region_word.'


def validate(cfg):
    m, t = cfg.get('model', {}), cfg.get('train', {})
    x = m.get(OPTION)
    if x is None: return None
    if (not isinstance(x, dict) or set(x) != {'version', 'stage'} or x['version'] != VERSION
            or x['stage'] not in ('pretrain', 'downstream')
            or m.get('fusion', {}).get('mode') != 'projection_only_v1'
            or not m.get('shared_simsiam_projection') or m.get('shared_projection_project_patches', True)
            or not m.get('dual_quality_representation', {}).get('enabled')
            or m.get('region_projection_transfer') or m.get('relation_module_ablation')
            or m.get('align_match_residual') or m.get('global_adapter', {}).get('enabled')
            or any(t.get(k) for k in ('local_warm_start', 'semantic_pair_rank', 'refit_plan', 'fair_40plus20', 'quality_stage_checkpoint'))
            or t.get('pretraining_phase', 'joint') != 'joint' or not t.get('two_output_only') or t.get('quality_only')):
        raise ValueError('Parallel local mode requires the unchanged projection-only two-task control')
    if x['stage'] == 'pretrain':
        if (not t.get('use_joint_iqa_pretraining') or t.get('human_supervision_view') != 'three_view'
                or m.get('align_region_word') or m.get('align_evidence')
                or not t.get('disable_negative_relations') or float(t.get('lambda_quality_text_ce', 0)) != 0
                or any(t.get(k) for k in ('resume', 'pretrained_checkpoint'))
                or not t.get('layerwise_lr', {}).get('enabled')):
            raise ValueError('Parallel local pretraining starts fresh and preserves original clean MOS routes')
    else:
        e = m.get('align_evidence', {})
        if (t.get('use_joint_iqa_pretraining') or m.get('align_region_word') != {'version': 'clip_region_word_v1'}
                or e.get('temperature', {}).get('mode') != 'fixed' or e['temperature'].get('initial') != .1
                or e.get('coverage', {}).get('mode') != 'mean' or not e['coverage'].get('lexical_mask')
                or e.get('native_reference', {}).get('enabled')):
            raise ValueError('Parallel transfer requires the matched downstream tau=.1 lexical-mean route')
    return x['stage']


def configure(model, cfg):
    stage = validate(cfg)
    model.parallel_local_mode = stage
    if stage is None: return
    visual = model.backbone.global_encoder
    if (not visual._uses_open_clip or not hasattr(visual.backbone, 'output_tokens')
            or getattr(visual.backbone, 'pool_type', 'tok') != 'tok'
            or getattr(visual.backbone, 'attn_pool', None) is not None
            or model.backbone.text_encoder.num_context_tokens != 5
            or getattr(model.backbone.text_encoder.model, 'text_pool_type', 'argmax') != 'argmax'):
        raise ValueError('Parallel local requires standard CLIP ViT tokens and five contexts')
    model.register_buffer(SIGNATURE, torch.tensor(1, dtype=torch.int64))


def rng_devices(device):
    return [device.index if device.index is not None else torch.cuda.current_device()] if device.type == 'cuda' else []


def capture(text_encoder, prompts, device, patches):
    # Extra frozen-text call has no gradient, RNG advancement or AMP weight-cache side effects.
    with torch.random.fork_rng(devices=rng_devices(device)), torch.no_grad(), torch.autocast(
            device_type=device.type, enabled=torch.is_autocast_enabled(device.type), cache_enabled=False):
        tokens, ids = text_encoder.encode_token_features(prompts, device)
    return patches.detach(), tokens.detach(), ids.detach()


def tensor_sha(t):
    return hashlib.sha256(t.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()


class Runtime:
    """Plain Python owner: aux parameters are outside main.parameters()/PCGrad/clipping."""
    def __init__(self, model, optimizer, cfg, device):
        self.cfg, self.device = cfg, device
        iqa = model.iqa
        from models.region_word_alignment import RegionWordAlignment
        with torch.random.fork_rng(devices=rng_devices(device)):
            self.module = nn.ModuleDict(dict(
                matcher=RegionWordAlignment(iqa.backbone.global_encoder.backbone.conv1.out_channels,
                    iqa.backbone.text_encoder.model.token_embedding.embedding_dim, iqa.backbone.fused_dim),
                head=copy.deepcopy(iqa.align_patch_head))).to(device)
        main_ids = {id(p) for p in model.parameters()}
        aux_ids = {id(p) for p in self.module.parameters()}
        if main_ids & aux_ids or aux_ids & {id(p) for g in optimizer.param_groups for p in g['params']}:
            raise RuntimeError('Auxiliary parameters leaked into main PCGrad/optimizer/clipping')
        t, lr = cfg['train'], float(cfg['train']['lr'])
        layer = t['layerwise_lr']
        self.optimizer = torch.optim.AdamW([
            dict(params=list(self.module['matcher'].parameters()), name='projection', lr=lr*layer['align_patch_mult']),
            dict(params=list(self.module['head'].parameters()), name='head', lr=lr*layer['iqa_head_mult'])],
            weight_decay=float(t['weight_decay']))
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(self.optimizer,
            T_max=int(t['epochs']), eta_min=float(cfg.get('scheduler', {}).get('min_lr', 1e-6)))
        self.amp = bool(t.get('amp', True)) and device.type == 'cuda'
        self.scaler = torch.amp.GradScaler(device.type, enabled=self.amp)
        self.total_steps = self.total_updates = self.epoch = 0
        self.initial = self.transfer_hashes()
        self.audit = dict(version=VERSION, inputs_detached=True, main_optimizer_disjoint=True,
            main_pcgrad_unchanged=True, separate_gradient_clipping=True, separate_amp_scaler=True,
            rng_isolated=True, original_mos_paths=True, scoring_head='independent_trainable_copy_discarded_at_transfer',
            trainable_parameters=list(dict(self.module.named_parameters())),
            initial_projection_sha256=self.initial,
            grad_clip=float(t.get('grad_clip', 1.)), amp_enabled=self.amp,
            timing_scope='auxiliary_optimizer_step_excludes_token_extraction',
            optimizer=[dict(name=g['name'], lr=g['lr'], weight_decay=g['weight_decay'], parameter_count=sum(p.numel() for p in g['params'])) for g in self.optimizer.param_groups])

    def begin_epoch(self, epoch):
        self.epoch = epoch; self.steps = self.updates = 0
        self.sums = dict(loss=0., reg=0., rank=0., srocc=0.)
        self.optimizer_seconds = 0.

    def forward(self, cache):
        from models.region_word_alignment import content_token_mask
        from models.alignment_evidence import lexical_mask
        patches, tokens, ids = cache
        if patches.requires_grad or tokens.requires_grad: raise RuntimeError('Auxiliary input was not detached')
        mask = content_token_mask(ids, 5)
        mask, _ = lexical_mask(ids, mask, self.tokenizer)
        evidence, text, _, _, _ = self.module['matcher'](patches, tokens, mask, .1, {'mode': 'mean'})
        return torch.sigmoid(self.module['head'](torch.cat([evidence, text, (evidence-text).abs()], -1)).squeeze(-1))

    def step(self, cache, batch):
        from utils.losses import masked_pairwise_label_ranking_loss, masked_hard_pairwise_label_ranking_loss, masked_soft_spearman_loss
        t = self.cfg['train']; self.module.train()
        if self.device.type == 'cuda': torch.cuda.synchronize(self.device)
        started = time.perf_counter()
        with torch.random.fork_rng(devices=rng_devices(self.device)):
            self.optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=self.device.type, enabled=self.amp, cache_enabled=False):
                pred = self.forward(cache)
                target = batch['align_score'].to(self.device).float().view(-1).clamp(0, 1)
                reg = F.mse_loss(pred, target)
                rank_fn = masked_hard_pairwise_label_ranking_loss if t.get('pretrain_use_hard_rank', False) else masked_pairwise_label_ranking_loss
                kwargs = dict(topk_ratio=float(t.get('pretrain_hard_rank_ratio', .35))) if t.get('pretrain_use_hard_rank', False) else {}
                rank = rank_fn(pred, target, mask=torch.ones_like(target), margin=float(t.get('align_rank_margin', .05)), **kwargs)
                srocc = masked_soft_spearman_loss(pred, target, mask=torch.ones_like(target), tau=float(t.get('align_srocc_tau', t.get('pretrain_srocc_tau', .02))))
                loss = (float(t.get('lambda_align_pretrain_reg', .2))*reg
                        + float(t.get('lambda_align_pretrain_rank', .1))*rank
                        + float(t.get('lambda_align_pretrain_srocc', .02))*srocc)
            if not torch.isfinite(loss): raise RuntimeError('Nonfinite parallel local auxiliary loss')
            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.module.parameters(), float(t.get('grad_clip', 1.)))
            before = self.scaler.get_scale(); self.scaler.step(self.optimizer); self.scaler.update()
            successful = self.scaler.get_scale() >= before
        self.steps += 1; self.total_steps += 1
        self.updates += int(successful); self.total_updates += int(successful)
        for name, value in dict(loss=loss, reg=reg, rank=rank, srocc=srocc).items(): self.sums[name] += float(value.detach())
        self.optimizer_seconds += time.perf_counter()-started

    def end_epoch(self):
        if self.steps < 1 or self.updates < 1: raise RuntimeError('Parallel auxiliary epoch had no successful update')
        self.scheduler.step()
        return {**{'parallel_'+k:v/max(self.steps, 1) for k, v in self.sums.items()},
            'parallel_processed_steps':self.steps, 'parallel_optimizer_updates':self.updates,
            'parallel_amp_skipped_steps':self.steps-self.updates,
            'parallel_optimizer_seconds':self.optimizer_seconds,
            **{'parallel_lr_'+g['name']:g['lr'] for g in self.optimizer.param_groups}}

    def transfer_state(self):
        return {'iqa.'+PREFIX+k:v for k, v in self.module['matcher'].state_dict().items()}

    def transfer_hashes(self):
        return {PREFIX+k:tensor_sha(v) for k, v in self.module['matcher'].state_dict().items()}

    def transfer_record(self):
        return {**self.audit, 'epoch':self.epoch, 'processed_steps':self.total_steps,
            'optimizer_updates':self.total_updates, 'amp_skipped_steps':self.total_steps-self.total_updates,
            'projection_sha256':self.transfer_hashes(), 'head_transferred':False}

    def state_dict(self):
        return dict(model=self.module.state_dict(), optimizer=self.optimizer.state_dict(),
            scheduler=self.scheduler.state_dict(), scaler=self.scaler.state_dict(), metadata=self.transfer_record())


def initialize(model, optimizer, cfg, device):
    if validate(cfg) != 'pretrain': return None
    if getattr(model.iqa, 'parallel_local_mode', None) != 'pretrain':
        raise ValueError('Parallel runtime cannot attach to an unconfigured main model')
    runtime = Runtime(model, optimizer, cfg, device)
    runtime.tokenizer = model.iqa.backbone.text_encoder.tokenizer
    model._parallel_local_runtime = runtime  # Runtime is not nn.Module: no registration.
    with (Path(cfg['output_dir'])/'parallel_local_initialization.json').open('x') as stream:
        json.dump(runtime.audit, stream, indent=2)
    return runtime


def check_transfer(model, checkpoint, source, scope):
    stage = getattr(model, 'parallel_local_mode', None)
    if stage != 'downstream':
        if SIGNATURE in source: raise RuntimeError('Parallel-local checkpoint requires its explicit downstream mode')
        return
    if scope != 'representation' or validate(checkpoint.get('cfg', {})) != 'pretrain':
        raise RuntimeError('Parallel transfer requires matched main-pretraining representation source')
    if checkpoint.get('selection_metric') != 'val_component_anchor_SROCC' or checkpoint.get('checkpoint_scope') != 'representation':
        raise RuntimeError('Wrong parallel local source selection/scope')
    target = model.state_dict()
    keys = {k for k in target if k.startswith(PREFIX) or k == SIGNATURE}
    if keys != {k for k in source if k.startswith(PREFIX) or k == SIGNATURE}:
        raise RuntimeError('Incomplete parallel local projection transfer')
    for k in keys:
        if source[k].shape != target[k].shape or source[k].dtype != target[k].dtype or not torch.isfinite(source[k]).all():
            raise RuntimeError('Invalid parallel local tensor: '+k)
    if int(source[SIGNATURE]) != 1: raise RuntimeError('Unknown parallel local signature')


def record_transfer(model, source):
    if getattr(model, 'parallel_local_mode', None) != 'downstream': return
    for k, v in model.state_dict().items():
        if k.startswith(PREFIX) or k == SIGNATURE:
            if not torch.equal(v, source[k].to(v.device)): raise RuntimeError('Parallel local tensor not restored: '+k)
    model._region_projection_initialization = 'inherited_parallel_pretraining'
