"""One original-path 60-epoch pretrain with a detached parallel local optimizer."""
from pathlib import Path
import sys
import math
import json

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.run_main_region_60 import make_runner as sixty_runner
from utils.parallel_local_pretraining import VERSION, PROTOCOL, OPTION, SIGNATURE, validate


def make_runner():
    r = sixty_runner(); r.VERSION = PROTOCOL; r.ARMS = ('parallel',); r.GPU = 1
    r.CONFIG = Path('configs/parallel_local_60'); r.PROTOCOL_DOC = 'docs/parallel_local_60.md'
    r.PACK_NOTE = 'Original main MOS/PCGrad paths plus a detached, RNG-isolated local auxiliary optimizer within the same 60 epochs. Only two local projections transfer; private auxiliary head discarded. No warmup. Compare to existing 60-epoch control; extra compute is reported separately.'
    old_budget = r.original_budget
    r.original_budget = lambda: dict(old_budget(), note=r.PACK_NOTE)
    template = sixty_runner(); template.VERSION = PROTOCOL
    def expected_config(arm, stage):
        if arm != 'parallel': raise ValueError('Only the detached parallel arm')
        c = template.expected_config('control', stage)
        c['model'][OPTION] = dict(version=VERSION, stage='pretrain' if stage == 'pretrain' else 'downstream')
        for k in ('run_id','output_dir','results_csv'): c[k] = c[k].replace('_control_', '_parallel_')
        if stage != 'pretrain': c['train']['pretrained_checkpoint'] = c['train']['pretrained_checkpoint'].replace('_control_', '_parallel_')
        return c
    r.expected_config = expected_config
    r.region_initialization = lambda arm: 'inherited_parallel_pretraining'
    original_pretrain = r.pretrain_artifacts
    def pretrain_artifacts(arm):
        import torch
        fp = original_pretrain(arm); d, table = r.paths(arm, 'pretrain')
        initial = r.base.read_json(d/'parallel_local_initialization.json')
        required = ('inputs_detached','main_optimizer_disjoint','main_pcgrad_unchanged',
                    'separate_gradient_clipping','separate_amp_scaler','rng_isolated','original_mos_paths')
        if initial['version'] != VERSION or any(initial.get(k) is not True for k in required):
            raise ValueError('Missing gradient/RNG/optimizer isolation evidence')
        if set(initial['initial_projection_sha256']) != {'align_region_word.image_projection.weight','align_region_word.text_projection.weight'}:
            raise ValueError('Missing initial local projections')
        if any(not n.startswith(('matcher.','head.')) for n in initial['trainable_parameters']):
            raise ValueError('Wrong independent auxiliary trainable scope')
        if {g['name']:g['lr'] for g in initial['optimizer']} != {'projection':4e-5,'head':1e-4}:
            raise ValueError('Unexpected auxiliary initial learning rates')
        if any(g['weight_decay'] != .001 for g in initial['optimizer']) or initial['grad_clip'] != 1.:
            raise ValueError('Auxiliary weight decay/clipping changed')
        selected_updates = 0
        for row in r.rows(table):
            if row['event'] != 'epoch': continue
            epoch = int(row['epoch']); m = json.loads(row['metrics_json'])
            if (m['train_parallel_processed_steps'] != r.BATCHES or m['train_parallel_optimizer_updates'] <= 0
                    or m['train_parallel_amp_skipped_steps'] < 0
                    or m['train_parallel_optimizer_updates']+m['train_parallel_amp_skipped_steps'] != r.BATCHES
                    or not all(math.isfinite(m['train_parallel_'+k]) for k in ('loss','reg','rank','srocc','optimizer_seconds'))
                    or m['train_parallel_optimizer_seconds'] < 0):
                raise ValueError('Incomplete/nonfinite parallel local update budget')
            if epoch <= fp['selected_epoch']: selected_updates += m['train_parallel_optimizer_updates']
            for g in initial['optimizer']:
                expected = 1e-6+(g['lr']-1e-6)*(1+math.cos(math.pi*epoch/60))/2
                if not math.isclose(m['train_parallel_lr_'+g['name']], expected, rel_tol=1e-10, abs_tol=1e-12):
                    raise ValueError('Parallel auxiliary LR schedule differs')
        payload = torch.load(fp['checkpoint'], map_location='cpu', weights_only=False)
        meta = payload.get('parallel_local_metadata', {})
        state = payload['model']
        signature = state.get('iqa.'+SIGNATURE)
        if (not isinstance(signature, torch.Tensor) or signature.dtype != torch.int64
                or signature.shape != torch.Size([]) or int(signature) != 1):
            raise ValueError('Invalid selected parallel local signature')
        if (validate(payload['cfg']) != 'pretrain' or int(state.get('iqa.'+SIGNATURE, 0)) != 1
                or meta.get('epoch') != fp['selected_epoch'] or meta.get('head_transferred') is not False
                or meta.get('processed_steps') != fp['selected_epoch']*r.BATCHES
                or meta.get('optimizer_updates') != selected_updates
                or meta.get('projection_sha256') != fp['region_projection_sha256']):
            raise ValueError('Selected same-epoch parallel local source incomplete')
        if any(meta['projection_sha256'][k] == initial['initial_projection_sha256'][k] for k in meta['projection_sha256']):
            raise ValueError('Selected parallel projections never changed')
        if any(('parallel_' in k and k != 'iqa.'+SIGNATURE) or 'matcher.' in k for k in state):
            raise ValueError('Temporary auxiliary head/state leaked into transfer')
        expected_shapes = {'image_projection.weight':(256,1024), 'text_projection.weight':(256,768)}
        if len(fp['region_projection_sha256']) != 2:
            raise ValueError('Exactly two local projection tensors must transfer')
        for key,shape in expected_shapes.items():
            tensor = state['iqa.align_region_word.'+key]
            if tuple(tensor.shape) != shape or tensor.dtype != torch.float32 or not torch.isfinite(tensor).all():
                raise ValueError('Invalid selected parallel projection tensor')
        fp['parallel_local_metadata'] = meta
        return fp
    r.pretrain_artifacts = pretrain_artifacts
    original_downstream = r.downstream_artifacts
    def downstream_artifacts(arm, ds, fp):
        original_downstream(arm, ds, fp)
        d, _ = r.paths(arm, ds); md = r.base.read_json(d/'run_metadata.json')
        if {x['name']:x['sha256'] for x in md['region_word_initialization']} != fp['region_projection_sha256']:
            raise ValueError('Downstream parallel projection values do not match selected source')
    r.downstream_artifacts = downstream_artifacts
    return r


if __name__ == '__main__': make_runner().main()
