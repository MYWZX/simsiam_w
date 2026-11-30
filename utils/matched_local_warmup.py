"""Strict two-projection transfer from the independently completed RichHF warmup."""
import copy
import hashlib
from pathlib import Path
import torch
from utils.run_metadata import checkpoint_fingerprint

VERSION='matched_local_projection_start_v1'


def validate_downstream_config(cfg):
    t,m=cfg['train'],cfg['model'];x=t['local_warm_start']
    from scripts.run_matched_local_warmup import config
    expected=config()['model']['align_evidence']
    if (set(x)!={'version','checkpoint','sha256'} or x['version']!=VERSION
            or not isinstance(x['sha256'],str) or len(x['sha256'])!=64
            or not isinstance(x['checkpoint'],str) or not x['checkpoint']
            or t.get('semantic_pair_rank') or m.get('align_match_residual')
            or m.get('align_evidence')!=expected
            or m.get('align_region_word')!={'version':'clip_region_word_v1'}
            or m.get('fusion',{}).get('mode')!='projection_only_v1'
            or t.get('pretrained_load_scope') not in ('representation','full') or t.get('epochs')!=60):
        raise ValueError('Warm projection start requires the exact matched-route checkpoint and unmodified 60-epoch MOS-only protocol')


def tensor_hash(tensor):
    return hashlib.sha256(tensor.detach().float().cpu().contiguous().numpy().tobytes()).hexdigest()


def source_payload(cfg):
    validate_downstream_config(cfg)
    from scripts.run_matched_local_warmup import make_runner
    from utils.semantic_training import SOURCE_SHA
    r=make_runner();r.verify('warmup','richhf')
    d,_=r.paths('warmup','richhf');path=d/'best_local.pth';x=cfg['train']['local_warm_start']
    if Path(x['checkpoint']).resolve()!=path.resolve() or checkpoint_fingerprint(path)['sha256']!=x['sha256']:
        raise ValueError('Wrong selected matched warmup path/SHA')
    payload=torch.load(path,map_location='cpu',weights_only=True)
    if (checkpoint_fingerprint(path)['sha256']!=x['sha256'] or payload['cfg']!=r.config('warmup','richhf')
            or payload['upstream']['sha256']!=SOURCE_SHA or not payload['training_complete']
            or payload['frozen_before']!=payload['frozen_after']):
        raise ValueError('Matched local warmup payload/source changed')
    return payload


def apply_projection_start(model,cfg):
    if cfg['train'].get('pretrained_load_scope')!='representation':
        raise ValueError('Warm projection replacement is only for fresh representation initialization, never a full selected-model load')
    payload=source_payload(cfg)
    prefix='align_region_word.'
    state={k.removeprefix(prefix):v for k,v in payload['model'].items() if k.startswith(prefix)}
    target=model.align_region_word.state_dict()
    if set(state)!=set(target) or any(state[k].shape!=target[k].shape or state[k].dtype!=target[k].dtype for k in target):
        raise ValueError('Incomplete or incompatible warm projection tensors')
    before={n:tensor_hash(p) for n,p in model.named_parameters() if not n.startswith(prefix)}
    model.align_region_word.load_state_dict(state,strict=True)
    if before!={n:tensor_hash(p) for n,p in model.named_parameters() if not n.startswith(prefix)}:
        raise RuntimeError('Warm start changed a non-projection parameter')
    loaded={prefix+k:tensor_hash(v) for k,v in model.align_region_word.state_dict().items()}
    if loaded!={prefix+k:tensor_hash(v) for k,v in state.items()}:
        raise RuntimeError('Warm projection values did not match after transfer')
    return dict(version=VERSION,checkpoint=copy.deepcopy(cfg['train']['local_warm_start']),
        loaded=loaded,
        explicitly_not_transferred=sorted(k for k in payload['model'] if not k.startswith(prefix)),
        scoring_head='new downstream seed42 initialization retained; RichHF head discarded',
        common_random_projection_record='region_word_initialization was recorded BEFORE this explicit replacement')


def verify_transfer_record(cfg,record):
    payload=source_payload(cfg)
    expected={k:tensor_hash(v) for k,v in payload['model'].items() if k.startswith('align_region_word.')}
    ignored=sorted(k for k in payload['model'] if not k.startswith('align_region_word.'))
    if (not record or record.get('version')!=VERSION or record.get('checkpoint')!=cfg['train']['local_warm_start']
            or record.get('loaded')!=expected or record.get('explicitly_not_transferred')!=ignored or not ignored):
        raise ValueError('Missing/incorrect warm projection transfer evidence')
