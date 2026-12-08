"""Equal-budget main pretraining: random downstream regions vs inherited regions.

Both arms start from original CLIP/ResNet, train RichHF for the historical
19 actual epochs (50-epoch scheduler), then 60 epochs on each downstream set.
No warmup, old project weights, split merging, or automatic partial overwrite.
"""
import argparse
import copy
import csv
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tarfile

os.environ['HF_HUB_OFFLINE'] = '1'
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import yaml
from scripts import run_projection_only_v1_baseline as base
from scripts import run_align_fixed_temperature as fixed
from scripts.run_align_representation import verify_comparison
from scripts.run_align_40plus20 import verify_lrs, verify_step_budget
from utils.main_region_pretraining import PROTOCOL as VERSION, VERSION as TRANSFER, OPTION, tensor_sha

ARMS = ('control', 'region')
DATASETS = ('agiqa3k', 'aigciqa2023')
STAGES = ('pretrain', *DATASETS)
EPOCHS, BATCHES = 19, 1976
SCHEDULER_EPOCHS = 50
HISTORICAL_EPOCHS = 19
PROTOCOL_DOC = 'docs/main_region_pretraining.md'
GPU = 0
PACK_NOTE = 'Compare new control vs region; historical scores remain historical. Equal batches, not equal FLOPs.'
HISTORICAL = 'richhf18k_projection_only_v1_baseline_ctx5_dev_seed42'
HISTORICAL_CSV_SHA = 'b05cbe059d74ee0f52054449737a2c66e7aed434feddba1c9deefc1c66c225fe'
HISTORICAL_SNAPSHOT_SHA = '39bb696adbb69ca38e5406d295f5c19a60b08e0ba9fef4a629e5e59fdc6329ae'
CLIP_SHA = '9ce2e8a8ebfff3793d7d375ad6d3c35cb9aebf3de7ace0fc7308accab7cd207e'
CONFIG = Path('configs/main_region_pretraining')


def evidence_config():
    return dict(version='align_evidence_v1', diagnostics=True,
                temperature=dict(mode='fixed', initial=.1),
                coverage=dict(mode='mean', lexical_mask=True))


def expected_config(arm, stage):
    if arm not in ARMS or stage not in STAGES:
        raise ValueError('Only control/region and RichHF/3K/2023 are supported')
    if stage == 'pretrain':
        c = yaml.safe_load((ROOT/'configs/projection_only_v1_baseline/pretrain.yaml').read_text())
        c['train'].update(epochs=SCHEDULER_EPOCHS, fixed_training_epochs=EPOCHS, main_pretraining_protocol=VERSION)
        if arm == 'region':
            c['model'].update(align_region_word={'version': 'clip_region_word_v1'},
                              align_evidence=evidence_config())
    else:
        c = copy.deepcopy(fixed.make_runner().config('tau010', stage))
        c['model']['align_evidence'] = evidence_config()
        c['train'].update(export_semantic_snapshots='semantic_selected_v1')
        c['train']['pretrained_checkpoint'] = f'outputs/richhf18k_{VERSION}_{arm}_seed42/best_component_anchor_pretrain.pth'
    if arm == 'region':
        c['model'][OPTION] = TRANSFER
    name = f'richhf18k_{VERSION}_{arm}_seed42' if stage == 'pretrain' else f'{stage}_{VERSION}_{arm}_train42_split42'
    c.update(run_id=name, output_dir='outputs/'+name, results_csv='outputs/'+name+'.csv')
    return c


def config(arm, stage):
    expected = expected_config(arm, stage)
    actual = yaml.safe_load((ROOT/CONFIG/arm/(stage+'.yaml')).read_text())
    if actual != expected:
        raise ValueError('Protocol config changed; create a separate version instead: '+str((arm, stage)))
    return actual


def paths(arm, stage):
    c = config(arm, stage)
    return ROOT/c['output_dir'], ROOT/c['results_csv']


def rows(path):
    csv.field_size_limit(50_000_000)
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def original_budget():
    """Only read historical CSV as budget evidence; never load its weights."""
    path = ROOT/'outputs'/(HISTORICAL+'.csv')
    if base.digest(path) != HISTORICAL_CSV_SHA:
        raise ValueError('Historical budget CSV fingerprint differs; no training started')
    snapshot = ROOT/'outputs'/HISTORICAL/'config_snapshot.yaml'
    if base.digest(snapshot) != HISTORICAL_SNAPSHOT_SHA:
        raise ValueError('Historical official-split snapshot differs')
    from utils.refit_protocol import digest
    old_split = yaml.safe_load(snapshot.read_text())['dataset']['pretrain_development_manifest']
    r = rows(path)
    epochs = [x for x in r if x['event'] == 'epoch']
    final = [json.loads(x['metrics_json']) for x in r if x['event'] == 'final']
    if ([int(x['epoch']) for x in epochs] != list(range(1, HISTORICAL_EPOCHS+1))
            or len(final) != 1 or final[0]['last_epoch'] != HISTORICAL_EPOCHS
            or any(json.loads(x['metrics_json'])['train_processed_steps'] != BATCHES for x in epochs)):
        raise ValueError('Historical actual pretraining budget is not 19 x 1976 batches')
    return dict(csv_sha256=HISTORICAL_CSV_SHA, snapshot_sha256=HISTORICAL_SNAPSHOT_SHA,
                official_split_sha256=digest(old_split), epochs=HISTORICAL_EPOCHS, batches_per_epoch=BATCHES,
                processed_batches=HISTORICAL_EPOCHS*BATCHES, scheduler_T_max=50,
                additional_warmup_epochs=0, old_project_weights_loaded=False,
                note='Equal processed-batch budgets; compute and AMP-skipped updates may differ.')


def original_cache(c):
    from scripts.semantic_repair_offline import check_text_cache
    clip = check_text_cache(c)
    if clip['sha256'] != CLIP_SHA:
        raise ValueError('Original CLIP cache SHA differs; no alternate bootstrap allowed')
    from timm.models import get_pretrained_cfg
    from timm.models._hub import _get_safe_alternatives, HF_WEIGHTS_NAME, _has_safetensors
    from huggingface_hub import hf_hub_download
    spec = get_pretrained_cfg(c['model']['local_encoder']['type'])
    filename = spec.hf_hub_filename or HF_WEIGHTS_NAME
    filenames = (*_get_safe_alternatives(filename), filename) if _has_safetensors else (filename,)
    for name in filenames:
        try:
            path = Path(hf_hub_download(spec.hf_hub_id, name, local_files_only=True))
        except FileNotFoundError:
            continue
        except OSError:
            continue
        if path.is_file() and path.stat().st_size:
            return dict(clip=clip, resnet=dict(repo=spec.hf_hub_id, path=str(path), sha256=base.digest(path)))
    raise RuntimeError('Exact original ResNet cache unavailable offline: '+spec.hf_hub_id)


def actual_split(c, stage):
    from datasets import build_dataloaders
    from train_cm_iqa import unpack_loaders
    from utils.pretrain_refit import dataset_manifest
    from utils.refit_protocol import split_manifest
    cc = copy.deepcopy(c)
    cc['loader'].update(num_workers=0, pin_memory=False)
    loaders = unpack_loaders(build_dataloaders(cc))
    if stage == 'pretrain':
        train, val, test = loaders
        if len(train) != BATCHES or not len(val) or test is None:
            raise ValueError('Official RichHF batch budget changed')
        raw = (train.dataset.datasets[0].dataset, val.dataset.datasets[0], test.dataset.datasets[0])
        return dataset_manifest(raw)
    return split_manifest(*loaders)


def verify_pretrain_budget(r, init):
    epochs = [x for x in r if x['event'] == 'epoch']
    finals = [json.loads(x['metrics_json']) for x in r if x['event'] == 'final']
    if ([int(x['epoch']) for x in epochs] != list(range(1, EPOCHS+1)) or len(finals) != 1
            or any(x['event'] in ('resume', 'early_stop') for x in r)
            or finals[0].get('last_epoch') != EPOCHS or finals[0].get('planned_training_epochs') != EPOCHS
            or not finals[0].get('fixed_training_budget')
            or finals[0].get('selection_metric') != 'val_component_anchor_SROCC'):
        raise ValueError(f'Missing complete fresh fixed {EPOCHS}-epoch main pretraining')
    values = []
    for row in epochs:
        m, epoch = json.loads(row['metrics_json']), int(row['epoch'])
        if (m['train_processed_steps'] != BATCHES or m['train_optimizer_updates'] <= 0
                or m['train_amp_skipped_steps'] < 0
                or m['train_optimizer_updates']+m['train_amp_skipped_steps'] != BATCHES):
            raise ValueError('Actual pretrain batch/update budget differs')
        value = m['val_component_anchor_SROCC']
        if not math.isfinite(value):
            raise ValueError('Nonfinite component anchor selection')
        values.append(value)
        for g in init['optimizer']:
            lr = 1e-6+(g['lr']-1e-6)*(1+math.cos(math.pi*epoch/SCHEDULER_EPOCHS))/2
            if not math.isclose(m['lr_'+g['name']], lr, rel_tol=1e-10, abs_tol=1e-12):
                raise ValueError(f'Expected {SCHEDULER_EPOCHS}-epoch scheduler horizon')
    best = max(range(len(values)), key=values.__getitem__)+1
    if (finals[0]['best_component_anchor_epoch'] != best
            or finals[0]['best_component_anchor_selection_value'] != values[best-1]):
        raise ValueError('Pretraining was not selected by max val component anchor SROCC')
    return best, values[best-1]


def pretrain_artifacts(arm):
    """Validate the trainer products before writing a completion assertion."""
    import torch
    c = config(arm, 'pretrain'); d, table = paths(arm, 'pretrain')
    if yaml.safe_load((d/'launch_config.yaml').read_text()) != c:
        raise ValueError('Unexpected pretraining launch config')
    launch = base.read_json(d/'launch_manifest.json')
    if launch != dict(version=VERSION, variant=arm, dataset='pretrain', split_seed=42,
                      source=None, config_sha256=base.digest(d/'launch_config.yaml')):
        raise ValueError('Main pretraining launch provenance differs')
    base.require_subset(c, yaml.safe_load((d/'config_snapshot.yaml').read_text()))
    init = base.read_json(d/'main_pretraining_initialization.json')
    if (init['version'] != VERSION or not init['original_pretrained_encoders']
            or init['project_checkpoint_loaded'] or init['additional_warmup_epochs'] != 0):
        raise ValueError('Wrong original initialization declaration')
    best, value = verify_pretrain_budget(rows(table), init)
    path = d/'best_component_anchor_pretrain.pth'
    sha = base.digest(path)
    payload = torch.load(path, map_location='cpu', weights_only=False)
    base.verify_checkpoint(path, c, best)
    if payload.get('selection_value') != value:
        raise ValueError('Selected checkpoint value disagrees with validation CSV')
    state = payload['model']
    region = {k.removeprefix('iqa.'): tensor_sha(v) for k, v in state.items() if k.startswith('iqa.align_region_word.')}
    expected = {'align_region_word.image_projection.weight', 'align_region_word.text_projection.weight'}
    if ((arm == 'region' and (set(region) != expected or not payload['cfg']['model'].get(OPTION)
                             or state.get('iqa.main_region_pretraining_signature') != 1))
            or (arm == 'control' and (region or init['region']))):
        raise ValueError('Region projector/signature mismatch in selected main-pretrained checkpoint')
    if arm == 'region':
        if any(not torch.isfinite(v).all() for k, v in state.items() if k.startswith('iqa.align_region_word.')):
            raise ValueError('Nonfinite selected main region projections')
        if ({x['name'] for x in init['region']} != expected
                or any(x['sha256'] == region[x['name']] for x in init['region'])):
            raise ValueError('Main-pretrained projections missing or unchanged from initialization')
        owners = {n: g for g in init['optimizer'] for n in g['parameters']}
        for name in expected:
            group = owners['iqa.'+name]
            if group['name'] != 'align_patch' or group['lr'] != 4e-5:
                raise ValueError('Region projector did not use original align_patch LR')
    owners = {n: g for g in init['optimizer'] for n in g['parameters']}
    global_group = owners.get('iqa.backbone.fusion.semantic_proj.weight', {})
    if global_group.get('name') != 'fusion' or global_group.get('lr') != 1e-5:
        raise ValueError('Global projection learning rate/group changed or projection was frozen')
    # No scoring head or disposable predictor is transferable from this file.
    if any(not k.startswith('iqa.') or any(p in k for p in ('.align_global_head.', '.align_patch_head.', '.global_quality_head.', '.patch_quality_head.')) for k in state):
        raise ValueError('Compact main-pretrain representation leaked scoring heads')
    split = yaml.safe_load((d/'config_snapshot.yaml').read_text())['dataset']['pretrain_development_manifest']
    if split != base.read_json(d/'official_split_manifest.json'):
        raise ValueError('Trainer used different official RichHF memberships')
    if base.digest(path) != sha:
        raise ValueError('Selected checkpoint changed while auditing')
    return dict(version=VERSION, arm=arm, mode='projection_only_v1', run_id=c['run_id'],
                checkpoint=str(path), sha256=sha, selected_epoch=best, selection_value=value,
                region_projection_sha256=region, scoring_heads_transferred=False,
                budget=dict(epochs=EPOCHS, batches=BATCHES, additional_warmup_epochs=0))


def source(arm):
    d, _ = paths(arm, 'pretrain')
    verify_seal(d, paths(arm, 'pretrain')[1])
    observed = pretrain_artifacts(arm)
    if observed != base.read_json(d/'selected_source.json'):
        raise ValueError('Selected source fingerprint differs')
    observed['completion_sha256'] = base.digest(d/'completion_manifest.json')
    return observed


def downstream_runner():
    spec = importlib.util.spec_from_file_location('_main_region_downstream', ROOT/'scripts/run_align_tuning.py')
    r = importlib.util.module_from_spec(spec); spec.loader.exec_module(r)
    r.VERSION = VERSION; r.config = lambda arm, ds, split=None: config(arm, ds); r.ROOT = ROOT
    r.verify_selection_records = verify_comparison
    return r


def downstream_artifacts(arm, ds, fp):
    r = downstream_runner(); r.verify(arm, ds, None, fp)
    d, table = paths(arm, ds); c = config(arm, ds)
    meta = base.read_json(d/'run_metadata.json'); rr = rows(table)
    fixed.verify_diagnostics(c, rr)
    verify_lrs(rr, meta['optimizer_initialization'])
    verify_step_budget(rr, base.read_json(d/'data_split_manifest.json'))
    projections = meta['region_word_initialization']
    expected = region_initialization(arm)
    if (len(projections) != 2 or any(x['initialization'] != expected for x in projections)
            or (arm == 'region' and {x['name']: x['sha256'] for x in projections} != fp['region_projection_sha256'])):
        raise ValueError('Downstream projector inheritance/random-control evidence mismatch')
    for policy in ('quality', 'joint'):
        manifest = base.read_json(d/('semantic_'+policy+'.json'))
        if (manifest['source_sha256'] != fp['sha256'] or manifest['last_epoch'] != 60
                or manifest['sha256'] != base.digest(d/('semantic_'+policy+'.pth'))):
            raise ValueError('Selected full downstream checkpoint/source changed')
    for peer_arm in ARMS:
        if peer_arm == arm: continue
        peer, _ = paths(peer_arm, ds)
        if (peer/'completion_manifest.json').is_file():
            other = base.read_json(peer/'data_split_manifest.json')
            actual = base.read_json(d/'data_split_manifest.json')
            for k in ('indices', 'dataset_ids_sha256', 'test_ids_sha256'):
                if actual[k] != other[k]:
                    raise ValueError('Paired downstream memberships differ')


def region_initialization(arm):
    return 'inherited_main_pretraining' if arm == 'region' else 'new_random'


def verify_seal(d, table):
    done = base.read_json(d/'completion_manifest.json')
    for name, sha in done['files_sha256'].items():
        if base.digest(d/name) != sha:
            raise ValueError('Completed artifact changed: '+str(d/name))
    if base.digest(table) != done['csv_sha256']:
        raise ValueError('Completed CSV changed')


def seal(d, table):
    files = [p for p in d.iterdir() if p.is_file() and p.suffix in ('.json', '.yaml', '.jsonl', '.log') and p.name != 'completion_manifest.json']
    base.write_new(d/'completion_manifest.json', dict(files_sha256={p.name: base.digest(p) for p in files}, csv_sha256=base.digest(table)))


def verify(arm, stage):
    if stage == 'pretrain':
        return source(arm)
    d, table = paths(arm, stage)
    verify_seal(d, table)
    fp = source(arm)
    downstream_artifacts(arm, stage, fp)
    return fp


def stages(arms, phase):
    return [(a, s) for a in arms for s in STAGES
            if phase == 'all' or (phase == 'pretrain') == (s == 'pretrain')]


def preflight(plan, skip_complete=False):
    budget = original_budget()
    cache = original_cache(config(plan[0][0], 'pretrain'))
    cohorts = {}
    for arm, stage in plan:
        d, table = paths(arm, stage)
        if d.exists() or table.exists():
            if not skip_complete:
                raise FileExistsError('Existing results preserved: '+str(d))
            verify(arm, stage)  # Missing completion is an interruption, never an implicit restart.
            continue
        cohort = actual_split(config(arm, stage), stage)
        if stage == 'pretrain':
            from utils.refit_protocol import digest
            if digest(cohort) != budget['official_split_sha256']:
                raise ValueError('Actual official RichHF memberships/label-source fingerprints differ from original baseline')
        for peer_arm in ARMS:
            if peer_arm == arm: continue
            peer, _ = paths(peer_arm, stage)
            if (peer/'completion_manifest.json').is_file():
                verify(peer_arm, stage)
                recorded = base.read_json(peer/('official_split_manifest.json' if stage == 'pretrain' else 'data_split_manifest.json'))
                keys = tuple(cohort) if stage == 'pretrain' else ('indices', 'dataset_ids_sha256', 'test_ids_sha256', 'split_sizes', 'train_batches')
                if any(cohort[k] != recorded[k] for k in keys):
                    raise ValueError('Pending run differs from completed peer memberships')
        if stage in cohorts and cohorts[stage] != cohort:
            raise ValueError('Paired actual data memberships differ')
        cohorts[stage] = cohort
        if stage != 'pretrain' and (arm, 'pretrain') not in plan:
            source(arm)
    return cache


def run(arms, phase, skip_complete=False, preflight_only=False):
    import torch
    if os.environ.get('CUDA_VISIBLE_DEVICES') != str(GPU) or not torch.cuda.is_available():
        raise RuntimeError(f'Server GPU{GPU} required; CPU/cloud or other-GPU launch refused')
    plan = stages(arms, phase)
    cache = preflight(plan, skip_complete)
    if preflight_only:
        print('Preflight passed; no training started'); return
    for arm, stage in plan:
        c = config(arm, stage); d, table = paths(arm, stage)
        if d.exists() or table.exists():
            verify(arm, stage); print(arm, stage, 'already complete; verified and skipped'); continue
        fp = None if stage == 'pretrain' else source(arm)
        d.mkdir(parents=True, exist_ok=False)
        launch_config = d/'launch_config.yaml'
        with launch_config.open('x') as stream: yaml.safe_dump(c, stream, sort_keys=False)
        launch = dict(version=VERSION, variant=arm, dataset=stage, split_seed=42,
                      source=fp, config_sha256=base.digest(launch_config))
        base.write_new(d/'launch_manifest.json', launch)
        if stage == 'pretrain':
            base.write_new(d/'original_budget.json', original_budget())
            base.write_new(d/'original_initialization.json', cache)
            base.write_new(d/'official_split_manifest.json', actual_split(c, stage))
        else:
            base.write_new(d/'source_fingerprint.json', fp)
        command = [sys.executable, 'train_cm_pretrain.py' if stage == 'pretrain' else 'train_cm_iqa.py', '--config', str(launch_config)]
        with (d/'console.log').open('x') as log:
            process = subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
            for line in process.stdout:
                print(line, end='', flush=True); log.write(line); log.flush()
            if process.wait() != 0:
                raise RuntimeError('Training failed; outputs/checkpoints preserved: '+str(d))
        if stage == 'pretrain':
            for record in cache.values():
                if base.digest(record['path']) != record['sha256']:
                    raise ValueError('Original bootstrap cache changed during training')
            base.write_new(d/'selected_source.json', pretrain_artifacts(arm))
        # Generic downstream verifier expects a completion manifest. It is only
        # usable after all verification passes; status/continue always reverify.
        seal(d, table)
        verify(arm, stage)
        print('Complete and verified:', arm, stage)


def pack(arms, destination):
    files, fingerprints = set(), {}
    for arm, stage in stages(arms, 'all'):
        fp = verify(arm, stage); fingerprints[arm] = fp
        d, table = paths(arm, stage); files.add(table)
        files.update(p for p in d.iterdir() if p.is_file() and p.suffix in ('.json', '.jsonl', '.yaml', '.log'))
    files.update((ROOT/CONFIG).glob('*/*.yaml'))
    files.add(ROOT/PROTOCOL_DOC)
    proof = dict(version=VERSION, sources=fingerprints, main_pretrain_epochs=EPOCHS,
                 main_pretrain_processed_batches=EPOCHS*BATCHES, scheduler_T_max=SCHEDULER_EPOCHS,
                 downstream_epochs=60, additional_warmup_epochs=0, gpu=GPU,
                 primary_selection='val_quality_SROCC', secondary_selection='val_quality_align_mean_SROCC',
                 note=PACK_NOTE)
    if any(p.is_symlink() for p in files): raise ValueError('Symlinked result artifact refused')
    with Path(destination).open('xb') as stream, tarfile.open(fileobj=stream, mode='w:gz') as tar:
        for p in sorted(files): tar.add(p, arcname=str(p.relative_to(ROOT)), recursive=False)
        data = json.dumps(proof, indent=2).encode(); info = tarfile.TarInfo('main_region_protocol.json')
        info.size = len(data); tar.addfile(info, io.BytesIO(data))
    print(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('check-configs', 'preflight', 'run', 'status', 'pack'))
    parser.add_argument('--arm', choices=(*ARMS, 'all'), default='all')
    parser.add_argument('--stage', choices=('pretrain', 'downstream', 'all'), default='all')
    parser.add_argument('--continue', dest='skip_complete', action='store_true')
    parser.add_argument('--output', type=Path)
    a = parser.parse_args(); os.chdir(ROOT)
    arms = ARMS if a.arm == 'all' else (a.arm,)
    if a.output and a.action != 'pack': parser.error('--output is only valid for pack')
    if a.action == 'check-configs':
        print(json.dumps(dict(version=VERSION, training_started=False,
            stages=[dict(arm=x, stage=s, config=config(x, s)) for x, s in stages(arms, a.stage)]), indent=2)); return
    if a.action == 'pack':
        if a.stage != 'all': parser.error('pack verifies pretraining and both downstream datasets together')
        pack(arms, a.output or ROOT/(VERSION+('_'+a.arm if a.arm != 'all' else '')+'_results.tar.gz')); return
    if a.action == 'status':
        complete = 0
        for arm, stage in stages(arms, a.stage):
            d, table = paths(arm, stage)
            if not d.exists() and not table.exists(): print(arm, stage, 'pending'); continue
            if not (d/'completion_manifest.json').is_file():
                print(arm, stage, 'incomplete (running/interrupted; inspect console.log)'); continue
            verify(arm, stage); complete += 1; print(arm, stage, 'complete and verified')
        print('Verified:', complete, '/', len(stages(arms, a.stage))); return
    run(arms, a.stage, a.skip_complete, a.action == 'preflight')


if __name__ == '__main__': main()
