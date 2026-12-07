"""Reuse one completed control pretrain; compare alignment/joint source selection."""
import argparse
import copy
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile

os.environ['HF_HUB_OFFLINE'] = '1'
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import yaml
from scripts.run_main_region_60 import make_runner as control_runner
from scripts import run_projection_only_v1_baseline as base
from scripts.run_align_representation import verify_comparison
from scripts.run_align_fixed_temperature import verify_initialization, verify_diagnostics
from scripts.run_align_40plus20 import verify_lrs, verify_step_budget
from utils.pretrain_selection_sources import VERSION, SPECS, validate_payload, aliases

DATASETS = ('agiqa3k', 'aigciqa2023')
CONFIG = Path('configs/pretrain_selection_60')
LOG_DIR = Path('run_logs')/VERSION
PINNED_ANCHOR = '88466f0b07e9c932404b316c33ef1a3facb09aaf03d1f7ec3a8576a09ff35814'
PINNED_COMPLETION = 'a9e811d2bc4deb980213b675be847f04626960bebcb497658d1d6453c16c8a51'


def controller():
    r = control_runner(); r.ROOT = ROOT
    return r


def expected_config(policy, ds):
    if policy not in SPECS or ds not in DATASETS: raise ValueError('Unknown source policy/dataset')
    c = copy.deepcopy(controller().config('control', ds))
    c['train']['pretrained_checkpoint'] = controller().config('control', 'pretrain')['output_dir']+'/'+SPECS[policy][1]
    name = f'{ds}_{VERSION}_{policy}_train42_split42'
    c.update(run_id=name, output_dir='outputs/'+name, results_csv='outputs/'+name+'.csv')
    return c


def config(policy, ds, split=None):
    if split not in (None, 42): raise ValueError('Fixed split42')
    expected = expected_config(policy, ds)
    c = yaml.safe_load((ROOT/CONFIG/policy/(ds+'.yaml')).read_text())
    if c != expected: raise ValueError('Changed downstream policy; create a separate version')
    return c


def paths(policy, ds):
    c = config(policy, ds)
    return ROOT/c['output_dir'], ROOT/c['results_csv']


def inventory():
    """Read actual weights, not logs as substitutes. CPU-only, no files written."""
    import torch
    r = controller()
    result = dict(version=VERSION, inventory_starts_training=False, sources={}, all_available=False)
    try:
        anchor = r.source('control')
        if anchor['sha256'] != PINNED_ANCHOR or anchor['completion_sha256'] != PINNED_COMPLETION:
            raise ValueError('Wrong control pretraining run; expected the accepted 60-epoch control')
        d, table = r.paths('control', 'pretrain'); cfg = r.config('control', 'pretrain')
        payload = torch.load(anchor['checkpoint'], map_location='cpu', weights_only=False)
        rows = r.rows(table)
        final = json.loads(next(x['metrics_json'] for x in rows if x['event'] == 'final'))
        result['anchor'] = anchor
        result['pretrain_csv_sha256'] = base.digest(table)
    except Exception as error:
        result['blocked_reason'] = type(error).__name__+': '+str(error)
        return result
    for policy, (_, filename) in SPECS.items():
        path = d/filename
        try:
            if not path.is_file():
                raise FileNotFoundError(f'Required actual auxiliary weights missing: {path}; no log/old-weight fallback')
            sha = base.digest(path)
            actual = torch.load(path, map_location='cpu', weights_only=False)
            record = validate_payload(actual, payload, cfg, rows, policy)
            declared = Path(final['best_'+policy+'_checkpoint'])
            if not declared.is_absolute(): declared = ROOT/declared
            if declared.resolve() != path.resolve(): raise ValueError('Auxiliary summary points to a different checkpoint')
            if base.digest(path) != sha: raise ValueError('Auxiliary weight changed while reading')
            result['sources'][policy] = dict(version=VERSION, policy=policy, status='verified',
                checkpoint=str(path), sha256=sha, pretraining_run_id=cfg['run_id'],
                pretraining_completion_sha256=anchor['completion_sha256'],
                anchor_checkpoint_sha256=anchor['sha256'], **record)
            del actual
        except Exception as error:
            result['sources'][policy] = dict(status='blocked', reason=type(error).__name__+': '+str(error))
    if all(x.get('status') == 'verified' for x in result['sources'].values()):
        try:
            result['aliases'] = aliases(result['sources'])
            result['all_available'] = True
            result['unique_source_states'] = len(set(result['aliases'].values()))
        except Exception as error:
            result['blocked_reason'] = str(error)
    return result


def ready(inv):
    if not inv.get('all_available'):
        raise RuntimeError('Source inventory blocked; no training started:\n'+json.dumps(inv, indent=2))


def plan(inv, datasets):
    ready(inv)
    return [(p, ds) for p in dict.fromkeys(inv['aliases'].values()) for ds in datasets]


def verifier():
    r = controller().downstream_runner()
    r.VERSION = VERSION; r.config = config; r.ROOT = ROOT
    r.verify_selection_records = verify_comparison
    return r


def control_reference(ds, inv):
    r = controller(); d, table = r.paths('control', ds)
    r.verify_seal(d, table)
    r.downstream_runner().verify('control', ds, None, inv['anchor'])
    return dict(run_id=d.name, csv_sha256=base.digest(table),
                completion_sha256=base.digest(d/'completion_manifest.json'),
                source_sha256=inv['anchor']['sha256'])


def bound(inv):
    path = ROOT/LOG_DIR/'source_inventory.json'
    if path.exists() and base.read_json(path) != inv:
        raise ValueError('Source weights/aliases changed since this protocol was launched')


def verify(policy, ds, inv):
    d, table = paths(policy, ds); fp = inv['sources'][policy]
    controller().verify_seal(d, table)
    verifier().verify(policy, ds, None, fp)
    c = config(policy, ds); md = base.read_json(d/'run_metadata.json')
    rows = controller().rows(table)
    verify_initialization(c, md); verify_diagnostics(c, rows)
    verify_lrs(rows, md['optimizer_initialization'])
    actual = base.read_json(d/'data_split_manifest.json'); verify_step_budget(rows, actual)
    cd, _ = controller().paths('control', ds)
    reference = base.read_json(cd/'data_split_manifest.json')
    for key in ('indices', 'dataset_ids_sha256', 'test_ids_sha256', 'train_batches'):
        if actual[key] != reference[key]: raise ValueError('New actual split differs from the reused control')
    if md['region_word_initialization'] != base.read_json(cd/'run_metadata.json')['region_word_initialization']:
        raise ValueError('Initial new local projections differ from control; source selection is no longer isolated')
    if base.read_json(d/'control_reference.json') != control_reference(ds, inv):
        raise ValueError('Reused control reference changed')
    if base.read_json(d/'source_inventory.json') != inv:
        raise ValueError('Run lost the source alias/tensor proof')
    for p in ('quality', 'joint'):
        sm = base.read_json(d/f'semantic_{p}.json')
        if sm['source_sha256'] != fp['sha256'] or sm['last_epoch'] != 60 or sm['sha256'] != base.digest(d/f'semantic_{p}.pth'):
            raise ValueError('Completed selected downstream model fingerprint differs')


def preflight(inv, datasets, skip_complete):
    ready(inv); bound(inv)
    from scripts.semantic_repair_offline import check_text_cache
    controls = {}
    for ds in datasets:
        controls[ds] = control_reference(ds, inv)
        cd, _ = controller().paths('control', ds)
        reference = base.read_json(cd/'data_split_manifest.json')
        for policy, item_ds in plan(inv, (ds,)):
            d, table = paths(policy, item_ds)
            if d.exists() or table.exists():
                if not skip_complete: raise FileExistsError('Existing output preserved: '+str(d))
                verify(policy, item_ds, inv)
                continue
            c = config(policy, ds); cache = check_text_cache(c)
            if cache['sha256'] != controller().CLIP_SHA: raise ValueError('Original frozen text cache differs')
            actual = controller().actual_split(c, ds)
            for k in ('indices', 'dataset_ids_sha256', 'test_ids_sha256', 'train_batches'):
                if actual[k] != reference[k]: raise ValueError('Actual pending split differs from control')
        # Aliased outputs must never masquerade as an independent run.
        for requested, owner in inv['aliases'].items():
            if requested != owner:
                d, table = paths(requested, ds)
                if d.exists() or table.exists(): raise FileExistsError('Unexpected separate aliased result; preserve and inspect: '+str(d))
    return controls


def recheck_weights(inv):
    for fp in (inv['anchor'], *inv['sources'].values()):
        if base.digest(fp['checkpoint']) != fp['sha256']:
            raise ValueError('Bound input weight changed')


def run(inv, datasets, skip_complete):
    import torch
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '1' or not torch.cuda.is_available():
        raise RuntimeError('Server GPU1 required; CPU/cloud training refused')
    controls = preflight(inv, datasets, skip_complete)
    log = ROOT/LOG_DIR; log.mkdir(parents=True, exist_ok=True)
    if not (log/'source_inventory.json').exists(): base.write_new(log/'source_inventory.json', inv)
    for policy, ds in plan(inv, datasets):
        d, table = paths(policy, ds)
        if d.exists() or table.exists():
            verify(policy, ds, inv); print('Verified and skipped:', policy, ds); continue
        recheck_weights(inv); c = config(policy, ds); fp = inv['sources'][policy]
        d.mkdir(parents=True, exist_ok=False)
        with (d/'launch_config.yaml').open('x') as stream: yaml.safe_dump(c, stream, sort_keys=False)
        base.write_new(d/'launch_manifest.json', dict(version=VERSION, variant=policy, dataset=ds,
            split_seed=42, source=fp, config_sha256=base.digest(d/'launch_config.yaml')))
        base.write_new(d/'source_fingerprint.json', fp)
        base.write_new(d/'source_inventory.json', inv)
        base.write_new(d/'control_reference.json', controls[ds])
        command = [sys.executable, 'train_cm_iqa.py', '--config', str(d/'launch_config.yaml')]
        with (d/'console.log').open('x') as log_stream:
            process = subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
            for line in process.stdout:
                print(line, end='', flush=True); log_stream.write(line); log_stream.flush()
            if process.wait() != 0: raise RuntimeError('Downstream failed; partial results preserved: '+str(d))
        recheck_weights(inv); controller().seal(d, table); verify(policy, ds, inv)
        print('Complete and verified:', policy, ds)


def summary(inv, datasets):
    result = []
    for policy in SPECS:
        owner = inv['aliases'][policy]
        for ds in datasets:
            verify(owner, ds, inv)
            _, table = paths(owner, ds)
            final = json.loads(next(x['metrics_json'] for x in controller().rows(table) if x['event'] == 'final'))
            result.append(dict(requested_source_policy=policy, actual_run_source_policy=owner, dataset=ds,
                shared_result=policy != owner, independently_trained=policy == owner,
                requested_checkpoint_sha256=inv['sources'][policy]['sha256'],
                actual_checkpoint_sha256=inv['sources'][owner]['sha256'],
                tensor_sha256=inv['sources'][policy]['tensor_sha256'],
                source_selected_epoch=inv['sources'][policy]['selected_epoch'],
                run_id=config(owner, ds)['run_id'], selection_policies=final['selection_policies']))
    return result


def pack(inv, datasets, output):
    bound(inv); recheck_weights(inv)
    results = summary(inv, datasets); files = set()
    for policy, ds in plan(inv, datasets):
        d, table = paths(policy, ds); files.add(table)
        files.update(p for p in d.iterdir() if p.is_file() and p.suffix in ('.json', '.jsonl', '.yaml', '.log'))
    for ds in datasets:
        control_reference(ds, inv); d, table = controller().paths('control', ds); files.add(table)
        files.update(p for p in d.iterdir() if p.is_file() and p.suffix in ('.json', '.yaml', '.log'))
    d, table = controller().paths('control', 'pretrain'); files.add(table)
    files.update(p for p in d.iterdir() if p.is_file() and p.suffix in ('.json', '.yaml', '.log'))
    files.update((ROOT/CONFIG).glob('*/*.yaml')); files.add(ROOT/'docs/pretrain_selection_60.md')
    if any(p.is_symlink() for p in files): raise ValueError('Symlinked artifact refused')
    proof = dict(version=VERSION, source_inventory=inv, results=results,
        new_pretraining_epochs=0, downstream_epochs=60, gpu=1,
        unique_downstream_runs=len(plan(inv, datasets)), requested_policy_rows=len(results),
        note='Identical representation tensors share actual runs; aliases are not independent training replications. Primary downstream selection remains validation quality SROCC.')
    with Path(output).open('xb') as stream, tarfile.open(fileobj=stream, mode='w:gz') as tar:
        for p in sorted(files): tar.add(p, arcname=str(p.relative_to(ROOT)), recursive=False)
        data = json.dumps(proof, indent=2).encode(); item = tarfile.TarInfo('pretrain_selection_protocol.json')
        item.size = len(data); tar.addfile(item, io.BytesIO(data))
    print(output)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=('check-configs', 'sources', 'preflight', 'run', 'status', 'pack'))
    p.add_argument('--dataset', choices=DATASETS)
    p.add_argument('--continue', dest='skip_complete', action='store_true')
    p.add_argument('--output', type=Path)
    a = p.parse_args(); os.chdir(ROOT)
    datasets = DATASETS if a.dataset is None else (a.dataset,)
    if a.output and a.action != 'pack': p.error('--output only applies to pack')
    if a.action == 'check-configs':
        print(json.dumps(dict(version=VERSION, training_started=False, new_pretraining_epochs=0,
            deduplication='Decided by actual tensor equality fingerprints, never filenames/epochs alone',
            requested_configs=[config(s, ds) for s in SPECS for ds in datasets]), indent=2)); return
    inv = inventory()
    if a.action == 'sources':
        print(json.dumps(inv, indent=2));
        if not inv['all_available']: raise SystemExit(2)
        return
    ready(inv); bound(inv)
    if a.action == 'preflight':
        preflight(inv, datasets, a.skip_complete); print('Preflight passed; no training started'); return
    if a.action == 'run': run(inv, datasets, a.skip_complete); return
    if a.action == 'pack': pack(inv, datasets, a.output or ROOT/(VERSION+'_results.tar.gz')); return
    complete = 0
    for policy, ds in plan(inv, datasets):
        d, table = paths(policy, ds)
        if not d.exists() and not table.exists(): print(policy, ds, 'pending'); continue
        if not (d/'completion_manifest.json').is_file(): print(policy, ds, 'incomplete; outputs preserved'); continue
        verify(policy, ds, inv); complete += 1; print(policy, ds, 'complete and verified')
    print('Verified unique downstream runs:', complete, '/', len(plan(inv, datasets)))
    print('Source policy aliases (not independent repeats):', inv['aliases'])


if __name__ == '__main__': main()
