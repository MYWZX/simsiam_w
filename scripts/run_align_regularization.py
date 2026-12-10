"""Original-source adapter dropout and cosine learning-rate floor controls."""
import csv
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import run_align_balance as baseline

VERSION = 'projection_only_v1_v2_align_regularization_v1'
VARIANTS = {
    'drop000': ('dropout', 0.), 'drop020': ('dropout', .2),
    'floor1e7': ('min_lr', 1e-7), 'floor5e7': ('min_lr', 5e-7),
}


def make_runner():
    r = baseline.make_runner()
    original_config, original_verify = r.config, r.verify
    r.VERSION = VERSION
    r.VARIANTS = dict(VARIANTS)
    r.QUEUES = {'dropout': ('drop000', 'drop020'), 'floor': ('floor1e7', 'floor5e7')}
    r.PROTOCOL_DOC = 'docs/align_regularization.md'
    r.CONFIG_SUMMARY = '8 original-source downstream runs; adapter dropout or shared cosine floor; GPU1'

    def config(v, ds, split=None):
        if v not in VARIANTS:raise ValueError('Unknown regularization variant')
        c = original_config('adapter050', ds, split)
        c['model']['align_adapter']['residual_scale'] = .1
        t = c['train']
        if (c['scheduler'] != dict(type='cosine', min_lr=1e-6) or
                any(k in t for k in ('align_pairwise_rank_margin', 'align_pairwise_hard_ratio')) or
                t['hard_rank_ratio'] != .35 or t['rank_margin'] != .02 or not t['use_hard_rank']):
            raise ValueError('Restore original cosine schedule and shared ranking; no prior tuning carryover')
        kind, value = VARIANTS[v]
        if kind == 'dropout':c['model']['align_adapter']['dropout'] = value
        else:c['scheduler']['min_lr'] = value
        name = f'{ds}_{VERSION}_{v}_train42_split42'
        c.update(run_id=name, output_dir='outputs/'+name, results_csv='outputs/'+name+'.csv')
        return c

    def verify(v, ds, split, fp):
        original_verify(v, ds, split, fp)
        c = config(v, ds, split)
        _, table = r.paths(v, ds, split)
        # Trainer records LRs AFTER scheduler.step(): verify all 60 post-step values.
        initial = r.expected_group_lrs(c)
        floor = c['scheduler']['min_lr']
        with table.open(encoding='utf-8-sig', newline='') as f:rows = list(csv.DictReader(f))
        for row in rows:
            if row['event'] != 'epoch':continue
            epoch = int(row['epoch']);m = json.loads(row['metrics_json'])
            for name, start in initial.items():
                if name == 'other':continue  # Optional empty group in the real model.
                expected = floor+(start-floor)*(1+math.cos(math.pi*epoch/60))/2
                actual = m.get('lr_'+name)
                if actual is None or not math.isclose(actual, expected, rel_tol=1e-6, abs_tol=1e-12):
                    raise ValueError('Missing/wrong cosine learning-rate trajectory: '+name)
            if 'lr_other' in m:
                expected = floor+(initial['other']-floor)*(1+math.cos(math.pi*epoch/60))/2
                if not math.isclose(m['lr_other'], expected, rel_tol=1e-6, abs_tol=1e-12):
                    raise ValueError('Wrong optional other-group learning-rate trajectory')

    r.config, r.verify = config, verify
    r.pack_extra_records = lambda fp: {'align_regularization_protocol.json': {
        'version': VERSION, 'variants': VARIANTS, 'source': fp, 'gpu': 1,
        'datasets': r.DATASETS, 'epochs': 60, 'selection_metric': 'val_quality_SROCC',
        'note': 'Dropout changes AG/AP/AT only; cosine floor affects ALL parameter groups after initialization. No warmup or pretraining.'}}
    return r


def main():
    import argparse
    import os
    r = make_runner()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=tuple(VARIANTS)+tuple(r.QUEUES)+('all', 'preflight', 'status', 'pack', 'check-configs'))
    p.add_argument('dataset', nargs='?', choices=r.DATASETS)
    p.add_argument('--dry-run', action='store_true')
    p.add_argument('--continue', dest='skip_completed', action='store_true')
    a = p.parse_args();os.chdir(r.ROOT)
    if a.action in ('check-configs', 'preflight', 'status', 'pack'):
        if a.dataset or a.dry_run or a.skip_completed:p.error('This action takes no dataset or flags')
        if a.action == 'check-configs':
            for ds in r.DATASETS:
                for v in r.VARIANTS:r.config(v, ds)
            print(r.CONFIG_SUMMARY)
        elif a.action == 'pack':r.pack()
        else:baseline.inspect(r, status=a.action == 'status')
    elif a.action in ('all', *r.QUEUES):
        r.run_all(a.action, a.dry_run, a.skip_completed, a.dataset)
    else:
        if a.dataset is None:p.error('Specify dataset for individual variant')
        if a.dry_run:
            print(json.dumps({'config': r.config(a.action, a.dataset), 'source': r.reference()['source']}, indent=2))
        else:
            fp = r.source();r.control(a.dataset, None, fp)
            if a.skip_completed and any(x.exists() for x in r.paths(a.action, a.dataset)):
                r.verify(a.action, a.dataset, None, fp)
            else:r.run(a.action, a.dataset)


if __name__ == '__main__':main()
