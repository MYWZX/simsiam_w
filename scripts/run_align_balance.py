"""Original-source adapter-scale and full alignment-objective balance controls."""
import argparse
import json
import os
from pathlib import Path
import sys
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.run_align_rank import make_runner as rank_runner

VERSION = 'projection_only_v1_v2_align_balance_v1'
VARIANTS = {
    'adapter050': ('adapter', .05), 'adapter200': ('adapter', .2),
    'task050': ('task', .5), 'task200': ('task', 2.),
}
# Every active alignment term in the pinned original baseline objective.
ALIGN_WEIGHTS = {'lambda_align': 1., 'lambda_align_aux': .3,
                 'lambda_rank_align': .03, 'lambda_srocc_align': .04}


def make_runner():
    r = rank_runner()
    original_config = r.config
    r.VERSION = VERSION
    r.VARIANTS = dict(VARIANTS)
    r.QUEUES = {'adapter': ('adapter050', 'adapter200'), 'task': ('task050', 'task200')}
    r.PROTOCOL_DOC = 'docs/align_balance.md'
    r.CONFIG_SUMMARY = 'eight downstream runs; original source; adapter AG/AP/AT scale or complete alignment objective multiplier'

    def config(v, ds, split=None):
        if v not in VARIANTS:
            raise ValueError('Unknown alignment-balance variant')
        # Reuse original-source/mode/seed/budget guards, undo its rank-only change.
        saved = r.VARIANTS
        r.VARIANTS = {'arank050': .015}
        try:
            c = original_config('arank050', ds, split)
        finally:
            r.VARIANTS = saved
        c['train']['lambda_rank_align'] = .03
        t, m = c['train'], c['model']
        if any(t[k] != value for k, value in ALIGN_WEIGHTS.items()):
            raise ValueError('Original alignment loss weights required')
        if (m['align_adapter'] != dict(enabled=True, adapt_text=True, hidden_dim=256,
                                      dropout=.1, residual_scale=.1)):
            raise ValueError('Original AG/AP/AT adapter configuration required')
        # New alignment objectives would invalidate the complete-task multiplier.
        allowed = set(ALIGN_WEIGHTS) | {'lambda_align_global_aux', 'lambda_align_local_aux'}
        for key, value in t.items():
            if key.startswith('lambda_') and ('align' in key or 'neg' in key or 'final' in key):
                if key not in allowed and value != 0:
                    raise ValueError('Unexpected active alignment/final/negative objective: ' + key)
        if any(k in t for k in ('lambda_align_global_aux', 'lambda_align_local_aux',
                                 'semantic_pair_rank', 'dynamic_align_gate')):
            raise ValueError('Expected unsplit original alignment objective')
        if m.get('align_region_word') or m.get('parallel_local') or m.get('alignment_evidence'):
            raise ValueError('Keep original baseline representation and alignment path')
        kind, value = VARIANTS[v]
        if kind == 'adapter':
            m['align_adapter']['residual_scale'] = value
        else:
            for key, weight in ALIGN_WEIGHTS.items():
                t[key] = weight * value
        name = f'{ds}_{VERSION}_{v}_train42_split42'
        c.update(run_id=name, output_dir='outputs/' + name, results_csv='outputs/' + name + '.csv')
        return c

    r.config = config
    r.pack_extra_records = lambda fp: {'align_balance_protocol.json': {
        'version': VERSION, 'variants': VARIANTS, 'alignment_baseline_weights': ALIGN_WEIGHTS,
        'source': fp, 'gpu': 1, 'epochs': 60, 'datasets': r.DATASETS,
        'selection_metric': 'val_quality_SROCC', 'quality_objective_unchanged': True,
        'note': 'Adapter scale applies to AG/AP/AT together. Task multiplier scales all four active alignment coefficients; lambda_align alone is only final alignment MSE.'}}
    return r


def inspect(r, status=False):
    fp = r.source()
    completed = 0
    for ds in r.DATASETS:
        r.control(ds, None, fp)
        for v in r.VARIANTS:
            d, table = r.paths(v, ds)
            if d.exists() or table.exists():
                # Existing incomplete/corrupt runs never count as completed.
                r.verify(v, ds, None, fp)
                completed += 1
                print(v, ds, 'completed and verified')
            else:
                print(v, ds, 'pending')
    print(f'Verified: {completed} / 8')
    return completed


def main():
    r = make_runner()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=tuple(VARIANTS) + tuple(r.QUEUES) +
                   ('all', 'preflight', 'status', 'pack', 'check-configs'))
    p.add_argument('dataset', nargs='?', choices=r.DATASETS)
    p.add_argument('--dry-run', action='store_true')
    p.add_argument('--continue', dest='skip_completed', action='store_true')
    a = p.parse_args()
    os.chdir(r.ROOT)
    if a.action in ('check-configs', 'status', 'preflight', 'pack'):
        if a.dataset or a.dry_run or a.skip_completed:
            p.error('This action takes no dataset or flags')
        if a.action == 'check-configs':
            for ds in r.DATASETS:
                for v in r.VARIANTS:
                    r.config(v, ds)
            print(r.CONFIG_SUMMARY)
        elif a.action == 'pack':
            r.pack()
        else:
            inspect(r, status=a.action == 'status')
    elif a.action in ('all', *r.QUEUES):
        r.run_all(a.action, a.dry_run, a.skip_completed, a.dataset)
    else:
        if a.dataset is None:
            p.error('Specify dataset for individual variant')
        if a.dry_run:
            print(json.dumps({'config': r.config(a.action, a.dataset), 'source': r.reference()['source']}, indent=2))
        else:
            fp = r.source()
            r.control(a.dataset, None, fp)
            if a.skip_completed and any(x.exists() for x in r.paths(a.action, a.dataset)):
                r.verify(a.action, a.dataset, None, fp)
            else:
                r.run(a.action, a.dataset)


if __name__ == '__main__':
    main()
