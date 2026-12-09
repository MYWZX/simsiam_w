"""Alignment-only hard-pair fraction and ranking-margin controls."""
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import run_align_balance as baseline
from utils.alignment_controls import alignment_pairwise_rank_settings

VERSION = 'projection_only_v1_v2_align_rank_shape_v1'
VARIANTS = {
    'ratio020': ('align_pairwise_hard_ratio', .2),
    'ratio050': ('align_pairwise_hard_ratio', .5),
    'margin010': ('align_pairwise_rank_margin', .01),
    'margin040': ('align_pairwise_rank_margin', .04),
}


def make_runner():
    r = baseline.make_runner()
    original_config, original_verify = r.config, r.verify
    r.VERSION = VERSION
    r.VARIANTS = dict(VARIANTS)
    r.QUEUES = {'ratio': ('ratio020', 'ratio050'), 'margin': ('margin010', 'margin040')}
    r.PROTOCOL_DOC = 'docs/align_rank_shape.md'
    r.CONFIG_SUMMARY = '8 original-source downstream runs; quality ranking unchanged; alignment-only ratio/margin'

    def config(v, ds, split=None):
        if v not in VARIANTS:
            raise ValueError('Unknown alignment-ranking-shape variant')
        c = original_config('adapter050', ds, split)
        c['model']['align_adapter']['residual_scale'] = .1
        t = c['train']
        if (not t.get('use_hard_rank') or t['hard_rank_ratio'] != .35 or t['rank_margin'] != .02
                or any(k in t for k in ('align_pairwise_hard_ratio', 'align_pairwise_rank_margin'))):
            raise ValueError('Expected original shared ranking settings; no carryover overrides')
        key, value = VARIANTS[v]
        t[key] = value
        alignment_pairwise_rank_settings(t)
        name = f'{ds}_{VERSION}_{v}_train42_split42'
        c.update(run_id=name, output_dir='outputs/'+name, results_csv='outputs/'+name+'.csv')
        return c

    def verify(v, ds, split, fp):
        original_verify(v, ds, split, fp)
        c = config(v, ds, split)
        _, table = r.paths(v, ds, split)
        import csv
        with table.open(encoding='utf-8-sig', newline='') as f:
            rows = list(csv.DictReader(f))
        expected = dict(zip(('align_pairwise_rank_margin', 'align_pairwise_hard_ratio'),
                            alignment_pairwise_rank_settings(c['train'])))
        for row in rows:
            if row['event'] == 'epoch':
                m = json.loads(row['metrics_json'])
                for k, value in expected.items():
                    x = m.get('train_train_'+k)
                    if x is None or not math.isclose(x, value, rel_tol=1e-6, abs_tol=1e-8):
                        raise ValueError('Missing/wrong effective alignment ranking setting: '+k)

    r.config, r.verify = config, verify
    r.pack_extra_records = lambda fp: {'align_rank_shape_protocol.json': {
        'version': VERSION, 'variants': VARIANTS, 'source': fp, 'gpu': 1,
        'datasets': r.DATASETS, 'epochs': 60, 'selection_metric': 'val_quality_SROCC',
        'quality_rank_margin': .02, 'quality_hard_rank_ratio': .35,
        'quality_objective_unchanged': True,
        'note': 'Existing margin controls both target-gap eligibility and predicted-score hinge. No new negatives; no new pretraining.'}}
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
