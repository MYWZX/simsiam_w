"""Two downstream gate input controls, original source, four runs on GPU0."""
import csv
import json
import math
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import run_align_balance as baseline

VERSION = 'projection_only_v1_v2_align_gate_inputs_v1'
VARIANTS = {'local': 'global_local_text_scores', 'scores': 'scores_only'}
INPUTS = {'local': ['g_A', 'p_A', 't_A', 's_G', 's_L'], 'scores': ['s_G', 's_L']}
DIMS = {'local': 770, 'scores': 2}


def make_runner():
    r = baseline.make_runner();original_config, original_verify = r.config, r.verify
    r.VERSION = VERSION;r.VARIANTS = dict(VARIANTS);r.QUEUES = {}
    r.PROTOCOL_DOC = 'docs/align_gate_inputs.md'
    r.CONFIG_SUMMARY = '4 original-source downstream runs; gate adds local feature or scores only; GPU0'

    def config(v, ds, split=None):
        if v not in VARIANTS:raise ValueError('Unknown gate-input variant')
        c = original_config('adapter050', ds, split)
        c['model']['align_adapter']['residual_scale'] = .1
        t = c['train']
        if (c['model']['align_gate'] != {'gate_hidden_dim': 256} or
                c['scheduler'] != dict(type='cosine', min_lr=1e-6) or
                t['hard_rank_ratio'] != .35 or t['rank_margin'] != .02 or
                any(k in t for k in ('align_pairwise_rank_margin', 'align_pairwise_hard_ratio'))):
            raise ValueError('Restore original gate, schedule and ranking; no prior tuning carryover')
        c['model']['align_gate']['input_mode'] = VARIANTS[v]
        name = f'{ds}_{VERSION}_{v}_train42_split42'
        c.update(run_id=name, output_dir='outputs/'+name, results_csv='outputs/'+name+'.csv')
        return c

    def verify(v, ds, split, fp):
        original_verify(v, ds, split, fp)
        d, table = r.paths(v, ds, split)
        meta = r.base.read_json(d/'run_metadata.json')
        record = meta.get('align_gate_initialization', {})
        if (record.get('version') != 'align_gate_inputs_v1' or record.get('mode') != VARIANTS[v] or
                record.get('input_dim') != DIMS[v] or record.get('hidden_dim') != 256 or
                record.get('inputs') != INPUTS[v] or
                record.get('initialization') != 'seeded_new_downstream_gate_not_transferred' or
                record.get('preserve_other_initialization_and_rng') is not True):
            raise ValueError('Missing/wrong explicit fresh gate initialization record')
        shapes = {'align_gate.0.weight': [256, DIMS[v]], 'align_gate.0.bias': [256],
                  'align_gate.3.weight': [1, 256], 'align_gate.3.bias': [1]}
        params = record.get('parameters', [])
        if (len(params) != 4 or {p['name']: p['shape'] for p in params} != shapes or
                any(len(p.get('sha256', '')) != 64 or any(ch not in '0123456789abcdef' for ch in p['sha256']) for p in params)):
            raise ValueError('Wrong gate parameter shapes/fingerprints')
        with table.open(encoding='utf-8-sig', newline='') as f:rows = list(csv.DictReader(f))
        if [json.loads(x['metrics_json']) for x in rows if x['event'] == 'align_gate_initialization'] != [record]:
            raise ValueError('Gate initialization event differs from runtime metadata')
        for row in rows:
            if row['event'] == 'epoch':
                m = json.loads(row['metrics_json'])
                for k, value in [('input_dim', DIMS[v]), ('mode_code', 1 if v == 'local' else 2)]:
                    if not math.isclose(m.get('train_train_align_gate_'+k, -1), value):
                        raise ValueError('Wrong effective gate input during training')

    r.config, r.verify = config, verify
    r.pack_extra_records = lambda fp: {'align_gate_inputs_protocol.json': {
        'version': VERSION, 'variants': VARIANTS, 'input_dims': DIMS, 'source': fp,
        'gpu': 0, 'datasets': r.DATASETS, 'epochs': 60, 'selection_metric': 'val_quality_SROCC',
        'note': 'Baseline gate 514 inputs; local adds pooled AP(P0) feature (770); scores uses 2. Gate reset, full representation transfer, no extra pretraining.'}}
    return r


def inspect(r):
    fp = r.source();completed = 0
    for ds in r.DATASETS:
        r.control(ds, None, fp)
        for v in r.VARIANTS:
            d, table = r.paths(v, ds)
            if d.exists() or table.exists():
                r.verify(v, ds, None, fp);completed += 1
                print(v, ds, 'completed and verified')
            else:print(v, ds, 'pending')
    print(f'Verified: {completed} / 4')
    return completed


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
        else:inspect(r)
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
