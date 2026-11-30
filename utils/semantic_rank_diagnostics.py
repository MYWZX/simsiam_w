"""Paired, descriptive rank-fit diagnostics; no training or automatic labels."""
from collections import defaultdict
import math
import statistics

VERSION = 'semantic_rank_fit_v1'
EPSILON = 1e-6
BRANCHES = ('global', 'local', 'final')


def direction(value):
    if not math.isfinite(value):
        raise ValueError('Nonfinite paired score')
    return 1 if value > EPSILON else -1 if value < -EPSILON else 0


def score_row(dataset, model, policy, split, case, original, edited):
    if split not in ('train', 'val') or case['review_status'] != 'confirmed_original_better':
        raise ValueError('Only reviewed TRAIN/VAL directional pairs enter rank-fit metrics')
    if abs(original['quality'] - edited['quality']) > 1e-5:
        raise ValueError('Text-independent quality changed for the same image')
    row = dict(dataset=dataset, model=model, selection=policy, split=split,
               case_id=case['case_id'], category=case['category'], row_index=case['row_index'],
               image_sha256=case['image_sha256'], original_prompt=case['original_prompt'],
               edited_prompt=case['edited_prompt'])
    for branch in BRANCHES:
        for side, prediction in (('original', original), ('edited', edited)):
            row[side + '_' + branch] = prediction[branch + '_score']
        delta = row['original_' + branch] - row['edited_' + branch]
        row['delta_' + branch] = delta
        row['direction_' + branch] = direction(delta)
    for side, prediction in (('original', original), ('edited', edited)):
        row[side + '_gate_global'] = prediction['gate_global']
        row[side + '_quality'] = prediction['quality']
    if any(not math.isfinite(x) for x in row.values() if isinstance(x, float)):
        raise ValueError('Nonfinite paired diagnostic')
    row['local_win_final_loss'] = row['direction_local'] == 1 and row['direction_final'] == -1
    row['local_win_final_nonwin'] = row['direction_local'] == 1 and row['direction_final'] != 1
    return row


def summarize(rows, margin=.02):
    groups = defaultdict(list)
    identities = set()
    for row in rows:
        key = tuple(row[k] for k in ('dataset', 'model', 'selection', 'split'))
        identity = (*key, row['case_id'])
        if identity in identities:
            raise ValueError('Duplicate paired diagnostic identity')
        identities.add(identity)
        groups[(*key, 'all')].append(row)
        groups[(*key, row['category'])].append(row)
    result = []
    for key, selected in sorted(groups.items()):
        item = dict(zip(('dataset', 'model', 'selection', 'split', 'category'), key))
        item.update(N=len(selected), images=len({r['image_sha256'] for r in selected}),
                    local_win_final_loss=sum(r['local_win_final_loss'] for r in selected),
                    local_win_final_nonwin=sum(r['local_win_final_nonwin'] for r in selected))
        for branch in BRANCHES:
            values = [r['delta_' + branch] for r in selected]
            signs = [direction(x) for x in values]
            per_image = defaultdict(list)
            for r, sign in zip(selected, signs):
                per_image[r['image_sha256']].append(sign == 1)
            item[branch] = dict(wins=signs.count(1), ties=signs.count(0), losses=signs.count(-1),
                win_rate=signs.count(1)/len(signs), tie_rate=signs.count(0)/len(signs),
                mean_delta=statistics.mean(values), median_delta=statistics.median(values),
                min_delta=min(values), max_delta=max(values),
                margin=margin, margin_hit_rate=sum(x >= margin for x in values)/len(values),
                image_balanced_win_rate=statistics.mean(statistics.mean(v) for v in per_image.values()))
        result.append(item)
    return result


def compare_models(rows):
    groups = defaultdict(dict)
    for row in rows:
        key = tuple(row[k] for k in ('dataset', 'selection', 'split', 'case_id'))
        if row['model'] in groups[key]:
            raise ValueError('Duplicate model/case score')
        groups[key][row['model']] = row
    result = []
    for key, models in sorted(groups.items()):
        if set(models) != {'control', 'rank'}:
            raise ValueError('Matched control and rank scores required for every case')
        a,b = models['control'],models['rank']
        if any(a[k] != b[k] for k in ('image_sha256','row_index','category','original_prompt','edited_prompt')):
            raise ValueError('Models evaluated different image/prompt pairs')
        row = dict(zip(('dataset','selection','split','case_id'),key))
        for branch in BRANCHES:
            row[branch+'_delta_change'] = b['delta_'+branch]-a['delta_'+branch]
            row[branch+'_corrected'] = direction(a['delta_'+branch]) != 1 and direction(b['delta_'+branch]) == 1
            row[branch+'_regressed'] = direction(a['delta_'+branch]) == 1 and direction(b['delta_'+branch]) != 1
        result.append(row)
    return result


def fit_gaps(summary):
    """Descriptive TRAIN-minus-VAL gaps, not a causal/generalization test."""
    groups = defaultdict(dict)
    for item in summary:
        if item['category'] == 'all':
            groups[tuple(item[k] for k in ('dataset','model','selection'))][item['split']] = item
    result = []
    for key, splits in sorted(groups.items()):
        if set(splits) != {'train','val'}:
            raise ValueError('Both TRAIN and VAL are required for fit-gap reporting')
        for branch in BRANCHES:
            a,b = splits['train'],splits['val']
            result.append(dict(zip(('dataset','model','selection'),key)) |
                dict(branch=branch,train_pairs=a['N'],val_pairs=b['N'],
                     train_win_rate=a[branch]['win_rate'],val_win_rate=b[branch]['win_rate'],
                     train_minus_val_win_rate=a[branch]['win_rate']-b[branch]['win_rate'],
                     train_mean_delta=a[branch]['mean_delta'],val_mean_delta=b[branch]['mean_delta']))
    return result
