"""Read-only capture of region/BPE matches, before cross-token pooling/scoring.

No trainable modules, new weights, normalization changes or alternate forward
paths. A focused BPE match is evidence about a changed attribute, not a word
annotation, calibrated probability, or a causal diagnosis of the MLP.
"""
from collections import Counter
import math

import torch
from torch.nn import functional as F

VERSION = 'semantic_token_probe_v1'
EPSILON = 1e-6


def validate_focused_edit(case):
    original, edited = case['original_prompt'], case['edited_prompt']
    before, after = case.get('focus_original'), case.get('focus_edited')
    if not isinstance(before, str) or not isinstance(after, str) or not before or not after or before == after:
        raise ValueError('Token probe requires distinct explicit focus_original and focus_edited strings')
    locations = [i for i in range(len(original)) if original.startswith(before, i)
                 and original[:i] + after + original[i + len(before):] == edited]
    if len(locations) != 1:
        raise ValueError('Token probe requires one controlled replacement matching the declared focus')


class RegionTokenCapture:
    """Hooks observe projections and the matching module's same forward call."""

    def __init__(self, module):
        self.module = module
        self.handles = []
        self.projected = {}
        self.observed = None

    def __enter__(self):
        if self.module is not None:
            try:
                for name in ('image', 'text'):
                    def capture(module, args, output, key=name):
                        # Match RegionWordAlignment.forward's normalization exactly.
                        self.projected[key] = F.normalize(output.detach(), dim=-1, eps=1e-6)
                    self.handles.append(getattr(self.module, name + '_projection').register_forward_hook(capture))
                self.handles.append(self.module.register_forward_hook(self._capture))
            except Exception:
                self.__exit__(None, None, None)
                raise
        return self

    def __exit__(self, *args):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        self.projected.clear()

    def _capture(self, module, args, output):
        if self.observed is not None:
            raise ValueError('Token probe requires one matching call per single-image forward')
        image, text = self.projected['image'], self.projected['text']
        mask, weights = args[2].detach(), output[2].detach()
        if image.shape[0] != 1 or mask.dtype != torch.bool:
            raise ValueError('Token probe requires a single image and the actual boolean content mask')
        cosine = image @ text.transpose(1, 2)
        per_token = weights.transpose(1, 2) @ image
        retrieved = (F.normalize(per_token, dim=-1) * text).sum(-1)
        if len(output) > 3:
            actual = output[3].detach()
            tolerance = 2e-3 if actual.dtype in (torch.float16, torch.bfloat16) else 1e-6
            if not torch.allclose(retrieved, actual, atol=tolerance, rtol=tolerance):
                raise ValueError('Probe cosine differs from actual token_coverage output')
            retrieved = actual  # Prefer the scalar produced by the real forward.
        mass = weights.sum(1)
        if not torch.allclose(mass[mask], torch.ones_like(mass[mask]), atol=2e-3, rtol=0):
            raise ValueError('Unexpected spatial attention mass')
        importance = (output[4].detach() if len(output) > 4 else mask / mask.sum(-1, keepdim=True))
        entropy = -(weights.float() * weights.float().clamp_min(1e-12).log()).sum(1)
        entropy = entropy / max(math.log(weights.shape[1]), 1e-12)
        values = dict(retrieved_cosine=retrieved, weighted_pair_cosine=(weights * cosine).sum(1),
                      max_region_cosine=cosine.max(1).values, mean_region_cosine=cosine.mean(1),
                      retrieval_norm=per_token.norm(dim=-1), coverage_importance=importance,
                      attention_entropy=entropy, attention_max=weights.max(1).values)
        if any(not bool(torch.isfinite(v[mask]).all()) for v in values.values()):
            raise ValueError('Nonfinite token probe values')
        pooled = F.cosine_similarity(output[0].detach(), output[1].detach(), dim=-1)
        if not bool(torch.isfinite(pooled).all()):
            raise ValueError('Nonfinite pooled-vector cosine')
        positions = mask[0].nonzero().flatten().tolist()
        self.observed = dict(positions=positions, values={k: v[0].float().cpu().tolist() for k, v in values.items()},
                             pooled_cosine=float(pooled[0]),
                             match_source='actual_token_coverage' if len(output) > 3 else 'same_forward_retrieval_cosine')

    def report(self, ids, tokenizer, focus):
        if self.module is None:
            return dict(status='not_available_baseline_whole_prompt', focus_status='not_available',
                        tokens=[], focus_positions=[], focus_match=None, prompt_match_mean=None,
                        prompt_match_min=None, pooled_cosine=None)
        if self.observed is None:
            raise ValueError('Region module did not execute; cannot invent token evidence')
        if ids is None:
            raise ValueError('Region token IDs unavailable; cannot locate a focus')
        ids = ids.detach().cpu().tolist()
        obs = self.observed
        positions = obs['positions']
        matches = []
        if focus:
            encoded = tokenizer([focus])[0]
            pattern = encoded[1:int(encoded.argmax())].tolist()
            if pattern:
                matches = [list(range(i, i + len(pattern))) for i in range(len(ids) - len(pattern) + 1)
                           if ids[i:i + len(pattern)] == pattern
                           and all(j in positions for j in range(i, i + len(pattern)))]
        status = ('missing_focus' if not focus else
                  'ok' if len(matches) == 1 else 'ambiguous_occurrences' if len(matches) > 1 else 'not_found')
        focused = matches[0] if status == 'ok' else []
        tokens = [dict(position=i, token_id=ids[i], piece=tokenizer.decode([ids[i]]), is_focus=i in focused,
                       **{k: v[i] for k, v in obs['values'].items()}) for i in positions]
        match_values = [x['retrieved_cosine'] for x in tokens]
        return dict(status='available', focus_status=status, focus_positions=focused, tokens=tokens,
                    focus_match=sum(obs['values']['retrieved_cosine'][i] for i in focused) / len(focused) if focused else None,
                    prompt_match_mean=sum(match_values) / len(match_values), prompt_match_min=min(match_values),
                    pooled_cosine=obs['pooled_cosine'], match_source=obs['match_source'],
                    focus_aggregation='arithmetic mean over uniquely located focus BPE pieces; no whole-Prompt fallback')


def direction(value):
    if value is None:
        return 'unavailable'
    return 'positive' if value > EPSILON else 'negative' if value < -EPSILON else 'tie'


def compare(row, original, edited):
    """Descriptive transitions; no declaration that a layer caused a failure."""
    a, b = original['token_probe'], edited['token_probe']
    result = {k: row[k] for k in ('model', 'model_run_id', 'case_id', 'category', 'review_status', 'reviewer', 'review_note',
                                  'focus_original', 'focus_edited', 'delta_global', 'delta_local', 'delta_final')}
    result.update(original_focus_status=a['focus_status'], edited_focus_status=b['focus_status'])
    for field in ('focus_match', 'prompt_match_mean', 'prompt_match_min', 'pooled_cosine'):
        result['original_' + field] = a[field]
        result['edited_' + field] = b[field]
        result['delta_' + field] = a[field] - b[field] if a[field] is not None and b[field] is not None else None
    for field in ('focus_match', 'prompt_match_mean', 'pooled_cosine', 'global', 'local', 'final'):
        result[field + '_direction'] = direction(result['delta_' + field])
    go, ge = original['gate_global'], edited['gate_global']
    result.update(original_gate_global=go, edited_gate_global=ge,
                  global_contribution=go * row['delta_global'],
                  local_contribution=(1 - go) * row['delta_local'],
                  gate_change_contribution=(go - ge) * (edited['global_score'] - edited['local_score']))
    if abs(sum(result[k] for k in ('global_contribution', 'local_contribution', 'gate_change_contribution')) - row['delta_final']) > 2e-7:
        raise ValueError('Probe gate decomposition differs from final score change')
    return result


def summarize(comparisons):
    result = {}
    for model in sorted({x['model'] for x in comparisons}):
        result[model] = {}
        for category in ['all', *sorted({x['category'] for x in comparisons if x['model'] == model})]:
            rows = [x for x in comparisons if x['model'] == model and (category == 'all' or x['category'] == category)]
            ordered = [x for x in rows if x['review_status'] == 'confirmed_original_better']
            focused = [x for x in ordered if x['focus_match_direction'] != 'unavailable']
            item = dict(confirmed_order_N=len(ordered), focus_available_N=len(focused),
                        focus_unavailable_N=len(ordered) - len(focused),
                        focus_ordering_accuracy=sum(x['focus_match_direction'] == 'positive' for x in focused) / len(focused) if focused else None,
                        candidate_excluded_N=sum(x['review_status'] == 'candidate' for x in rows),
                        equivalent_excluded_from_order_N=sum(x['review_status'] == 'confirmed_equivalent' for x in rows))
            for left, right in [('focus_match', 'local'), ('prompt_match_mean', 'local'), ('pooled_cosine', 'local'), ('local', 'final')]:
                usable = [x for x in ordered if x[left + '_direction'] != 'unavailable']
                item[left + '_vs_' + right] = dict(Counter(x[left + '_direction'] + '/' + x[right + '_direction'] for x in usable))
            result[model][category] = item
    return result
