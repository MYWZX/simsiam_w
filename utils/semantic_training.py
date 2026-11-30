"""Versioned, default-off downstream semantic supervision.

Reviewed ranking pairs are TRAIN members, never the validation diagnostic set.
Lexical replacements only propose candidates; a review is required to use them.
"""
from contextlib import contextmanager
import hashlib
import json
import math
from pathlib import Path

import torch
from torch.nn import functional as F

PAIR_FORMAT = 'semantic_training_pairs_v1'
RANK_VERSION = 'reviewed_train_rank_v1'
LOCAL_RANK_VERSION = 'reviewed_train_local_rank_v1'
ROUTED_RANK_VERSION = 'reviewed_train_local_routed_rank_v1'
ROUTING_PREFIXES = {'head': ('align_patch_head.',),
                    'local': ('align_region_word.', 'align_patch_head.')}
SOURCE_SHA = 'fa702194827ea2023375cef8dfec6014e9dd91fd80207a00ecebbb7ae6e34686'


def original_prompt(dataset, index):
    if hasattr(dataset, '_make_prompt'):
        return dataset._make_prompt(dataset.df.iloc[index])
    if hasattr(dataset, '_prompt'):
        return dataset._prompt(index)
    raise ValueError('Unsupported training Prompt schema')


def validate_configuration(cfg):
    m, t = cfg.get('model', {}), cfg.get('train', {})
    if 'local_warm_start' in t:
        from utils.matched_local_warmup import validate_downstream_config
        validate_downstream_config(cfg)
    stats, rank = m.get('align_match_residual'), t.get('semantic_pair_rank')
    if not stats and not rank:
        return
    if stats and rank:
        raise ValueError('Semantic repair variants must be independent: residual OR ranking')
    e = m.get('align_evidence', {})
    if (m.get('align_region_word') != {'version': 'clip_region_word_v1'}
            or m.get('fusion', {}).get('mode') != 'projection_only_v1'
            or e.get('temperature', {}).get('mode') != 'fixed'
            or e['temperature'].get('initial') != .1
            or e.get('coverage', {}).get('mode') != 'mean'
            or e.get('native_reference', {}).get('enabled')
            or t.get('use_joint_iqa_pretraining') or t.get('quality_only')
            or t.get('refit_plan') or t.get('fair_40plus20')
            or m.get('quality_branch_use_text_gate', False)):
        raise ValueError('Semantic repair requires the unchanged downstream region tau=.1 mean path')
    if stats and stats != {'version': 'match_statistics_residual_v1'}:
        raise ValueError('Unknown matching-statistics residual configuration')
    if rank:
        routed = rank.get('version') == ROUTED_RANK_VERSION
        keys = {'version', 'pairs_file', 'pairs_sha256', 'weight', 'margin'} | ({'gradient_scope'} if routed else set())
        if (set(rank) != keys
                or rank['version'] not in (RANK_VERSION, LOCAL_RANK_VERSION, ROUTED_RANK_VERSION) or not isinstance(rank['pairs_file'], str)
                or not isinstance(rank['pairs_sha256'], str) or len(rank['pairs_sha256']) != 64
                or any(c not in '0123456789abcdef' for c in rank['pairs_sha256'])
                or not all(math.isfinite(rank[k]) and 0 < rank[k] <= .1 for k in ('weight', 'margin'))):
            raise ValueError('Reviewed rank requires version, sealed pairs/hash, weight/margin in (0,.1]')
        if rank['version'] in (LOCAL_RANK_VERSION, ROUTED_RANK_VERSION) and (rank['weight'] != .01 or rank['margin'] != .02):
            raise ValueError('Local-only rank fixes the original local coefficient .01 and margin .02')
        if routed and rank['gradient_scope'] not in ROUTING_PREFIXES:
            raise ValueError('Routed local rank supports only head or local gradient scopes')
        d = cfg.get('dataset', {})
        if (d.get('train_augmentation_mode') != 'quality_safe' or d.get('quality_safe_flip_prob') != 0
                or d.get('mirror_augmentation', {}).get('enabled')
                or d.get('local_multicrop', {}).get('enabled') or d.get('use_perturb')):
            raise ValueError('Reviewed semantic pairs require unchanged whole images without flips/perturbations')


def read_pairs(path, expected_sha=None, require_review=True):
    from utils.refit_protocol import file_digest
    path = Path(path)
    before = file_digest(path)
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != before or (expected_sha and before != expected_sha):
        raise ValueError('Reviewed training pairs fingerprint changed')
    document = json.loads(raw)
    if (document.get('version') != PAIR_FORMAT or document.get('split') != 'train'
            or document.get('dataset') not in ('agiqa3k', 'aigciqa2023')
            or document.get('source_checkpoint_sha256') != SOURCE_SHA):
        raise ValueError('Only versioned TRAIN pairs from the pinned source are accepted; validation/test cases forbidden')
    from utils.semantic_token_probe import validate_focused_edit
    ids = set()
    confirmed = []
    for case in document['cases']:
        if not case.get('case_id') or case['case_id'] in ids:
            raise ValueError('Training pair IDs must be unique')
        ids.add(case['case_id'])
        if case.get('review_status') not in ('candidate', 'confirmed_original_better', 'confirmed_equivalent', 'rejected'):
            raise ValueError('Unknown training review status')
        validate_focused_edit(case)
        if case['review_status'].startswith('confirmed_'):
            if not case.get('reviewer', '').strip() or not case.get('review_note', '').strip():
                raise ValueError('Training supervision requires image-grounded review evidence')
        if case['review_status'] == 'confirmed_original_better':
            confirmed.append(case)
    if require_review and not confirmed:
        raise ValueError('No reviewed training ordering pairs; candidates are not negative labels')
    provenance = document.get('review_provenance', {})
    if require_review and (not isinstance(provenance, dict) or not provenance.get('method')
            or provenance['method'] == 'unreviewed_lexical_candidates'
            or type(provenance.get('human_review_completed')) is not bool):
        raise ValueError('Declare the actual review_provenance method and human_review_completed status')
    return document, confirmed, raw, before


def validate_memberships(document, loaders):
    from utils.refit_protocol import split_manifest, image_identity_order, digest, file_digest
    split = split_manifest(*loaders)
    if (document['dataset_ids_sha256'] != split['dataset_ids_sha256']
            or document['split_indices_sha256'] != digest(split['indices'])
            or document['training_indices'] != split['indices']['train']):
        raise ValueError('Training-pair actual split/order differs; seed alone is insufficient')
    ds = loaders[0].dataset.dataset
    paths = image_identity_order(ds)
    train = set(split['indices']['train'])
    for case in document['cases']:
        i = case['row_index']
        if (type(i) is not int or i not in train
                or Path(case['image_path']).resolve() != Path(paths[i]).resolve()):
            raise ValueError('Non-TRAIN or foreign image in semantic supervision')
        if case['original_prompt'] != original_prompt(ds, i) or case['image_sha256'] != file_digest(paths[i]):
            raise ValueError('Reviewed image/Prompt changed')
    return split


class ReviewedTrainPairs:
    def __init__(self, cfg, loaders):
        validate_configuration(cfg)
        self.options = dict(cfg['train']['semantic_pair_rank'])
        document, cases, self.raw, sha = read_pairs(self.options['pairs_file'], self.options['pairs_sha256'])
        expected_ds = {'agiqa3k_simsiam': 'agiqa3k', 'aigciqa2023_iqa': 'aigciqa2023'}
        if expected_ds.get(cfg['dataset']['type']) != document['dataset']:
            raise ValueError('Training-pair dataset mismatch')
        split = validate_memberships(document, loaders)
        self.by_key = {}
        self.images = {}
        for c in sorted(cases, key=lambda c: c['case_id']):
            path = str(Path(c['image_path']).resolve())
            self.by_key.setdefault((path, c['original_prompt']), []).append(c)
            self.images[path] = c['image_sha256']
        self.record = dict(version=self.options['version'], pairs_sha256=sha, source_checkpoint_sha256=SOURCE_SHA,
            split='train', dataset=document['dataset'], confirmed_pairs=len(cases),
            unique_images=len(self.images), candidate_pairs=sum(c['review_status']=='candidate' for c in document['cases']),
            dataset_ids_sha256=split['dataset_ids_sha256'], split_indices_sha256=document['split_indices_sha256'],
            review_provenance=document.get('review_provenance'),
            scheduling='one reviewed pair per matching batch image; sorted case_id, rotate by epoch; no new sampler/RNG',
            auxiliary_forward='reuse same augmented visual tensors; alignment-only deterministic eval-mode with autograd; no BN updates')
        if self.options['version'] in (LOCAL_RANK_VERSION, ROUTED_RANK_VERSION):
            self.record['objective'] = dict(outputs=['s_align_patch'], local_coefficient=.01,
                                            final_coefficient=0., margin=.02)

    def assert_unchanged(self, images=False):
        from utils.refit_protocol import file_digest
        if file_digest(self.options['pairs_file']) != self.options['pairs_sha256']:
            raise ValueError('Sealed training supervision changed during run')
        if images and any(file_digest(path) != sha for path, sha in self.images.items()):
            raise ValueError('Reviewed training image changed during run')

    def select(self, batch, epoch):
        if 'path' not in batch:
            raise ValueError('Reviewed training requires actual batch image identities')
        selected = []
        for i, (path, prompt) in enumerate(zip(batch['path'], batch['prompt'])):
            candidates = self.by_key.get((str(Path(path).resolve()), prompt), [])
            if candidates:
                if float(batch.get('mirror_applied', torch.zeros(len(batch['prompt'])))[i]) != 0:
                    raise ValueError('Reviewed training image was mirrored')
                selected.append((i, candidates[(int(epoch or 1) - 1) % len(candidates)]))
        return selected


@contextmanager
def deterministic_alignment(model):
    # eval mode does NOT disable autograd. Restore the EXACT previous per-module
    # flags, including the baseline's deliberately frozen BatchNorm submodules.
    modes = [(module, module.training) for module in model.modules()]
    try:
        for module, _ in modes:
            module.training = False
        yield
    finally:
        for module, mode in modes:
            module.training = mode


def routing_record(model, cfg):
    options = cfg.get('train', {}).get('semantic_pair_rank', {})
    if options.get('version') != ROUTED_RANK_VERSION:
        return None
    prefixes = ROUTING_PREFIXES[options['gradient_scope']]
    names = [n for n,p in model.named_parameters() if p.requires_grad and n.startswith(prefixes)]
    if not names or any(not any(n.startswith(prefix) for n in names) for prefix in prefixes):
        raise ValueError('Auxiliary routing target missing or frozen in the main optimizer')
    return dict(version=ROUTED_RANK_VERSION, scope=options['gradient_scope'], prefixes=list(prefixes),
                parameters=names, cached_visual_detached=True, main_mos_routing='unchanged',
                auxiliary_autocast_weight_cache=False,
                normal_trainable_parameters=[n for n,p in model.named_parameters() if p.requires_grad])


@contextmanager
def auxiliary_routing(model, cfg, cached):
    record = routing_record(model, cfg)
    if record is None:
        yield cached
        return
    # Main-forward graphs already exist. Restore every flag before the normal
    # backward, preserving main MOS gradients/optimizer/AMP behavior. Auxiliary
    # graphs see only allowed leaf parameters and detached cached visual inputs.
    flags = [(p,p.requires_grad) for p in model.parameters()]
    allowed = set(record['parameters'])
    try:
        for name,p in model.named_parameters():
            if name not in allowed:p.requires_grad_(False)
        device=cached['s_align'].device.type
        # Reusing autocast weights from the main forward could retain their old
        # gradient edges despite temporarily frozen leaves. Preserve the outer
        # AMP dtype/enabled state but build fresh casts for this auxiliary call.
        with torch.autocast(device_type=device,enabled=torch.is_autocast_enabled(device),cache_enabled=False):
            yield {k:v.detach() if torch.is_tensor(v) else v for k,v in cached.items()}
    finally:
        for p,flag in flags:p.requires_grad_(flag)


def pair_ranking_loss(model, out, batch, cfg, epoch):
    bank = getattr(model, '_semantic_pair_bank', None)
    if bank is None or not model.training:
        raise ValueError('Reviewed ranking requires an attached TRAIN-only pair bank and training mode')
    pairs = bank.select(batch, epoch)
    if not pairs:
        return out['s_align'].new_zeros(()), 0
    device = out['s_align'].device
    indices = torch.tensor([i for i, _ in pairs] * 2, dtype=torch.long, device=device)
    prompts = [c['original_prompt'] for _, c in pairs] + [c['edited_prompt'] for _, c in pairs]
    with deterministic_alignment(model), auxiliary_routing(model, cfg, out) as cached:
        predictions = model.alignment_from_cached_image(cached, indices, prompts)
    n = len(pairs)
    # Legacy: .02 * .5 * (final + local) = .01 final + .01 local.
    # New explicit version: .01 * local, deleting only the final term.
    # Keep the same cached-image forward, masks, BN/dropout modes and RNG.
    options = cfg['train']['semantic_pair_rank']
    version = options['version']
    if version not in (RANK_VERSION, LOCAL_RANK_VERSION, ROUTED_RANK_VERSION):
        raise ValueError('Unknown semantic ranking objective version')
    keys = ('s_align', 's_align_patch') if version == RANK_VERSION else ('s_align_patch',)
    terms = []
    for key in keys:
        positive, negative = predictions[key][:n], predictions[key][n:]
        terms.append(F.relu(float(cfg['train']['semantic_pair_rank']['margin']) - positive + negative).mean())
    return (.5 * (terms[0] + terms[1]) if version == RANK_VERSION else terms[0]), n


def residual_initialization(model):
    records = []
    for name, p in model.named_parameters():
        if name.startswith('align_match_residual.'):
            records.append(dict(name=name, shape=list(p.shape),
                initialization='zero_output' if '.net.2.' in name else 'new_seeded_fork_rng',
                sha256=hashlib.sha256(p.detach().float().cpu().contiguous().numpy().tobytes()).hexdigest()))
    return records
