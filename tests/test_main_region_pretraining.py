"""Synthetic CPU tests; never start real RichHF/downstream training."""
import contextlib
import copy
import csv
import io
import json
import math
from pathlib import Path
import tempfile
import tarfile
import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F

from models.two_stage_models import CrossModalIQAJointPretrain, CrossModalIQAFullModel, load_pretrained_backbone
from train_cm_pretrain import _extract_representation_state, build_optimizer, train_one_epoch
from utils.main_region_pretraining import OPTION, VERSION, SIGNATURE, record_initialization
from utils.task_gradient_probe import new_region_parameter_record
from scripts import run_main_region_pretraining as study


def cfg(region=True):
    from test_projection_only import config
    c = config(True)
    c['model']['shared_projection_project_patches'] = False
    c['train'].update(disable_negative_relations=True, lambda_quality_text_ce=0,
                      lr=2e-5, weight_decay=.001, record_step_budget=True,
                      layerwise_lr=dict(enabled=True, fusion_mult=.5, align_patch_mult=2))
    if region:
        c['model'].update(align_region_word={'version': 'clip_region_word_v1'},
                          align_evidence=study.evidence_config())
        c['model'][OPTION] = VERSION
    return c


def make(c, joint=True):
    from test_align_representation import TinyVisual
    from test_frozen_visual_encoder_mode import LocalBN
    from test_learnable_text_context import LearnableTextContextTests
    with patch('models.two_stage_models.GlobalVisualEncoder', TinyVisual), \
         patch('models.two_stage_models.ResNet50LocalEncoder', LocalBN), \
         patch('models.two_stage_models.FrozenCLIPTextEncoder', side_effect=lambda **kw: LearnableTextContextTests().make_encoder(5)):
        m = CrossModalIQAJointPretrain(c) if joint else CrossModalIQAFullModel(c)
    text = (m.iqa if joint else m).backbone.text_encoder
    # The synthetic tokenizer has no real vocabulary; all fixture tokens are lexical.
    text.tokenizer.decode = lambda ids: 'word'
    return m


class MainRegionTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        torch.set_num_threads(1)

    def test_preserves_quality_four_global_relations_and_old_local_feedback(self):
        from test_dual_quality_representation import batch, views
        old = make(cfg(False)).eval(); after = torch.random.get_rng_state()
        torch.manual_seed(42); new = make(cfg()).eval()
        torch.testing.assert_close(after, torch.random.get_rng_state(), rtol=0, atol=0)
        for k, v in old.state_dict().items():
            torch.testing.assert_close(v, new.state_dict()[k], rtol=0, atol=0)
        b = batch(); a = views(old, b); z = views(new, b)
        for key in ('quality_pred_clean', 'quality_clean_z', 'quality_global_clean_z',
                    'quality_local_clean_z', 'img1_z', 'img1_p', 'img2_z', 'img2_p',
                    'prompt_z', 'prompt_p', 'answer_z', 'answer_p', 'align_patch_features_clean'):
            self.assertIsNotNone(z[key], key)
            torch.testing.assert_close(a[key], z[key], rtol=0, atol=0, msg=key)
        params = [new.iqa.align_region_word.image_projection.weight,
                  new.iqa.align_region_word.text_projection.weight,
                  new.iqa.backbone.text_encoder.context_vectors]
        loss = F.mse_loss(z['align_pred_clean'], b['align_score'])
        gradients = torch.autograd.grad(loss, params, retain_graph=True)
        for g in gradients:
            self.assertTrue(torch.isfinite(g).all()); self.assertGreater(g.abs().sum(), 0)
        # Quality/OAS do not accidentally use region-word weights.
        self.assertTrue(all(g is None for g in torch.autograd.grad(z['quality_clean_z'][:, 0].sum(), params[:2], allow_unused=True)))
        self.assertTrue(all(p.requires_grad for p in new.iqa.align_patch_adapter.parameters()))
        self.assertTrue(all(not p.requires_grad for p in new.iqa.backbone.text_encoder.model.parameters()))
        self.assertFalse(any(isinstance(m, torch.nn.MultiheadAttention) for m in new.iqa.backbone.fusion.modules()))

    def test_real_joint_optimizer_step_updates_both_projections(self):
        from test_dual_quality_representation import batch
        from torch.amp import GradScaler
        c = cfg(); m = make(c)
        before = {n: p.detach().clone() for n, p in m.iqa.align_region_word.named_parameters()}
        with contextlib.redirect_stdout(io.StringIO()):
            opt = build_optimizer(c, m)
            result = train_one_epoch(m, [batch()], opt, GradScaler('cpu', enabled=False), torch.device('cpu'), c, 1)
        self.assertEqual(result['processed_steps'], 1); self.assertEqual(result['optimizer_updates'], 1)
        for n, p in m.iqa.align_region_word.named_parameters():
            self.assertFalse(torch.equal(before[n], p)); self.assertTrue(torch.isfinite(p).all())
        owner = {id(p): g for g in opt.param_groups for p in g['params']}
        for p in m.iqa.align_region_word.parameters():
            self.assertEqual(owner[id(p)]['name'], 'align_patch'); self.assertEqual(owner[id(p)]['lr'], 4e-5)
        self.assertEqual(owner[id(m.iqa.backbone.fusion.semantic_proj.weight)]['lr'], 1e-5)
        prior = make(cfg(False))
        with contextlib.redirect_stdout(io.StringIO()): old_opt = build_optimizer(cfg(False), prior)
        def ownership(model, optimizer):
            groups = {id(p): (g['name'], g['lr'], g['weight_decay']) for g in optimizer.param_groups for p in g['params']}
            return {n: groups[id(p)] for n, p in model.named_parameters() if p.requires_grad}
        a, z = ownership(prior, old_opt), ownership(m, opt)
        self.assertEqual(a, {n: z[n] for n in a})

    def test_strict_transfer_and_eval_parity_heads_reset_no_random_fallback(self):
        from test_dual_quality_representation import batch
        c = cfg(); pre = make(c).eval()
        state = _extract_representation_state(pre.state_dict())
        self.assertIn('iqa.'+SIGNATURE, state)
        self.assertEqual(len([k for k in state if k.startswith('iqa.align_region_word.')]), 2)
        payload = dict(model=state, cfg=c, checkpoint_scope='representation', selection_metric='val_component_anchor_SROCC')
        downstream = copy.deepcopy(c); downstream['train']['use_joint_iqa_pretraining'] = False
        target = make(downstream, False).eval()
        reset_heads = {n: v.clone() for n, v in target.state_dict().items() if 'head.' in n}
        with patch('torch.load', return_value=payload), contextlib.redirect_stdout(io.StringIO()):
            load_pretrained_backbone(target, 'synthetic.pth', load_scope='representation')
        for k, v in state.items():
            torch.testing.assert_close(v, target.state_dict()[k.removeprefix('iqa.')], rtol=0, atol=0)
        for k, v in reset_heads.items():
            torch.testing.assert_close(v, target.state_dict()[k], rtol=0, atol=0)
        self.assertTrue(all(x['initialization'] == 'inherited_main_pretraining' for x in new_region_parameter_record(target)))
        # Match reset heads only to isolate forward-route parity.
        target.load_state_dict(pre.iqa.state_dict(), strict=True)
        b = batch(); a = pre.iqa.forward_single(b['image_clean'], b['prompt']); z = target.forward_single(b['image_clean'], b['prompt'])
        for key in ('s_quality', 's_align', 's_align_global', 's_align_patch'):
            torch.testing.assert_close(a[key], z[key], rtol=0, atol=0)
        for key in ('iqa.align_region_word.image_projection.weight', 'iqa.align_region_word.text_projection.weight',
                    'iqa.'+SIGNATURE, 'iqa.backbone.fusion.semantic_proj.weight'):
            broken = copy.deepcopy(payload); del broken['model'][key]
            with patch('torch.load', return_value=broken), self.assertRaises(RuntimeError):
                load_pretrained_backbone(target, 'broken.pth', load_scope='representation')
        # A source cannot silently be used by the historical cold-start config.
        cold = copy.deepcopy(downstream); cold['model'].pop(OPTION)
        with patch('torch.load', return_value=payload), self.assertRaises(RuntimeError):
            load_pretrained_backbone(make(cold, False), 'foreign.pth', load_scope='representation')
        old = dict(model=_extract_representation_state(make(cfg(False)).state_dict()))
        with patch('torch.load', return_value=old), self.assertRaises(RuntimeError):
            load_pretrained_backbone(target, 'old.pth', load_scope='representation')
        key = 'iqa.align_region_word.image_projection.weight'
        for tensor in (state[key].double(), state[key][:1], torch.full_like(state[key], float('nan'))):
            broken = copy.deepcopy(payload); broken['model'][key] = tensor
            with patch('torch.load', return_value=broken), self.assertRaises(RuntimeError):
                load_pretrained_backbone(target, 'corrupted.pth', load_scope='representation')

    def test_unsupported_combinations_fail_and_old_joint_region_stays_unsupported(self):
        for section, key, value in (
            ('model', OPTION, 'unknown'), ('model', 'align_evidence', {}),
            ('train', 'pretrained_checkpoint', 'old.pth'), ('train', 'disable_negative_relations', False),
            ('train', 'local_warm_start', {'version': 'fake'}), ('train', 'pretraining_phase', 'quality'),
            ('train', 'lambda_quality_text_ce', .01)):
            c = cfg(); c[section][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError): make(c)
        c = cfg(); c['model'].pop(OPTION)
        with self.assertRaises(ValueError): make(c)


class ProtocolTests(unittest.TestCase):
    def test_configs_only_change_declared_main_route_and_source(self):
        for stage in study.STAGES:
            a, b = study.config('control', stage), study.config('region', stage)
            for k in ('run_id', 'output_dir', 'results_csv'): a.pop(k); b.pop(k)
            b['model'].pop(OPTION)
            if stage == 'pretrain':
                b['model'].pop('align_region_word'); b['model'].pop('align_evidence')
                self.assertEqual(a['train']['fixed_training_epochs'], 19)
                self.assertEqual(a['train']['epochs'], 50)
                self.assertNotIn('pretrained_checkpoint', a['train'])
            else:
                for c in (a, b):
                    c['train'].pop('pretrained_checkpoint')
                    self.assertEqual(c['train']['epochs'], 60)
                    self.assertEqual(c['train']['layerwise_lr']['shared_projection_mult'], 1.)
                    self.assertEqual(c['train']['lambda_srocc_quality'], .02 if stage == 'agiqa3k' else .04)
            self.assertEqual(a, b)
        self.assertEqual(study.stages(study.ARMS, 'all'), [(a, s) for a in study.ARMS for s in study.STAGES])
        # Generic verifier calls config with an optional third split argument.
        self.assertEqual(study.downstream_runner().config('region', 'agiqa3k', None), study.config('region', 'agiqa3k'))

    def test_cpu_launch_refused_without_creating_experiments(self):
        with patch('torch.cuda.is_available', return_value=False), patch.object(study, 'preflight') as preflight:
            with self.assertRaisesRegex(RuntimeError, 'GPU0'): study.run(study.ARMS, 'all')
            preflight.assert_not_called()

    def test_partial_results_never_overwritten_and_status_does_not_require_python_alias(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)/'partial'; out.mkdir(); (out/'console.log').write_text('partial')
            table = Path(d)/'partial.csv'
            with patch.object(study, 'original_budget'), patch.object(study, 'original_cache'), \
                 patch.object(study, 'paths', return_value=(out, table)), patch.object(study, 'actual_split') as loader:
                with self.assertRaises(FileExistsError): study.preflight([('control', 'pretrain')])
                with self.assertRaises(FileNotFoundError): study.preflight([('control', 'pretrain')], True)
                loader.assert_not_called()
            self.assertEqual((out/'console.log').read_text(), 'partial')
        shell = (study.ROOT/'scripts/run_main_region_pretraining.sh').read_text()
        self.assertIn('CUDA_VISIBLE_DEVICES=0', shell); self.assertIn('/envs/WZX-AI/bin/python', shell)
        self.assertIn('flock -n', shell)

    def test_completed_main_checkpoint_source_and_csv_selection_are_actually_verified(self):
        import yaml
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); out = root/'outputs'/'synthetic'; out.mkdir(parents=True)
            c = cfg(); c.update(run_id='synthetic', output_dir=str(out), results_csv=str(out)+'.csv')
            c['train']['main_pretraining_protocol'] = study.VERSION
            c['dataset'] = {}
            model = make(c)
            with contextlib.redirect_stdout(io.StringIO()): opt = build_optimizer(c, model)
            record_initialization(model, opt, c)
            official = dict(counts=dict(train=10, val=3, test=3))
            snapshot = copy.deepcopy(c); snapshot['dataset']['pretrain_development_manifest'] = official
            (out/'config_snapshot.yaml').write_text(yaml.safe_dump(snapshot))
            (out/'launch_config.yaml').write_text(yaml.safe_dump(c))
            study.base.write_new(out/'launch_manifest.json', dict(version=study.VERSION, variant='region', dataset='pretrain',
                split_seed=42, source=None, config_sha256=study.base.digest(out/'launch_config.yaml')))
            study.base.write_new(out/'official_split_manifest.json', official)
            (out/'console.log').write_text('synthetic completed trainer')
            init = study.base.read_json(out/'main_pretraining_initialization.json')
            with torch.no_grad():
                for p in model.iqa.align_region_word.parameters(): p.add_(.01)
            payload = dict(model=_extract_representation_state(model.state_dict()), cfg=snapshot,
                epoch=5, run_id='synthetic', checkpoint_scope='representation',
                selection_metric='val_component_anchor_SROCC', selection_value=.8)
            torch.save(payload, out/'best_component_anchor_pretrain.pth')
            rr = []
            for epoch in range(1, 20):
                metric = .8 if epoch == 5 else .6
                m = dict(train_processed_steps=1976, train_optimizer_updates=1975,
                         train_amp_skipped_steps=1, val_component_anchor_SROCC=metric)
                for g in init['optimizer']:
                    m['lr_'+g['name']] = 1e-6+(g['lr']-1e-6)*(1+math.cos(math.pi*epoch/50))/2
                rr.append(dict(event='epoch', epoch=epoch, metrics_json=json.dumps(m)))
            rr.append(dict(event='final', epoch=19, metrics_json=json.dumps(dict(last_epoch=19, planned_training_epochs=19,
                fixed_training_budget=True, selection_metric='val_component_anchor_SROCC',
                best_component_anchor_epoch=5, best_component_anchor_selection_value=.8))))
            table = Path(c['results_csv'])
            with table.open('w', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=('event', 'epoch', 'metrics_json')); writer.writeheader(); writer.writerows(rr)
            with patch.object(study, 'ROOT', root), patch.object(study, 'config', return_value=c):
                fp = study.pretrain_artifacts('region')
                self.assertEqual(fp['selected_epoch'], 5)
                self.assertEqual(len(fp['region_projection_sha256']), 2)
                study.base.write_new(out/'selected_source.json', fp)
                study.seal(out, table)
                self.assertEqual(study.source('region')['sha256'], fp['sha256'])
                # A forged best-epoch record fails even when the file is readable.
                broken = copy.deepcopy(rr); broken[-1]['metrics_json'] = json.dumps(dict(
                    last_epoch=19, planned_training_epochs=19, fixed_training_budget=True,
                    selection_metric='val_component_anchor_SROCC', best_component_anchor_epoch=4,
                    best_component_anchor_selection_value=.8))
                with self.assertRaisesRegex(ValueError, 'selected'):
                    study.verify_pretrain_budget(broken, init)
                changed = dict(payload); changed['epoch'] = 6; torch.save(changed, out/'best_component_anchor_pretrain.pth')
                with self.assertRaises(ValueError): study.source('region')

    def test_pack_is_exclusive_and_omits_all_weight_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); (root/'docs').mkdir(); (root/'docs/main_region_pretraining.md').write_text('protocol')
            outputs = {}
            for stage in study.STAGES:
                out = root/'outputs'/stage; out.mkdir(parents=True)
                table = out.with_suffix('.csv'); table.write_text('synthetic csv')
                (out/'console.log').write_text('log'); (out/'source.json').write_text('{}')
                (out/'large.pth').write_bytes(b'must never be packed')
                outputs[stage] = out, table
            dest = root/'results.tar.gz'
            with patch.object(study, 'ROOT', root), patch.object(study, 'verify', return_value={'sha256': 'a'*64}), \
                 patch.object(study, 'paths', side_effect=lambda arm, stage: outputs[stage]):
                with contextlib.redirect_stdout(io.StringIO()): study.pack(('region',), dest)
                with self.assertRaises(FileExistsError): study.pack(('region',), dest)
            with tarfile.open(dest) as archive:
                self.assertFalse(any(n.endswith('.pth') for n in archive.getnames()))
                proof = json.load(archive.extractfile('main_region_protocol.json'))
                self.assertEqual(proof['additional_warmup_epochs'], 0)
                self.assertEqual(proof['main_pretrain_epochs'], 19)
                self.assertEqual(proof['downstream_epochs'], 60)
