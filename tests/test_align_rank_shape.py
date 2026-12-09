"""Alignment-only ranking overrides: exact legacy parity, gradients and provenance."""
import contextlib
import copy
import csv
import io
import json
import shutil
import tarfile
import unittest
from unittest.mock import patch

import torch
import yaml
from scripts import run_align_rank_shape as study
from scripts import run_align_balance as previous
from utils.alignment_controls import alignment_pairwise_rank_settings as settings
from utils.losses import masked_hard_pairwise_label_ranking_loss, masked_pairwise_label_ranking_loss
from train_cm_iqa import compute_losses, build_optimizer, train_one_epoch
from test_projection_only import config as tiny
from test_frozen_clip_baseline import small_model
from test_downstream_pipeline_controls import ToyScores, batch
import test_align_tuning as fixture


class MathAndConfigTests(unittest.TestCase):
    def setUp(self):
        rng = torch.random.get_rng_state();self.addCleanup(torch.random.set_rng_state, rng)
        torch.manual_seed(42)

    def test_exact_single_factor_configs_and_optimizer_unchanged(self):
        r = study.make_runner();names = []
        for ds in r.DATASETS:
            baseline = yaml.safe_load((r.ROOT/f'configs/current_tuning_reference/{ds}.yaml').read_text())
            for v, (key, value) in study.VARIANTS.items():
                c = r.config(v, ds);expected = copy.deepcopy(baseline)
                for k in ('run_id', 'output_dir', 'results_csv'):expected[k] = c[k]
                expected['train'].update(record_split_manifest=True, record_optimizer_initialization=True)
                expected['train'][key] = value
                self.assertEqual(c, expected);names.append(c['run_id'])
                self.assertEqual(previous.make_runner().config('task050', ds)['train']['lambda_align'], .5)
        self.assertEqual(len(set(names)), 8)
        c = tiny(True);c['train'] = r.config('ratio020', 'agiqa3k')['train']
        m = small_model(c)
        groups = [(g['name'], g['lr'], [id(p) for p in g['params']]) for g in build_optimizer(c, m).param_groups]
        for v in study.VARIANTS:
            c['train'] = r.config(v, 'agiqa3k')['train']
            self.assertEqual(groups, [(g['name'], g['lr'], [id(p) for p in g['params']]) for g in build_optimizer(c, m).param_groups])
        with self.assertRaises(ValueError):r.config('ratio020', 'agiqa1k')
        with self.assertRaises(ValueError):r.config('ratio020', 'agiqa3k', 3407)

    def data(self):
        b = batch();b['image'] = torch.tensor([-.8, -.1, .15, .5])[:, None, None, None].expand(-1, 3, 8, 8).clone()
        b['align_score'] = torch.tensor([.15, .65, .4, .85]);return b

    def test_legacy_fallback_outputs_losses_and_gradients_bit_exact(self):
        c = study.make_runner().config('ratio020', 'agiqa3k');del c['train']['align_pairwise_hard_ratio']
        m = ToyScores();b = self.data()
        out, old = compute_losses(m, b, 'cpu', c)
        g = torch.autograd.grad(old['loss'], m.weight)[0]
        explicit = copy.deepcopy(c);explicit['train'].update(align_pairwise_rank_margin=.02, align_pairwise_hard_ratio=.35)
        changed, new = compute_losses(m, b, 'cpu', explicit)
        for k in old:torch.testing.assert_close(old[k], new[k], rtol=0, atol=0)
        torch.testing.assert_close(g, torch.autograd.grad(new['loss'], m.weight)[0], rtol=0, atol=0)
        for k in out:
            if isinstance(out[k], torch.Tensor):torch.testing.assert_close(out[k], changed[k], rtol=0, atol=0)
        self.assertEqual(settings({'rank_margin': .07, 'hard_rank_ratio': .8}), (.07, .8))

    def test_only_alignment_pairwise_loss_and_gradient_change(self):
        r = study.make_runner();c = r.config('ratio020', 'agiqa3k');del c['train']['align_pairwise_hard_ratio']
        m = ToyScores();b = self.data();out, base = compute_losses(m, b, 'cpu', c)
        base_grad = torch.autograd.grad(base['loss'], m.weight)[0]
        for v in study.VARIANTS:
            cc = r.config(v, 'agiqa3k');changed, loss = compute_losses(m, b, 'cpu', cc)
            margin, ratio = settings(cc['train'])
            expected = masked_hard_pairwise_label_ranking_loss(changed['s_align'], b['align_score'], margin=margin, topk_ratio=ratio)
            torch.testing.assert_close(loss['rank_align'], expected.detach(), rtol=0, atol=0)
            self.assertNotEqual(loss['rank_align'].item(), base['rank_align'].item())
            torch.testing.assert_close(loss['loss_quality_task'], base['loss_quality_task'], rtol=0, atol=0)
            for k in ('rank_quality', 'rank_final', 'quality', 'align', 'srocc_quality', 'srocc_align'):
                torch.testing.assert_close(loss[k], base[k], rtol=0, atol=0)
            torch.testing.assert_close(loss['loss']-base['loss'], .03*(loss['rank_align']-base['rank_align']), atol=1e-7, rtol=1e-5)
            gradient = torch.autograd.grad(loss['loss'], m.weight)[0]
            self.assertTrue(torch.isfinite(gradient))
            if v.startswith('ratio'):
                self.assertFalse(torch.equal(gradient, base_grad))
            self.assertAlmostEqual(loss['align_pairwise_rank_margin'].item(), margin)
            self.assertAlmostEqual(loss['align_pairwise_hard_ratio'].item(), ratio)
            for k in out:
                if isinstance(out[k], torch.Tensor):torch.testing.assert_close(out[k], changed[k], rtol=0, atol=0)

    def test_invalid_overrides_nonhard_and_masks(self):
        for k, bads in [('align_pairwise_hard_ratio', [0, -1, 1.1, float('nan'), float('inf')]),
                        ('align_pairwise_rank_margin', [-.01, float('nan'), float('inf')])]:
            for bad in bads:
                with self.assertRaises(ValueError):settings({'use_hard_rank': True, k: bad})
        with self.assertRaises(ValueError):settings({'align_pairwise_hard_ratio': .5})
        c = study.make_runner().config('margin040', 'agiqa3k');c['train']['use_hard_rank'] = False
        b = self.data();m = ToyScores();out, loss = compute_losses(m, b, 'cpu', c)
        expected = masked_pairwise_label_ranking_loss(out['s_align'], b['align_score'], margin=.04)
        torch.testing.assert_close(loss['rank_align'], expected.detach())
        b['align_mask'] = torch.zeros(4)
        _, loss = compute_losses(m, b, 'cpu', c)
        self.assertEqual(loss['rank_align'].item(), 0.)
        self.assertTrue(torch.isfinite(loss['loss']))

    def test_actual_training_loop_records_effective_settings(self):
        r = study.make_runner()
        for v in study.VARIANTS:
            c = tiny(True);c['train'] = copy.deepcopy(r.config(v, 'agiqa3k')['train'])
            c['train']['amp'] = False
            model = small_model(c)
            optimizer = build_optimizer(c, model)
            with contextlib.redirect_stdout(io.StringIO()):
                metrics = train_one_epoch(model, [self.data()], optimizer,
                    torch.amp.GradScaler('cpu', enabled=False), torch.device('cpu'), c, 1)
            margin, ratio = settings(c['train'])
            self.assertAlmostEqual(metrics['train_align_pairwise_rank_margin'], margin)
            self.assertAlmostEqual(metrics['train_align_pairwise_hard_ratio'], ratio)
            self.assertEqual(metrics['optimizer_updates'], 1)


class ProtocolTests(unittest.TestCase):
    def setUp(self):
        self.r = study.make_runner();p = patch.object(fixture, 'r', self.r);p.start();self.addCleanup(p.stop)
        self.f = fixture.RunnerTests();self.f.setUp();self.addCleanup(self.f.doCleanups)
        self.root, self.source = self.f.root, self.f.source
        shutil.copy(study.ROOT/'docs/align_rank_shape.md', self.root/'docs/align_rank_shape.md')

    def fake(self, v, ds):
        d, table = self.f.fake(v, ds);c = self.r.config(v, ds)
        with table.open() as f:rows = list(csv.DictReader(f))
        margin, ratio = settings(c['train'])
        for row in rows:
            if row['event'] == 'epoch':
                m = json.loads(row['metrics_json']);m.update(train_train_align_pairwise_rank_margin=margin, train_train_align_pairwise_hard_ratio=ratio)
                row['metrics_json'] = json.dumps(m)
        with table.open('w') as f:
            w = csv.DictWriter(f, fieldnames=rows[0]);w.writeheader();w.writerows(rows)
        self.f.seal(d, table);return d, table

    def test_complete_runs_verification_skip_and_pack(self):
        r = self.r;controls = {}
        for ds in r.DATASETS:
            for v in r.VARIANTS:
                d, t = self.fake(v, ds);r.verify(v, ds, None, self.source);controls.setdefault(ds, (d, t))
        with patch.object(r, 'control', side_effect=lambda ds, s, fp: controls[ds]), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(study.baseline.inspect(r), 8)
            with patch.object(r, 'run') as launch:r.run_all('all', continue_completed=True)
            launch.assert_not_called();r.pack()
            with self.assertRaises(FileExistsError):r.pack()
        with tarfile.open(self.root/f'{r.VERSION}_results.tar.gz') as t:
            names = t.getnames();self.assertEqual(sum(x.endswith('.csv') for x in names), 8)
            self.assertIn('align_rank_shape_protocol.json', names)
            self.assertFalse(any(x.endswith('.pth') for x in names))

    def test_partial_cpu_guards_and_effective_setting_tampering(self):
        r = self.r
        for queue, count in [('all', 8), ('ratio', 4), ('margin', 4)]:
            with patch.object(r, 'control'), patch.object(r, 'run') as launch:r.run_all(queue)
            self.assertEqual(launch.call_count, count)
        with patch.object(r, 'control'), patch('torch.cuda.is_available', return_value=False), self.assertRaisesRegex(RuntimeError, 'CUDA'):
            r.run('ratio020', 'agiqa3k')
        d, table = self.fake('ratio020', 'agiqa3k')
        with table.open() as f:rows = list(csv.DictReader(f))
        row = next(x for x in rows if x['event'] == 'epoch');m = json.loads(row['metrics_json'])
        m['train_train_align_pairwise_hard_ratio'] = .35;row['metrics_json'] = json.dumps(m)
        with table.open('w') as f:
            w = csv.DictWriter(f, fieldnames=rows[0]);w.writeheader();w.writerows(rows)
        self.f.seal(d, table)
        with self.assertRaisesRegex(ValueError, 'effective'):r.verify('ratio020', 'agiqa3k', None, self.source)
        m['train_train_align_pairwise_hard_ratio'] = .2;row['metrics_json'] = json.dumps(m)
        with table.open('w') as f:
            w = csv.DictWriter(f, fieldnames=rows[0]);w.writeheader();w.writerows(rows)
        self.f.seal(d, table)
        d, _ = r.paths('margin040', 'aigciqa2023');d.mkdir(parents=True)
        with patch.object(r, 'control'), patch.object(r, 'run') as launch:
            with self.assertRaises(FileNotFoundError):r.run_all('all', continue_completed=True)
            launch.assert_not_called()
        self.assertTrue(d.exists())


if __name__ == '__main__':unittest.main()
