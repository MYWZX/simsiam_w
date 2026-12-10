"""Independent dropout/floor configs, model semantics and strict schedule provenance."""
import contextlib
import copy
import csv
import io
import json
import math
import shutil
import tarfile
import unittest
from unittest.mock import patch

import torch
import yaml
from scripts import run_align_regularization as study
from scripts import run_align_balance as previous
from train_cm_iqa import build_optimizer
from models.two_stage_models import load_pretrained_backbone
from train_cm_pretrain import _extract_representation_state
from test_projection_only import config as tiny
from test_frozen_clip_baseline import small_model
import test_align_tuning as fixture


class ModelTests(unittest.TestCase):
    def setUp(self):
        rng = torch.random.get_rng_state();self.addCleanup(torch.random.set_rng_state, rng);torch.manual_seed(42)

    def test_exact_single_factor_configs_without_previous_carryover(self):
        r = study.make_runner();names = []
        for ds in r.DATASETS:
            original = yaml.safe_load((r.ROOT/f'configs/current_tuning_reference/{ds}.yaml').read_text())
            for v, (kind, value) in study.VARIANTS.items():
                c = r.config(v, ds);expected = copy.deepcopy(original)
                for k in ('run_id', 'output_dir', 'results_csv'):expected[k] = c[k]
                expected['train'].update(record_split_manifest=True, record_optimizer_initialization=True)
                if kind == 'dropout':expected['model']['align_adapter']['dropout'] = value
                else:expected['scheduler']['min_lr'] = value
                self.assertEqual(c, expected);names.append(c['run_id'])
        self.assertEqual(len(set(names)), 8)
        self.assertEqual(previous.make_runner().config('adapter050', 'agiqa3k')['model']['align_adapter']['residual_scale'], .05)
        with self.assertRaises(ValueError):r.config('drop000', 'agiqa1k')
        with self.assertRaises(ValueError):r.config('drop000', 'agiqa3k', 3407)

    def config(self, v):
        c = tiny(True);real = study.make_runner().config(v, 'agiqa3k')
        c['train'] = copy.deepcopy(real['train']);c['scheduler'] = copy.deepcopy(real['scheduler'])
        c['model']['align_adapter'] = copy.deepcopy(real['model']['align_adapter'])
        return c

    def test_dropout_preserves_transfer_eval_and_other_modules(self):
        import tempfile
        from pathlib import Path
        c = self.config('floor1e7');source = small_model(c).eval()
        old_groups = [(g['name'], g['lr'], len(g['params'])) for g in build_optimizer(c, source).param_groups]
        image = torch.randn(3, 3, 16, 16);old = source.forward_single(image, ['cat']*3)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)/'source.pth'
            state = _extract_representation_state({'iqa.'+k: v for k, v in source.state_dict().items()})
            torch.save({'model': state}, p)
            for v, probability in [('drop000', 0.), ('drop020', .2)]:
                cc = self.config(v);target = small_model(cc).eval()
                load_pretrained_backbone(target, p, load_scope='representation')
                for k, x in state.items():torch.testing.assert_close(target.state_dict()[k.removeprefix('iqa.')], x, rtol=0, atol=0)
                target.load_state_dict(source.state_dict(), strict=True)
                for name in ('align_global_adapter', 'align_patch_adapter', 'align_text_adapter'):
                    adapter = getattr(target, name)
                    self.assertEqual(adapter.net[3].p, probability)
                    self.assertEqual(adapter.residual_scale, .1)
                    adapter.train();x = torch.randn(8, adapter.net[0].normalized_shape[0])
                    a, b = adapter(x), adapter(x)
                    self.assertEqual(torch.equal(a, b), probability == 0.)
                    adapter.eval()
                for name, module in source.named_modules():
                    if isinstance(module, torch.nn.Dropout) and not name.startswith(('align_global_adapter.', 'align_patch_adapter.', 'align_text_adapter.')):
                        self.assertEqual(dict(target.named_modules())[name].p, module.p)
                new = target.forward_single(image, ['cat']*3)
                for k in old:
                    if isinstance(old[k], torch.Tensor):torch.testing.assert_close(old[k], new[k], rtol=0, atol=0)
                groups = [(g['name'], g['lr'], len(g['params'])) for g in build_optimizer(cc, target).param_groups]
                self.assertEqual(groups, old_groups)

    def test_actual_cosine_scheduler_all_groups_initial_lrs_unchanged(self):
        r = study.make_runner();c = self.config('floor1e7');m = small_model(c)
        ownership = None
        for v in study.VARIANTS:
            cc = self.config(v);optimizer = build_optimizer(cc, m)
            groups = {g['name']: {id(p) for p in g['params']} for g in optimizer.param_groups}
            if ownership is None:ownership = groups
            self.assertEqual(groups, ownership)
            initial = {g['name']: g['lr'] for g in optimizer.param_groups}
            for name, lr in initial.items():self.assertEqual(lr, r.expected_group_lrs(cc)[name])
            floor = cc['scheduler']['min_lr'];scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=60, eta_min=floor)
            for e in range(1, 61):
                optimizer.step();scheduler.step()
                for g in optimizer.param_groups:
                    expected = floor+(initial[g['name']]-floor)*(1+math.cos(math.pi*e/60))/2
                    self.assertAlmostEqual(g['lr'], expected, places=14)
            for g in optimizer.param_groups:self.assertAlmostEqual(g['lr'], floor, places=14)


class ProtocolTests(unittest.TestCase):
    def setUp(self):
        self.r = study.make_runner();p = patch.object(fixture, 'r', self.r);p.start();self.addCleanup(p.stop)
        self.f = fixture.RunnerTests();self.f.setUp();self.addCleanup(self.f.doCleanups)
        self.root, self.source = self.f.root, self.f.source
        shutil.copy(study.ROOT/'docs/align_regularization.md', self.root/'docs/align_regularization.md')

    def write(self, table, rows):
        with table.open('w') as f:
            w = csv.DictWriter(f, fieldnames=rows[0]);w.writeheader();w.writerows(rows)
        self.f.seal(table.with_suffix(''), table)

    def fake(self, v, ds):
        d, table = self.f.fake(v, ds);c = self.r.config(v, ds)
        with table.open() as f:rows = list(csv.DictReader(f))
        for row in rows:
            if row['event'] == 'epoch':
                e = int(row['epoch']);m = json.loads(row['metrics_json']);floor = c['scheduler']['min_lr']
                for name, initial in self.r.expected_group_lrs(c).items():
                    m['lr_'+name] = floor+(initial-floor)*(1+math.cos(math.pi*e/60))/2
                row['metrics_json'] = json.dumps(m)
        self.write(table, rows);return d, table

    def test_eight_complete_runs_skip_and_pack_exclude_weights(self):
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
            self.assertIn('align_regularization_protocol.json', names)
            self.assertFalse(any(x.endswith('.pth') for x in names))

    def test_scheduler_tampering_even_with_valid_hashes_is_rejected(self):
        r = self.r;d, table = self.fake('floor1e7', 'agiqa3k')
        with table.open() as f:rows = list(csv.DictReader(f))
        row = next(x for x in rows if x['event'] == 'epoch');m = json.loads(row['metrics_json'])
        m['lr_global_encoder'] = 1e-6;row['metrics_json'] = json.dumps(m);self.write(table, rows)
        with self.assertRaisesRegex(ValueError, 'trajectory'):r.verify('floor1e7', 'agiqa3k', None, self.source)
        p = self.root/'configs/current_tuning_reference/agiqa3k.yaml';c = yaml.safe_load(p.read_text());c['scheduler']['min_lr'] = 1e-7;p.write_text(yaml.safe_dump(c))
        with self.assertRaises(ValueError):r.config('drop000', 'agiqa3k')

    def test_pending_partial_and_cpu_safety(self):
        r = self.r
        for queue, count in [('all', 8), ('dropout', 4), ('floor', 4)]:
            with patch.object(r, 'control'), patch.object(r, 'run') as launch:r.run_all(queue)
            self.assertEqual(launch.call_count, count)
        with patch.object(r, 'source', side_effect=AssertionError('source load')), contextlib.redirect_stdout(io.StringIO()):r.run_all('all', True)
        with patch.object(r, 'control'), patch('torch.cuda.is_available', return_value=False), self.assertRaisesRegex(RuntimeError, 'CUDA'):
            r.run('drop000', 'agiqa3k')
        d, _ = r.paths('floor5e7', 'aigciqa2023');d.mkdir(parents=True)
        with patch.object(r, 'control'), patch.object(r, 'run') as launch:
            with self.assertRaises(FileNotFoundError):r.run_all('all', continue_completed=True)
            launch.assert_not_called()
        self.assertTrue(d.exists())


if __name__ == '__main__':unittest.main()
