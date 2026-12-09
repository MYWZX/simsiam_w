"""Single-factor balance controls, actual loss gradients, transfer and queue safety."""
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
from scripts import run_align_balance as study
from scripts import run_align_tuning as previous
from models.two_stage_models import load_pretrained_backbone
from train_cm_pretrain import _extract_representation_state
from train_cm_iqa import compute_losses, build_optimizer
from test_projection_only import config as tiny
from test_frozen_clip_baseline import small_model
from test_downstream_pipeline_controls import ToyScores, batch
import test_align_tuning as fixture


class ConfigAndModelTests(unittest.TestCase):
    def setUp(self):
        rng = torch.random.get_rng_state()
        self.addCleanup(torch.random.set_rng_state, rng)
        torch.manual_seed(42)

    def test_exact_factors_original_source_and_optimizer(self):
        r = study.make_runner()
        self.assertEqual(previous.VERSION, 'projection_only_v1_v2_align_tuning')
        names = []
        for ds in r.DATASETS:
            baseline = yaml.safe_load((r.ROOT/f'configs/current_tuning_reference/{ds}.yaml').read_text())
            for v, (kind, value) in study.VARIANTS.items():
                c = r.config(v, ds)
                expected = copy.deepcopy(baseline)
                for k in ('run_id', 'output_dir', 'results_csv'):
                    expected[k] = c[k]
                expected['train'].update(record_split_manifest=True, record_optimizer_initialization=True)
                if kind == 'adapter':
                    expected['model']['align_adapter']['residual_scale'] = value
                else:
                    expected['train'].update({k: w*value for k, w in study.ALIGN_WEIGHTS.items()})
                self.assertEqual(c, expected)
                names.append(c['run_id'])
                self.assertEqual(r.expected_group_lrs(c)['fusion'], 1e-5)
                self.assertEqual(r.expected_group_lrs(c)['shared_projection'], 1e-4)
                self.assertEqual(r.expected_group_lrs(c)['align'], 1e-4)
        self.assertEqual(len(set(names)), 8)
        with self.assertRaises(ValueError):r.config('task050', 'agiqa1k')
        with self.assertRaises(ValueError):r.config('task050', 'agiqa3k', 3407)

    def test_entire_alignment_objective_and_gradient_scale_quality_unchanged(self):
        r = study.make_runner()
        c = r.config('adapter050', 'agiqa3k')
        c['model']['align_adapter']['residual_scale'] = .1
        m = ToyScores()
        data = batch()
        data['image'] = torch.tensor([-.8, -.1, .15, .5])[:, None, None, None].expand(-1, 3, 8, 8).clone()
        data['align_score'] = torch.tensor([.15, .65, .4, .85])
        out, original = compute_losses(m, data, 'cpu', c)
        grad = torch.autograd.grad(original['loss_align_task'], m.weight)[0]
        for v, coef in [('task050', .5), ('task200', 2.)]:
            changed, loss = compute_losses(m, data, 'cpu', r.config(v, 'agiqa3k'))
            torch.testing.assert_close(loss['loss_align_task'], coef*original['loss_align_task'])
            torch.testing.assert_close(loss['loss_quality_task'], original['loss_quality_task'], rtol=0, atol=0)
            torch.testing.assert_close(loss['loss'], original['loss_quality_task']+coef*original['loss_align_task'])
            torch.testing.assert_close(torch.autograd.grad(loss['loss_align_task'], m.weight)[0], coef*grad)
            for k in out:
                if isinstance(out[k], torch.Tensor):torch.testing.assert_close(out[k], changed[k], rtol=0, atol=0)

    def test_representation_transfer_retains_all_weights_and_configured_adapter_scales(self):
        import tempfile
        from pathlib import Path
        r = study.make_runner()
        c = tiny(True)
        c['model']['align_adapter'] = copy.deepcopy(r.config('adapter050', 'agiqa3k')['model']['align_adapter'])
        c['model']['align_adapter']['residual_scale'] = .1
        c['train'] = copy.deepcopy(r.config('adapter050', 'agiqa3k')['train'])
        source = small_model(c).eval()
        with tempfile.TemporaryDirectory() as td:
            path = Path(td)/'source.pth'
            state = _extract_representation_state({'iqa.'+k: v for k, v in source.state_dict().items()})
            torch.save({'model': state}, path)
            image = torch.randn(3, 3, 16, 16)
            old = source.forward_single(image, ['cat']*3)
            opt = build_optimizer(c, source)
            expected_groups = [(g['name'], g['lr'], len(g['params'])) for g in opt.param_groups]
            for v in ('adapter050', 'adapter200'):
                cc = copy.deepcopy(c)
                scale = r.config(v, 'agiqa3k')['model']['align_adapter']['residual_scale']
                cc['model']['align_adapter']['residual_scale'] = scale
                target = small_model(cc).eval()
                load_pretrained_backbone(target, path, load_scope='representation')
                for k, tensor in state.items():
                    torch.testing.assert_close(target.state_dict()[k.removeprefix('iqa.')], tensor, rtol=0, atol=0)
                # Match scoring heads as well to isolate the effect of residual scale.
                target.load_state_dict(source.state_dict(), strict=True)
                for name in ('align_global_adapter', 'align_patch_adapter', 'align_text_adapter'):
                    adapter = getattr(target, name)
                    self.assertEqual(adapter.residual_scale, scale)
                    x = torch.randn(3, 8)
                    # Use actual module input size, not the full model's default dimension.
                    x = x[:, :adapter.net[0].normalized_shape[0]]
                    torch.testing.assert_close(adapter(x), x+scale*adapter.net(x))
                new = target.forward_single(image, ['cat']*3)
                torch.testing.assert_close(new['s_quality'], old['s_quality'], rtol=0, atol=0)
                self.assertFalse(torch.equal(new['s_align'], old['s_align']))
                groups = [(g['name'], g['lr'], len(g['params'])) for g in build_optimizer(cc, target).param_groups]
                self.assertEqual(groups, expected_groups)


class ProtocolTests(unittest.TestCase):
    def setUp(self):
        self.r = study.make_runner()
        p = patch.object(fixture, 'r', self.r);p.start();self.addCleanup(p.stop)
        self.f = fixture.RunnerTests();self.f.setUp();self.addCleanup(self.f.doCleanups)
        self.root, self.source = self.f.root, self.f.source
        shutil.copy(study.ROOT/'docs/align_balance.md', self.root/'docs/align_balance.md')

    def fake(self, v, ds):
        d, table = self.f.fake(v, ds)
        c = self.r.config(v, ds)
        with table.open() as f:rows = list(csv.DictReader(f))
        # Parent fixture assumes the original final-alignment MSE coefficient=1.
        for row in rows:
            if row['event'] == 'epoch':
                m = json.loads(row['metrics_json'])
                m['train_train_loss'] += .03*(c['train']['lambda_align']-1.)
                row['metrics_json'] = json.dumps(m)
        with table.open('w') as f:
            w = csv.DictWriter(f, fieldnames=rows[0]);w.writeheader();w.writerows(rows)
        self.f.seal(d, table)
        return d, table

    def test_eight_complete_runs_strict_verification_and_pack(self):
        r = self.r;controls = {}
        for ds in r.DATASETS:
            for v in r.VARIANTS:
                d, table = self.fake(v, ds)
                r.verify(v, ds, None, self.source)
                controls.setdefault(ds, (d, table))
        with patch.object(r, 'control', side_effect=lambda ds, s, fp: controls[ds]), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(study.inspect(r), 8)
            r.pack()
            with self.assertRaises(FileExistsError):r.pack()
        with tarfile.open(self.root/f'{r.VERSION}_results.tar.gz') as t:
            names = t.getnames()
            self.assertEqual(sum(n.endswith('.csv') for n in names), 8)
            self.assertIn('align_balance_protocol.json', names)
            self.assertFalse(any(n.endswith('.pth') for n in names))
            record = json.load(t.extractfile('align_balance_protocol.json'))
            self.assertEqual(record['gpu'], 1)

    def test_preflight_partial_preservation_and_queue_cpu_guards(self):
        r = self.r
        with patch.object(r, 'control'), contextlib.redirect_stdout(io.StringIO()):self.assertEqual(study.inspect(r), 0)
        for queue, count in [('all', 8), ('adapter', 4), ('task', 4)]:
            with patch.object(r, 'control'), patch.object(r, 'run') as launch:r.run_all(queue)
            self.assertEqual(launch.call_count, count)
        with patch.object(r, 'source', side_effect=AssertionError('source load')), contextlib.redirect_stdout(io.StringIO()):r.run_all('all', True)
        with patch.object(r, 'control'), patch('torch.cuda.is_available', return_value=False), self.assertRaisesRegex(RuntimeError, 'CUDA'):
            r.run('task050', 'agiqa3k')
        d, table = r.paths('task200', 'aigciqa2023');d.mkdir(parents=True)
        with patch.object(r, 'control'), patch.object(r, 'run') as launch:
            with self.assertRaises(FileNotFoundError):r.run_all('all', continue_completed=True)
            launch.assert_not_called()
            with self.assertRaises(FileNotFoundError):study.inspect(r)
        self.assertTrue(d.exists())

    def test_changed_objective_and_carryover_rejected(self):
        r = self.r
        p = self.root/'configs/current_tuning_reference/agiqa3k.yaml'
        original = yaml.safe_load(p.read_text())
        for path, value in [('lambda_align', 2.), ('lambda_neg', .1), ('lambda_align_aux', .6)]:
            c = copy.deepcopy(original);c['train'][path] = value;p.write_text(yaml.safe_dump(c))
            with self.assertRaises(ValueError):r.config('task050', 'agiqa3k')
        p.write_text(yaml.safe_dump(original))
        d, table = self.fake('task200', 'agiqa3k')
        with table.open() as f:rows = list(csv.DictReader(f))
        row = next(x for x in rows if x['event'] == 'epoch')
        m = json.loads(row['metrics_json']);m['train_train_loss'] += .01;row['metrics_json'] = json.dumps(m)
        with table.open('w') as f:
            w = csv.DictWriter(f, fieldnames=rows[0]);w.writeheader();w.writerows(rows)
        self.f.seal(d, table)
        with self.assertRaisesRegex(ValueError, 'objective'):r.verify('task200', 'agiqa3k', None, self.source)


if __name__ == '__main__':unittest.main()
