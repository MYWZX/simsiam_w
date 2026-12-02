"""Version isolation, exact 60-epoch budgets and unchanged old protocol."""
import copy
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts import run_main_region_pretraining as old
from scripts.run_main_region_60 import make_runner
from utils.main_region_pretraining import PROTOCOL60, record_initialization


class MainRegion60Tests(unittest.TestCase):
    def test_only_budget_and_experiment_identity_change(self):
        r = make_runner()
        for arm in r.ARMS:
            for stage in r.STAGES:
                c, prior = r.config(arm, stage), old.config(arm, stage)
                self.assertNotEqual(c['output_dir'], prior['output_dir'])
                a, b = copy.deepcopy(c), copy.deepcopy(prior)
                for key in ('run_id', 'output_dir', 'results_csv'): a.pop(key); b.pop(key)
                if stage == 'pretrain':
                    self.assertEqual(c['train']['epochs'], 60)
                    self.assertEqual(c['train']['fixed_training_epochs'], 60)
                    self.assertEqual(c['train']['main_pretraining_protocol'], PROTOCOL60)
                    self.assertNotIn('pretrained_checkpoint', c['train'])
                    for key in ('epochs', 'fixed_training_epochs', 'main_pretraining_protocol'):
                        a['train'].pop(key); b['train'].pop(key)
                else:
                    self.assertEqual(c['train']['epochs'], 60)
                    self.assertIn(PROTOCOL60, c['train']['pretrained_checkpoint'])
                    self.assertNotEqual(c['train']['pretrained_checkpoint'], prior['train']['pretrained_checkpoint'])
                    a['train'].pop('pretrained_checkpoint'); b['train'].pop('pretrained_checkpoint')
                self.assertEqual(a, b)
        self.assertEqual((old.EPOCHS, old.SCHEDULER_EPOCHS), (19, 50))
        self.assertEqual(old.config('control', 'pretrain')['train']['epochs'], 50)

    def test_requires_all_sixty_epochs_correct_selection_and_schedule(self):
        r = make_runner(); init = {'optimizer': [dict(name='fusion', lr=1e-5)]}
        rows = []
        for epoch in range(1, 61):
            m = dict(train_processed_steps=1976, train_optimizer_updates=1975, train_amp_skipped_steps=1,
                     val_component_anchor_SROCC=.8 if epoch == 57 else .6,
                     lr_fusion=1e-6+9e-6*(1+math.cos(math.pi*epoch/60))/2)
            rows.append(dict(event='epoch', epoch=epoch, metrics_json=json.dumps(m)))
        rows.append(dict(event='final', epoch=60, metrics_json=json.dumps(dict(last_epoch=60,
            planned_training_epochs=60, fixed_training_budget=True,
            selection_metric='val_component_anchor_SROCC', best_component_anchor_epoch=57,
            best_component_anchor_selection_value=.8))))
        self.assertEqual(r.verify_pretrain_budget(rows, init), (57, .8))
        for bad in (rows[:19]+rows[-1:], rows[:-2]+rows[-1:], rows+[dict(event='early_stop')]):
            with self.assertRaises(ValueError): r.verify_pretrain_budget(bad, init)
        bad = copy.deepcopy(rows)
        m = json.loads(bad[0]['metrics_json']); m['lr_fusion'] = 1e-6+9e-6*(1+math.cos(math.pi/50))/2
        bad[0]['metrics_json'] = json.dumps(m)
        with self.assertRaisesRegex(ValueError, 'scheduler'): r.verify_pretrain_budget(bad, init)

    def test_historical_reference_remains_nineteen_but_declared_budget_sixty(self):
        r = make_runner()
        with tempfile.TemporaryDirectory() as temp:
            r.ROOT = Path(temp)
            d = r.ROOT/'outputs'/r.HISTORICAL; d.mkdir(parents=True)
            (d/'config_snapshot.yaml').write_text('dataset:\n  pretrain_development_manifest: {}\n')
            reference = [dict(event='epoch', epoch=e, metrics_json=json.dumps(dict(train_processed_steps=1976))) for e in range(1, 20)]
            reference.append(dict(event='final', metrics_json=json.dumps(dict(last_epoch=19))))
            with patch.object(r, 'rows', return_value=reference), patch.object(r.base, 'digest', side_effect=lambda p:
                    r.HISTORICAL_SNAPSHOT_SHA if Path(p).name == 'config_snapshot.yaml' else r.HISTORICAL_CSV_SHA):
                budget = r.original_budget()
            self.assertEqual(budget['historical_reference_epochs'], 19)
            self.assertEqual(budget['epochs'], 60)
            self.assertEqual(budget['processed_batches'], 118560)
            self.assertEqual(budget['scheduler_T_max'], 60)
            self.assertEqual(budget['additional_warmup_epochs'], 0)

    def test_old_checkpoint_config_is_not_a_sixty_epoch_source(self):
        r = make_runner()
        for arm in r.ARMS:
            with self.assertRaises(ValueError):
                r.base.require_subset(r.config(arm, 'pretrain'), old.config(arm, 'pretrain'))

    def test_new_initialization_protocol_is_recorded(self):
        import contextlib, io
        from test_main_region_pretraining import cfg, make
        from train_cm_pretrain import build_optimizer
        with tempfile.TemporaryDirectory() as temp:
            c = cfg(); c['train']['main_pretraining_protocol'] = PROTOCOL60; c['output_dir'] = temp
            m = make(c)
            with contextlib.redirect_stdout(io.StringIO()): opt = build_optimizer(c, m)
            record_initialization(m, opt, c)
            record = json.loads((Path(temp)/'main_pretraining_initialization.json').read_text())
            self.assertEqual(record['version'], PROTOCOL60)
            self.assertEqual(len(record['region']), 2)

    def test_shared_gpu_zero_lock_and_cpu_launch_refusal(self):
        r = make_runner()
        with patch('torch.cuda.is_available', return_value=False), patch.object(r, 'preflight') as preflight:
            with self.assertRaisesRegex(RuntimeError, 'GPU0'): r.run(r.ARMS, 'all')
            preflight.assert_not_called()
        shell = (r.ROOT/'scripts/run_main_region_60.sh').read_text()
        self.assertIn('CUDA_VISIBLE_DEVICES=0', shell)
        self.assertIn('run_logs/main_region_pretraining_v1.lock', shell)
