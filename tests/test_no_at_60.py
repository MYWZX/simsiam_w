"""Independent no-AT protocol; generic relation tests exercise actual CPU training/transfer."""
import contextlib
import copy
import io
import json
from pathlib import Path
import tempfile
import unittest

from scripts.run_no_at_60 import make_runner
from scripts.run_relation_modules_60 import make_runner as old_runner, expected_record
from scripts.run_main_region_60 import make_runner as control_runner
from utils.relation_module_ablation import IDS, NO_AT_PROTOCOL, OPTION


class NoATTests(unittest.TestCase):
    def test_new_protocol_only_changes_at_and_experiment_identity(self):
        r, reference = make_runner(), control_runner()
        self.assertEqual(r.ARMS, ('no_at',)); self.assertEqual(r.GPU, 1)
        self.assertEqual(r.stages(r.ARMS,'all'), [('no_at','pretrain'),('no_at','agiqa3k'),('no_at','aigciqa2023')])
        for stage in r.STAGES:
            c, old = r.config('no_at',stage), reference.config('control',stage)
            a, b = copy.deepcopy(c), copy.deepcopy(old)
            self.assertEqual(c['model'][OPTION], dict(version='relation_modules_v1',variant='no_at'))
            a['model'].pop(OPTION)
            for key in ('run_id','output_dir','results_csv'):
                self.assertNotEqual(a[key],b[key]); a.pop(key); b.pop(key)
            self.assertEqual(c['train']['epochs'],60)
            if stage == 'pretrain':
                self.assertEqual(c['train']['fixed_training_epochs'],60)
                self.assertNotIn('pretrained_checkpoint',c['train'])
                self.assertEqual(c['train']['main_pretraining_protocol'], NO_AT_PROTOCOL)
                a['train'].pop('main_pretraining_protocol'); b['train'].pop('main_pretraining_protocol')
            else:
                self.assertIn(NO_AT_PROTOCOL,c['train']['pretrained_checkpoint'])
                a['train'].pop('pretrained_checkpoint'); b['train'].pop('pretrained_checkpoint')
            self.assertEqual(a,b)

    def test_old_three_arms_and_signatures_do_not_change(self):
        old=old_runner()
        self.assertEqual(old.ARMS,('no_pi','no_ag','no_ag_at'))
        self.assertEqual(len(old.stages(old.ARMS,'all')),9)
        self.assertEqual(IDS,dict(no_pi=1,no_ag=2,no_ag_at=3,no_at=4))
        with self.assertRaises(ValueError): old.expected_config('no_at','pretrain')

    def test_initialization_evidence_and_independent_gpu_one_launcher(self):
        from test_relation_modules_60 import config,make
        from train_cm_pretrain import build_optimizer
        from utils.main_region_pretraining import record_initialization
        with tempfile.TemporaryDirectory() as temp:
            c=config('no_at');c['output_dir']=temp;c['train']['main_pretraining_protocol']=NO_AT_PROTOCOL
            m=make(c)
            with contextlib.redirect_stdout(io.StringIO()): opt=build_optimizer(c,m)
            record_initialization(m,opt,c)
            record=json.loads((Path(temp)/'main_pretraining_initialization.json').read_text())
            self.assertEqual(record['version'],NO_AT_PROTOCOL)
            self.assertEqual(record[OPTION],expected_record('no_at'))
            names=[name for g in record['optimizer'] for name in g['parameters']]
            self.assertFalse(any(n.startswith('iqa.align_text_adapter.') for n in names))
            for prefix in ('iqa.shared_image_projector.','iqa.shared_text_projector.','iqa.align_global_adapter.','iqa.align_patch_adapter.'):
                self.assertTrue(any(n.startswith(prefix) for n in names))
        r=make_runner();shell=(r.ROOT/'scripts/run_no_at_60.sh').read_text()
        self.assertIn('CUDA_VISIBLE_DEVICES=1',shell)
        self.assertIn('run_logs/relation_modules_60_gpu1.lock',shell)
