"""Gate input modes, unchanged baseline, complete transfer and queue provenance."""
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
from scripts import run_align_gate_inputs as study
from utils.alignment_gate_inputs import DEFAULT, gate_input, initialization_record
from models.two_stage_models import load_pretrained_backbone
from train_cm_iqa import compute_losses, build_optimizer, train_one_epoch
from test_projection_only import config as tiny
from test_frozen_clip_baseline import small_model
from test_downstream_pipeline_controls import batch
import test_align_tuning as fixture


def config(v=None):
    c = tiny(True);real = study.make_runner().config(v or 'local', 'agiqa3k')
    c['train'] = copy.deepcopy(real['train']);c['train']['amp'] = False
    c['model']['align_adapter'] = copy.deepcopy(real['model']['align_adapter'])
    c['model']['align_gate'] = copy.deepcopy(real['model']['align_gate'])
    if v is None:del c['model']['align_gate']['input_mode']
    return c


class ModelTests(unittest.TestCase):
    def setUp(self):
        rng = torch.random.get_rng_state();self.addCleanup(torch.random.set_rng_state, rng);torch.manual_seed(42)

    def test_original_and_explicit_default_exact_all_other_initialization_preserved(self):
        torch.manual_seed(42);old = small_model(config()).eval();rng = torch.random.get_rng_state()
        image = torch.randn(4, 3, 16, 16);prompts = ['cat', 'dog', 'bird', 'fish']
        out = old.forward_single(image, prompts)
        self.assertIsNone(initialization_record(old))
        for v in (None, 'local', 'scores'):
            c = config(v)
            if v is None:c['model']['align_gate']['input_mode'] = DEFAULT
            torch.manual_seed(42);new = small_model(c).eval()
            self.assertTrue(torch.equal(rng, torch.random.get_rng_state()))
            for k, tensor in old.state_dict().items():
                if v is None or not k.startswith('align_gate.0.'):
                    torch.testing.assert_close(new.state_dict()[k], tensor, rtol=0, atol=0)
            changed = new.forward_single(image, prompts)
            for k in ('s_quality', 's_quality_global', 's_quality_patch', 's_align_global', 's_align_patch', 'align_patch_weights'):
                torch.testing.assert_close(changed[k], out[k], rtol=0, atol=0)
            if v is None:
                for k in out:
                    if isinstance(out[k], torch.Tensor):torch.testing.assert_close(changed[k], out[k], rtol=0, atol=0)

    def test_actual_local_pool_and_exact_gate_input_order(self):
        for v in study.VARIANTS:
            m = small_model(config(v)).eval();features = {}
            handles = []
            for key, name in [('g', 'align_global_adapter'), ('p', 'align_patch_adapter'), ('t', 'align_text_adapter')]:
                handles.append(getattr(m, name).register_forward_hook(lambda module, ins, out, k=key: features.update({k: out})))
            out = m.forward_single(torch.randn(4, 3, 16, 16), ['cat']*4)
            for h in handles:h.remove()
            pooled = (out['align_patch_weights'].unsqueeze(-1)*features['p']).sum(1)
            values = [features['g'], pooled, features['t']] if v == 'local' else []
            expected = torch.cat([*values, out['s_align_global'][:, None], out['s_align_patch'][:, None]], -1)
            torch.testing.assert_close(out['align_gate_input'], expected, rtol=0, atol=0)
            dim = m.backbone.fused_dim*3+2 if v == 'local' else 2
            self.assertEqual(out['align_gate_input'].shape, (4, dim))
            torch.testing.assert_close(out['align_gate'], torch.sigmoid(m.align_gate(expected).squeeze(-1)))
            torch.testing.assert_close(out['s_align'], out['align_gate']*out['s_align_global']+(1-out['align_gate'])*out['s_align_patch'])
            # Isolate DIRECT gate inputs from indirect routes through scores.
            width = m.backbone.fused_dim
            inputs = [torch.randn(4, width, requires_grad=True) for _ in range(3)]
            scores = [torch.randn(4, requires_grad=True) for _ in range(2)]
            gate = m.align_gate(gate_input(m, *inputs, *scores)).sum()
            grads = torch.autograd.grad(gate, [*inputs, *scores], allow_unused=True)
            for g in grads[:3]:
                if v == 'scores':self.assertIsNone(g)
                else:self.assertGreater(g.abs().sum(), 0)
            for g in grads[3:]:self.assertGreater(g.abs().sum(), 0)

    def test_representation_transfer_resets_gate_and_allows_real_training(self):
        old = small_model(config()).eval()
        source = {'iqa.'+k: v for k, v in old.state_dict().items()}
        for v in study.VARIANTS:
            torch.manual_seed(42)
            c = config(v);m = small_model(c)
            before = {k: p.clone() for k, p in m.align_gate.state_dict().items()}
            with patch('torch.load', return_value={'model': source}):load_pretrained_backbone(m, 'source.pth', load_scope='representation')
            for k, tensor in before.items():torch.testing.assert_close(m.align_gate.state_dict()[k], tensor, rtol=0, atol=0)
            for prefix in ('backbone.', 'quality_adapter.', 'shared_image_projector.', 'shared_text_projector.', 'align_global_adapter.', 'align_patch_adapter.', 'align_text_adapter.'):
                for k, tensor in old.state_dict().items():
                    if k.startswith(prefix):torch.testing.assert_close(m.state_dict()[k], tensor, rtol=0, atol=0)
            optimizer = build_optimizer(c, m)
            owner = {id(p): g for g in optimizer.param_groups for p in g['params']}
            for p in m.align_gate.parameters():self.assertEqual(owner[id(p)]['name'], 'align');self.assertEqual(owner[id(p)]['lr'], 1e-4)
            b = batch();b['image'] = torch.randn(4, 3, 16, 16)
            with contextlib.redirect_stdout(io.StringIO()):
                metrics = train_one_epoch(m, [b], optimizer, torch.amp.GradScaler('cpu', enabled=False), torch.device('cpu'), c, 1)
            self.assertEqual(metrics['train_align_gate_input_dim'], m.align_gate[0].in_features)
            self.assertEqual(metrics['train_align_gate_mode_code'], 1 if v == 'local' else 2)
            self.assertFalse(torch.equal(before['0.weight'], m.align_gate[0].weight))
            self.assertEqual(initialization_record(m)['initialization'], 'seeded_new_downstream_gate_not_transferred')

    def test_invalid_configuration_combinations(self):
        for key in ('unknown', 'pretrain', 'quality_only', 'gate_loss', 'constant'):
            c = config('local')
            if key == 'unknown':c['model']['align_gate']['input_mode'] = 'wrong'
            elif key == 'pretrain':c['train']['use_joint_iqa_pretraining'] = True
            elif key == 'quality_only':c['train']['quality_only'] = True
            elif key == 'gate_loss':c['train']['lambda_align_gate_reg'] = .1
            else:c['model']['align_branch_control'] = {'version': 'align_branch_control_v1', 'output': 'half', 'local_pool': 'text'}
            with self.assertRaises(ValueError):small_model(c)


class ProtocolTests(unittest.TestCase):
    def setUp(self):
        self.r = study.make_runner();p = patch.object(fixture, 'r', self.r);p.start();self.addCleanup(p.stop)
        self.f = fixture.RunnerTests();self.f.setUp();self.addCleanup(self.f.doCleanups)
        self.root, self.source = self.f.root, self.f.source
        shutil.copy(study.ROOT/'docs/align_gate_inputs.md', self.root/'docs/align_gate_inputs.md')

    def fake(self, v, ds):
        r = self.r;d, table = self.f.fake(v, ds)
        record = dict(version='align_gate_inputs_v1', mode=study.VARIANTS[v], input_dim=study.DIMS[v],
            hidden_dim=256, inputs=study.INPUTS[v], initialization='seeded_new_downstream_gate_not_transferred',
            preserve_other_initialization_and_rng=True, parameters=[{'name': k, 'shape': shape, 'sha256': 'a'*64} for k, shape in {
                'align_gate.0.weight': [256, study.DIMS[v]], 'align_gate.0.bias': [256], 'align_gate.3.weight': [1, 256], 'align_gate.3.bias': [1]}.items()])
        meta=json.loads((d/'run_metadata.json').read_text());meta['align_gate_initialization']=record;(d/'run_metadata.json').write_text(json.dumps(meta))
        with table.open() as f:rows=list(csv.DictReader(f))
        rows.insert(1, dict(event='align_gate_initialization',epoch='0',metrics_json=json.dumps(record)))
        for row in rows:
            if row['event']=='epoch':
                m=json.loads(row['metrics_json']);m.update(train_train_align_gate_input_dim=study.DIMS[v],train_train_align_gate_mode_code=1 if v=='local' else 2);row['metrics_json']=json.dumps(m)
        with table.open('w') as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
        self.f.seal(d,table);return d,table

    def test_exact_configs_four_complete_runs_and_pack(self):
        r=self.r;controls={}
        for ds in r.DATASETS:
            baseline=yaml.safe_load((r.ROOT/f'configs/current_tuning_reference/{ds}.yaml').read_text())
            for v in r.VARIANTS:
                c=r.config(v,ds);expected=copy.deepcopy(baseline)
                for k in ('run_id','output_dir','results_csv'):expected[k]=c[k]
                expected['model']['align_gate']['input_mode']=study.VARIANTS[v]
                expected['train'].update(record_split_manifest=True,record_optimizer_initialization=True)
                self.assertEqual(c,expected)
                d,t=self.fake(v,ds);r.verify(v,ds,None,self.source);controls.setdefault(ds,(d,t))
        with patch.object(r,'control',side_effect=lambda ds,s,fp:controls[ds]),contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(study.inspect(r),4)
            with patch.object(r,'run') as launch:r.run_all('all',continue_completed=True)
            launch.assert_not_called();r.pack()
            with self.assertRaises(FileExistsError):r.pack()
        with tarfile.open(self.root/f'{r.VERSION}_results.tar.gz') as t:
            names=t.getnames();self.assertEqual(sum(x.endswith('.csv') for x in names),4)
            self.assertFalse(any(x.endswith('.pth') for x in names))
            self.assertEqual(json.load(t.extractfile('align_gate_inputs_protocol.json'))['gpu'],0)

    def test_pending_cpu_partial_and_shape_record_rejected(self):
        r=self.r
        with patch.object(r,'control'),patch.object(r,'run') as launch:r.run_all('all')
        self.assertEqual(launch.call_count,4)
        with patch.object(r,'control'),patch('torch.cuda.is_available',return_value=False),self.assertRaisesRegex(RuntimeError,'CUDA'):r.run('local','agiqa3k')
        d,t=self.fake('scores','aigciqa2023');meta=json.loads((d/'run_metadata.json').read_text());meta['align_gate_initialization']['input_dim']=514;(d/'run_metadata.json').write_text(json.dumps(meta));self.f.seal(d,t)
        with self.assertRaisesRegex(ValueError,'initialization'):r.verify('scores','aigciqa2023',None,self.source)
        d,_=r.paths('local','agiqa3k');d.mkdir(parents=True)
        with patch.object(r,'control'),patch.object(r,'run') as launch:
            with self.assertRaises(FileNotFoundError):r.run_all('all',continue_completed=True)
            launch.assert_not_called()
        self.assertTrue(d.exists())


if __name__=='__main__':unittest.main()
