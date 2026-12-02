"""CPU-only route, gradient, strict migration and GPU1 protocol tests."""
import contextlib
import copy
import io
import json
import os
from pathlib import Path
import tempfile
import tarfile
import unittest
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F

from scripts.run_relation_modules_60 import make_runner, expected_record
from scripts.run_main_region_60 import make_runner as control_runner
from utils.relation_module_ablation import OPTION, VERSION, PROTOCOL, REMOVED, SIGNATURE, validate_state
from train_cm_pretrain import _extract_representation_state, build_optimizer, train_one_epoch
from train_cm_iqa import build_optimizer as downstream_optimizer
from models.two_stage_models import load_pretrained_backbone


def config(arm=None, joint=True):
    from test_main_region_pretraining import cfg
    c = cfg(False)
    c['model']['align_adapter'] = dict(enabled=True, adapt_text=True, hidden_dim=16, dropout=0., residual_scale=.1)
    c['train']['use_joint_iqa_pretraining'] = joint
    if arm: c['model'][OPTION] = dict(version=VERSION, variant=arm)
    return c


def make(c, joint=True):
    from test_main_region_pretraining import make as tiny_model
    return tiny_model(c, joint)


class RelationModulesTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_three_removals_preserve_other_initial_weights_rng_and_quality(self):
        from test_dual_quality_representation import batch, views
        torch.manual_seed(42); original = make(config()).eval(); rng = torch.random.get_rng_state()
        b = batch(); baseline = views(original, b)
        for arm in REMOVED:
            torch.manual_seed(42); m = make(config(arm)).eval()
            torch.testing.assert_close(rng, torch.random.get_rng_state(), rtol=0, atol=0)
            state = m.state_dict(); removed = tuple('iqa.'+k+'.' for k in REMOVED[arm])
            for name, value in original.state_dict().items():
                if name.startswith(removed): self.assertNotIn(name, state)
                else: torch.testing.assert_close(value, state[name], rtol=0, atol=0)
            self.assertEqual(len(state)-len([k for k in original.state_dict() if not k.startswith(removed)]), 1)
            self.assertEqual(m.iqa.shared_simsiam_projection, True)
            self.assertFalse(isinstance(m.iqa.shared_text_projector, nn.Identity))
            self.assertFalse(isinstance(m.iqa.align_patch_adapter, nn.Identity))
            for name in REMOVED[arm]:
                self.assertIsInstance(getattr(m.iqa, name), nn.Identity)
                self.assertFalse(list(getattr(m.iqa, name).parameters()))
            out = views(m, b)
            for key in ('quality_clean_z', 'quality_pred_clean', 'quality_global_clean_z', 'quality_local_clean_z'):
                torch.testing.assert_close(out[key], baseline[key], rtol=0, atol=0)
            if arm == 'no_pi':
                f = m.iqa.backbone.encode_image(b['image1'])
                expected = F.normalize(m.iqa.backbone.fusion.semantic_proj(f['f_sem']), dim=-1)
                torch.testing.assert_close(out['quality_img1_z'], expected)
            self.assertTrue(all(torch.isfinite(out[k]).all() for k in ('img1_p', 'prompt_p', 'align_pred_clean')))

    def test_real_optimizer_step_surviving_learning_rates_and_no_deleted_parameters(self):
        from test_dual_quality_representation import batch
        from torch.amp import GradScaler
        with contextlib.redirect_stdout(io.StringIO()):
            prior = make(config()); prior_opt = build_optimizer(config(), prior)
        def owners(m, opt):
            groups = {id(p):(g['name'],g['lr'],g['weight_decay']) for g in opt.param_groups for p in g['params']}
            return {n:groups[id(p)] for n,p in m.named_parameters() if p.requires_grad}
        before_groups = owners(prior, prior_opt)
        for arm in REMOVED:
            c = config(arm); m = make(c)
            before = m.iqa.shared_text_projector.net[0].weight.detach().clone()
            with contextlib.redirect_stdout(io.StringIO()):
                opt = build_optimizer(c, m)
                result = train_one_epoch(m,[batch()],opt,GradScaler('cpu',enabled=False),torch.device('cpu'),c,1)
            self.assertEqual(result['optimizer_updates'],1)
            self.assertFalse(torch.equal(before,m.iqa.shared_text_projector.net[0].weight))
            names = owners(m,opt)
            self.assertFalse(any(n.startswith(tuple('iqa.'+p+'.' for p in REMOVED[arm])) for n in names))
            self.assertEqual(names,{n:before_groups[n] for n in names})

    def test_complete_matching_transfer_heads_reset_and_cross_variant_refusal(self):
        sources = {}
        for arm in REMOVED:
            c = config(arm); source = make(c).eval()
            c['run_id'] = 'synthetic_ablation_'+arm
            compact = _extract_representation_state(source.state_dict()); validate_state(compact,c)
            self.assertIn('iqa.'+SIGNATURE,compact)
            sources[arm] = dict(model=compact,cfg=c,run_id=c['run_id'],epoch=1,
                checkpoint_scope='representation',selection_metric='val_component_anchor_SROCC')
            from scripts.run_projection_only_v1_baseline import verify_checkpoint
            with tempfile.TemporaryDirectory() as temp:
                path=Path(temp)/'selected.pth';torch.save(sources[arm],path)
                verify_checkpoint(path,c,1)
        for arm in REMOVED:
            target = make(config(arm,False),False).eval()
            reset = {k:v.clone() for k,v in target.state_dict().items() if 'head.' in k}
            with patch('torch.load',return_value=sources[arm]),contextlib.redirect_stdout(io.StringIO()):
                load_pretrained_backbone(target,'synthetic.pth',load_scope='representation')
            for name,value in sources[arm]['model'].items():
                torch.testing.assert_close(value,target.state_dict()[name.removeprefix('iqa.')],rtol=0,atol=0)
            for name,value in reset.items():torch.testing.assert_close(value,target.state_dict()[name],rtol=0,atol=0)
            for other in REMOVED:
                if other==arm:continue
                with patch('torch.load',return_value=sources[other]),self.assertRaises(RuntimeError):
                    load_pretrained_backbone(target,'foreign.pth',load_scope='representation')
            broken=copy.deepcopy(sources[arm]);del broken['model']['iqa.shared_text_projector.net.0.weight']
            with patch('torch.load',return_value=broken),self.assertRaises(RuntimeError):
                load_pretrained_backbone(target,'incomplete.pth',load_scope='representation')
            with patch('torch.load',return_value=sources[arm]),self.assertRaises(RuntimeError):
                load_pretrained_backbone(make(config(None,False),False),'ablated.pth',load_scope='representation')
        old=dict(model=_extract_representation_state(make(config()).state_dict()),cfg=config())
        with patch('torch.load',return_value=old),self.assertRaises(RuntimeError):
            load_pretrained_backbone(make(config('no_pi',False),False),'old.pth',load_scope='representation')

    def test_downstream_region_path_gradients_and_optimizer_still_work(self):
        from test_dual_quality_representation import batch
        from scripts.run_main_region_pretraining import evidence_config
        for arm in REMOVED:
            c=config(arm,False)
            c['model'].update(align_region_word={'version':'clip_region_word_v1'},align_evidence=evidence_config())
            c['train'].update(lr=1e-4,layerwise_lr=dict(enabled=True,fusion_mult=.1,shared_projection_mult=1.,align_mult=1.))
            m=make(c,False);b=batch();out=m.forward_single(b['image_clean'],b['prompt'])
            (out['s_align'].sum()+out['s_quality'].sum()).backward()
            self.assertGreater(m.shared_text_projector.net[0].weight.grad.abs().sum(),0)
            with contextlib.redirect_stdout(io.StringIO()):opt=downstream_optimizer(c,m)
            groups={id(p):g for g in opt.param_groups for p in g['params']}
            self.assertEqual(groups[id(m.backbone.fusion.semantic_proj.weight)]['lr'],1e-5)
            self.assertEqual(groups[id(m.shared_text_projector.net[0].weight)]['lr'],1e-4)
            for name in REMOVED[arm]:self.assertFalse(list(getattr(m,name).parameters()))

    def test_invalid_and_mixed_modes_fail(self):
        for section,key,value in [('model','region_projection_transfer','main_pretrain_region_v1'),
            ('model','shared_simsiam_projection',False),('model','align_adapter',dict(enabled=False)),
            ('train','pretrained_checkpoint','old.pth')]:
            c=config('no_pi');c[section][key]=value
            with self.assertRaises(ValueError):make(c)


class RelationProtocolTests(unittest.TestCase):
    def test_exactly_three_pretrains_six_downstream_and_only_declared_change(self):
        r=make_runner();control=control_runner()
        plan=r.stages(r.ARMS,'all')
        self.assertEqual(len(plan),9);self.assertEqual(sum(s=='pretrain' for _,s in plan),3)
        self.assertEqual(plan[:3],[(arm,'pretrain') for arm in REMOVED])
        self.assertTrue(all(stage!='pretrain' for _,stage in plan[3:]))
        for arm,stage in plan:
            c=r.config(arm,stage);old=control.config('control',stage)
            self.assertEqual(c['model'][OPTION],dict(version=VERSION,variant=arm))
            self.assertEqual(c['train']['epochs'],60)
            a,b=copy.deepcopy(c),copy.deepcopy(old)
            for k in ('run_id','output_dir','results_csv'):
                self.assertNotEqual(a[k],b[k]);a.pop(k);b.pop(k)
            a['model'].pop(OPTION)
            if stage=='pretrain':
                self.assertEqual(c['train']['fixed_training_epochs'],60)
                self.assertNotIn('pretrained_checkpoint',c['train'])
                a['train'].pop('main_pretraining_protocol');b['train'].pop('main_pretraining_protocol')
            else:
                self.assertIn('_'+arm+'_',c['train']['pretrained_checkpoint'])
                a['train'].pop('pretrained_checkpoint');b['train'].pop('pretrained_checkpoint')
            self.assertEqual(a,b)
        self.assertEqual(r.GPU,1);self.assertEqual(control.GPU,0)

    def test_gpu_one_only_and_old_protocols_unchanged(self):
        r=make_runner()
        with patch.dict(os.environ,CUDA_VISIBLE_DEVICES='0'),patch('torch.cuda.is_available',return_value=True):
            with self.assertRaisesRegex(RuntimeError,'GPU1'):r.run(r.ARMS,'all')
        with patch.dict(os.environ,CUDA_VISIBLE_DEVICES='1'),patch('torch.cuda.is_available',return_value=False):
            with self.assertRaisesRegex(RuntimeError,'GPU1'):r.run(r.ARMS,'all')
        shell=(ROOT/'scripts/run_relation_modules_60.sh').read_text()
        self.assertIn('CUDA_VISIBLE_DEVICES=1',shell)

    def test_pack_records_all_three_variants_gpu_one_and_no_weights(self):
        r=make_runner()
        with tempfile.TemporaryDirectory() as temp:
            r.ROOT=Path(temp);doc=r.ROOT/r.PROTOCOL_DOC;doc.parent.mkdir();doc.write_text('protocol')
            paths={}
            for arm,stage in r.stages(r.ARMS,'all'):
                d=r.ROOT/'outputs'/(arm+'_'+stage);d.mkdir(parents=True)
                t=d.with_suffix('.csv');t.write_text('synthetic')
                (d/'console.log').write_text('log');(d/'large.pth').write_bytes(b'not for packing')
                paths[arm,stage]=d,t
            destination=r.ROOT/'result.tar.gz'
            with patch.object(r,'paths',side_effect=lambda a,s:paths[a,s]), \
                 patch.object(r,'verify',side_effect=lambda a,s:dict(sha256='a'*64,relation_module_ablation=expected_record(a))), \
                 contextlib.redirect_stdout(io.StringIO()):
                r.pack(r.ARMS,destination)
                with self.assertRaises(FileExistsError):r.pack(r.ARMS,destination)
            with tarfile.open(destination) as archive:
                proof=json.load(archive.extractfile('main_region_protocol.json'))
                self.assertEqual(set(proof['sources']),set(REMOVED))
                self.assertEqual(proof['gpu'],1);self.assertEqual(proof['main_pretrain_epochs'],60)
                self.assertEqual(proof['main_pretrain_processed_batches'],118560)
                self.assertFalse(any(n.endswith('.pth') for n in archive.getnames()))


ROOT=Path(__file__).resolve().parents[1]
