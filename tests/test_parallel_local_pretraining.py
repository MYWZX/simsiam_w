"""CPU integration: main trajectory parity, disconnected gradients and strict transfer."""
import contextlib
import copy
import io
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

import torch
from torch.amp import GradScaler

from utils.parallel_local_pretraining import (OPTION, VERSION, PROTOCOL, SIGNATURE, initialize)
from train_cm_pretrain import build_optimizer, train_one_epoch, _extract_representation_state
from models.two_stage_models import load_pretrained_backbone
from scripts.run_parallel_local_60 import make_runner
from scripts.run_main_region_60 import make_runner as control_runner


def config(parallel=True):
    from test_relation_modules_60 import config as old
    c=old();c['train'].update(epochs=60,weight_decay=.001)
    c['model'].setdefault('heads',{})['dropout']=.2
    c['train']['layerwise_lr'].update(align_patch_mult=2.,iqa_head_mult=5.)
    if parallel:c['model'][OPTION]=dict(version=VERSION,stage='pretrain')
    return c


def make(c):
    from test_relation_modules_60 import make as tiny
    return tiny(c)


class ParallelLocalTests(unittest.TestCase):
    def setUp(self):torch.set_num_threads(1)

    def test_main_forward_and_rng_identical_but_aux_inputs_detached(self):
        from test_dual_quality_representation import batch,views
        torch.manual_seed(42);old=make(config(False)).train();state=torch.random.get_rng_state()
        torch.manual_seed(42);new=make(config()).train()
        torch.testing.assert_close(state,torch.random.get_rng_state(),atol=0,rtol=0)
        for k,v in old.state_dict().items():torch.testing.assert_close(v,new.state_dict()[k],atol=0,rtol=0)
        b=batch();torch.manual_seed(77);a=views(old,b);rng=torch.random.get_rng_state()
        torch.manual_seed(77);z=views(new,b)
        torch.testing.assert_close(rng,torch.random.get_rng_state(),atol=0,rtol=0)
        for k,v in a.items():
            if isinstance(v,torch.Tensor):torch.testing.assert_close(v,z[k],atol=0,rtol=0,msg=k)
        self.assertIn('parallel_local_cache',z)
        self.assertTrue(all(not v.requires_grad for v in z['parallel_local_cache']))
        self.assertIsNone(new.iqa.align_region_word)

    def test_cpu_autocast_capture_preserves_main_gradients(self):
        from test_dual_quality_representation import batch,views
        torch.manual_seed(42);old=make(config(False))
        torch.manual_seed(42);new=make(config())
        b=batch()
        for model in (old,new):
            torch.manual_seed(73)
            with torch.autocast('cpu',dtype=torch.bfloat16):
                out=views(model,b);loss=out['quality_pred_clean'].sum()+out['align_pred_clean'].sum()+out['prompt_p'][:,0].sum()
            loss.backward()
        for (name,a),(other,b) in zip(old.named_parameters(),new.named_parameters()):
            self.assertEqual(name,other)
            if a.grad is None:self.assertIsNone(b.grad)
            else:torch.testing.assert_close(a.grad,b.grad,atol=0,rtol=0,msg=name)

    def test_actual_main_optimizer_step_and_buffers_remain_identical(self):
        from test_dual_quality_representation import batch
        torch.manual_seed(42);old=make(config(False))
        torch.manual_seed(42);new=make(config())
        b=batch()
        with tempfile.TemporaryDirectory() as temp,contextlib.redirect_stdout(io.StringIO()):
            c=config();c['output_dir']=temp
            oo=build_optimizer(config(False),old);no=build_optimizer(c,new)
            before_rng=torch.random.get_rng_state().clone()
            runtime=initialize(new,no,c,torch.device('cpu'))
            torch.testing.assert_close(before_rng,torch.random.get_rng_state(),atol=0,rtol=0)
            self.assertFalse(set(map(id,new.parameters())) & set(map(id,runtime.module.parameters())))
            self.assertFalse(any(n.startswith('_parallel_local_runtime.') for n in new.state_dict()))
            original=runtime.transfer_hashes()
            torch.manual_seed(103);a=train_one_epoch(old,[b],oo,GradScaler('cpu',enabled=False),torch.device('cpu'),config(False),1)
            after=torch.random.get_rng_state().clone()
            torch.manual_seed(103);z=train_one_epoch(new,[b],no,GradScaler('cpu',enabled=False),torch.device('cpu'),c,1)
            torch.testing.assert_close(after,torch.random.get_rng_state(),atol=0,rtol=0)
            for k,v in old.state_dict().items():torch.testing.assert_close(v,new.state_dict()[k],atol=0,rtol=0,msg=k)
            self.assertEqual(oo.state_dict()['param_groups'],no.state_dict()['param_groups'])
            for index,state in oo.state_dict()['state'].items():
                for key,value in state.items():torch.testing.assert_close(value,no.state_dict()['state'][index][key],atol=0,rtol=0)
            for key in a:self.assertEqual(a[key],z[key],key)
            self.assertEqual(z['parallel_processed_steps'],1);self.assertEqual(z['parallel_optimizer_updates'],1)
            for name,h in runtime.transfer_hashes().items():self.assertNotEqual(h,original[name])
            self.assertEqual(runtime.transfer_record()['processed_steps'],1)

    def test_auxiliary_backward_cannot_touch_main_gradients_parameters_or_bn(self):
        from test_dual_quality_representation import batch,views
        m=make(config());b=batch()
        with tempfile.TemporaryDirectory() as temp,contextlib.redirect_stdout(io.StringIO()):
            c=config();c['output_dir']=temp;opt=build_optimizer(c,m);rt=initialize(m,opt,c,torch.device('cpu'))
            out=views(m,b)
            (out['align_pred_clean'].sum()+out['quality_pred_clean'].sum()).backward()
            grads={n:None if p.grad is None else p.grad.clone() for n,p in m.named_parameters()}
            state={n:p.clone() for n,p in m.state_dict().items()}
            rng=torch.random.get_rng_state().clone();rt.begin_epoch(1);rt.step(out['parallel_local_cache'],b)
            torch.testing.assert_close(rng,torch.random.get_rng_state(),atol=0,rtol=0)
            for n,p in m.named_parameters():
                if grads[n] is None:self.assertIsNone(p.grad)
                else:torch.testing.assert_close(grads[n],p.grad,atol=0,rtol=0)
            for n,p in m.state_dict().items():torch.testing.assert_close(p,state[n],atol=0,rtol=0)

    def test_complete_same_epoch_transfer_only_projections_not_private_head(self):
        from test_dual_quality_representation import batch,views
        from test_relation_modules_60 import make as tiny
        from scripts.run_main_region_pretraining import evidence_config
        from utils.task_gradient_probe import new_region_parameter_record
        c=config();m=make(c)
        with tempfile.TemporaryDirectory() as temp,contextlib.redirect_stdout(io.StringIO()):
            c['output_dir']=temp;opt=build_optimizer(c,m);rt=initialize(m,opt,c,torch.device('cpu'))
            rt.begin_epoch(1);rt.step(views(m,batch())['parallel_local_cache'],batch())
            with self.assertRaises(RuntimeError):_extract_representation_state(m.state_dict())
            state=_extract_representation_state(m.state_dict(),rt.transfer_state())
            self.assertFalse(any('head.' in n for n in state))
            down=copy.deepcopy(c);down['model'][OPTION]['stage']='downstream';down['train']['use_joint_iqa_pretraining']=False
            down['model'].update(align_region_word={'version':'clip_region_word_v1'},align_evidence=evidence_config())
            target=tiny(down,False)
            heads={n:v.clone() for n,v in target.state_dict().items() if 'head.' in n}
            payload=dict(model=state,cfg=c,checkpoint_scope='representation',selection_metric='val_component_anchor_SROCC')
            with patch('torch.load',return_value=payload):load_pretrained_backbone(target,'fake',load_scope='representation')
            for n,v in state.items():torch.testing.assert_close(v,target.state_dict()[n.removeprefix('iqa.')],atol=0,rtol=0)
            for n,v in heads.items():torch.testing.assert_close(v,target.state_dict()[n],atol=0,rtol=0)
            self.assertTrue(all(r['initialization']=='inherited_parallel_pretraining' for r in new_region_parameter_record(target)))
            for key in ('iqa.align_region_word.image_projection.weight','iqa.align_region_word.text_projection.weight','iqa.'+SIGNATURE):
                bad=copy.deepcopy(payload);del bad['model'][key]
                with patch('torch.load',return_value=bad),self.assertRaises(RuntimeError):load_pretrained_backbone(target,'bad',load_scope='representation')
            cold=copy.deepcopy(down);cold['model'].pop(OPTION)
            with patch('torch.load',return_value=payload),self.assertRaises(RuntimeError):load_pretrained_backbone(tiny(cold,False),'foreign',load_scope='representation')


class ParallelProtocolTests(unittest.TestCase):
    def test_budget_sources_and_old_paths_only_explicit_parallel_option_changes(self):
        r=make_runner();control=control_runner()
        self.assertEqual(r.stages(r.ARMS,'all'),[('parallel','pretrain'),('parallel','agiqa3k'),('parallel','aigciqa2023')])
        self.assertEqual(r.GPU,1)
        for stage in r.STAGES:
            c=r.config('parallel',stage);old=control.config('control',stage)
            a,b=copy.deepcopy(c),copy.deepcopy(old)
            a['model'].pop(OPTION)
            for k in ('run_id','output_dir','results_csv'):self.assertNotEqual(a[k],b[k]);a.pop(k);b.pop(k)
            if stage=='pretrain':
                self.assertEqual(c['train']['fixed_training_epochs'],60)
                self.assertNotIn('align_region_word',c['model'])
                a['train'].pop('main_pretraining_protocol');b['train'].pop('main_pretraining_protocol')
            else:
                self.assertIn(PROTOCOL,c['train']['pretrained_checkpoint'])
                a['train'].pop('pretrained_checkpoint');b['train'].pop('pretrained_checkpoint')
            self.assertEqual(a,b)

    def test_unsupported_combinations_fail_before_training(self):
        for section,key,value in [('model','align_region_word',{'version':'clip_region_word_v1'}),
            ('train','pretrained_checkpoint','old_project.pth'),('train','lambda_quality_text_ce',.01),
            ('train','local_warm_start',{'version':'old'}),('model','relation_module_ablation',{'version':'relation_modules_v1','variant':'no_pi'})]:
            c=config();c[section][key]=value
            with self.subTest(key=key),self.assertRaises(ValueError):make(c)
