"""Synthetic CPU tests: independent objectives, transfer, TRAIN provenance and runners."""
import contextlib
import copy
import csv
import io
import json
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch import nn
from torch.utils.data import Dataset,DataLoader,Subset
import yaml

from models.match_statistics_residual import MatchStatisticsResidual,STATISTICS
from models.two_stage_models import load_pretrained_backbone
from train_cm_iqa import compute_losses,build_optimizer
from train_cm_pretrain import _extract_representation_state
from utils import semantic_training as training
from utils.refit_protocol import split_manifest,image_identity_order,digest,file_digest
from scripts import run_align_semantic_repair as study
from test_alignment_evidence import model as small_model
from test_align_representation import config as small_config
from test_downstream_pipeline_controls import batch as basic_batch


def tiny(variant=None):
    c=small_config();full=study.config('stats','agiqa3k')
    c['train']=copy.deepcopy(full['train'])
    c['dataset']=copy.deepcopy(full['dataset'])
    for key in ('align_region_word','align_evidence'):c['model'][key]=copy.deepcopy(full['model'][key])
    c['model']['align_evidence']['coverage']['lexical_mask']=False
    if variant=='stats':c['model']['align_match_residual']=full['model']['align_match_residual']
    return c


class FilesDataset(Dataset):
    def __init__(self,root,prompt='a'):
        self.root=Path(root);self.df=pd.DataFrame({'name':[f'{i}.png' for i in range(6)],'prompt':[prompt]*6})
        for i,name in enumerate(self.df['name']):Image.fromarray(np.full((16,16,3),i*30,np.uint8)).save(self.root/name)
    def _resolve_image_path(self,name):return self.root/name
    def _make_prompt(self,row):return row['prompt']
    def __len__(self):return 6
    def __getitem__(self,index):return index


def pair_fixture(root,prompt='a',reviewed=True):
    dataset=FilesDataset(root,prompt);loaders=tuple(DataLoader(Subset(dataset,ids),batch_size=2) for ids in ([0,1,2,3],[4],[5]))
    split=split_manifest(*loaders);paths=image_identity_order(dataset)
    case=dict(case_id='0_entity',row_index=0,image_path=paths[0],image_sha256=file_digest(paths[0]),
        original_prompt=prompt,edited_prompt='b' if prompt=='a' else 'a blue dog',
        focus_original='a' if prompt=='a' else 'red',focus_edited='b' if prompt=='a' else 'blue',
        review_status='confirmed_original_better' if reviewed else 'candidate',reviewer='synthetic-reviewer' if reviewed else '',
        review_note='Synthetic fixture; not a real image label' if reviewed else '',category='entity')
    doc=dict(version=training.PAIR_FORMAT,dataset='agiqa3k',split='train',source_checkpoint_sha256=training.SOURCE_SHA,
        dataset_ids_sha256=split['dataset_ids_sha256'],split_indices_sha256=digest(split['indices']),
        training_indices=split['indices']['train'],cases=[case],review_provenance={'method':'synthetic','human_review_completed':False})
    path=root/'pairs.json';path.write_text(json.dumps(doc))
    c=tiny();c['train']['semantic_pair_rank']=dict(version=training.RANK_VERSION,pairs_file=str(path),
        pairs_sha256=file_digest(path),weight=.02,margin=.02)
    return c,loaders,doc,path,split


class StatisticsTests(unittest.TestCase):
    def test_statistics_formula_masking_zero_output_gradients_and_bound(self):
        m=MatchStatisticsResidual();match=torch.tensor([[.2,.6,999.]],requires_grad=True);mask=torch.tensor([[True,True,False]])
        evidence=torch.tensor([[1.,0.]]);text=torch.tensor([[0.,1.]])
        delta,stats=m(match,mask,evidence,text)
        self.assertEqual(delta.item(),0.);self.assertEqual(stats.shape,(1,6))
        self.assertAlmostEqual(stats[0,0].item(),.4,places=6)
        self.assertAlmostEqual(stats[0,1].item(),(-.1*(torch.logsumexp(torch.tensor([-2.,-6.]),0)-math.log(2))).item(),places=6)
        self.assertAlmostEqual(stats[0,4].item(),.04,places=6);self.assertEqual(stats[0,5].item(),0.)
        delta.sum().backward();self.assertGreater(m.net[-1].weight.grad.abs().sum().item(),0)
        self.assertEqual(match.grad[0,2].item(),0.)
        with torch.no_grad():m.net[-1].bias.fill_(99)
        self.assertLessEqual(m(match,mask,evidence,text)[0].abs().max().item(),.5)

    def test_new_model_preserves_existing_weights_rng_and_eval_outputs_and_optimizer_policy(self):
        models=[];states=[]
        for v in (None,'stats'):
            torch.manual_seed(42);c=tiny(v);m=small_model(c).eval();models.append((c,m));states.append(torch.random.get_rng_state())
        (c,a),(cc,b)=models;torch.testing.assert_close(*states,atol=0,rtol=0)
        for key,value in a.state_dict().items():torch.testing.assert_close(value,b.state_dict()[key],atol=0,rtol=0)
        self.assertEqual(sum(p.numel() for p in b.align_match_residual.parameters()),129)
        x=torch.rand(3,3,16,16);texts=['a','b','c'];out=[m.forward_single(x,texts) for _,m in models]
        for key in ('s_quality','s_align','s_align_global','s_align_patch','align_gate'):
            torch.testing.assert_close(out[0][key],out[1][key],atol=0,rtol=0)
        self.assertTrue(torch.equal(out[1]['alignment_diagnostics']['match_residual_logit'],torch.zeros(3)))
        groups={id(p):g for g in build_optimizer(cc,b).param_groups for p in g['params']}
        for p in b.align_match_residual.parameters():self.assertEqual(groups[id(p)]['name'],'align');self.assertEqual(groups[id(p)]['lr'],1e-4)
        self.assertEqual(groups[id(b.backbone.fusion.semantic_proj.weight)]['lr'],1e-5)
        self.assertEqual(groups[id(b.shared_image_projector.net[0].weight)]['lr'],1e-4)
        before=out[1]['s_quality'].detach().clone()
        with torch.no_grad():b.align_match_residual.net[-1].bias.fill_(1.)
        changed=b.forward_single(x,texts)
        torch.testing.assert_close(before,changed['s_quality'],atol=0,rtol=0)
        self.assertFalse(torch.equal(out[1]['s_align_patch'],changed['s_align_patch']))

    def test_pretraining_representation_transfer_preserves_new_zero_head_and_all_old_keys(self):
        c=tiny('stats');model=small_model(c);source=_extract_representation_state(model.state_dict())
        # This helper may accept unwrapped state; explicitly provide every
        # representation key with the historical iqa. prefix.
        source={'iqa.'+k:v.clone() for k,v in model.state_dict().items() if not k.startswith('align_match_residual.')}
        before={k:v.clone() for k,v in model.align_match_residual.state_dict().items()}
        with patch('torch.load',return_value={'model':source}),contextlib.redirect_stdout(io.StringIO()):
            load_pretrained_backbone(model,'synthetic',load_scope='representation')
        for k,v in before.items():torch.testing.assert_close(v,model.align_match_residual.state_dict()[k],atol=0,rtol=0)
        self.assertTrue(training.residual_initialization(model))


class TrainingPairTests(unittest.TestCase):
    def test_candidates_validation_cases_and_unreviewed_labels_cannot_train(self):
        with tempfile.TemporaryDirectory() as tmp:
            c,loaders,doc,path,_=pair_fixture(Path(tmp),reviewed=False)
            with self.assertRaisesRegex(ValueError,'No reviewed'):training.ReviewedTrainPairs(c,loaders)
            doc.update(version='semantic_pairs_v1',split='val');path.write_text(json.dumps(doc))
            with self.assertRaisesRegex(ValueError,'TRAIN'):training.read_pairs(path)

    def test_actual_membership_prompt_image_hash_and_split_are_enforced(self):
        with tempfile.TemporaryDirectory() as tmp:
            c,loaders,doc,path,_=pair_fixture(Path(tmp));training.ReviewedTrainPairs(c,loaders)
            for change in ('val','hash','prompt','split','review'):
                bad=copy.deepcopy(doc)
                if change=='val':bad['cases'][0]['row_index']=4
                if change=='hash':bad['cases'][0]['image_sha256']='bad'
                if change=='prompt':bad['cases'][0].update(original_prompt='c',edited_prompt='b',focus_original='c')
                if change=='split':bad['split_indices_sha256']='bad'
                if change=='review':bad['cases'][0]['review_note']=''
                path.write_text(json.dumps(bad));c['train']['semantic_pair_rank']['pairs_sha256']=file_digest(path)
                with self.subTest(change=change),self.assertRaises(ValueError):training.ReviewedTrainPairs(c,loaders)

    def test_deterministic_rotation_and_file_mutation_are_detected(self):
        with tempfile.TemporaryDirectory() as tmp:
            c,loaders,doc,path,_=pair_fixture(Path(tmp))
            doc['cases'].append(dict(doc['cases'][0],case_id='0_other',edited_prompt='c',focus_edited='c'))
            path.write_text(json.dumps(doc));c['train']['semantic_pair_rank']['pairs_sha256']=file_digest(path)
            bank=training.ReviewedTrainPairs(c,loaders);batch={'path':[doc['cases'][0]['image_path']],'prompt':['a']}
            state=torch.random.get_rng_state();self.assertEqual(bank.select(batch,1)[0][1]['case_id'],'0_entity')
            self.assertEqual(bank.select(batch,2)[0][1]['case_id'],'0_other')
            torch.testing.assert_close(state,torch.random.get_rng_state(),atol=0,rtol=0)
            path.write_text(path.read_text()+' ')
            with self.assertRaisesRegex(ValueError,'changed'):bank.assert_unchanged()

    def test_rank_adds_only_its_weighted_loss_reuses_visual_forward_and_preserves_bn_rng(self):
        with tempfile.TemporaryDirectory() as tmp:
            c,loaders,doc,path,_=pair_fixture(Path(tmp));base=copy.deepcopy(c);base['train'].pop('semantic_pair_rank')
            torch.manual_seed(42);a=small_model(base).train();torch.manual_seed(42);b=small_model(c).train()
            b._semantic_pair_bank=training.ReviewedTrainPairs(c,loaders)
            batch=basic_batch(['a']*4);batch['image']=torch.rand(4,3,16,16)
            paths=image_identity_order(loaders[0].dataset.dataset);batch['path']=paths[:4]
            rng=torch.random.get_rng_state();oa,la=compute_losses(a,batch,'cpu',base,epoch=1);after=torch.random.get_rng_state()
            torch.random.set_rng_state(rng)
            with patch.object(b.backbone.global_encoder,'forward',wraps=b.backbone.global_encoder.forward) as forward:
                ob,lb=compute_losses(b,batch,'cpu',c,epoch=1)
                self.assertEqual(forward.call_count,1)
            torch.testing.assert_close(after,torch.random.get_rng_state(),atol=0,rtol=0)
            for key in ('s_quality','s_align','s_align_patch'):torch.testing.assert_close(oa[key],ob[key],atol=0,rtol=0)
            torch.testing.assert_close(la['loss_quality_task'],lb['loss_quality_task'],atol=0,rtol=0)
            torch.testing.assert_close(lb['loss']-la['loss'],lb['weighted_semantic_pair_rank'],atol=1e-7,rtol=1e-4)
            self.assertAlmostEqual(lb['semantic_pair_coverage'].item(),.25)
            self.assertTrue(b.training)
            for (name,x),(_,y) in zip(a.named_buffers(),b.named_buffers()):torch.testing.assert_close(x,y,atol=0,rtol=0)
            rank,n=training.pair_ranking_loss(b,ob,batch,c,1)
            self.assertEqual(n,1);rank.backward()
            self.assertIsNotNone(b.align_patch_head[0].weight.grad)
            self.assertIsNotNone(b.backbone.global_encoder.backbone.conv1.weight.grad)
            self.assertIsNotNone(b.backbone.text_encoder.context_vectors.grad)
            self.assertTrue(all(p.grad is None for p in b.global_quality_head.parameters()))

    def test_extra_eval_flags_restore_even_on_failure_and_invalid_augmentations_refused(self):
        model=nn.Sequential(nn.BatchNorm1d(2),nn.Dropout(.5));model.train();model[0].eval()
        modes=[m.training for m in model.modules()]
        with self.assertRaises(RuntimeError):
            with training.deterministic_alignment(model):
                self.assertTrue(all(not m.training for m in model.modules()));raise RuntimeError('fixture')
        self.assertEqual([m.training for m in model.modules()],modes)
        with tempfile.TemporaryDirectory() as tmp:
            c,_,_,_,_=pair_fixture(Path(tmp));c['dataset']['quality_safe_flip_prob']=.5
            with self.assertRaisesRegex(ValueError,'whole images'):training.validate_configuration(c)
            c['dataset']['quality_safe_flip_prob']=0;c['model']['align_match_residual']={'version':'match_statistics_residual_v1'}
            with self.assertRaisesRegex(ValueError,'independent'):training.validate_configuration(c)


class ProtocolTests(unittest.TestCase):
    def test_four_configs_have_only_the_declared_arm_change_and_original_lrs_budget(self):
        names=[]
        for ds in study.DATASETS:
            parent=study.parent.make_runner().config('tau010',ds)
            for variant in study.VARIANTS:
                c=study.config(variant,ds);names.append(c['run_id'])
                expected=copy.deepcopy(parent)
                for key in ('run_id','output_dir','results_csv'):expected[key]=c[key]
                expected['train']['export_semantic_snapshots']='semantic_selected_v1'
                if variant=='stats':expected['model']['align_match_residual']=c['model']['align_match_residual']
                else:expected['train']['semantic_pair_rank']=c['train']['semantic_pair_rank']
                self.assertEqual(c,expected);self.assertEqual(c['train']['epochs'],60)
                self.assertEqual(c['train']['layerwise_lr']['shared_projection_mult'],1.)
                self.assertEqual(c['train']['lr']*c['train']['layerwise_lr']['fusion_mult'],1e-5)
        self.assertEqual(len(set(names)),4)

    def test_dry_run_is_plan_only_and_no_gpu_or_weights_needed(self):
        with patch.object(study.protocol,'source',side_effect=AssertionError('no weights')),patch('subprocess.Popen',side_effect=AssertionError('no trainer')),contextlib.redirect_stdout(io.StringIO()):
            study.run(study.VARIANTS,study.DATASETS,study.DEFAULT_PAIRS,study.DEFAULT_MODELS,dry_run=True)

    def test_missing_rank_review_or_partial_output_stops_queue_before_any_launch(self):
        with tempfile.TemporaryDirectory() as tmp,patch.object(study,'ROOT',Path(tmp)):
            c,loaders,doc,path,split=pair_fixture(Path(tmp));ctl={'metadata':{'data_split':{'dataset_ids_sha256':split['dataset_ids_sha256'],'split_indices_sha256':digest(split['indices'])}}}
            with patch.object(study.protocol,'source',return_value={}),patch.object(study,'control',return_value=ctl),patch.object(study,'loaders_and_split',return_value=(loaders,split)),patch('subprocess.Popen',side_effect=AssertionError('no trainer')):
                with self.assertRaisesRegex(ValueError,'sealed pairs'):study.run(study.VARIANTS,('agiqa3k',),Path(tmp)/'missing',None)
                d,_=study.paths('stats','agiqa3k');d.mkdir(parents=True);(d/'sentinel').write_text('keep')
                with self.assertRaises(FileExistsError):study.run(('stats',),('agiqa3k',),Path(tmp)/'missing',None)
                with self.assertRaisesRegex(RuntimeError,'interrupted'):study.run(('stats',),('agiqa3k',),Path(tmp)/'missing',None,continue_completed=True)
                self.assertEqual((d/'sentinel').read_text(),'keep')

    def test_candidate_prepare_and_seal_never_auto_label_or_use_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);c,loaders,_,_,split=pair_fixture(root,prompt='a red dog',reviewed=False)
            pairs=root/'prepared'
            with patch.object(study,'loaders_and_split',return_value=(loaders,split)):
                study.prepare('agiqa3k',pairs,128)
                doc=json.loads((pairs/'agiqa3k/pairs.json').read_text())
                self.assertTrue(doc['cases']);self.assertTrue(all(x['row_index'] in split['indices']['train'] and x['review_status']=='candidate' for x in doc['cases']))
                with self.assertRaisesRegex(ValueError,'No reviewed'):study.seal('agiqa3k',pairs)
                doc['cases'][0].update(review_status='confirmed_original_better',reviewer='synthetic',review_note='fixture only')
                doc['review_provenance']={'method':'synthetic','human_review_completed':False}
                (pairs/'agiqa3k/pairs.json').write_text(json.dumps(doc));study.seal('agiqa3k',pairs)
                rank=study.config('rank','agiqa3k',pairs);training.validate_configuration(rank)
                training.ReviewedTrainPairs(rank,loaders)
                with self.assertRaises(FileExistsError):study.seal('agiqa3k',pairs)


if __name__=='__main__':unittest.main()
