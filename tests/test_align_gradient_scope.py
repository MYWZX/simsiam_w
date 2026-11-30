"""Synthetic gradient isolation, matched warm transfer, and no-training pipeline checks."""
import contextlib
import copy
import io
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import torch
from torch import nn
import yaml
from utils import semantic_training as training,matched_local_warmup as transfer
from scripts import run_align_gradient_scope as study,run_matched_local_warmup as warmup
from scripts import run_align_local_rank as previous
from test_align_semantic_repair import pair_fixture,small_model,basic_batch
from utils.refit_protocol import image_identity_order,file_digest
from train_cm_iqa import compute_losses


class Routing(unittest.TestCase):
    def test_cpu_autocast_main_weight_cache_cannot_leak_auxiliary_gradients(self):
        for scope in ('head','local'):
            with tempfile.TemporaryDirectory() as tmp:
                c,loaders,_,_,_=pair_fixture(Path(tmp))
                c['train']['semantic_pair_rank'].update(version=training.ROUTED_RANK_VERSION,weight=.01,gradient_scope=scope)
                model=small_model(c).train();model._semantic_pair_bank=training.ReviewedTrainPairs(c,loaders)
                batch=basic_batch(['a']*4);batch['image']=torch.rand(4,3,16,16)
                batch['path']=image_identity_order(loaders[0].dataset.dataset)[:4]
                with torch.autocast('cpu',dtype=torch.bfloat16):
                    out=model.forward_single(batch['image'],batch['prompt'])
                    raw,_=training.pair_ranking_loss(model,out,batch,c,1)
                (.01*raw).backward()
                for name,p in model.named_parameters():
                    if name.startswith(training.ROUTING_PREFIXES[scope]):self.assertIsNotNone(p.grad,name)
                    else:self.assertIsNone(p.grad,name)

    def test_real_small_model_auxiliary_targets_only_declared_modules_main_gradients_survive(self):
        for scope in ('head','local'):
            with self.subTest(scope=scope),tempfile.TemporaryDirectory() as tmp:
                c,loaders,_,_,_=pair_fixture(Path(tmp))
                c['train']['semantic_pair_rank'].update(version=training.ROUTED_RANK_VERSION,weight=.01,gradient_scope=scope)
                baseline=copy.deepcopy(c);baseline['train'].pop('semantic_pair_rank')
                torch.manual_seed(42);a=small_model(baseline).train()
                torch.manual_seed(42);b=small_model(c).train();b._semantic_pair_bank=training.ReviewedTrainPairs(c,loaders)
                batch=basic_batch(['a']*4);batch['image']=torch.rand(4,3,16,16)
                batch['path']=image_identity_order(loaders[0].dataset.dataset)[:4]
                flags={n:p.requires_grad for n,p in b.named_parameters()};modes=[m.training for m in b.modules()]
                rng=torch.random.get_rng_state();oa,la=compute_losses(a,batch,'cpu',baseline,epoch=1);after=torch.random.get_rng_state()
                torch.random.set_rng_state(rng)
                with patch.object(b.backbone.global_encoder,'forward',wraps=b.backbone.global_encoder.forward) as visual:
                    ob,lb=compute_losses(b,batch,'cpu',c,epoch=1)
                self.assertEqual(visual.call_count,1)
                torch.testing.assert_close(after,torch.random.get_rng_state(),atol=0,rtol=0)
                self.assertEqual(flags,{n:p.requires_grad for n,p in b.named_parameters()})
                self.assertEqual([m.training for m in a.modules()],[m.training for m in b.modules()])
                for k in ('s_quality','s_align','s_align_patch'):torch.testing.assert_close(oa[k],ob[k],atol=0,rtol=0)
                for (_,x),(_,y) in zip(a.named_buffers(),b.named_buffers()):torch.testing.assert_close(x,y,atol=0,rtol=0)
                raw,_=training.pair_ranking_loss(b,ob,batch,c,1)
                (.01*raw).backward(retain_graph=True)
                for name,p in b.named_parameters():
                    if name.startswith(training.ROUTING_PREFIXES[scope]):self.assertIsNotNone(p.grad,name)
                    else:self.assertIsNone(p.grad,name)
                b.zero_grad(set_to_none=True)
                la['loss'].backward();lb['loss'].backward()
                # Main MOS gradients on every non-routed parameter are preserved
                # despite temporary requires_grad flags during the extra forward.
                for (name,x),(_,y) in zip(a.named_parameters(),b.named_parameters()):
                    if name.startswith(training.ROUTING_PREFIXES[scope]):continue
                    if x.grad is None:self.assertIsNone(y.grad,name)
                    else:torch.testing.assert_close(x.grad,y.grad,atol=0,rtol=0,msg=name)
                record=training.routing_record(b,c)
                self.assertEqual(record['parameters'],[n for n,p in b.named_parameters() if p.requires_grad and n.startswith(training.ROUTING_PREFIXES[scope])])

    def test_flags_and_bn_modes_restore_on_exception_no_cached_gradient_leak(self):
        with tempfile.TemporaryDirectory() as tmp:
            c,loaders,_,_,_=pair_fixture(Path(tmp));c['train']['semantic_pair_rank'].update(version=training.ROUTED_RANK_VERSION,weight=.01,gradient_scope='head')
            m=small_model(c).train();m._semantic_pair_bank=training.ReviewedTrainPairs(c,loaders)
            flags=[p.requires_grad for p in m.parameters()];modes=[x.training for x in m.modules()]
            cached={'s_align':torch.ones(1,requires_grad=True),'f_sem':torch.ones(1,2,requires_grad=True)}
            with self.assertRaises(RuntimeError):
                with training.deterministic_alignment(m),training.auxiliary_routing(m,c,cached) as detached:
                    self.assertFalse(detached['f_sem'].requires_grad)
                    self.assertTrue(all(not x.training for x in m.modules()))
                    raise RuntimeError('synthetic failure')
            self.assertEqual(flags,[p.requires_grad for p in m.parameters()]);self.assertEqual(modes,[x.training for x in m.modules()])

    def test_invalid_scope_and_combined_warm_rank_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            c,_,_,_,_=pair_fixture(Path(tmp));c['train']['semantic_pair_rank'].update(version=training.ROUTED_RANK_VERSION,weight=.01,gradient_scope='encoder')
            with self.assertRaises(ValueError):training.validate_configuration(c)
            c['train']['semantic_pair_rank']['gradient_scope']='head';c['train']['local_warm_start']={}
            with self.assertRaises(ValueError):training.validate_configuration(c)


class WarmTransfer(unittest.TestCase):
    def test_actual_matched_tiny_fit_freezes_inherited_state_and_never_evaluates_test(self):
        import test_protected_local as fixtures
        from utils.protected_local import frozen_digest
        from scripts.train_protected_local import fit
        from train_cm_iqa import evaluate
        with tempfile.TemporaryDirectory() as tmp:
            c=fixtures.config('warmup')
            c['model']['align_evidence']=copy.deepcopy(warmup.config()['model']['align_evidence'])
            c.update(output_dir=tmp,results_csv=tmp+'/metrics.csv',run_id='synthetic-matched')
            m=fixtures.make(c);m.backbone.text_encoder.tokenizer.decode=lambda ids:'synthetic'
            m.protect('warmup');before=frozen_digest(m)
            data=fixtures.batch(['a','b','c','d']);data['image']=torch.rand(4,3,16,16)
            with contextlib.redirect_stdout(io.StringIO()),patch('scripts.train_protected_local.evaluate',wraps=evaluate) as ev:
                final=fit(m,([data],[data],None),c,{'sha256':'synthetic-source'},{},torch.device('cpu'))
            self.assertEqual(before,frozen_digest(m));self.assertEqual(final['best_test'],{})
            self.assertFalse(any(x.kwargs.get('split')=='test' for x in ev.call_args_list))
            self.assertEqual(m.align_evidence.config,c['model']['align_evidence'])

    def test_completed_warmup_payload_requires_exact_cfg_sha_and_step_budget(self):
        import test_protected_local as fixtures
        r=warmup.make_runner()
        r.text_cache=lambda cfg:dict(model='synthetic',sha256='c'*64,path='synthetic-cache')
        with patch.object(fixtures,'protocol',r):
            helper=fixtures.PipelineTests();helper.setUp();self.addCleanup(helper.doCleanups)
            files=r.local_files
            with patch.object(r,'local_files',side_effect=lambda v:tuple(n for n in files(v) if n!='matched_warmup_budget.json')):
                d,t=helper.artifact('warmup','richhf')
            (d/'matched_warmup_budget.json').write_text(json.dumps(dict(epochs=20,train_batches=1,val_batches=1,test_evaluated=False)))
            rows=[]
            import csv
            with t.open() as stream:rows=list(csv.DictReader(stream))
            for row in rows:
                if row['event']=='epoch':
                    m=json.loads(row['metrics_json']);m.update(train_processed_steps=1,train_optimizer_updates=1,train_amp_skipped_steps=0,train_train_loss=.1)
                    m['lr_align']=1e-6+(1e-4-1e-6)*(1+math.cos(math.pi*int(row['epoch'])/20))/2
                    row['metrics_json']=json.dumps(m)
            with t.open('w') as f:
                w=csv.DictWriter(f,fieldnames=['event','epoch','metrics_json']);w.writeheader();w.writerows(rows)
            helper.seal('warmup','richhf')
            r.verify('warmup','richhf')
            c=study.make_runner('warm').config('warm','agiqa3k')
            c['train']['local_warm_start'].update(checkpoint=str(d/'best_local.pth'),sha256=file_digest(d/'best_local.pth'))
            with patch.object(warmup,'make_runner',return_value=r):
                payload=transfer.source_payload(c);self.assertEqual(payload['last_epoch'],20)
                bad=copy.deepcopy(c);bad['train']['local_warm_start']['sha256']='b'*64
                with self.assertRaises(ValueError):transfer.source_payload(bad)
            budget=json.loads((d/'matched_warmup_budget.json').read_text());budget['train_batches']=2
            (d/'matched_warmup_budget.json').write_text(json.dumps(budget));helper.seal('warmup','richhf')
            with self.assertRaisesRegex(ValueError,'step/update'):r.verify('warmup','richhf')

    def model(self):
        m=nn.Module();m.align_region_word=nn.Module()
        m.align_region_word.image_projection=nn.Linear(4,3,bias=False)
        m.align_region_word.text_projection=nn.Linear(5,3,bias=False)
        m.align_patch_head=nn.Linear(3,1);m.global_quality_head=nn.Linear(3,1)
        return m
    def test_only_two_complete_projections_transfer_head_and_quality_unchanged(self):
        m=self.model();before={n:p.clone() for n,p in m.named_parameters()};c={'train':{'pretrained_load_scope':'representation','local_warm_start':{'sha256':'fixture'}}}
        payload={'model':{'align_region_word.image_projection.weight':torch.ones(3,4),
            'align_region_word.text_projection.weight':torch.full((3,5),2.),'align_patch_head.weight':torch.full((1,3),99.)}}
        with patch.object(transfer,'source_payload',return_value=payload):
            record=transfer.apply_projection_start(m,c);transfer.verify_transfer_record(c,record)
        torch.testing.assert_close(m.align_region_word.image_projection.weight,torch.ones(3,4))
        for n,p in m.named_parameters():
            if not n.startswith('align_region_word.'):torch.testing.assert_close(p,before[n],atol=0,rtol=0)
        self.assertIn('align_patch_head.weight',record['explicitly_not_transferred'])
        bad=copy.deepcopy(payload);bad['model'].pop('align_region_word.text_projection.weight')
        saved={n:p.clone() for n,p in m.named_parameters()}
        with patch.object(transfer,'source_payload',return_value=bad):
            with self.assertRaises(ValueError):transfer.apply_projection_start(m,c)
        for n,p in m.named_parameters():torch.testing.assert_close(p,saved[n],atol=0,rtol=0)
        full=copy.deepcopy(c);full['train']['pretrained_load_scope']='full'
        with patch.object(transfer,'source_payload',side_effect=AssertionError('full loads must not import warm weights')):
            with self.assertRaisesRegex(ValueError,'full selected-model'):transfer.apply_projection_start(m,full)

    def test_matched_warmup_exact_route_budget_and_no_old_warm_overwrite(self):
        from scripts import run_protected_local as old
        c=warmup.config();prior=old.config('warmup','richhf')
        self.assertEqual(c['train']['epochs'],20);self.assertEqual(c['train']['protected_local_variant'],'warmup')
        self.assertEqual(c['dataset'],prior['dataset']);self.assertEqual(c['loader'],prior['loader'])
        self.assertNotEqual(c['output_dir'],prior['output_dir'])
        self.assertEqual(c['model']['align_evidence']['temperature']['initial'],.1)
        self.assertEqual(c['model']['align_evidence']['coverage'],dict(mode='mean',temperature=.1,lexical_mask=True))
        self.assertNotIn('align_evidence',prior['model'])
        r=warmup.make_runner();self.assertEqual(r.TRAINER_SCRIPT,'scripts/train_matched_local_warmup.py')

    def test_warm_config_missing_source_and_wrong_route_refused(self):
        r=study.make_runner('warm');c=r.config('warm','agiqa3k')
        with self.assertRaises(ValueError):training.validate_configuration(c)
        c['train']['local_warm_start']['sha256']='a'*64
        training.validate_configuration(c)
        c['model']['align_evidence']['temperature']['initial']=1.
        with self.assertRaises(ValueError):training.validate_configuration(c)


class Protocol(unittest.TestCase):
    def test_complete_routed_artifact_verification_and_tamper_rejection(self):
        from test_align_local_rank import Completed
        helper=Completed();helper.setUp();self.addCleanup(helper.doCleanups)
        old,old_table,_,_=helper.artifact('agiqa3k')
        for arm in ('head','local'):
            r=study.make_runner(arm,helper.pairs);r.ROOT=helper.root
            c=r.config('rank','agiqa3k',helper.pairs);d,t=r.paths('rank','agiqa3k')
            shutil.copytree(old,d)
            for name in ('launch_config.yaml','config_snapshot.yaml'):(d/name).write_text(yaml.safe_dump(c))
            m=json.loads((d/'run_metadata.json').read_text())
            prefixes=training.ROUTING_PREFIXES[arm]
            normal=['align_patch_head.0.weight','align_region_word.image_projection.weight','align_region_word.text_projection.weight','backbone.global_encoder.weight']
            m['semantic_training_pairs'].update(version=training.ROUTED_RANK_VERSION,gradient_routing=dict(
                version=training.ROUTED_RANK_VERSION,scope=arm,prefixes=list(prefixes),
                parameters=[n for n in normal if n.startswith(prefixes)],normal_trainable_parameters=normal,
                cached_visual_detached=True,main_mos_routing='unchanged',auxiliary_autocast_weight_cache=False))
            (d/'run_metadata.json').write_text(json.dumps(m))
            launch=json.loads((d/'launch_manifest.json').read_text());launch.update(version=r.VERSION,config_sha256=file_digest(d/'launch_config.yaml'))
            (d/'launch_manifest.json').write_text(json.dumps(launch))
            ref=json.loads((d/'control_reference.json').read_text());ref.update(run_id=old.name,table=str(old_table),
                checkpoint_sha256=file_digest(old/'semantic_quality.pth'),csv_sha256=file_digest(old_table),checkpoint=str(old/'semantic_quality.pth'))
            (d/'control_reference.json').write_text(json.dumps(ref))
            t.write_bytes(old_table.read_bytes())
            for policy in ('quality','joint'):
                p=d/f'semantic_{policy}.json';manifest=json.loads(p.read_text());manifest['run_id']=c['run_id'];p.write_text(json.dumps(manifest))
            helper.fixture.seal_result(d,t);r.verify('rank','agiqa3k',helper.pairs)
            m['semantic_training_pairs']['gradient_routing']['parameters'].append('backbone.global_encoder.weight')
            (d/'run_metadata.json').write_text(json.dumps(m));helper.fixture.seal_result(d,t)
            with self.assertRaisesRegex(ValueError,'routing proof'):r.verify('rank','agiqa3k',helper.pairs)

    def test_aggregate_pack_contains_seven_csvs_and_no_weights_and_preverifies(self):
        import tarfile
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'docs').mkdir();(root/'outputs').mkdir()
            for name in ('align_gradient_scope.md','current_tuning_reference.json'):
                shutil.copy(study.ROOT/'docs'/name,root/'docs'/name)
            def artifacts(name):
                d=root/'outputs'/name;d.mkdir();t=d.with_suffix('.csv');t.write_text('synthetic')
                (d/'run_metadata.json').write_text('{}');(d/'weights.pth').write_bytes(b'omit')
                return d,t
            controls={ds:artifacts(ds+'_control') for ds in ('agiqa3k','aigciqa2023')}
            factories={}
            for arm in study.ARMS:
                items={ds:artifacts(arm+'_'+ds) for ds in controls}
                def control(ds,models=None):
                    d,t=controls[ds]
                    return dict(table=str(t),spec={'run_dir':str(d),'run_id':d.name},sha256='fixture')
                factories[arm]=SimpleNamespace(internal='warm' if arm=='warm' else 'rank',
                    verify=lambda v,ds,p,items=items:items[ds],control=control,file_digest=file_digest)
            wd,wt=artifacts('warmup')
            w=SimpleNamespace(verify=lambda *a:None,paths=lambda *a:(wd,wt))
            out=root/'results.tar.gz'
            with patch.object(study,'ROOT',root),patch.object(study,'make_runner',side_effect=lambda arm,*args:factories[arm]), \
                    patch.object(warmup,'make_runner',return_value=w),contextlib.redirect_stdout(io.StringIO()):
                study.pack(tuple(controls),Path('unused'),None,out)
            with tarfile.open(out) as tar:
                names=tar.getnames();self.assertEqual(sum(x.endswith('.csv') for x in names),9) # seven new + two controls
                self.assertFalse(any(x.endswith(('.pth','.bin','.pt')) for x in names))
                proof=json.loads(tar.extractfile('gradient_scope_protocol.json').read())
                self.assertEqual(proof['additional_richhf_warmup_epochs'],20)
                self.assertEqual(proof['downstream_epochs_each'],60)
            direct_out=root/'direct.tar.gz'
            with patch.object(study,'ROOT',root),patch.object(study,'make_runner',side_effect=lambda arm,*args:factories[arm]), \
                    patch.object(warmup,'make_runner',side_effect=AssertionError('fair direct pack must not require warmup')),contextlib.redirect_stdout(io.StringIO()):
                study.pack(tuple(controls),Path('unused'),None,direct_out,arms=('head','local'))
            with tarfile.open(direct_out) as tar:
                proof=json.loads(tar.extractfile('gradient_scope_protocol.json').read())
                self.assertEqual(proof['additional_richhf_warmup_epochs'],0)
                self.assertEqual(proof['arms'],['head','local'])
                self.assertEqual(sum(x.endswith('.csv') for x in tar.getnames()),6)
            factories['head'].verify=lambda *a:(_ for _ in ()).throw(ValueError('incomplete'))
            with patch.object(study,'ROOT',root),patch.object(study,'make_runner',side_effect=lambda arm,*args:factories[arm]):
                with self.assertRaises(ValueError):study.pack(tuple(controls),Path('unused'),None,root/'bad.tar.gz')
            self.assertFalse((root/'bad.tar.gz').exists())

    def test_seven_stages_two_independent_queues_and_old_configs_unchanged(self):
        self.assertEqual(len(study.stages('all',('agiqa3k','aigciqa2023'))),7)
        direct=study.stages('direct',('agiqa3k','aigciqa2023'));warm=study.stages('warm-chain',('agiqa3k','aigciqa2023'))
        self.assertEqual(len(direct),4);self.assertEqual(len(warm),3);self.assertFalse(set(direct)&set(warm))
        for arm in ('head','local'):
            r=study.make_runner(arm)
            for ds in r.DATASETS:
                c=r.config('rank',ds);old=previous.make_runner().config('rank',ds)
                for k in ('run_id','output_dir','results_csv'):c[k]=old[k]
                c['train']['semantic_pair_rank'].pop('gradient_scope');c['train']['semantic_pair_rank']['version']=training.LOCAL_RANK_VERSION
                self.assertEqual(c,old)
        self.assertEqual(previous.VERSION,'projection_only_v1_v2_align_local_rank_v1')

    def test_dry_run_never_reads_weights_cache_dataset_or_starts_processes(self):
        with patch.object(study,'preflight',side_effect=AssertionError('no IO preflight')), \
                patch('subprocess.Popen',side_effect=AssertionError('no trainers')),contextlib.redirect_stdout(io.StringIO()) as out:
            study.run('all',('agiqa3k','aigciqa2023'),study.DEFAULT_PAIRS,study.DEFAULT_MODELS,dry_run=True)
        data=json.loads(out.getvalue());self.assertEqual(len(data['plan']),7);self.assertFalse(data['training_started'])

    def test_warm_selected_source_failure_is_before_any_downstream_launch(self):
        r=study.make_runner('warm')
        with patch.object(transfer,'source_payload',side_effect=ValueError('warm source SHA mismatch')), \
                patch.object(r.protocol,'source',side_effect=AssertionError('must stop before launch preparation')), \
                patch('subprocess.Popen',side_effect=AssertionError('no trainer')):
            with self.assertRaisesRegex(ValueError,'warm source SHA mismatch'):
                r.run(('warm',),('agiqa3k',),study.DEFAULT_PAIRS,study.DEFAULT_MODELS)

    def test_pending_warm_preflight_does_not_forge_a_source_or_start_downstream(self):
        from types import SimpleNamespace
        from utils.refit_protocol import digest
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);indices={'train':[0],'val':[1],'test':[2]}
            split=dict(indices=indices,dataset_ids_sha256='fixture')
            ctl=dict(metadata={'data_split':{'dataset_ids_sha256':'fixture','split_indices_sha256':digest(indices)}})
            w=SimpleNamespace(paths=lambda *a:(root/'warmup',root/'warmup.csv'),verify=lambda *a:(_ for _ in ()).throw(AssertionError('not completed')))
            r=SimpleNamespace(internal='warm',control=lambda *a:ctl,
                config=lambda *a:{'train':{'local_warm_start':{'sha256':None}}},paths=lambda *a:(root/'down',root/'down.csv'),
                loaders_and_split=lambda c:(None,split),digest=digest,
                run=lambda *a,**k:(_ for _ in ()).throw(AssertionError('no downstream before warmup')))
            with patch.object(study,'warm_preflight',return_value=w),patch.object(study,'make_runner',return_value=r), \
                    contextlib.redirect_stdout(io.StringIO()) as out:
                study.preflight([('warmup','richhf'),('warm','agiqa3k')],study.DEFAULT_PAIRS,study.DEFAULT_MODELS,True)
            self.assertIn('final SHA/transfer checks deferred',out.getvalue());self.assertFalse(any(root.iterdir()))

    def test_templates_are_public_null_source_plans_and_cli_dry_pack_is_refused(self):
        for arm in study.ARMS:
            r=study.make_runner(arm)
            for ds in r.DATASETS:
                c=yaml.safe_load((study.ROOT/f'configs/align_gradient_scope/{arm}_{ds}.yaml').read_text())
                expected=r.config(r.internal,ds)
                if arm=='warm':expected['train']['local_warm_start']['sha256']=None
                else:expected['train']['semantic_pair_rank']['pairs_sha256']=None
                self.assertEqual(c,expected)
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'must-not-exist.tar.gz'
            result=subprocess.run([sys.executable,str(study.ROOT/'scripts/run_align_gradient_scope.py'),'pack','--dry-run','--output',str(p)],capture_output=True,text=True)
            self.assertNotEqual(result.returncode,0);self.assertFalse(p.exists())

    def test_preflight_failure_prevents_every_stage_launch(self):
        with patch.object(study,'preflight',side_effect=ValueError('source mismatch')), \
                patch('subprocess.Popen',side_effect=AssertionError('no trainer')):
            with self.assertRaisesRegex(ValueError,'source mismatch'):
                study.run('all',('agiqa3k','aigciqa2023'),study.DEFAULT_PAIRS,study.DEFAULT_MODELS)

    def test_launcher_preflight_offline_and_separate_queue(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'scripts').mkdir()
            shutil.copy(study.ROOT/'scripts/launch_align_gradient_scope_background.sh',root/'scripts')
            (root/'scripts/run_align_gradient_scope.sh').write_text('#!/usr/bin/env bash\n[[ "$HF_HUB_OFFLINE" == 1 ]] || exit 99\nprintf "%s\\n" "$*" >> "$TRACE"\nif [[ "$1" == preflight && "$REJECT" == 1 ]]; then exit 2; fi\n')
            env=dict(os.environ,TRACE=str(root/'trace'),REJECT='1')
            command=['bash',str(root/'scripts/launch_align_gradient_scope_background.sh'),'warm-chain']
            r=subprocess.run(command,env=env,capture_output=True,text=True)
            self.assertNotEqual(r.returncode,0);self.assertFalse((root/'run_logs').exists())
            self.assertIn('preflight --queue warm-chain --continue',(root/'trace').read_text())
            env['REJECT']='0';r=subprocess.run(command,env=env,capture_output=True,text=True)
            self.assertEqual(r.returncode,0);self.assertIn('PID=',r.stdout)
            # All stages use one foreground runner on the selected physical GPU.
            env['CUDA_VISIBLE_DEVICES']='0'
            command[-1]='all'
            r=subprocess.run(command,env=env,capture_output=True,text=True)
            self.assertEqual(r.returncode,0);self.assertIn('GPU=0',r.stdout)
            self.assertIn('preflight --queue all --continue',(root/'trace').read_text())
            self.assertEqual(len(list((root/'run_logs').glob('align_gradient_all_*/console.log'))),1)


if __name__=='__main__':unittest.main()
