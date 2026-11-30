"""Synthetic CPU inference only; no real model downloads or user review data."""
import contextlib
import copy
import csv
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image
import torch
from torch import nn
from scripts import diagnose_semantic_rank_fit as cli
from utils import semantic_rank_diagnostics as metrics, semantic_snapshot as snapshot


def case(index=0):
    return dict(case_id=f'{index}_color',row_index=index,image_sha256=f'image{index}',category='color',
                original_prompt='red cat',edited_prompt='blue cat',focus_original='red',focus_edited='blue',
                review_status='confirmed_original_better',reviewer='synthetic',review_note='Synthetic fixture')


def prediction(local=.8,final=.7,global_score=.6):
    return dict(local_score=local,final_score=final,global_score=global_score,gate_global=.8,quality=.5)


def row(index=0,model='rank',split='train',a=None,b=None):
    return metrics.score_row('agiqa3k',model,'quality',split,case(index),
                             prediction() if a is None else a, prediction(.4,.5,.4) if b is None else b)


class Metrics(unittest.TestCase):
    def test_wins_ties_losses_and_denominator(self):
        rows=[row(0),row(1,a=prediction(.4,.5,.4)),row(2,a=prediction(.2,.3,.2))]
        report=next(x for x in metrics.summarize(rows) if x['category']=='all')
        self.assertEqual(report['N'],3)
        for branch in metrics.BRANCHES:
            self.assertEqual([report[branch][x] for x in ('wins','ties','losses')],[1,1,1])
            self.assertAlmostEqual(report[branch]['win_rate'],1/3)
        self.assertEqual(metrics.direction(1e-6),0)
        self.assertEqual(metrics.direction(-1e-6),0)

    def test_candidates_equivalents_test_split_and_nonfinite_are_refused(self):
        for status in ('candidate','rejected','confirmed_equivalent'):
            c=case();c['review_status']=status
            with self.assertRaises(ValueError):metrics.score_row('agiqa3k','rank','quality','val',c,prediction(),prediction())
        with self.assertRaises(ValueError):metrics.score_row('agiqa3k','rank','quality','test',case(),prediction(),prediction())
        with self.assertRaises(ValueError):row(a=prediction(float('nan')))
        a=prediction();a['quality']=.9
        with self.assertRaises(ValueError):row(a=a)

    def test_local_positive_final_negative_and_tie_distinguished(self):
        rows=[row(0,a=prediction(.8,.3)),row(1,a=prediction(.8,.5))]
        item=next(x for x in metrics.summarize(rows) if x['category']=='all')
        self.assertEqual(item['local_win_final_loss'],1)
        self.assertEqual(item['local_win_final_nonwin'],2)

    def test_image_balanced_and_pair_weighted_rates_are_distinct(self):
        rows=[row(0),row(1),row(2,a=prediction(.2,.3))]
        rows[1]['image_sha256']=rows[0]['image_sha256']
        item=next(x for x in metrics.summarize(rows) if x['category']=='all')
        self.assertAlmostEqual(item['final']['win_rate'],2/3)
        self.assertAlmostEqual(item['final']['image_balanced_win_rate'],.5)

    def test_matched_model_corrections_and_regressions(self):
        rows=[row(0,model='control',a=prediction(.2,.3)),row(0),
              row(1,model='control'),row(1,a=prediction(.2,.3))]
        changes=metrics.compare_models(rows)
        self.assertTrue(changes[0]['final_corrected']);self.assertTrue(changes[1]['final_regressed'])
        with self.assertRaises(ValueError):metrics.compare_models(rows[:-1])
        with self.assertRaises(ValueError):metrics.summarize([rows[0],rows[0]])
        changed=copy.deepcopy(rows);changed[1]['edited_prompt']='foreign'
        with self.assertRaises(ValueError):metrics.compare_models(changed)

    def test_train_val_gaps_do_not_mix_policy_or_cohort(self):
        rows=[row(0),row(1,split='val',a=prediction(.2,.3,.2))]
        gaps=metrics.fit_gaps(metrics.summarize(rows))
        self.assertEqual(len(gaps),3);self.assertTrue(all(x['train_minus_val_win_rate']==1 for x in gaps))
        with self.assertRaises(ValueError):metrics.fit_gaps(metrics.summarize(rows[:1]))


class Inputs(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory();self.addCleanup(temp.cleanup);self.root=Path(temp.name)
        self.document=dict(version='semantic_pairs_v1',dataset='agiqa3k',split='val',cohort_anchor='capture',
            dataset_ids_sha256='fixture',validation_indices=[1],cases=[case(1)])

    def seal(self,folder=None,document=None):
        folder=self.root/'old' if folder is None else folder;folder.mkdir()
        doc=self.document if document is None else document
        (folder/'input_cases.json').write_text(json.dumps(doc))
        (folder/'report.json').write_text(json.dumps(dict(version='semantic_diagnostics_v1',training_started=False,
            split='val',input_cases_sha256=cli.diag.digest(folder/'input_cases.json'))))
        return folder

    def test_exact_previous_report_required_no_auto_label_or_seal(self):
        folder=self.seal();item=cli.validation_input(folder,'agiqa3k','capture')
        self.assertEqual(len(item['cases']),1)
        (folder/'input_cases.json').write_text('{}')
        with self.assertRaisesRegex(ValueError,'fingerprint'):cli.validation_input(folder,'agiqa3k','capture')

    def test_wrong_dataset_anchor_test_and_no_directional_pairs_refused(self):
        folder=self.seal()
        with self.assertRaises(ValueError):cli.validation_input(folder,'aigciqa2023','capture')
        with self.assertRaises(ValueError):cli.validation_input(folder,'agiqa3k','different')
        for key,value in (('split','test'),('cases',[case(1)|{'review_status':'candidate'}])):
            doc=copy.deepcopy(self.document);doc[key]=value;f=self.seal(self.root/key,doc)
            with self.assertRaises(ValueError):cli.validation_input(f,'agiqa3k','capture')

    def test_auto_discovery_unique_fingerprint_and_ambiguity(self):
        self.seal();self.seal(self.root/'duplicate')
        item=cli.discover_validation(self.root,None,'agiqa3k','capture')
        self.assertEqual(len(item['cases']),1)
        doc=copy.deepcopy(self.document);doc['cases'][0]['review_note']='Changed review'
        other=self.seal(self.root/'other',doc)
        with self.assertRaisesRegex(ValueError,'found 2'):cli.discover_validation(self.root,None,'agiqa3k','capture')
        cli.discover_validation(self.root,other,'agiqa3k','capture')

    def test_train_val_disjoint_by_index_and_physical_image(self):
        cli.require_disjoint([case(0)],[case(1)])
        with self.assertRaises(ValueError):cli.require_disjoint([case(0)],[case(0)])
        v=case(1);v['image_sha256']=case(0)['image_sha256']
        with self.assertRaises(ValueError):cli.require_disjoint([case(0)],[v])

    def test_input_or_image_changes_refused(self):
        folder=self.seal();item=cli.validation_input(folder,'agiqa3k','capture')
        image=self.root/'image.png';Image.new('RGB',(8,8)).save(image)
        item['cases'][0].update(image_path=str(image),image_sha256=cli.diag.digest(image))
        cli.check_inputs({'agiqa3k':{'val':item}})
        image.write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError,'image changed'):cli.check_inputs({'agiqa3k':{'val':item}})


class Tiny(nn.Module):
    def __init__(self):
        super().__init__();self.linear=nn.Linear(2,1)
        self.register_buffer('hidden',torch.tensor([.4]),persistent=False)


class Snapshot(unittest.TestCase):
    def test_physical_selected_manifest_and_validation_policy_audit(self):
        from test_semantic_repair_artifacts import Artifacts
        fixture=Artifacts();fixture.setUp();self.addCleanup(fixture.doCleanups)
        d,_=fixture.artifact('rank','agiqa3k')
        for policy in ('quality','joint'):
            p=d/f'semantic_{policy}.json';m=json.loads(p.read_text())
            import yaml
            cfg=yaml.safe_load((d/'config_snapshot.yaml').read_text())
            m['checkpoint']=f'semantic_{policy}.pth'
            m['config_sha256']=snapshot.config_digest(cli.canonical(cfg));p.write_text(json.dumps(m))
            record=cli.selected_record(d,'agiqa3k','rank',policy)
            self.assertEqual(record['selected']['best_epoch'],40 if policy=='quality' else 30)
        p=d/'semantic_quality.json';original=p.read_bytes();m=json.loads(original);m['selection_policy']='joint'
        p.write_text(json.dumps(m))
        with self.assertRaises(ValueError):cli.selected_record(d,'agiqa3k','rank','quality')
        p.write_bytes(original);(d/'semantic_quality.pth').write_bytes(b'changed')
        with self.assertRaises(ValueError):cli.selected_record(d,'agiqa3k','rank','quality')
        (d/'semantic_quality.pth').unlink()
        with self.assertRaises(FileNotFoundError):cli.selected_record(d,'agiqa3k','rank','quality')

    def artifact(self,root,policy='quality'):
        metric='val_quality_SROCC' if policy=='quality' else 'val_quality_align_mean_SROCC'
        cfg=dict(run_id=root.name,output_dir=str(root),model={'fusion':{'mode':'projection_only_v1'}},
                 train=dict(epochs=60,selection_metric='val_quality_SROCC',selection_mode='max',
                            export_semantic_snapshots='semantic_selected_v1'))
        net=Tiny();selected=dict(best_epoch=5,selection_metric=metric,best_val={'v':.7},best_test={'t':.6})
        snapshot.save(cfg,policy,selected,60,{'sha256':cli.study.training.SOURCE_SHA},net.state_dict(),snapshot.buffers(net))
        p=root/f'semantic_{policy}.pth'
        return net,dict(checkpoint=str(p),sha256=cli.diag.digest(p),run_id=root.name,
                        policy=policy,selected=selected,cfg=cfg)

    def test_strict_quality_and_joint_full_load_no_bootstrap_or_optimizer(self):
        import train_cm_iqa
        for policy in ('quality','joint'):
            with tempfile.TemporaryDirectory() as tmp:
                net,record=self.artifact(Path(tmp),policy)
                with patch.object(train_cm_iqa,'build_iqa_model',return_value=Tiny()) as build:
                    target=cli.load_model(record,'cpu')
                self.assertEqual(build.call_args.args[0]['train']['pretrained_load_scope'],'full')
                self.assertFalse(target.training);self.assertTrue(all(not p.requires_grad for p in target.parameters()))
                for k,v in net.state_dict().items():torch.testing.assert_close(target.state_dict()[k],v,atol=0,rtol=0)
                torch.testing.assert_close(target.hidden,net.hidden,atol=0,rtol=0)

    def test_snapshot_tamper_wrong_config_policy_and_incomplete_tensors_rejected(self):
        import train_cm_iqa
        for change in ('sha','config','policy','tensors','source'):
            with self.subTest(change=change),tempfile.TemporaryDirectory() as tmp:
                _,record=self.artifact(Path(tmp));p=Path(record['checkpoint'])
                payload=torch.load(p,weights_only=True)
                if change=='sha':p.write_bytes(b'changed')
                else:
                    if change=='config':payload['cfg']['model']['foreign']=True
                    if change=='policy':payload['selection_policy']='joint'
                    if change=='tensors':payload['model'].pop('linear.bias')
                    if change=='source':payload['source']['sha256']='foreign'
                    torch.save(payload,p);record['sha256']=cli.diag.digest(p)
                with patch.object(train_cm_iqa,'build_iqa_model',return_value=Tiny()):
                    with self.assertRaises((ValueError,EOFError,IndexError)):cli.load_model(record,'cpu')


class Inference(unittest.TestCase):
    def test_frozen_inference_artifacts_plots_pack_and_preservation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);records=[];inputs={'agiqa3k':{}}
            for split,index in (('train',0),('val',1)):
                image=root/f'{split}.png';Image.new('RGB',(24,24),(index*100,0,0)).save(image)
                c=case(index)|{'image_path':str(image),'image_sha256':cli.diag.digest(image)}
                doc={'cases':[c],'review_provenance':{'method':'synthetic','human_review_completed':False}}
                path=root/f'{split}.json';path.write_text(json.dumps(doc))
                item=dict(document=doc,cases=[c],path=str(path),sha256=cli.diag.digest(path))
                if split=='val':
                    rp=root/'prior_report.json';rp.write_text('{}')
                    item.update(prior_report=str(rp),prior_report_sha256=cli.diag.digest(rp))
                inputs['agiqa3k'][split]=item
            for role in ('control','rank'):
                p=root/f'{role}.pth';p.write_bytes(b'fixture-not-loadable')
                records.append(dict(dataset='agiqa3k',role=role,policy='quality',run_id=role,checkpoint=str(p),
                    sha256=cli.diag.digest(p),cfg={'dataset':{'input_size':224}},metadata={},selected={'best_epoch':5}))
            calls=[]
            def infer(model,image,prompt):
                self.assertFalse(torch.is_grad_enabled());self.assertFalse(model.training)
                calls.append(prompt);return prediction() if prompt=='red cat' else prediction(.4,.5,.4)
            output=root/'new'
            # Matplotlib may consult fontconfig via a benign subprocess on its
            # first import. Initialize it before guarding against trainer launches.
            with patch.dict(os.environ,{'MPLCONFIGDIR':str(root/'mpl-cache')}):
                import matplotlib.pyplot
            with patch.object(cli,'load_model',side_effect=lambda r,d:Tiny().requires_grad_(False).eval()), \
                    patch.object(cli.diag,'infer',side_effect=infer), \
                    patch('subprocess.Popen',side_effect=AssertionError('no training subprocess')), \
                    contextlib.redirect_stdout(io.StringIO()):
                cli.run(records,inputs,output,'cpu')
            self.assertEqual(len(calls),8)
            self.assertTrue((output/'completion_manifest.json').is_file())
            with Image.open(output/'win_rates.png') as rendered:
                self.assertGreater(rendered.width,4000)
            with self.assertRaises(FileExistsError):cli.run(records,inputs,output,'cpu')
            with contextlib.redirect_stdout(io.StringIO()):cli.pack(output,root/'results.tar.gz')
            import tarfile
            with tarfile.open(root/'results.tar.gz') as tar:
                self.assertFalse(any(x.endswith(('.pth','.pt','.bin')) for x in tar.getnames()))
            (output/'scores.csv').write_text('tampered')
            with self.assertRaises(ValueError):cli.pack(output,root/'bad.tar.gz')
            self.assertFalse((root/'bad.tar.gz').exists())

    def test_failed_global_preflight_never_runs_model_or_creates_output(self):
        with patch.object(cli.study,'verify',side_effect=ValueError('source mismatch')), \
                patch.object(cli,'load_model',side_effect=AssertionError('no inference')):
            with self.assertRaisesRegex(ValueError,'source mismatch'):
                cli.preflight(('agiqa3k',),('quality','joint'),Path('pairs'),None,Path('logs'),{})


class Launcher(unittest.TestCase):
    def test_background_launch_requires_successful_read_only_audit_and_offline_env(self):
        import shutil,subprocess,os
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'scripts').mkdir()
            shutil.copy(cli.ROOT/'scripts/launch_semantic_rank_fit_background.sh',root/'scripts')
            wrapper=root/'scripts/run_semantic_rank_fit.sh'
            wrapper.write_text('#!/usr/bin/env bash\n[[ "$HF_HUB_OFFLINE" == 1 ]] || exit 99\nprintf "%s\\n" "$*" >> "$TRACE"\nif [[ "$1" == audit && "$REJECT" == 1 ]]; then exit 2; fi\n')
            env=dict(os.environ,TRACE=str(root/'trace'),REJECT='1')
            command=['bash',str(root/'scripts/launch_semantic_rank_fit_background.sh')]
            r=subprocess.run(command,env=env,capture_output=True,text=True)
            self.assertNotEqual(r.returncode,0);self.assertFalse((root/'run_logs').exists())
            self.assertEqual((root/'trace').read_text().strip(),'audit')
            env['REJECT']='0';r=subprocess.run(command,env=env,capture_output=True,text=True)
            self.assertEqual(r.returncode,0);self.assertIn('Inference only:',r.stdout)
            self.assertEqual(len(list((root/'run_logs').glob('*/console.log'))),1)


if __name__=='__main__':unittest.main()
