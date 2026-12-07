"""Actual tiny checkpoint files, strict selection/schema validation and alias safety."""
import copy
import contextlib
import io
import json
import os
from pathlib import Path
import tempfile
import tarfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from utils.pretrain_selection_sources import SPECS, selected, validate_payload, tensor_fingerprint, aliases
from scripts import run_pretrain_selection_60 as study


def rows():
    result=[]
    for epoch in range(1,61):
        q,a=.6,(.8 if epoch==14 else .5)
        result.append(dict(event='epoch',epoch=epoch,metrics_json=json.dumps(dict(
            val_quality_proxy_SROCC=q,val_align_proxy_SROCC=a,val_joint_SROCC=(q+a)/2))))
    result.append(dict(event='final',epoch=60,metrics_json=json.dumps(dict(last_epoch=60,
        best_align_epoch=14,best_align_selection_value=.8,best_align_checkpoint='best_align_pretrain.pth',
        best_joint_epoch=14,best_joint_selection_value=.7,best_joint_checkpoint='best_joint_pretrain.pth'))))
    return result


def fixtures():
    from test_relation_modules_60 import config, make
    c=config();c['run_id']='synthetic_control'
    model=make(c)
    from train_cm_pretrain import _extract_representation_state
    state=_extract_representation_state(model.state_dict())
    anchor=dict(run_id=c['run_id'],cfg=c,model=state,checkpoint_scope='representation',epoch=9,
                selection_metric='val_component_anchor_SROCC',selection_value=.71)
    payloads={}
    for policy,(metric,_) in SPECS.items():
        payloads[policy]=dict(anchor,epoch=14,selection_metric=metric,
            selection_value=.8 if policy=='align' else .7,model={k:v.clone() for k,v in state.items()})
    return c,anchor,payloads


class SourceValidationTests(unittest.TestCase):
    def setUp(self):torch.set_num_threads(1)

    def test_actual_tensor_fingerprints_alias_different_files_and_metrics(self):
        c,anchor,p=fixtures();records={}
        for policy in SPECS:records[policy]=validate_payload(p[policy],anchor,c,rows(),policy)
        self.assertNotEqual(p['align']['selection_metric'],p['joint']['selection_metric'])
        self.assertEqual(aliases(records),dict(align='align',joint='align'))
        self.assertEqual(records['align']['tensor_sha256'],records['joint']['tensor_sha256'])

    def test_both_auxiliary_files_restore_real_downstream_representations_and_reset_heads(self):
        from test_relation_modules_60 import make
        from models.two_stage_models import load_pretrained_backbone
        c,anchor,p=fixtures();down=copy.deepcopy(c);down['train']['use_joint_iqa_pretraining']=False
        for policy in SPECS:
            target=make(down,False)
            heads={n:v.clone() for n,v in target.state_dict().items() if 'head.' in n}
            with tempfile.TemporaryDirectory() as temp:
                path=Path(temp)/SPECS[policy][1];torch.save(p[policy],path)
                with contextlib.redirect_stdout(io.StringIO()):load_pretrained_backbone(target,path,load_scope='representation')
            for name,value in p[policy]['model'].items():
                torch.testing.assert_close(value,target.state_dict()[name.removeprefix('iqa.')],atol=0,rtol=0)
            for name,value in heads.items():torch.testing.assert_close(value,target.state_dict()[name],atol=0,rtol=0)

    def test_incomplete_wrong_dtype_nonfinite_and_wrong_source_fail(self):
        c,anchor,p=fixtures();key='iqa.shared_image_projector.net.0.weight'
        for change in ('missing','extra','dtype','shape','nan','cfg','run','epoch','metric','value'):
            broken=copy.deepcopy(p['align'])
            if change=='missing':del broken['model'][key]
            elif change=='extra':broken['model']['foreign.weight']=torch.ones(1)
            elif change=='dtype':broken['model'][key]=broken['model'][key].double()
            elif change=='shape':broken['model'][key]=broken['model'][key][:1]
            elif change=='nan':broken['model'][key].fill_(float('nan'))
            elif change=='cfg':broken['cfg']['seed']=99
            elif change=='run':broken['run_id']='other_experiment'
            elif change=='epoch':broken['epoch']=60
            elif change=='metric':broken['selection_metric']='val_loss'
            else:broken['selection_value']=.1
            with self.subTest(change=change),self.assertRaises(ValueError):
                validate_payload(broken,anchor,c,rows(),'align')

    def test_logs_must_have_sixty_epochs_and_correct_joint_mean_argmax(self):
        for policy in SPECS:self.assertEqual(selected(rows(),policy)[0],14)
        for change in ('incomplete','duplicate','resume','joint','nan','summary'):
            r=rows()
            if change=='incomplete':r=r[:19]+r[-1:]
            elif change=='duplicate':r.insert(1,copy.deepcopy(r[0]))
            elif change=='resume':r.append(dict(event='resume'))
            elif change=='summary':
                final=json.loads(r[-1]['metrics_json']);final['best_align_epoch']=15;r[-1]['metrics_json']=json.dumps(final)
            else:
                m=json.loads(r[0]['metrics_json']);m['val_joint_SROCC']=float('nan') if change=='nan' else .1
                r[0]['metrics_json']=json.dumps(m)
            with self.subTest(change=change),self.assertRaises(ValueError):selected(r,'align')

    def test_same_epoch_different_tensors_is_an_error_not_deduplication(self):
        c,anchor,p=fixtures();p['joint']['model']['iqa.text_to_fused.bias'].add_(.1)
        records={k:validate_payload(v,anchor,c,rows(),k) for k,v in p.items()}
        with self.assertRaisesRegex(ValueError,'Same-epoch'):aliases(records)
        records['joint']['selected_epoch']=15
        self.assertEqual(aliases(records),dict(align='align',joint='joint'))

    def test_inventory_loads_actual_files_and_refuses_missing_or_wrong_anchor(self):
        c,anchor,p=fixtures()
        with tempfile.TemporaryDirectory() as temp:
            d=Path(temp);torch.save(anchor,d/'anchor.pth')
            for policy,(_,name) in SPECS.items():torch.save(p[policy],d/name)
            rr=rows();final=json.loads(rr[-1]['metrics_json'])
            for policy,(_,name) in SPECS.items():final['best_'+policy+'_checkpoint']=str(d/name)
            rr[-1]['metrics_json']=json.dumps(final);table=d/'source.csv';table.write_text('sealed csv fixture')
            fp=dict(checkpoint=str(d/'anchor.pth'),sha256=study.base.digest(d/'anchor.pth'),completion_sha256='sealed_complete')
            ctl=SimpleNamespace(source=lambda arm:fp,paths=lambda arm,stage:(d,table),config=lambda arm,stage:c,rows=lambda path:rr)
            with patch.object(study,'controller',return_value=ctl),patch.object(study,'PINNED_ANCHOR',fp['sha256']), \
                 patch.object(study,'PINNED_COMPLETION',fp['completion_sha256']):
                inv=study.inventory();self.assertTrue(inv['all_available']);self.assertEqual(inv['unique_source_states'],1)
                self.assertNotEqual(inv['sources']['align']['sha256'],inv['sources']['joint']['sha256'])
                self.assertEqual(study.plan(inv,study.DATASETS),[('align','agiqa3k'),('align','aigciqa2023')])
                (d/SPECS['joint'][1]).unlink();blocked=study.inventory()
                self.assertFalse(blocked['all_available']);self.assertEqual(blocked['sources']['joint']['status'],'blocked')
                with self.assertRaises(RuntimeError):study.ready(blocked)
                with patch.object(study,'PINNED_ANCHOR','wrong'):
                    self.assertFalse(study.inventory()['all_available'])


class SelectionProtocolTests(unittest.TestCase):
    def test_only_source_identity_changes_and_no_pretraining_plan_exists(self):
        for policy in SPECS:
            for ds in study.DATASETS:
                c=study.config(policy,ds);old=study.controller().config('control',ds)
                a,b=copy.deepcopy(c),copy.deepcopy(old)
                for key in ('run_id','output_dir','results_csv'):
                    self.assertNotEqual(a[key],b[key]);a.pop(key);b.pop(key)
                self.assertEqual(Path(c['train']['pretrained_checkpoint']).name,SPECS[policy][1])
                a['train'].pop('pretrained_checkpoint');b['train'].pop('pretrained_checkpoint')
                self.assertEqual(a,b);self.assertEqual(c['train']['epochs'],60)
        with self.assertRaises(ValueError):study.config('align','pretrain')

    def test_cpu_or_gpu_zero_cannot_start_training(self):
        with patch.dict(os.environ,CUDA_VISIBLE_DEVICES='0'),patch('torch.cuda.is_available',return_value=True),patch.object(study,'preflight') as preflight:
            with self.assertRaisesRegex(RuntimeError,'GPU1'):study.run({},study.DATASETS,False)
            preflight.assert_not_called()
        with patch.dict(os.environ,CUDA_VISIBLE_DEVICES='1'),patch('torch.cuda.is_available',return_value=False):
            with self.assertRaisesRegex(RuntimeError,'GPU1'):study.run({},study.DATASETS,False)

    def test_inventory_binding_refuses_changed_weights_or_aliases(self):
        with tempfile.TemporaryDirectory() as temp,patch.object(study,'ROOT',Path(temp)):
            path=Path(temp)/study.LOG_DIR/'source_inventory.json';path.parent.mkdir(parents=True)
            path.write_text(json.dumps(dict(all_available=True,aliases={'joint':'align'})))
            study.bound(dict(all_available=True,aliases={'joint':'align'}))
            with self.assertRaises(ValueError):study.bound(dict(all_available=True,aliases={'joint':'joint'}))

    def test_partial_output_is_preserved_before_any_loader_or_training(self):
        inv=dict(all_available=True,aliases=dict(align='align',joint='align'))
        with tempfile.TemporaryDirectory() as temp,patch.object(study,'ROOT',Path(temp)):
            root=Path(temp);control=root/'control';control.mkdir()
            (control/'data_split_manifest.json').write_text('{}')
            partial=root/'partial';partial.mkdir();(partial/'console.log').write_text('keep partial results')
            ctl=SimpleNamespace(paths=lambda *args:(control,root/'control.csv'))
            with patch.object(study,'controller',return_value=ctl),patch.object(study,'control_reference',return_value={}), \
                 patch.object(study,'paths',return_value=(partial,root/'partial.csv')):
                with self.assertRaises(FileExistsError):study.preflight(inv,('agiqa3k',),False)
                with patch.object(study,'verify',side_effect=FileNotFoundError('No completion manifest')):
                    with self.assertRaises(FileNotFoundError):study.preflight(inv,('agiqa3k',),True)
            self.assertEqual((partial/'console.log').read_text(),'keep partial results')

    def test_pack_labels_shared_results_and_omits_weights(self):
        inv=dict(all_available=True,aliases=dict(align='align',joint='align'),sources={
            p:dict(sha256=p+'_file_sha',tensor_sha256='same_tensors',selected_epoch=14) for p in SPECS})
        with tempfile.TemporaryDirectory() as temp,patch.object(study,'ROOT',Path(temp)):
            root=Path(temp);(root/'docs').mkdir();(root/'docs/pretrain_selection_60.md').write_text('protocol')
            outputs={};controls={}
            for ds in study.DATASETS:
                d=root/'outputs'/('align_'+ds);d.mkdir(parents=True);t=d.with_suffix('.csv');t.write_text('csv')
                (d/'large.pth').write_bytes(b'not for packing');outputs['align',ds]=d,t
            for ds in (*study.DATASETS,'pretrain'):
                d=root/'control'/ds;d.mkdir(parents=True);t=d.with_suffix('.csv');t.write_text('control csv');controls[ds]=d,t
            finals=[dict(event='final',metrics_json=json.dumps(dict(selection_policies={
                'quality':dict(best_epoch=28),'joint':dict(best_epoch=58)})))]
            ctl=SimpleNamespace(paths=lambda arm,ds:controls[ds],rows=lambda path:finals)
            dest=root/'results.tar.gz'
            with patch.object(study,'controller',return_value=ctl),patch.object(study,'verify'), \
                 patch.object(study,'recheck_weights'),patch.object(study,'control_reference',return_value={}), \
                 patch.object(study,'paths',side_effect=lambda p,ds:outputs[p,ds]), \
                 patch.object(study,'config',side_effect=lambda p,ds:dict(run_id=p+'_'+ds)):
                with contextlib.redirect_stdout(io.StringIO()):study.pack(inv,study.DATASETS,dest)
                with self.assertRaises(FileExistsError):study.pack(inv,study.DATASETS,dest)
            with tarfile.open(dest) as archive:
                self.assertFalse(any(p.endswith('.pth') for p in archive.getnames()))
                proof=json.load(archive.extractfile('pretrain_selection_protocol.json'))
                self.assertEqual(proof['unique_downstream_runs'],2)
                self.assertEqual(proof['requested_policy_rows'],4)
                self.assertEqual(proof['new_pretraining_epochs'],0)
                joint=[x for x in proof['results'] if x['requested_source_policy']=='joint']
                self.assertTrue(all(x['shared_result'] and not x['independently_trained'] for x in joint))
