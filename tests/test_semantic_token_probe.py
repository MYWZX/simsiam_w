"""CPU numerical references, unchanged forward/RNG/state and report integration."""
import copy
import csv
import json
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F

from models.region_word_alignment import RegionWordAlignment
from utils import semantic_token_probe as probe, semantic_diagnostics as diag
from scripts import alignment_semantic_diagnostics as cli
import test_alignment_evidence as fixture
from test_align_representation import config


class Tokenizer:
    def __call__(self, texts):
        patterns = {'red': [2], 'blue': [3], 'multi': [2, 3], 'absent': [4]}
        return torch.tensor([[1, *patterns[x], 99, *([0] * (5 - len(patterns[x])))] for x in texts])

    def decode(self, ids):
        return {2: 'red ', 3: 'blue ', 4: 'absent '}[ids[0]]


class CaptureTests(unittest.TestCase):
    def module(self):
        m = RegionWordAlignment(2, 2, 2).eval()
        with torch.no_grad():
            m.image_projection.weight.copy_(torch.eye(2))
            m.text_projection.weight.copy_(torch.eye(2))
        return m

    def test_actual_retrieval_cosine_matches_manual_formula_and_preserves_forward_rng_state(self):
        m = self.module();image = torch.eye(2)[None];text = torch.tensor([[[1., 0.], [0., 1.], [1., 0.]]])
        mask = torch.tensor([[True, True, False]])
        state = copy.deepcopy(m.state_dict());rng = torch.random.get_rng_state()
        with torch.inference_mode():
            before = m(image, text, mask, temperature=.5, coverage={'mode': 'mean'})
            with probe.RegionTokenCapture(m) as capture:
                after = m(image, text, mask, temperature=.5, coverage={'mode': 'mean'})
        for a, b in zip(before, after):torch.testing.assert_close(a, b, rtol=0, atol=0)
        torch.testing.assert_close(rng, torch.random.get_rng_state(), rtol=0, atol=0)
        for k,v in state.items():torch.testing.assert_close(v,m.state_dict()[k],rtol=0,atol=0)
        self.assertFalse(m._forward_hooks);self.assertFalse(m.image_projection._forward_hooks)
        ids = torch.tensor([2, 3, 99]);report = capture.report(ids, Tokenizer(), 'red')
        p = torch.tensor([2.,0.]).softmax(0)
        expected = p[0] / p.norm()
        self.assertAlmostEqual(report['focus_match'], float(expected), places=6)
        self.assertEqual(report['focus_positions'], [0]);self.assertEqual(report['focus_status'], 'ok')
        self.assertEqual(len(report['tokens']), 2);self.assertEqual(report['match_source'], 'actual_token_coverage')
        self.assertAlmostEqual(report['tokens'][0]['weighted_pair_cosine'], float(p[0]), places=6)
        self.assertEqual(report['tokens'][0]['max_region_cosine'], 1.)
        self.assertAlmostEqual(report['tokens'][0]['mean_region_cosine'], .5, places=6)
        self.assertTrue(all(x.grad is None for x in m.parameters()))

    def test_focus_subpieces_unique_missing_and_repeated_without_fallback(self):
        m=self.module();image=torch.eye(2)[None];text=torch.eye(2)[None];mask=torch.ones(1,2,dtype=torch.bool)
        with torch.inference_mode(),probe.RegionTokenCapture(m) as capture:
            m(image,text,mask)
        ids=torch.tensor([2,3])
        report=capture.report(ids,Tokenizer(),'multi')
        self.assertEqual(report['focus_positions'],[0,1])
        self.assertAlmostEqual(report['focus_match'],sum(x['retrieved_cosine'] for x in report['tokens'])/2)
        self.assertEqual(report['match_source'],'same_forward_retrieval_cosine')
        for focus,status in [('', 'missing_focus'),('absent','not_found')]:
            report=capture.report(ids,Tokenizer(),focus)
            self.assertEqual(report['focus_status'],status);self.assertIsNone(report['focus_match'])
        report=capture.report(torch.tensor([2,2]),Tokenizer(),'red')
        self.assertEqual(report['focus_status'],'ambiguous_occurrences');self.assertIsNone(report['focus_match'])
        self.assertTrue(all(not x['is_focus'] for x in report['tokens']))

    def test_baseline_and_nonexecuted_region_are_not_invented(self):
        with probe.RegionTokenCapture(None) as capture:pass
        report=capture.report(None,None,'red')
        self.assertEqual(report['status'],'not_available_baseline_whole_prompt');self.assertEqual(report['tokens'],[])
        self.assertIsNone(report['focus_match'])
        with probe.RegionTokenCapture(self.module()) as capture:pass
        with self.assertRaisesRegex(ValueError,'did not execute'):capture.report(torch.tensor([2]),Tokenizer(),'red')

    def test_hooks_removed_after_failure(self):
        m=self.module()
        with patch.object(m.text_projection,'forward',side_effect=RuntimeError('fixture')):
            with self.assertRaisesRegex(RuntimeError,'fixture'):
                with torch.inference_mode(),probe.RegionTokenCapture(m):m(torch.eye(2)[None],torch.eye(2)[None],torch.ones(1,2,dtype=torch.bool))
        for module in (m,m.image_projection,m.text_projection):self.assertFalse(module._forward_hooks)

    def test_actual_full_model_probe_outputs_are_exactly_unchanged(self):
        for region in (False,True):
            c=config()
            if region:
                c['model']['align_region_word']={'version':'clip_region_word_v1'}
                c['model']['align_evidence']={'version':'align_evidence_v1','temperature':{'mode':'fixed','initial':.1}}
            m=fixture.model(c).eval().requires_grad_(False)
            m.backbone.text_encoder.tokenizer.decode=lambda ids:str(ids[0])
            image=torch.rand(1,3,16,16);state=copy.deepcopy(m.state_dict())
            buffers={k:v.clone() for k,v in m.named_buffers()};rng=torch.random.get_rng_state()
            a=diag.infer(m,image,'a','a');b=diag.infer(m,image,'a','a',token_probe=True)
            for field in ('quality','global_score','local_score','final_score','gate_global'):
                self.assertEqual(a[field],b[field])
            torch.testing.assert_close(torch.from_numpy(a['map']),torch.from_numpy(b['map']),rtol=0,atol=0)
            torch.testing.assert_close(rng,torch.random.get_rng_state(),rtol=0,atol=0)
            for k,v in m.state_dict().items():torch.testing.assert_close(state[k],v,rtol=0,atol=0)
            for k,v in m.named_buffers():torch.testing.assert_close(buffers[k],v,rtol=0,atol=0)
            if region:self.assertEqual(b['token_probe']['focus_status'],'ok')
            else:self.assertIsNone(b['token_probe']['focus_match'])
            self.assertTrue(all(not p.requires_grad and p.grad is None for p in m.parameters()))


class ComparisonTests(unittest.TestCase):
    def test_probe_requires_declared_single_controlled_edit(self):
        case=dict(original_prompt='a red cat',edited_prompt='a blue cat',focus_original='red',focus_edited='blue')
        probe.validate_focused_edit(case)
        for bad in (dict(case,focus_original='cat',focus_edited='dog'),dict(case,edited_prompt='a blue dog'),dict(case,focus_original='')):
            with self.assertRaisesRegex(ValueError,'Token probe requires'):probe.validate_focused_edit(bad)

    def example(self, available=True):
        a=dict(global_score=.7,local_score=.5,gate_global=.6)
        b=dict(global_score=.6,local_score=.55,gate_global=.4)
        for x in (a,b):x['final_score']=x['gate_global']*x['global_score']+(1-x['gate_global'])*x['local_score']
        for x,match in [(a,.8),(b,.7)]:
            x['token_probe']=dict(focus_status='ok' if available else 'not_available',focus_match=match if available else None,
                                 prompt_match_mean=match if available else None,prompt_match_min=match if available else None,
                                 pooled_cosine=match if available else None,tokens=[])
        row=dict(model='region',model_run_id='fixture',case_id='1',category='color',review_status='confirmed_original_better',
                 reviewer='AI',review_note='fixture',focus_original='red',focus_edited='blue')
        for branch in ('global','local','final'):row['delta_'+branch]=a[branch+'_score']-b[branch+'_score']
        return row,a,b

    def test_gate_decomposition_and_descriptive_sign_transitions(self):
        row,a,b=self.example();r=probe.compare(row,a,b)
        self.assertEqual(r['focus_match_direction'],'positive');self.assertEqual(r['local_direction'],'negative')
        self.assertAlmostEqual(r['global_contribution']+r['local_contribution']+r['gate_change_contribution'],row['delta_final'])
        with self.assertRaisesRegex(ValueError,'decomposition'):probe.compare(dict(row,delta_final=99),a,b)
        self.assertEqual(probe.direction(1e-8),'tie');self.assertEqual(probe.direction(None),'unavailable')

    def test_summary_excludes_unreviewed_and_equivalent_pairs_and_unavailable_is_not_zero(self):
        row,a,b=self.example();r=probe.compare(row,a,b)
        cases=[r,dict(r,review_status='candidate',focus_match_direction='negative'),dict(r,review_status='confirmed_equivalent')]
        report=probe.summarize(cases)['region']['all']
        self.assertEqual(report['confirmed_order_N'],1);self.assertEqual(report['focus_available_N'],1)
        self.assertEqual(report['focus_ordering_accuracy'],1);self.assertEqual(report['focus_match_vs_local'],{'positive/negative':1})
        row,a,b=self.example(False);r=probe.compare(row,a,b)
        report=probe.summarize([r])['region']['all']
        self.assertEqual(report['focus_available_N'],0);self.assertIsNone(report['focus_ordering_accuracy'])
        self.assertEqual(report['focus_match_vs_local'],{})

    def test_export_csv_json_provenance_and_numeric_only_pack(self):
        row,a,b=self.example();doc={'review_provenance':{'human_review_completed':False}}
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            report=cli.export_token_probe(root,doc,[row],{('region','1'):(a,b)},'casesha')
            self.assertEqual(report['version'],probe.VERSION)
            data=json.loads((root/'token_probe.json').read_text())
            self.assertFalse(data['review_provenance']['human_review_completed'])
            self.assertEqual(data['input_cases_sha256'],'casesha')
            with (root/'focus_comparison.csv').open() as f:records=list(csv.DictReader(f))
            self.assertEqual(len(records),1);self.assertEqual(records[0]['local_direction'],'negative')
            (root/'report.json').write_text(json.dumps({'input_cases_sha256':'casesha'}))
            (root/'large.png').write_bytes(b'not included');(root/'model.pth').write_bytes(b'never included')
            archive=root.parent/(root.name+'_numeric.tar.gz')
            try:
                with patch('torch.load',side_effect=AssertionError('no weights for pack')):cli.pack(root,archive,numeric_only=True)
                with tarfile.open(archive) as t:
                    names=t.getnames();self.assertIn('focus_comparison.csv',names);self.assertIn('token_probe.json',names)
                    self.assertFalse(any(x.endswith(('.png','.html','.pth')) for x in names))
            finally:archive.unlink(missing_ok=True)


if __name__=='__main__':unittest.main()
