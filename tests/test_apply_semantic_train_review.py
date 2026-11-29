"""Guarded review application preserves candidate identity; no trainer exists."""
import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts import apply_semantic_train_review_v1 as review
from utils.semantic_training import SOURCE_SHA
from utils.refit_protocol import file_digest,digest


class ApplicationTests(unittest.TestCase):
    def fixture(self,root):
        src=root/'source';folder=src/'agiqa3k';(folder/'assets').mkdir(parents=True)
        asset=folder/'assets/image_0.jpg';asset.write_bytes(b'synthetic preview; not a visual label')
        doc=dict(version='semantic_training_pairs_v1',dataset='agiqa3k',split='train',source_checkpoint_sha256=SOURCE_SHA,
            dataset_ids_sha256='ids',split_indices_sha256='split',training_indices=[0],
            cases=[dict(case_id='0_color',row_index=0,image_path='/synthetic/image.png',image_sha256='image',
                original_prompt='red',edited_prompt='blue',focus_original='red',focus_edited='blue',category='color',
                review_status='candidate',reviewer='',review_note='')],
            review_provenance={'method':'unreviewed_lexical_candidates','human_review_completed':False})
        (folder/'pairs.json').write_text(json.dumps(doc))
        bundle=dict(version='semantic_train_visual_review_bundle_v1',reviewer='synthetic-model-review',review_date='2026-11-29',
            method='model_assisted_visual_review_v1',human_review_completed=False,datasets={'agiqa3k':dict(
            source_pairs_sha256=file_digest(folder/'pairs.json'),dataset_ids_sha256='ids',split_indices_sha256='split',
            previews_digest=digest({asset.name:file_digest(asset)}),decisions={'0_color':dict(review_status='confirmed_original_better',review_note='Synthetic fixture only')})})
        path=root/'bundle.json';path.write_text(json.dumps(bundle));return src,root/'reviewed',path,doc

    def test_only_review_fields_change_and_source_stays_byte_identical(self):
        with tempfile.TemporaryDirectory() as tmp:
            src,out,bundle,original=self.fixture(Path(tmp));before=(src/'agiqa3k/pairs.json').read_bytes()
            with patch('subprocess.Popen',side_effect=AssertionError('never train')):review.apply(src,out,bundle)
            after=json.loads((out/'agiqa3k/pairs.json').read_text())
            self.assertEqual((src/'agiqa3k/pairs.json').read_bytes(),before)
            for k in original:
                if k not in ('cases','review_provenance'):self.assertEqual(original[k],after[k])
            for k in original['cases'][0]:
                if k not in ('review_status','reviewer','review_note'):self.assertEqual(original['cases'][0][k],after['cases'][0][k])
            self.assertFalse(after['review_provenance']['human_review_completed'])
            self.assertFalse((out/'agiqa3k/reviewed_pairs.json').exists())
            self.assertTrue((out/'agiqa3k/review_records.csv').is_file())
            with self.assertRaises(FileExistsError):review.apply(src,out,bundle)

    def test_candidate_or_preview_change_refused_before_any_write(self):
        for target in ('pairs.json','assets/image_0.jpg'):
            with tempfile.TemporaryDirectory() as tmp:
                src,out,bundle,_=self.fixture(Path(tmp));path=src/'agiqa3k'/target
                path.write_bytes(path.read_bytes()+b'changed')
                with self.assertRaises(ValueError):review.apply(src,out,bundle)
                self.assertFalse(out.exists())

    def test_dry_run_does_not_write_or_seal(self):
        with tempfile.TemporaryDirectory() as tmp:
            src,out,bundle,_=self.fixture(Path(tmp));review.apply(src,out,bundle,dry_run=True)
            self.assertFalse(out.exists())

    def test_review_cannot_override_prompt_or_other_identity_fields(self):
        with tempfile.TemporaryDirectory() as tmp:
            src,out,bundle,_=self.fixture(Path(tmp));b=json.loads(bundle.read_text())
            b['datasets']['agiqa3k']['decisions']['0_color']['original_prompt']='forbidden'
            bundle.write_text(json.dumps(b))
            with self.assertRaisesRegex(ValueError,'decision'):review.apply(src,out,bundle)
            self.assertFalse(out.exists())

    def test_disjoint_output_roots_and_train_members_are_required(self):
        with tempfile.TemporaryDirectory() as tmp:
            src,out,bundle,_=self.fixture(Path(tmp))
            for path in (src,src/'nested',src.parent):
                with self.assertRaisesRegex(ValueError,'disjoint'):review.apply(src,path,bundle)
            doc=json.loads((src/'agiqa3k/pairs.json').read_text());doc['training_indices']=[1]
            (src/'agiqa3k/pairs.json').write_text(json.dumps(doc))
            b=json.loads(bundle.read_text());b['datasets']['agiqa3k']['source_pairs_sha256']=file_digest(src/'agiqa3k/pairs.json');bundle.write_text(json.dumps(b))
            with self.assertRaisesRegex(ValueError,'Non-TRAIN'):review.apply(src,out,bundle)
            self.assertFalse(out.exists())

    def test_review_data_default_lives_outside_versioned_code(self):
        self.assertIn('run_logs',review.BUNDLE.parts)
        self.assertFalse(review.BUNDLE.is_relative_to(review.ROOT/'reviews'))

    def test_compact_reason_only_expands_explanation_never_infers_a_label(self):
        with tempfile.TemporaryDirectory() as tmp:
            src,out,bundle,_=self.fixture(Path(tmp));b=json.loads(bundle.read_text());b['reason_catalog']=review.REASON_CATALOG
            b['datasets']['agiqa3k']['decisions']['0_color']={'review_status':'candidate','reason_id':'unclear_color'}
            bundle.write_text(json.dumps(b))
            with self.assertRaisesRegex(ValueError,'No confirmed'):review.apply(src,out,bundle)
            self.assertFalse(out.exists())
            b['datasets']['agiqa3k']['decisions']['0_color']={'review_status':'confirmed_original_better','reason_id':'color'}
            bundle.write_text(json.dumps(b));review.apply(src,out,bundle)
            case=json.loads((out/'agiqa3k/pairs.json').read_text())['cases'][0]
            self.assertEqual(case['review_status'],'confirmed_original_better')
            self.assertIn('red',case['review_note']);self.assertIn('blue',case['review_note'])


if __name__=='__main__':unittest.main()
