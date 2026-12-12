"""Independent corruption checks against a real tiny-policy durable run."""
import copy
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest

from rollout_plane.audit_v2 import AuditError, _replay_tiny, audit, trajectory, validate_case
from rollout_plane.text_policy_v2 import make_policy
import torch
from rollout_plane.window_v2 import run


class AuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.output = Path(cls.temp.name) / 'run'
        manifest = json.loads((Path(__file__).resolve().parents[1] / 'configs/math-v2.json').read_text())
        manifest.update(updates=1, samples_per_update=2, queue_capacity=2,
                        token_caps=[1, 2], timeout_seconds=30, stragglers=[])
        manifest['taskset']['evaluation'] = manifest['taskset']['evaluation'][:1]
        manifest['evaluation_max_new_tokens'] = 2
        cls.manifest = manifest
        run(manifest, cls.output, 'sync')
        cls.original_result = (cls.output / 'result.json').read_text()

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_real_checkpoint_store_and_result_agree(self):
        report = audit(self.output, self.manifest)
        self.assertEqual(report['accepted_samples'], 2)
        self.assertEqual(report['duplicate_acceptances'], 0)
        self.assertEqual(report['version_lag'], 0)

    def test_modified_history_text_is_rejected(self):
        value = json.loads(self.original_result)
        value['history'][0]['samples'][0]['text'] += ' forged'
        try:
            (self.output / 'result.json').write_text(json.dumps(value))
            with self.assertRaisesRegex(AuditError, 'history differs'):
                audit(self.output, self.manifest)
        finally:
            (self.output / 'result.json').write_text(self.original_result)

    def test_forged_durable_text_cannot_earn_reward(self):
        with sqlite3.connect(self.output / 'rollouts.sqlite') as db:
            sid, raw = db.execute('SELECT sample_id,payload FROM samples ORDER BY seq LIMIT 1').fetchone()
            value = json.loads(raw)
            value['text'] = 'Final answer: 3'
            db.execute('UPDATE samples SET payload=? WHERE sample_id=?', (json.dumps(value), sid))
        try:
            with self.assertRaisesRegex(AuditError, 'token/text'):
                audit(self.output, self.manifest)
        finally:
            with sqlite3.connect(self.output / 'rollouts.sqlite') as db:
                db.execute('UPDATE samples SET payload=? WHERE sample_id=?', (raw, sid))

    def test_valid_scored_alternative_cannot_replace_declared_seed_sample(self):
        result = json.loads(self.original_result)
        with sqlite3.connect(self.output / 'rollouts.sqlite') as db:
            rows = db.execute('SELECT request,payload FROM samples ORDER BY seq').fetchall()
        evidence = [{'request': json.loads(request), **json.loads(payload), 'reward': 0.0}
                    for request, payload in rows]
        policy = make_policy('tiny', 17)
        changed = evidence[0]
        changed['token_ids'] = [changed['token_ids'][0] % 256 + 1]
        changed['text'] = policy.decode(changed['token_ids'])
        changed['behavior_logprobs'] = policy.score(changed['request']['prompt'], changed['token_ids']).detach().tolist()
        checkpoint = torch.load(self.output / 'checkpoint.pt', weights_only=False)
        with self.assertRaisesRegex(AuditError, 'sampled trajectory differs'):
            _replay_tiny(result, self.manifest, evidence, checkpoint)

    def test_clean_case_cannot_be_relabelled_as_worker_death(self):
        valid = audit(self.output, self.manifest)
        execution = {'arm': 'overlap', 'scenario': 'worker-death', 'invocation_exitcodes': [0]}
        with self.assertRaisesRegex(AuditError, 'case arm/scenario'):
            validate_case('worker-death', self.output, execution, valid)
        forged = dict(valid, arm='overlap', scenario='worker-death')
        with self.assertRaisesRegex(AuditError, 'worker fault marker missing'):
            validate_case('worker-death', self.output, execution, forged)

    def test_invalid_termination_and_probability_evidence_reject(self):
        base = {'token_ids': [ord('3') + 1], 'text': '3', 'stop_reason': 'length',
                'behavior_logprobs': [-1.0]}
        trajectory(base, 1, 'tiny')
        for changed in ({'stop_reason': 'eos'}, {'behavior_logprobs': [float('nan')]},
                        {'token_ids': [0, 2], 'behavior_logprobs': [-1.0, -1.0]}):
            row = copy.deepcopy(base)
            row.update(changed)
            with self.assertRaises(AuditError):
                trajectory(row, 2, 'tiny')


if __name__ == '__main__':
    unittest.main()
