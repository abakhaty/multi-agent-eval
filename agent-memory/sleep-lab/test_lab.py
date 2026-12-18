"""CPU regression checks. Run from the project root after setup."""
from collections import Counter
from pathlib import Path
import re
import tempfile
import unittest

import torch

from corpus import CITIES, COLORS, file_text, probes, records, retrieve, training_rows
from model import Experiment
from run import ARMS, score


class CorpusTests(unittest.TestCase):
    def test_balanced_temporal_split_and_replay(self):
        for seed in (101, 202, 303):
            prior = {}
            for day in range(1, 8):
                state, unseen = records(seed, day)
                self.assertEqual(len(state), 4 * day)
                self.assertEqual(len(unseen), 8)
                self.assertTrue(set(state).isdisjoint(unseen))
                self.assertEqual(Counter(unseen.values()), {c: 2 for c in CITIES})
                self.assertEqual(Counter(v['city'] for v in state.values()), {c: day for c in CITIES})
                changed = {n for n in prior if prior[n]['city'] != state[n]['city']}
                self.assertEqual(len(changed), 4 if day >= 5 else 0)
                for n in changed:
                    self.assertEqual(state[n]['previous'], prior[n]['city'])
                    self.assertEqual(state[n]['updated'], day)
                rows = training_rows(state)
                self.assertEqual(len(rows), 4 * len(state))
                for prompt, answer in rows:
                    words = set(re.findall(r'[A-Za-z]+', prompt))
                    self.assertFalse(words.intersection(unseen))
                    key, = words.intersection(state)
                    self.assertEqual(answer, state[key]['city'])
                tests = probes(seed, day, state, unseen)
                self.assertTrue({p for p, _ in rows}.isdisjoint(t['prompt'] for t in tests))
                files = {k: file_text(k, v['city']) for k, v in state.items()}
                for q in tests:
                    key = q['key']
                    self.assertEqual(retrieve(q['prompt'], files), files.get(key, ''))
                    if q['kind'] in ('job', 'recall', 'remap'):
                        city, old = state[key]['city'], state[key]['previous']
                        if q['kind'] == 'remap':
                            lookup = dict(re.findall(r'(\w+) = (\w+)', q['prompt']))
                            self.assertEqual(set(lookup.values()), set(COLORS))
                            city, old = lookup[city], lookup.get(old)
                        self.assertEqual((q['answer'], q['stale']), (city, old))
                prior = state

    def test_retrieval_needs_a_unique_whole_key(self):
        files = {'Oak': 'one', 'Cedar': 'two'}
        self.assertEqual(retrieve('Oaks', files), '')
        self.assertEqual(retrieve('Oak.', files), 'one')
        with self.assertRaises(ValueError):
            retrieve('Oak and Cedar', files)


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.exp = Experiment('weights', 801)

    @torch.no_grad()
    def test_reference_logits_and_padding(self):
        m = self.exp
        m.enable(False)
        prompts = ['CI for Raven runs in', 'Repository Oak. A new lint job is scheduled in']
        self.assertEqual(m.tok.padding_side, 'right')
        for choices in (CITIES, COLORS):
            ids, lengths, cols = m.encode(prompts, choices)
            self.assertLess(lengths[0], lengths[1])
            got = m.scores(m.features(ids), lengths, cols)
            for i, prompt in enumerate(prompts):
                unpadded = ids[i:i+1, :lengths[i]]
                reference = m.lm(unpadded, use_cache=False).logits[0, -1, cols]
                torch.testing.assert_close(got[i], reference, atol=2e-4, rtol=1e-5)
                for token, word in zip(cols.tolist(), choices):
                    encoded = m.tok.encode(prompt + ' ' + word, add_special_tokens=False)
                    self.assertEqual(encoded, unpadded[0].tolist() + [token])

    def test_training_switch_and_checkpoint(self):
        m = self.exp
        state, unseen = records(17, 1)
        files = {k: file_text(k, v['city']) for k, v in state.items()}
        q = probes(17, 1, state, unseen)[:1]
        def read(arm):
            return score(m, q, files, arm)[0][0]
        before = read('base')['distribution']
        self.assertEqual(before, read('weights')['distribution'])
        self.assertTrue(all(k.endswith(('.a', '.b')) for k in m.params))
        m.fit(training_rows(state)[:4], 62)
        results = {arm: read(arm) for arm in ARMS}
        self.assertEqual(before, results['base']['distribution'])
        self.assertEqual(results['base']['evidence'], results['weights']['evidence'])
        self.assertEqual(results['files']['evidence'], results['both']['evidence'])
        self.assertTrue(results['files']['evidence'])
        self.assertFalse(results['weights']['evidence'])
        after = results['weights']['distribution']
        self.assertNotEqual(before, after)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'adapter.safetensors'
            m.save(path)
            with torch.no_grad():
                for p in m.params.values():
                    p.zero_()
            self.assertEqual(before, read('weights')['distribution'])
            m.restore(path)
            self.assertEqual(after, read('weights')['distribution'])


if __name__ == '__main__':
    unittest.main()
