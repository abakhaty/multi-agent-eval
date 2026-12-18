"""Regression checks for the held-out split, simulator, training and decoding."""

from collections import Counter
import unittest

import torch

import engine
import run
import tasks
import verify

torch.set_num_threads(1)


class ProcedureDataTests(unittest.TestCase):
    def test_balanced_history_and_control(self):
        for seed in run.SEEDS:
            fixed, varied, shuffled = (
                tasks.history(seed, kind) for kind in ('fixed', 'varied', 'shuffled')
            )
            self.assertEqual(len(fixed), 144)
            self.assertEqual([r['prompt'] for r in fixed], [r['prompt'] for r in shuffled])
            self.assertTrue(all(set(r['actions']) <= set(tasks.TRAIN) for r in fixed + varied))
            for day in range(1, 7):
                block = [i for i, r in enumerate(fixed) if r['day'] == day]
                self.assertEqual(len(block), 24)
                self.assertEqual(Counter(len(varied[i]['result']) for i in block), {3: 12, 5: 12})
                self.assertEqual(Counter(fixed[i]['result'] for i in block),
                                 Counter(shuffled[i]['result'] for i in block))
                self.assertEqual(sum(fixed[i]['result'] != shuffled[i]['result']
                                     for i in block), 12)
                ids = tasks.replay_indices(seed, day)
                self.assertTrue(set(block) <= set(ids))
                self.assertTrue(all(fixed[i]['day'] <= day for i in ids))
                self.assertEqual(len(set(ids)), 24 if day == 1 else 48)
                self.assertEqual(sum(len(fixed[i]['result']) for i in ids),
                                 sum(len(varied[i]['result']) for i in ids))
            for history in (fixed, varied):
                for i in range(0, len(history), 2):
                    a, b = history[i:i + 2]
                    self.assertEqual(a['actions'], b['actions'])
                    self.assertEqual(a['result'], a['actions'])
                    self.assertEqual(b['result'], a['actions'][::-1])

    def test_no_held_out_answers_and_independent_simulator(self):
        self.assertTrue(set(tasks.TRAIN).isdisjoint(tasks.NEW))
        for seed in run.SEEDS:
            log = tasks.history(seed, 'fixed')
            cases = tasks.tests(seed, log)
            self.assertEqual(len({q['prompt'] for q in cases}), len(cases))
            for kind in ('fixed', 'varied', 'shuffled'):
                history = tasks.history(seed, kind)
                for key in ('prompt', 'actions', 'result'):
                    self.assertTrue({q[key] for q in cases}.isdisjoint(r[key] for r in history))
            for name in tasks.SPLITS:
                group = [q for q in cases if q['split'] == name]
                self.assertEqual(len(group), 2 * tasks.N_PAIRS)
                self.assertEqual(len(set(q['actions'] for q in group)), tasks.N_PAIRS)
                self.assertEqual(len(set(q['result'] for q in group)), len(group))
                for i in range(0, len(group), 4):
                    first, opposite, swapped, swapped_opp = group[i:i + 4]
                    for x, y in ((first, opposite), (swapped, swapped_opp)):
                        self.assertEqual(x['actions'], y['actions'])
                        self.assertNotEqual(x['result'], y['result'])
                        self.assertEqual([x['goal'], y['goal']], [0, 1])
                        self.assertEqual(x['pair'], y['pair'])
                    a = first['actions']
                    self.assertEqual(swapped['actions'], a[:1] + a[1:3][::-1] + a[3:])
                for q in group:
                    self.assertEqual(q['result'], verify.expected(q['actions'], q['rule']))
                    self.assertEqual(verify.check(q['actions'], q['rule'], q['result']),
                                     len(q['actions']))
                    self.assertTrue(set(q['actions']) <= set(q['vocab']))
                    if name in ('new_ids', 'new_task_ids'):
                        self.assertEqual(q['vocab'], tasks.NEW)


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.net = engine.Experiment('weights', 57)
        # Nonzero updates also exercise adapted attention, without training on any test data.
        with torch.no_grad():
            for block in cls.net.adapt:
                block.b.normal_(0., 0.003)

    @torch.no_grad()
    def test_cached_decoding_matches_uncached_rollouts(self):
        prompts = ['Input: Q S W R\nBackward:',
                   'Train stops from origin to terminal: W Q T S\nReturn journey:']
        m = self.net
        for enabled in (False, True):
            m.enable(enabled)
            cached = m.generate(prompts, tasks.NEW, 4)
            uncached = m.rollout(prompts, tasks.NEW, 4)
            self.assertTrue(torch.equal(cached, uncached))
            for i, prompt in enumerate(prompts):
                alone = m.rollout([prompt], tasks.NEW, 4)
                self.assertTrue(torch.equal(cached[i], alone[0]))

    @torch.no_grad()
    def test_exact_prefix_logits_no_future_leakage(self):
        m = self.net
        m.enable(True)
        examples = [('Input: E B D\nBackward:', tuple('DBE')),
                    ('Patch log: H G C A F\nReplay:', tuple('HGCAF'))]
        data = m.prepare(examples, tasks.TRAIN)
        logits, labels = m.predict_batch(data, torch.arange(len(examples)))
        for i, (prompt, target) in enumerate(examples):
            for j, ch in enumerate(target):
                ids, _, cols = m.encode([prompt], tasks.TRAIN)
                ref = m.lm(ids, use_cache=False).logits[0, -1, cols]
                torch.testing.assert_close(logits[i, j], ref, atol=3e-4, rtol=1e-5)
                self.assertEqual(labels[i, j].item(), tasks.TRAIN.index(ch))
                prompt += ' ' + ch
            self.assertTrue((labels[i, len(target):] == -100).all())


if __name__ == '__main__':
    unittest.main()
