"""Small synthetic worker traces. Run with python3 tools/worker_trace_test.py."""
import csv
import io
import unittest

from worker_trace import MS, analyze, critical_path, instruction_counts, reference_waits


class WorkerTraceTest(unittest.TestCase):
    def test_reference_edges_and_joins(self):
        # The second picture can start at publication unless it also needs saved CDFs.
        units = {(p, s): {(0, 0): 0, (-2, -1): 0} for p in (0, 1) for s in range(7, 21)}
        for p in (0, 1):
            # Two rows of three superblocks take five steps with the two-column lag.
            units[p, 9].update({(r, c): MS for r in range(2) for c in range(3)})
            # The second horizontal pass must also wait for the first vertical pass.
            units[p, 11].update({(0, 0): 3*MS, (0, 1): MS, (1, 0): MS, (1, 1): 2*MS})
            # The tile and digest overlap, then finish joins them.
            units[p, 20].update({(0, 0): 4*MS, (1, 0): 2*MS, (-2, -1): MS})
        deps = {0: set(), 1: {(0, 19)}}
        result = critical_path(units, {0: 0, 1: 1}, deps)
        self.assertEqual(result['chain'], [0, 1])
        self.assertEqual(result['picture_ms'][0]['encdec'], 5)
        self.assertEqual(result['picture_ms'][0]['db'], 5)
        self.assertEqual(result['span_ms'], 25)
        deps[1].add((0, 20))
        self.assertEqual(critical_path(units, {0: 0, 1: 1}, deps)['span_ms'], 30)

    def test_overlapping_publications(self):
        delays = reference_waits({3: MS}, {3: 10*MS}, {3: {(1, 19), (1, 20), (2, 19)}},
                                 {(1, 19): (0, 4*MS), (1, 20): (0, 11*MS), (2, 19): (0, 7*MS)})
        self.assertEqual(delays[3], {'reconstruction': 6, 'cdf': 3, 'dispatch_or_pool': 0})

    def test_instructions(self):
        records = [(10, 0, 'admit', 0, 0, 0, -1), (12, 0, 'begin', 0, 9, 0, 0),
                   (14, 0, 'end', -1, -1, -1, -1), (16, 0, 'admit', 1, 1, 0, -1),
                   (17, 0, 'ref', 1, 0, -1, -1), (18, 0, 'begin', 1, 9, 0, 0),
                   (19, 0, 'end', -1, -1, -1, -1)]
        samples = ['1/2 0.000000009: 1', '1/2 0.000000012: 2', '1/1 0.000000013: 3',
                   '1/2 0.000000014: 4', '1/2 0.000000018: 5']
        self.assertEqual(instruction_counts(records, samples),
                         dict(picture={0: 2, 1: 5}, layer={'key': 2, '0': 5}, unattributed=8))
        with self.assertRaises(ValueError):
            instruction_counts(records + [(20, 1, 'wait', -1, -1, -1, -1)], samples)

    def test_wait_accounting(self):
        records = []

        def event(t, worker, kind, picture=-1, stage=-1, row=-1, col=-1):
            records.append((t*MS, worker, kind, picture, stage, row, col))

        event(0, -1, 'input', 0)
        event(0, 1, 'lock')
        event(1, 1, 'wait')
        event(0, 0, 'admit', 0, 0)
        event(0, 0, 'start', 0)
        event(1, 0, 'blocked', 1)
        event(3, 0, 'pool', 1)
        event(4, 0, 'start', 1)
        for stage in range(7, 21):
            t = stage - 7
            event(t, 0, 'begin', 0, stage, 0, 0)
            event(t+1, 0, 'end')
            event(t+1, 0, 'begin', 0, stage, -2)
            event(t+1, 0, 'end')
        output = io.StringIO()
        result = analyze(records, csv.writer(output))
        self.assertEqual(result['runnable'], 1)
        self.assertEqual(sum(result['idle_ms'].values()), 14)
        self.assertEqual(result['idle_ms']['queue lock'], 1)
        self.assertEqual(result['idle_ms']['wavefront+references'], 1)
        self.assertEqual(result['idle_ms']['pool'], 1)
        self.assertEqual(result['filter_chain_ms'][0], 10)
        wave = list(csv.DictReader(io.StringIO(output.getvalue())))[2]
        self.assertEqual(wave['worker_0'], 'encdec(0,0,0)')
        self.assertEqual(wave['worker_1'], 'wait')


if __name__ == '__main__':
    unittest.main()
