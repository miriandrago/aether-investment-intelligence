import unittest
from aether import *

class AgentTests(unittest.TestCase):
    def test_detection_and_no_lookahead(self):
        day = 86400000
        values = {i*day: 50. for i in range(21)}
        values[20*day] = 200.
        self.assertEqual(detect(values, 20*day), 20*day)
        self.assertEqual(compare(values, 20*day)['baseline_median'], 50.)
        self.assertIsNone(detect(values, 21*day))

    def test_missing_and_intersection(self):
        self.assertEqual(combined({1:2,2:3},{2:4}), {2:7})
        self.assertEqual(compare({}, 1)['status'], 'insufficient_data')

    def test_adaptive_order(self):
        self.assertEqual(next_tool(['wind'], {'wind':{'relative_change':-.5}}), 'forecast')
        self.assertIsNone(next_tool(list(TOOLS), {}))

    def test_smard_mock(self):
        def fake(url):
            return {'timestamps':[0, 100]} if 'index' in url else {'series':[[0,0],[50,None],[75,3],[100,9]]}
        self.assertEqual(SMARD(0,100,fake).series('price'), {0:0.,75:3.})

    def test_agent_end_to_end(self):
        day = 86400000
        event = 20*day
        class Fixture:
            sources = {'fixture':['synthetic-test-only']}
            def series(self, name):
                if name == 'load': raise ValueError('missing')
                s = {i*day: 50. for i in range(21)}
                s[event] = 200. if name == 'price' else 10.
                return s
        def offline(url): raise OSError('offline fixture')
        r = investigate(Fixture(), event, weather_fetch=offline)
        self.assertEqual(r['event_utc'], iso(event))
        self.assertEqual(r['hypotheses']['wind'], 'directionally_consistent')
        self.assertEqual(r['hypotheses']['demand'], 'insufficient_data')
        self.assertEqual(r['evidence']['exposure']['one_hour_gross_revenue_delta_eur_at_capacity_factors']['0.5'], 750.)
        self.assertEqual(len(r['trace']),len(TOOLS))
        json.dumps(r, allow_nan=False)

if __name__ == '__main__': unittest.main()
