import unittest
from orchestration import execute_graph
from semantic import hybrid
from copilot import run

class AdvancedTests(unittest.TestCase):
    def test_graph_routing(self):
        def action(name,report):
            report["trace"].append(name)
            return report
        r=execute_graph(["portfolio","evidence"],{"trace":[]},action)
        self.assertEqual(r["trace"],["portfolio","evidence"])
        self.assertEqual(r["orchestration"],"langgraph")
        with self.assertRaises(ValueError): execute_graph(["arbitrary"],{},action)
    def test_hybrid_rrf(self):
        corpus=[{"id":"a"},{"id":"b"},{"id":"c"}]
        r=hybrid("test",corpus,[corpus[1]],2,score_fn=lambda q,c:[.9,.8,.2])
        self.assertEqual([e["id"] for e in r],["b","a"])
        self.assertEqual(r[0]["retrieval"],"hybrid_rrf")
    def test_hybrid_low_scores_abstain(self):
        self.assertEqual(hybrid("unknown",[{"id":"a"}],[],score_fn=lambda q,c:[.1]),[])
    def test_actual_run_uses_graph(self):
        r=run("human oversight")
        self.assertEqual(r["orchestration"],"langgraph")
        self.assertEqual([x["tool"] for x in r["trace"]],["evidence"])
if __name__=="__main__": unittest.main()
