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
class BriefTests(unittest.TestCase):
    def test_requires_approval_and_integrity(self):
        import tempfile
        from pathlib import Path
        from copilot import Store, run
        from brief import approved_brief
        with tempfile.TemporaryDirectory() as d:
            store=Store(Path(d)/"test.db")
            report=run("What is human oversight for high-risk AI?")
            store.save(report)
            with self.assertRaises(ValueError): approved_brief(store.read(report["id"]))
            store.review(report["id"],"approved_for_research","Test reviewer","Reviewed evidence")
            saved=store.export(report["id"])
            self.assertIn("AI-14",approved_brief(saved))
            saved["report"]["question"]="tampered"
            with self.assertRaises(ValueError): approved_brief(saved)
    def test_schema_for_real_provider(self):
        from unittest.mock import patch
        import copilot
        provider=copilot.ask_model
        with patch("urllib.request.urlopen") as request:
            response=request.return_value.__enter__.return_value
            response.read.return_value='{"response":"{\\"status\\":\\"ok\\"}","done_reason":"stop"}'
            result=provider("fixture","probe",copilot.object_schema("status",{"type":"string","enum":["ok"]}))
            self.assertEqual(result,{"status":"ok"})
            import json
            payload=json.loads(request.call_args.args[0].data)
            self.assertEqual(payload["format"]["properties"]["status"]["enum"],["ok"])
if __name__=="__main__": unittest.main()
