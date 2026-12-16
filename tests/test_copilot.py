import tempfile
import unittest
from pathlib import Path
from copilot import run, retrieve, portfolio, Store, CORPUS, plan

class CopilotTests(unittest.TestCase):
    def test_retrieval(self):
        self.assertEqual(retrieve("human oversight high-risk AI")[0]["id"],"AI-14")
    def test_citation_integrity(self):
        r=run("DORA ICT governance")
        self.assertTrue(r["claims"])
        for claim in r["claims"]:
            e=next(e for e in CORPUS if e["id"]==claim["citation"])
            self.assertEqual(claim["quote"],e["quote"])
            self.assertEqual(claim["text"],e["summary"])
    def test_abstention(self):
        self.assertEqual(run("What is the population of Neptune?")["answer_status"],"insufficient_evidence")
    def test_portfolio_math(self):
        p=portfolio(hours=1,base_price=80,stress_price=160,wind_factor=.5,solar_factor=.5)
        self.assertAlmostEqual(p["delta_eur"],0)
        self.assertAlmostEqual(p["baseline_eur"],2200.)
    def test_invalid_input(self):
        with self.assertRaises(ValueError): portfolio(wind_factor=1.1)
        with self.assertRaises(ValueError): portfolio(hours=float("nan"))
    def test_model_invalid_citation(self):
        def fake(model,prompt):
            return {"tools":["evidence"]} if prompt.startswith("Return") else {"ids":["invented"]}
        r=run("human oversight",model="mock",model_fn=fake)
        self.assertEqual(r["generation"],"llm_fallback_extractive")
        self.assertTrue(r["claims"])
    def test_market_opt_in(self):
        self.assertNotIn("market",plan("price spike",False)[0])
        self.assertIn("market",plan("price spike",True)[0])
    def test_live_failure(self):
        def fail(*args): raise OSError("offline")
        r=run("electricity price",live=True,market_fn=fail)
        self.assertIsNone(r["market"])
        self.assertTrue(any(t["tool"]=="market" and t["status"]=="unavailable" for t in r["trace"]))
    def test_approval(self):
        with tempfile.TemporaryDirectory() as d:
            s=Store(Path(d)/"test.db"); r=run("human oversight"); s.save(r)
            with self.assertRaises(ValueError): s.export(r["id"])
            s.review(r["id"],"approved_for_research","test reviewer","Reviewed evidence")
            self.assertEqual(s.export(r["id"])["review"]["decision"],"approved_for_research")
            with self.assertRaises(ValueError): s.review(r["id"],"rejected","x","y")
    def test_abstention_cannot_approve(self):
        with tempfile.TemporaryDirectory() as d:
            s=Store(Path(d)/"test.db"); r=run("Neptune population"); s.save(r)
            with self.assertRaises(ValueError): s.review(r["id"],"approved_for_research","test","review")
if __name__=="__main__": unittest.main()
