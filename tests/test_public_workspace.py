import unittest
from public_workspace import DEFAULT, research, review, sensitivity, export
from streamlit.testing.v1 import AppTest

ASSUMPTIONS={"hours":24,"base_price":80,"stress_price":120,"wind_factor":.5,"solar_factor":.8}
class PublicWorkspaceTests(unittest.TestCase):
    def test_stress_case(self):
        saved=research(DEFAULT,ASSUMPTIONS)
        r=saved["report"]
        self.assertEqual(r["orchestration"],"langgraph")
        self.assertEqual(r["portfolio"]["inputs"],ASSUMPTIONS)
        self.assertTrue(r["claims"])
        self.assertIsNone(saved["review"])
        rows=sensitivity(ASSUMPTIONS)
        self.assertEqual(len(rows),555)
        chosen=[x for x in rows if x["Selected curve"] and x["Price (EUR/MWh)"]==ASSUMPTIONS["stress_price"]]
        self.assertEqual(len(chosen),1)
        self.assertEqual(chosen[0]["Revenue difference (EUR)"],r["portfolio"]["delta_eur"])
        self.assertEqual(min(x["Price (EUR/MWh)"] for x in rows),-50)
        self.assertEqual(max(x["Price (EUR/MWh)"] for x in rows),500)
        off_grid=sensitivity({**ASSUMPTIONS,"wind_factor":.37,"stress_price":123})
        self.assertEqual(len([x for x in off_grid if x["Selected curve"] and x["Price (EUR/MWh)"]==123]),1)
    def test_review_and_rejection(self):
        saved=research(DEFAULT,ASSUMPTIONS)
        with self.assertRaises(ValueError): export(saved)
        with self.assertRaises(ValueError): review(saved,"approved_for_research",[True,False,True])
        approved=review(saved,"approved_for_research",[True,True,True])
        self.assertIn("Synthetic portfolio stress scenario",export(approved))
        with self.assertRaises(ValueError): review(approved,"rejected",[])
        rejected=review(saved,"rejected",[])
        with self.assertRaises(ValueError): export(rejected)
    def test_no_evidence_cannot_approve(self):
        saved=research("Out-of-domain challenge",ASSUMPTIONS)
        self.assertEqual(saved["report"]["answer_status"],"insufficient_evidence")
        with self.assertRaises(ValueError): review(saved,"approved_for_research",[True]*3)
    def test_public_render_and_review(self):
        app=AppTest.from_file("../demo.py",default_timeout=30).run()
        self.assertFalse(app.exception)
        self.assertTrue(any(m.label=="Baseline gross revenue" for m in app.metric))
        for check in app.checkbox: check.check()
        next(b for b in app.button if b.label=="Record review").click().run()
        self.assertFalse(app.exception)
        self.assertEqual(app.session_state["workspace"]["review"]["decision"],"approved_for_research")
        next(x for x in app.selectbox if x.label=="Research scenario").select("Out-of-domain challenge").run()
        next(b for b in app.button if b.label=="Run investigation").click().run()
        self.assertFalse(app.exception)
        self.assertIsNone(app.session_state["workspace"]["review"])
        self.assertEqual(app.session_state["workspace"]["report"]["answer_status"],"insufficient_evidence")
class HostedModelTests(unittest.TestCase):
    def test_remote_synthesis_uses_fixed_endpoint_and_validates_citations(self):
        import httpx,json
        from hosted_model import synthesize,RequestBudget,authorize
        saved=research("AI oversight and transparency",ASSUMPTIONS)
        citation=saved["report"]["claims"][0]["citation"]
        def response(req):
            self.assertEqual(str(req.url),"https://api.groq.com/openai/v1/chat/completions")
            self.assertEqual(req.headers["authorization"],"Bearer test-key")
            body=json.loads(req.content)
            self.assertNotIn("test-key",json.dumps(body))
            return httpx.Response(200,json={"choices":[{"finish_reason":"stop","message":{"content":json.dumps({"statements":[{"text":"Example supported draft","citations":[citation]}]})}}]})
        budget=RequestBudget(limit=1)
        result=synthesize(saved,"test-key","test-model",budget,httpx.MockTransport(response))
        self.assertEqual(result["report"]["generation"],"remote_groq_synthesis")
        self.assertIsNone(result["review"])
        self.assertNotEqual(result["report_hash"],saved["report_hash"])
        self.assertNotIn("test-key",json.dumps(result))
        with self.assertRaises(ValueError): synthesize(saved,"test-key","test-model",budget,httpx.MockTransport(response))
        self.assertFalse(authorize("wrong","long-demo-secret"))
        self.assertTrue(authorize("long-demo-secret","long-demo-secret"))
    def test_rejects_invented_citations(self):
        import httpx,json
        from hosted_model import synthesize,RequestBudget
        saved=research("AI oversight and transparency",ASSUMPTIONS)
        def response(req):
            return httpx.Response(200,json={"choices":[{"finish_reason":"stop","message":{"content":json.dumps({"statements":[{"text":"Bad","citations":["FAKE"]}]})}}]})
        with self.assertRaises(ValueError): synthesize(saved,"test-key","test-model",RequestBudget(),httpx.MockTransport(response))
if __name__=="__main__": unittest.main()
