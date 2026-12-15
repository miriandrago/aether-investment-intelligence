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
        self.assertEqual(len(sensitivity(ASSUMPTIONS)),35)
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
        app=AppTest.from_file("demo.py",default_timeout=30).run()
        self.assertFalse(app.exception)
        self.assertTrue(any(m.label=="Baseline gross revenue" for m in app.metric))
        for check in app.checkbox: check.check()
        next(b for b in app.button if b.label=="Record review").click().run()
        self.assertFalse(app.exception)
        self.assertEqual(app.session_state["workspace"]["review"]["decision"],"approved_for_research")
        app.selectbox[0].select("Out-of-domain challenge").run()
        next(b for b in app.button if b.label=="Run investigation").click().run()
        self.assertFalse(app.exception)
        self.assertIsNone(app.session_state["workspace"]["review"])
        self.assertEqual(app.session_state["workspace"]["report"]["answer_status"],"insufficient_evidence")
if __name__=="__main__": unittest.main()
