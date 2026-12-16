import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest
from copilot import Store, run
from ingest import parse_html
import api

class IntegrationTests(unittest.TestCase):
    def test_api_auth_and_review(self):
        with tempfile.TemporaryDirectory() as d:
            store=Store(Path(d)/"api.db")
            with patch.dict(os.environ,{"AETHER_TOKEN":"test-token"}), patch("api.Store",return_value=store):
                client=TestClient(api.app)
                self.assertEqual(client.get("/health").status_code,200)
                self.assertEqual(client.post("/reports",json={"question":"human oversight"}).status_code,401)
                headers={"X-Aether-Token":"test-token"}
                res=client.post("/reports",headers=headers,json={"question":"human oversight"})
                self.assertEqual(res.status_code,200,res.text)
                rid=res.json()["report"]["id"]
                self.assertEqual(client.get(f"/reports/{rid}/export",headers=headers).status_code,409)
                self.assertEqual(client.post(f"/reports/{rid}/review",headers=headers,json={"decision":"approved_for_research","reviewer":"test","note":"reviewed"}).status_code,200)
                self.assertEqual(client.get(f"/reports/{rid}/export",headers=headers).status_code,200)
    def test_streamlit_render_and_research(self):
        with tempfile.TemporaryDirectory() as d:
            store=Store(Path(d)/"ui.db")
            with patch("copilot.Store",return_value=store):
                app=AppTest.from_file("../app.py",default_timeout=30).run()
                self.assertFalse(app.exception)
                next(b for b in app.button if b.label=="Run research").click().run()
                self.assertFalse(app.exception)
                self.assertTrue(any("Baseline gross revenue"==m.label for m in app.metric))
    def test_ingestion_parser_fixture(self):
        html="".join('<p class="oj-ti-art">Article '+str(i)+'</p>'+''.join('<p class="oj-normal">Example legal paragraph sufficiently long for the parser to preserve and index this fixture.</p>' for _ in range(4)) for i in range(1,6))
        chunks=parse_html(html,"FIX","Fixture","https://eur-lex.europa.eu/example")
        self.assertEqual(len(chunks),20)
        self.assertEqual(chunks[0]["locator"],"Article 1, extracted passage 1 (original publication)")
        with self.assertRaises(ValueError): parse_html("<p>Access denied</p>","FIX","Fixture","https://eur-lex.europa.eu/example")
    def test_llm_draft_citation_ids(self):
        def fake(model,prompt):
            if prompt.startswith("Return"): return {"tools":["evidence"]}
            if prompt.startswith("Select"): return {"ids":["AI-14"]}
            return {"statements":[{"text":"Draft paraphrase for fixture.","citations":["AI-14"]}]}
        result=run("human oversight",model="fixture",model_fn=fake)
        self.assertEqual(result["llm_draft_status"],"citation_ids_checked_semantic_review_required")
        self.assertEqual(result["llm_draft"][0]["citations"],["AI-14"])
if __name__=="__main__": unittest.main()
