import hashlib,io,tempfile,unittest,urllib.error
from pathlib import Path
from heft_audit import download_verified

class DownloadIntegrityTests(unittest.TestCase):
    def test_retry_504_and_verify(self):
        payload=b"verified data";calls=[];delays=[]
        def fetch(req,timeout):
            calls.append(req.full_url)
            if len(calls)==1:raise urllib.error.HTTPError(req.full_url,504,"timeout",{},None)
            return io.BytesIO(payload)
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"data.csv"
            download_verified("https://example.com/data",p,hashlib.md5(payload).hexdigest(),fetch=fetch,sleep=delays.append)
            self.assertEqual(p.read_bytes(),payload)
            self.assertEqual(len(calls),2)
            self.assertEqual(delays,[5])
            self.assertFalse(p.with_suffix(".csv.part").exists())
    def test_corrupt_file_never_published(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"data.csv"
            with self.assertRaises(ValueError):
                download_verified("https://example.com/data",p,hashlib.md5(b"correct").hexdigest(),fetch=lambda *a,**k:io.BytesIO(b"wrong"),sleep=lambda _:None)
            self.assertFalse(p.exists())
            self.assertFalse(p.with_suffix(".csv.part").exists())
    def test_nontransient_error_not_retried(self):
        calls=[]
        def fetch(req,timeout):
            calls.append(1)
            raise urllib.error.HTTPError(req.full_url,404,"missing",{},None)
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(urllib.error.HTTPError):
                download_verified("https://example.com/data",Path(d)/"data.csv","0"*32,fetch=fetch,sleep=lambda _:None)
        self.assertEqual(len(calls),1)
if __name__=="__main__":unittest.main()
