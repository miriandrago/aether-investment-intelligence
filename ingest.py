"""Optional ingestion of original EU regulations from a fixed official allowlist."""
import hashlib
import datetime as dt
import json
import re
import urllib.request
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit
from bs4 import BeautifulSoup

SOURCES=[
    ("AI-ACT","EU AI Act (original 2024 publication)","https://eur-lex.europa.eu/eli/reg/2024/1689/oj/eng","32024R1689"),
    ("DORA","DORA (original 2022 publication)","https://eur-lex.europa.eu/eli/reg/2022/2554/oj/eng","32022R2554"),
]
OUTPUT=Path(__file__).resolve().parent/"data"/"fulltext.local.json"
def parse_html(html,prefix,title,url):
    soup=BeautifulSoup(html,"html.parser")
    article=None; counters={}; chunks=[]
    # EUR-Lex original Official Journal HTML: article headings and normal paragraphs.
    for p in soup.find_all(["p","div"]):
        classes=p.get("class",[])
        if set(classes) & {"oj-ti-art","ti-art"}:
            m=re.fullmatch(r"Article\s+(\d+[a-z]?)",p.get_text(" ",strip=True),re.I)
            article=m.group(1) if m else None
            continue
        if p.name!="p" or not set(classes) & {"oj-normal","normal"} or not article:
            continue
        text=" ".join(p.get_text(" ",strip=True).split())
        if len(text)<45:
            continue
        # Preserve whole paragraphs; long ones are split into contiguous word windows.
        words=text.split()
        for offset in range(0,len(words),180):
            part=" ".join(words[offset:offset+180])
            counters[article]=counters.get(article,0)+1
            n=counters[article]
            chunks.append({"id":f"{prefix}-ART-{article}-P{n}","title":title,
                           "locator":f"Article {article}, extracted passage {n} (original publication)",
                           "url":url,"quote":part,"summary":part,
                           "tags":f"{prefix} legislation article {article}",
                           "kind":"verbatim_legislation"})
    if len(chunks)<20 or len(counters)<5:
        raise ValueError("Unexpected EUR-Lex HTML or incomplete extraction; refuse to publish a partial index")
    return chunks
TRUSTED_HOSTS={"publications.europa.eu","op.europa.eu","eur-lex.europa.eu","cellar-cdn.europarl.europa.eu","cellar-cdn.publications.europa.eu"}

class SecureRedirect(urllib.request.HTTPRedirectHandler):
    """CELLAR can advertise HTTP locations; fetch them over HTTPS instead."""
    def redirect_request(self,req,fp,code,msg,headers,newurl):
        target=urlsplit(newurl)
        if target.hostname not in TRUSTED_HOSTS or target.scheme not in {"http","https"}:
            raise ValueError("Untrusted CELLAR redirect")
        secure=urlunsplit(("https",target.netloc,target.path,target.query,target.fragment))
        return super().redirect_request(req,fp,code,msg,headers,secure)

def main():
    opener=urllib.request.build_opener(SecureRedirect())
    all_chunks=[]
    for prefix,title,url,celex in SOURCES:
        endpoint="https://publications.europa.eu/resource/celex/"+celex
        req=urllib.request.Request(endpoint,headers={"User-Agent":"Aether portfolio research/2.0","Accept":"application/xhtml+xml","Accept-Language":"eng"})
        with opener.open(req,timeout=45) as response:
            final=urlsplit(response.geturl())
            if final.scheme!="https" or final.hostname not in TRUSTED_HOSTS:
                raise ValueError(f"Unexpected redirect: {final.scheme}://{final.hostname}")
            if response.status!=200:
                raise ValueError(f"CELLAR returned HTTP {response.status}")
            raw=response.read(8_000_001)
            print(prefix,"HTTP",response.status,"bytes",len(raw),"host",final.hostname)
        if len(raw)>8_000_000:
            raise ValueError("Document exceeds size limit")
        chunks=parse_html(raw,prefix,title,url)
        for c in chunks:
            c["retrieved_utc"]=dt.datetime.now(dt.timezone.utc).isoformat()
            c["document_sha256"]=hashlib.sha256(raw).hexdigest()
            c["retrieval_endpoint"]=endpoint
        all_chunks.extend(chunks)
        print(prefix,len(chunks),"passages")
    OUTPUT.parent.mkdir(exist_ok=True)
    tmp=OUTPUT.with_suffix(".tmp")
    tmp.write_text(json.dumps(all_chunks,ensure_ascii=False,indent=2),encoding="utf-8")
    tmp.replace(OUTPUT)
    print("Saved local full-text evidence index:",OUTPUT)
if __name__=="__main__": main()
