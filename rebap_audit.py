"""Read-only audit of official 50Hertz monthly reBAP files; no inferred schema."""
import csv,hashlib,io,json,urllib.request
from pathlib import Path
BASE="https://www.50hertz.com/Portals/1/Dokumente/Transparenz/Regelenergie/Bilanzkreisabrechnung/Aktueller_Inhalt/reBAP/"
FILES={"202510":"202510_reBAP.CSV?ver=ifdTguWKcMm_LZAIWByVNg%3D%3D","202511":"202511_reBAP.CSV?ver=QSdmj7Vxbn1UDReThX_xag%3D%3D","202512":"202512_reBAP.CSV?ver=GvCgvbf3mTbCE3aA6WHA1Q%3D%3D"}
def inspect(data):
    if len(data)>2_000_000 or not data: raise ValueError("Unexpected file size")
    try: text=data.decode("utf-8-sig")
    except UnicodeDecodeError: text=data.decode("cp1252")
    if "<html" in text[:1000].lower(): raise ValueError("HTML response, not CSV")
    rows=list(csv.reader(io.StringIO(text),delimiter=";"))
    if len(rows)<1000: raise ValueError("Unexpectedly short CSV")
    return {"sha256":hashlib.sha256(data).hexdigest(),"bytes":len(data),"rows":len(rows),
            "first_rows":rows[:8],"last_rows":rows[-4:],"column_counts":sorted({len(r) for r in rows})}
def main():
    result={}
    for month,path in FILES.items():
        url=BASE+path
        print("Download official reBAP "+month,flush=True)
        req=urllib.request.Request(url,headers={"User-Agent":"Aether-research/0.3"})
        with urllib.request.urlopen(req,timeout=60) as response: data=response.read(2_000_001)
        result[month]={"url":url,**inspect(data)}
    report={"status":"schema_audit_only","source":"https://www.50hertz.com/Vertragspartner/Bilanzkreiskunden","files":result,
            "limitations":"Inspect timestamp, timezone, DST and price column before settlement; no price join or financial result yet."}
    Path("rebap-audit.json").write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding="utf-8")
    print("REBAP_AUDIT="+json.dumps(report,separators=(",",":")),flush=True)
if __name__=="__main__":main()
