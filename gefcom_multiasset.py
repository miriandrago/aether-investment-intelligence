"""Independent multi-asset research benchmark using GEFCom2014 wind track.

Official competition archive linked by IEA Wind TCP. Use only labeled
Task 15 historical rows, not competition submissions or forecast targets.
Frozen chronological protocol: latest 90 complete common days for test,
preceding 60 for calibration, earlier days for training (>=120).
No physical MW, revenue, verified issue-time or official ranking claims.
"""
import hashlib,io,json,re,urllib.request,zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from asset_regime import weighted_score
SOURCE="https://www.dropbox.com/s/pqenrr2mcvl0hk9/GEFCom2014.zip?dl=1"
REFERENCE="https://iea-wind.org/task51/task51-information-portal/benchmarks/"
COLS=["ZONEID","TIMESTAMP","TARGETVAR","U10","V10","U100","V100"]
FEATURES=["U10","V10","U100","V100","speed10","speed100"]
MAX_BYTES=350*1024*1024

def acquire(path):
    if not path.exists():
        tmp=path.with_suffix(".part")
        try:
            req=urllib.request.Request(SOURCE,headers={"User-Agent":"Aether-research/0.4"})
            with urllib.request.urlopen(req,timeout=120) as src,tmp.open("wb") as dst:
                size=0
                while chunk:=src.read(1024*1024):
                    size+=len(chunk)
                    if size>MAX_BYTES:raise ValueError("Archive exceeds bounded research download")
                    dst.write(chunk)
            if not zipfile.is_zipfile(tmp):raise ValueError("Not a ZIP archive")
            tmp.replace(path)
        finally:tmp.unlink(missing_ok=True)
    return path

def task15_tables(path):
    with zipfile.ZipFile(path) as outer:
        nested=[v for v in outer.infolist() if re.search(r"GEFCom2014-W_V2\.zip$",v.filename,re.I)]
        if len(nested)!=1 or nested[0].file_size>MAX_BYTES:raise ValueError("Expected one bounded official wind archive")
        with zipfile.ZipFile(io.BytesIO(outer.read(nested[0]))) as z:
            tables=[]
            # Print paths and sizes only, not the observations. Support
            # an additional nested Task 15 ZIP when present in the archive.
            inventory=[{"name":v.filename,"bytes":v.file_size} for v in z.infolist() if re.search(r"15|Train_W_Zone",v.filename,re.I)]
            print("GEFCOM_INVENTORY="+json.dumps(inventory[:100]),flush=True)
            tasks=[v for v in z.infolist() if re.fullmatch(r"(?:.*/)?Task[ _-]*15(?:[_ -][^/]*)?\.zip",v.filename,re.I)]
            if len(tasks)>1:raise ValueError("Ambiguous Task 15 archive")
            if tasks:
                if tasks[0].file_size>MAX_BYTES:raise ValueError("Oversized Task 15 ZIP")
                inner=zipfile.ZipFile(io.BytesIO(z.read(tasks[0])))
                candidates=[(inner,v) for v in inner.infolist()]
            else:
                candidates=[(z,v) for v in z.infolist() if re.search(r"(?:^|/)Task[ _-]*15(?:[_ -][^/]*)?/",v.filename,re.I)]
            print("GEFCOM_TASK15_MEMBERS="+json.dumps([v.filename for _,v in candidates][:100]),flush=True)
            for archive,item in candidates:
                if not item.filename.lower().endswith(".csv"):continue
                if item.file_size>100*1024*1024:raise ValueError("Oversized task CSV")
                with archive.open(item) as stream:
                    header=pd.read_csv(stream,nrows=0).columns
                print("GEFCOM_HEADER="+json.dumps({"file":item.filename,"columns":list(header)}),flush=True)
                if set(COLS)<=set(header):
                    with archive.open(item) as stream:df=pd.read_csv(stream,usecols=COLS)
                    if df.TARGETVAR.notna().any():tables.append((item.filename,df))
            if tasks:inner.close()
            if not tables:raise ValueError("No labeled Task 15 wind tables with expected schema")
    # Duplicates from overlapping identical labeled tables can be removed.
    print("GEFCOM_TABLES="+json.dumps([{"file":n,"rows":len(d)} for n,d in tables]),flush=True)
    return pd.concat([d for _,d in tables],ignore_index=True),[n for n,_ in tables]

def prepare(raw):
    df=raw[COLS].copy().dropna()
    # Competition wind timestamps documented as YYYYMMDD HH:MM.
    df["dt"]=pd.to_datetime(df.TIMESTAMP.astype(str),format="%Y%m%d %H:%M",errors="raise")
    for c in ["ZONEID","TARGETVAR","U10","V10","U100","V100"]:
        df[c]=pd.to_numeric(df[c],errors="raise")
    if not np.isfinite(df[COLS[2:]].to_numpy()).all() or not df.TARGETVAR.between(0,1).all():raise ValueError("Unexpected normalized power or features")
    if set(df.ZONEID.unique())!=set(range(1,11)):raise ValueError("Expected all ten competition zones")
    df=df.drop_duplicates(["ZONEID","dt",*COLS[2:]])
    if df.duplicated(["ZONEID","dt"]).any():raise ValueError("Conflicting labeled rows")
    df["speed10"]=np.hypot(df.U10,df.V10);df["speed100"]=np.hypot(df.U100,df.V100)
    df["day"]=df.dt.dt.normalize()
    df=df.sort_values(["ZONEID","dt"]).reset_index(drop=True)
    return df

def common_days(df):
    days=[]
    for day,part in df.groupby("day",sort=True):
        if len(part)==240 and all(len(p)==24 and np.array_equal(p.dt.dt.hour.to_numpy(),np.arange(24)) and (p.dt.dt.minute==0).all() for _,p in part.groupby("ZONEID")):
            days.append(day)
    if len(days)<270:raise ValueError("Need >=270 common complete days")
    return days

def weights(hist,target,scale):
    h=np.asarray(hist,float);t=np.asarray(target,float)
    d=np.mean(((h-t)/scale)**2,axis=1)
    bw=max(float(np.median(d)),1e-6);k=np.exp(-(d-d.min())/(2*bw));k/=k.sum()
    return .5/len(h)+.5*k

def descriptor(x):
    w=x.speed100.to_numpy()
    return np.array([w.mean(),w.std(),np.mean(abs(np.diff(w))),x.U100.mean(),x.V100.mean()])

def evaluate(df):
    from sklearn.isotonic import IsotonicRegression
    from sklearn.ensemble import HistGradientBoostingRegressor
    days=common_days(df);train_days=days[:-150];cal_days=days[-150:-90];test_days=days[-90:]
    results={}
    for zone,g in df.groupby("ZONEID"):
        train=g[g.day.isin(train_days)];cal=g[g.day.isin(cal_days)];test=g[g.day.isin(test_days)]
        curve=IsotonicRegression(y_min=0,y_max=1,out_of_bounds="clip").fit(train.speed100,train.TARGETVAR)
        model=HistGradientBoostingRegressor(loss="quantile",quantile=.5,max_iter=120,max_leaf_nodes=12,min_samples_leaf=40,l2_regularization=1.,early_stopping=False,random_state=42)
        model.fit(train[FEATURES],train.TARGETVAR.to_numpy()-curve.predict(train.speed100))
        def med(p):
            c=curve.predict(p.speed100)
            return c,np.clip(c+model.predict(p[FEATURES]),0,1)
        scale=np.maximum(np.std([descriptor(p) for _,p in train.groupby("day")],axis=0),[.5,.3,.05,.5,.5])
        history=[]
        def entry(day,p):
            y=p.TARGETVAR.to_numpy();c,h=med(p)
            return day,descriptor(p),y-c,y-h
        for day,p in cal.groupby("day"):history.append(entry(day,p))
        daily=[]
        for day,p in test.groupby("day"):
            eligible=[r for r in history if r[0]+pd.Timedelta(days=8)<=day][-28:]
            if len(eligible)<12:raise ValueError("Insufficient embargoed calibration")
            c,h=med(p);y=p.TARGETVAR.to_numpy();u=np.full(len(eligible),1/len(eligible))
            w=weights([r[1] for r in eligible],descriptor(p),scale)
            a=np.clip(c+np.array([r[2] for r in eligible]),0,1)
            b=np.clip(h+np.array([r[3] for r in eligible]),0,1)
            methods={"conventional_uniform":(a,u),"conventional_regime":(a,w),
                "hybrid_regime":(b,w),"pool_regime":(np.concatenate([a,b]),np.concatenate([w,w])*.5)}
            row={}
            for name,(paths,ww) in methods.items():
                vals={"daily_energy":(paths.sum(axis=1),y.sum())}
                for threshold in (.25,.5,.75):vals["shortfall_"+str(threshold)]=(np.maximum(threshold-paths,0).sum(axis=1),np.maximum(threshold-y,0).sum())
                row[name]={k+"_"+metric:v for k,(sample,truth) in vals.items() for metric,v in weighted_score(sample,truth,ww).items()}
            daily.append(row);history.append(entry(day,p))
        results[str(int(zone))]={m:{k:float(np.mean([r[m][k] for r in daily])) for k in daily[0][m]} for m in daily[0]}
        print("GEFCOM_ZONE="+str(zone),flush=True)
    aggregate={m:{k:float(np.mean([r[m][k] for r in results.values()])) for k in next(iter(results.values()))[m]} for m in next(iter(results.values()))}
    wins=sum(r["pool_regime"]["daily_energy_crps"]<r["conventional_regime"]["daily_energy_crps"] for r in results.values())
    return {"status":"prespecified_multi_asset_normalized_research_benchmark","zones":len(results),"train_days":len(train_days),"calibration_days":60,"test_days":90,
        "test_start":str(test_days[0]),"test_end":str(test_days[-1]),"aggregate":aggregate,"zone_scores":results,"pool_wins_vs_matched_conventional":wins,
        "limitations":["Anonymous Australian wind farms, normalized output; daily energy expressed in equivalent full-power hours, not MWh.",
        "Forecast inputs from competition archive; exact issue timestamps and publication vintages not provided or verified.",
        "Fixed chronological test protocol; not official competition score. Seven-day post-delivery observation embargo assumed.",
        "No MW capacity, contract prices, or economic result; no claim of commercial redistribution rights."]}

def main():
    path=acquire(Path("gefcom2014.zip"))
    raw,tables=task15_tables(path);df=prepare(raw);r=evaluate(df)
    r.update({"archive_sha256":hashlib.sha256(path.read_bytes()).hexdigest(),"source":REFERENCE,"tables":tables,"input_sha256":hashlib.sha256(df.to_csv(index=False).encode()).hexdigest()})
    Path("gefcom-multiasset-report.json").write_text(json.dumps(r,indent=2,allow_nan=False))
    print("GEFCOM_MULTI="+json.dumps(r,separators=(",",":"),allow_nan=False),flush=True)
if __name__=="__main__":main()
