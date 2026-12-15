"""German Q4 2025 retrospective settlement using observed 15-min prices.

Fixed hourly research quantiles, flat quarter-hour nominations, actual
quarter-hour generation. No optimization on realized settlement prices.
"""
import csv,io,json,hashlib,urllib.request,math
from datetime import datetime,timedelta,timezone
from zoneinfo import ZoneInfo
from pathlib import Path
import numpy as np
from aether import BASE,SMARD,timestamp,iso,get_json,finite
from rebap_audit import BASE as REBAP_BASE,FILES
from weather_risk import START,weather_archive,joined_rows,split,HOUR
from confirmatory_weather import REQUESTS,TEST_START,TEST_END
from train_wind_model import train_export
from wind_inference import FILES as MODEL_FILES

Q=900000
TZ=ZoneInfo("Europe/Berlin")

def parse_rebap(data,month):
    try: txt=data.decode("utf-8-sig")
    except UnicodeDecodeError: txt=data.decode("cp1252")
    reader=csv.reader(io.StringIO(txt),delimiter=";")
    header=next(reader)
    if header!=["","Endezeit der Viertelstunde","NRV Saldo (MW)","reBAP überspeiste BK (EUR/MWh)","reBAP unterspeiste BK (EUR/MWh)"]:
        raise ValueError("Unexpected reBAP header")
    local=datetime.strptime(month,"%Y%m").replace(tzinfo=TZ)
    nextmonth=(local.replace(day=28)+timedelta(days=4)).replace(day=1)
    start=local.astimezone(timezone.utc); end=nextmonth.astimezone(timezone.utc)
    rows=list(reader)
    if len(rows)!=int((end-start).total_seconds()/900): raise ValueError("Month quarter count mismatch")
    result={}
    for i,row in enumerate(rows):
        if len(row)!=5 or row[0]!="reBAP": raise ValueError("Unexpected reBAP row")
        t=start+timedelta(minutes=15*i)
        expected=(t+timedelta(minutes=15)).astimezone(TZ)
        label=expected.strftime("%d.%m.%Y %H:%M")
        if expected.hour==0 and expected.minute==0:
            label=(expected.date()-timedelta(days=1)).strftime("%d.%m.%Y")+" 24:00"
        # Accept explicit midnight and source's 24:00 convention, but never guess DST.
        accepted={label,expected.strftime("%d.%m.%Y %H:%M")}
        # The official autumn CSV labels ambiguous wall times A (first)
        # and B (second). Determine suffix from the UTC-derived fold.
        if expected.replace(fold=0).utcoffset()!=expected.replace(fold=1).utcoffset():
            accepted.add(label+("B" if expected.fold else "A"))
        # On spring-forward day the quarter ending at the clock jump may
        # be labelled with the pre-transition wall-clock endpoint (02:00)
        # rather than the post-transition wall-clock endpoint (03:00).
        before=t.astimezone(TZ)
        if expected.utcoffset()>before.utcoffset():
            accepted.add((before.replace(tzinfo=None)+timedelta(minutes=15)).strftime("%d.%m.%Y %H:%M"))
        if row[1] not in accepted:
            raise ValueError(f"Nonsequential timestamp {row[1]} expected {label}")
        def price(s):
            v=float(s.replace(".","").replace(",","."))
            if not math.isfinite(v): raise ValueError("Nonfinite price")
            return v
        result[int(t.timestamp()*1000)]=(price(row[3]),price(row[4]))
    return result

def read_prices(files=FILES):
    result={}; hashes={}
    for month,path in files.items():
        url=REBAP_BASE+path
        req=urllib.request.Request(url,headers={"User-Agent":"Aether-research/0.3"})
        with urllib.request.urlopen(req,timeout=60) as f: raw=f.read(2_000_001)
        if len(raw)>2_000_000: raise ValueError("Unexpected reBAP size")
        vals=parse_rebap(raw,month)
        if set(vals)&set(result): raise ValueError("Duplicate quarter")
        result.update(vals);hashes[month]={"url":url,"sha256":hashlib.sha256(raw).hexdigest(),"quarters":len(vals)}
    return result,hashes

def quarter_series(code,region,start,end,fetch=get_json):
    root=f"{BASE}/{code}/{region}"
    url=f"{root}/index_quarterhour.json"
    ts=sorted(set(fetch(url)["timestamps"])); urls=[url]; out={}
    for i,t in enumerate(ts):
        if t>=end or (i+1<len(ts) and ts[i+1]<=start): continue
        u=f"{root}/{code}_{region}_quarterhour_{t}.json";urls.append(u)
        for ms,v in fetch(u)["series"]:
            if start<=ms<end and finite(v):
                if ms%Q: raise ValueError("Unexpected quarter grid")
                if ms in out and out[ms]!=v: raise ValueError("Conflicting quarter data")
                out[ms]=float(v)
    if not out: raise ValueError("No quarter-hour records")
    return out,urls

def settle(actual,commitment,da,over,under):
    # All quantities are MWh. A deficit is a negative imbalance cash flow
    # for positive prices; negative prices are preserved.
    diff=actual-commitment
    return commitment*da+diff*(over if diff>=0 else under)

def compare(test,quantiles,actual,da,rebap,share=.001):
    daily={}; matched=0; mismatch=[]
    for (t,_,hour_actual,op),base,hybrid in zip(test,quantiles[0],quantiles[1]):
        qs=[t+i*Q for i in range(4)]
        if not all(k in actual and k in da and k in rebap for k in qs): continue
        total=sum(actual[k] for k in qs)
        if abs(total-hour_actual)>max(1.,abs(hour_actual)*.002):
            mismatch.append((t,total,hour_actual));continue
        matched+=4; day=iso(t)[:10]; d=daily.setdefault(day,{"quarters":0,"raw":0.,"calibrated_p20":0.,"hybrid_p20":0.,"perfect_generation_reference":0.})
        for k in qs:
            y=actual[k]*share
            for name,bid in [("raw",op*share/4),("calibrated_p20",base*share/4),("hybrid_p20",hybrid*share/4),("perfect_generation_reference",y)]:
                d[name]+=settle(y,bid,da[k],*rebap[k])
            d["quarters"]+=1
    if mismatch: raise ValueError(f"Quarter/hour generation reconciliation failed: {len(mismatch)}; sample {mismatch[:2]}")
    complete={k:v for k,v in daily.items() if v["quarters"]==96}
    if len(complete)<85: raise ValueError(f"Insufficient complete UTC days: {len(complete)}")
    summary={}
    for name in ("raw","calibrated_p20","hybrid_p20","perfect_generation_reference"):
        vals=np.array([v[name] for v in complete.values()])
        q=float(np.quantile(vals,.05))
        summary[name]={"cash_flow_eur":float(vals.sum()),"daily_cash_flow_p05_eur":q,"lower_tail_mean_daily_cash_flow_eur":float(vals[vals<=q].mean())}
    return {"matched_quarters":matched,"complete_days":len(complete),"settled_quarters":len(complete)*96,"strategies":summary,
            "daily_cash_flow":[{"date":d,**v} for d,v in sorted(complete.items())],
            "hybrid_minus_calibrated_eur":summary["hybrid_p20"]["cash_flow_eur"]-summary["calibrated_p20"]["cash_flow_eur"]}

def main():
    from xgboost import XGBRegressor
    rebap,hashes=read_prices()
    print("REBAP_PARSED="+json.dumps({k:v["quarters"] for k,v in hashes.items()}),flush=True)
    start,end=timestamp(TEST_START),timestamp(TEST_END)
    actual,actual_urls=quarter_series(4067,"DE",start,end)
    da,da_urls=quarter_series(4169,"DE-LU",start,end)
    w,weather_urls=weather_archive(windows=REQUESTS)
    sm=SMARD(timestamp(START),end)
    rows=joined_rows(w,sm.series("onshore"),sm.series("wind_forecast_on"))
    train,val,test=split(rows,24,TEST_START,TEST_END)
    directory=Path("wind-model")
    manifest=train_export(rows,directory)
    op=np.array([r[3] for r in test]);x=np.array([r[1]+[r[3]] for r in test])
    residual=np.quantile([r[2]-r[3] for r in val],.2)
    base=np.maximum(0,op+residual)
    predictions=[]
    for name in MODEL_FILES:
        m=XGBRegressor(n_jobs=2);m.load_model(directory/name)
        predictions.append(np.maximum(0,op+m.predict(x)))
    hybrid=np.sort(np.column_stack(predictions),axis=1)[:,1]
    result=compare(test,(base,hybrid),actual,da,rebap)
    result.update({"status":"historical_price_development_backtest","period":"October–December 2025; complete matched UTC days only",
        "national_share":.001,"rebap_sources":hashes,"day_ahead_sources":da_urls,"actual_sources":actual_urls,"weather_sources":weather_urls,"hourly_sources":sm.sources,
        "model_training_sha256":manifest["input_sha256"],
        "limitations":["Previously inspected quarter; historical-price developmental comparison, not a fresh holdout.",
        "National generation share is hypothetical, not an actual asset or balancing group. Hourly forecasts allocated evenly to four quarters.",
        "Actual generation, day-ahead prices and signed reBAP by quarter. No fees, intraday trades, PPAs or market impact.",
        "Operator forecast issuance vintage and actual availability are unverified; not a deployable bidding claim.",
        "P20 policies were fixed under earlier hypothetical asymmetric penalties, not chosen using realized prices. Perfect generation is a reference, not a profit upper bound.",
        "Daily cash flow quantiles and lower-tail means are historical descriptive measures, not calibrated forward VaR/ES."]})
    Path("german-settlement-report.json").write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf-8")
    print("GERMAN_SETTLEMENT="+json.dumps({k:v for k,v in result.items() if k not in ("daily_cash_flow","day_ahead_sources","actual_sources","weather_sources","hourly_sources")},separators=(",",":"),allow_nan=False),flush=True)
if __name__=="__main__":main()
