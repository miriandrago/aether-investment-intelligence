"""Bounded price source probe on the existing UK alternate-date test slots.

Indicative system prices and market index values are ex-post outcomes,
not decision-time predictors or verified day-ahead contract prices.
"""
import json, math
from pathlib import Path
from uk_source_audit import get_json, start_time, timestamp, UTC
from uk_alternate_benchmark import schedule

BASE="https://data.elexon.co.uk/bmrs/api/v1/balancing/settlement/summary"

def parse_price(row,date,period):
    if row.get("settlementDate")!=date or int(row.get("settlementPeriod",0))!=period:
        raise ValueError("Settlement key mismatch")
    if not row.get("startTime") or timestamp(row["startTime"],UTC)!=start_time(date,period):
        raise ValueError("Settlement start mismatch")
    p=row.get("marketPrice") or {}
    values={"buy_gbp_mwh":float(row["systemBuyPrice"]),"sell_gbp_mwh":float(row["systemSellPrice"]),"market_index_gbp_mwh":float(p["value"])}
    if not all(math.isfinite(x) for x in values.values()):raise ValueError("Nonfinite prices")
    return {**values,"price_calculation_created":row.get("createdDateTime"),"single_price":values["buy_gbp_mwh"]==values["sell_gbp_mwh"]}

def main():
    out=[]
    for date,period in schedule():
        if date<"2025-08-01":continue
        try:
            raw=get_json(f"{BASE}/{date}/{period}",{"format":"json"})
            out.append({"date":date,"period":period,**parse_price(raw,date,period)})
        except Exception as exc:out.append({"date":date,"period":period,"error":str(exc)})
    good=[x for x in out if "error" not in x]
    r={"status":"indicative_price_source_probe_only","samples":out,"valid_slots":len(good),"scheduled_slots":len(out),
       "negative_price_slots":sum(any(x[k]<0 for k in ("buy_gbp_mwh","sell_gbp_mwh","market_index_gbp_mwh")) for x in good),
       "single_price_slots":sum(x["single_price"] for x in good),
       "limitations":["Indicative settlement summaries are not final invoiced cashflows. Market index is not a day-ahead auction price.",
       "Prices acquired ex post; not allowed as decision inputs. No portfolio netting, participant contract or market impact assumptions.",
       "Sample is the same six dates already inspected. No economic performance claim or commercial licensing clearance."]}
    Path("uk-price-audit.json").write_text(json.dumps(r,indent=2,allow_nan=False))
    print("UK_PRICE_AUDIT="+json.dumps(r,separators=(",",":"),allow_nan=False),flush=True)
    if len(good)!=len(out):raise SystemExit("Price sample incomplete")
if __name__=="__main__":main()
