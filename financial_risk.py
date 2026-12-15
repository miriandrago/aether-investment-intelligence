"""Quarter-hour physical power sales and imbalance cash-flow scenarios.

Illustrative seller-perspective settlement, not an exchange/TSO billing engine.
All energy inputs are MWh per interval; prices are signed EUR/MWh.
"""
from dataclasses import dataclass, asdict
from datetime import datetime, timedelta, timezone
import math

SOURCES={
 "imbalance":"https://www.netztransparenz.de/en/Balancing-Capacity/Imbalance-price/Uniform-imbalance-price-reBAP",
 "interval":"https://www.transnetbw.de/en/energy-market/balancing-group-management/balancing-group-billing",
 "ppa":"https://pexapark.com/faq/",
}
LIMITATION=("Illustrative physical PPA cash-flow before operating costs, fees, taxes, credit/collateral, "
 "curtailment and storage. Single signed imbalance price is an assumption, not a full reBAP billing model. "
 "Pay-as-produced assumes buyer takes balancing responsibility; actual contractual allocation varies. "
 "Prices and generation in the public scenario are synthetic, not forecasts or historical measurements.")

@dataclass(frozen=True)
class Interval:
    timestamp: str
    forecast_mwh: float
    updated_forecast_mwh: float
    actual_mwh: float
    contracted_mwh: float
    ppa_price: float
    day_ahead_price: float
    intraday_price: float
    imbalance_price: float

def finite(value, name, minimum, maximum):
    if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or not minimum<=value<=maximum:
        raise ValueError(f"Invalid {name}; expected finite number in [{minimum}, {maximum}]")
    return float(value)

def time_of(value):
    try:
        t=datetime.fromisoformat(value.replace("Z","+00:00"))
    except (ValueError,AttributeError):
        raise ValueError("Timestamp must be an ISO-8601 UTC quarter hour") from None
    if t.utcoffset()!=timedelta(0) or t.minute%15 or t.second or t.microsecond:
        raise ValueError("Timestamp must be an ISO-8601 UTC quarter hour")
    return t

def settle_interval(interval, contract="baseload", hedge_fraction=1.0):
    if contract not in ("baseload","pay_as_produced","merchant"):
        raise ValueError("Unsupported contract")
    hedge=finite(hedge_fraction,"intraday adjustment fraction",0,1)
    t=time_of(interval.timestamp)
    for name in ("forecast_mwh","updated_forecast_mwh","actual_mwh","contracted_mwh"):
        finite(getattr(interval,name),name,0,1_000_000)
    for name in ("ppa_price","day_ahead_price","intraday_price","imbalance_price"):
        finite(getattr(interval,name),name,-100_000,100_000)
    g=interval.actual_mwh
    if contract=="pay_as_produced":
        # Buyer carries all imbalance exposure under this simplified contract.
        q=g; da=id_trade=residual=0.
    else:
        q=interval.contracted_mwh if contract=="baseload" else 0.
        da=interval.forecast_mwh-q
        id_trade=hedge*(interval.updated_forecast_mwh-q-da)
        residual=g-q-da-id_trade
    legs={"contract_eur":q*interval.ppa_price,"day_ahead_eur":da*interval.day_ahead_price,
          "intraday_eur":id_trade*interval.intraday_price,"imbalance_eur":residual*interval.imbalance_price}
    return {"timestamp":t.isoformat(),"contract":contract,"actual_mwh":g,
            "contract_delivery_mwh":q,"day_ahead_sale_mwh":da,"intraday_sale_mwh":id_trade,
            "imbalance_mwh":residual,"shortfall_mwh":max(-residual,0),"surplus_mwh":max(residual,0),
            **legs,"net_settlement_eur":sum(legs.values())}

def evaluate(intervals,contract="baseload",hedge_fraction=1.0):
    items=list(intervals)
    if not 1<=len(items)<=2976:
        raise ValueError("Use 1–2976 consecutive quarter-hour intervals (up to 31 days)")
    times=[time_of(i.timestamp) for i in items]
    if any(b-a!=timedelta(minutes=15) for a,b in zip(times,times[1:])):
        raise ValueError("Intervals must be consecutive and ordered, without duplicates or gaps")
    rows=[settle_interval(i,contract,hedge_fraction) for i in items]
    reference=[settle_interval(i,contract,0) for i in items]
    keys=("actual_mwh","contract_delivery_mwh","day_ahead_sale_mwh","intraday_sale_mwh","imbalance_mwh",
          "shortfall_mwh","surplus_mwh","contract_eur","day_ahead_eur","intraday_eur","imbalance_eur","net_settlement_eur")
    totals={k:round(math.fsum(r[k] for r in rows),6) for k in keys}
    no_adjustment=math.fsum(r["net_settlement_eur"] for r in reference)
    return {"contract":contract,"hedge_fraction":hedge_fraction,"interval_minutes":15,"interval_count":len(rows),
            "totals":totals,"no_intraday_adjustment_eur":round(no_adjustment,6),
            "intraday_adjustment_effect_eur":round(totals["net_settlement_eur"]-no_adjustment,6),
            "rows":rows,"sources":SOURCES,"limitations":LIMITATION}

def synthetic_intervals(hours=24,forecast_mw=25,updated_mw=18,actual_mw=16.25,contract_mw=25,
                        ppa_price=80,day_ahead_price=80,intraday_price=180,imbalance_price=250):
    if isinstance(hours,bool) or not isinstance(hours,int) or not 1<=hours<=168:
        raise ValueError("Scenario horizon must be an integer from 1 to 168 hours")
    start=datetime(2024,12,12,tzinfo=timezone.utc)
    # Constant profiles deliberately isolate the financial mechanism; timestamps are illustrative.
    return [Interval((start+timedelta(minutes=15*i)).isoformat(),forecast_mw/4,updated_mw/4,
                     actual_mw/4,contract_mw/4,ppa_price,day_ahead_price,intraday_price,imbalance_price)
            for i in range(hours*4)]
