"""Local REST API. Start: uvicorn api:app --host 127.0.0.1 --port 8000"""
import os
from typing import Literal
import secrets
from fastapi import FastAPI, HTTPException, Header, Depends
from pydantic import BaseModel, Field
from copilot import run, Store
from financial_risk import Interval, evaluate

app=FastAPI(title="Aether Investment Intelligence",version="3.2.0",description="Local research prototype. No trading or investment advice.")
def auth(x_aether_token:str=Header(default="")):
    token=os.environ.get("AETHER_TOKEN")
    if not token or not secrets.compare_digest(token,x_aether_token):
        raise HTTPException(401,"Configure AETHER_TOKEN and supply X-Aether-Token")
class Scenario(BaseModel):
    hours:float=24
    base_price:float=80
    stress_price:float=120
    wind_factor:float=.5
    solar_factor:float=.8
class Request(BaseModel):
    question:str=Field(min_length=1,max_length=2000)
    live:bool=False
    full_text:bool=False
    retrieval_mode:Literal['lexical','hybrid']='lexical'
    start:str="2024-12-09"
    end:str="2024-12-16"
    model:str|None=None
    scenario:Scenario=Field(default_factory=Scenario)
class Review(BaseModel):
    decision:str
    reviewer:str=Field(min_length=1,max_length=120)
    note:str=Field(min_length=1,max_length=2000)
@app.get("/health")
def health(): return {"status":"ok","version":"3.2.0"}
@app.post("/reports",dependencies=[Depends(auth)])
def create(req:Request):
    try:
        data=req.model_dump(); report=run(**data); Store().save(report)
        return Store().read(report["id"])
    except ValueError as exc: raise HTTPException(400,str(exc))
@app.get("/reports/{id}",dependencies=[Depends(auth)])
def read(id:str):
    try: return Store().read(id)
    except KeyError: raise HTTPException(404,"Not found")
@app.post("/reports/{id}/review",dependencies=[Depends(auth)])
def review(id:str,req:Review):
    try: return Store().review(id,**req.model_dump())
    except KeyError: raise HTTPException(404,"Not found")
    except ValueError as exc: raise HTTPException(409,str(exc))
@app.get("/reports/{id}/export",dependencies=[Depends(auth)])
def export(id:str):
    try: return Store().export(id)
    except KeyError: raise HTTPException(404,"Not found")
    except ValueError as exc: raise HTTPException(409,str(exc))

class SettlementInterval(BaseModel):
    timestamp:str
    forecast_mwh:float=Field(ge=0,le=1000000)
    updated_forecast_mwh:float=Field(ge=0,le=1000000)
    actual_mwh:float=Field(ge=0,le=1000000)
    contracted_mwh:float=Field(ge=0,le=1000000)
    ppa_price:float
    day_ahead_price:float
    intraday_price:float
    imbalance_price:float
class SettlementRequest(BaseModel):
    contract:Literal["baseload","pay_as_produced","merchant"]="baseload"
    hedge_fraction:float=Field(default=1,ge=0,le=1)
    intervals:list[SettlementInterval]=Field(min_length=1,max_length=2976)
@app.post("/energy-risk/settlement",dependencies=[Depends(auth)])
def energy_settlement(req:SettlementRequest):
    try:
        return evaluate([Interval(**i.model_dump()) for i in req.intervals],req.contract,req.hedge_fraction)
    except ValueError as exc:
        raise HTTPException(400,str(exc))

class WindInferenceRequest(BaseModel):
    target_utc:str=Field(max_length=40)
    reference_utc:str=Field(max_length=40)
    winds_ms:list[float]=Field(min_length=6,max_length=6)
    operator_mwh:float=Field(ge=0,le=100000)
@app.post("/energy-risk/predict",dependencies=[Depends(auth)])
def wind_prediction(req:WindInferenceRequest):
    from wind_inference import features,predict
    directory=os.environ.get("AETHER_WIND_MODEL_DIR")
    try:
        features(req.target_utc,req.reference_utc,req.winds_ms,req.operator_mwh)
    except ValueError as exc:
        raise HTTPException(422,str(exc))
    if not directory:
        raise HTTPException(503,"Experimental wind model is not provisioned")
    try:
        return predict(directory,req.target_utc,req.reference_utc,req.winds_ms,req.operator_mwh)
    except Exception:
        raise HTTPException(503,"Experimental wind model unavailable or invalid")

class ForecastStressHour(WindInferenceRequest):
    day_ahead_prices:list[float]=Field(min_length=4,max_length=4)
    imbalance_prices:list[float]=Field(min_length=4,max_length=4)
class ForecastStressRequest(BaseModel):
    hours:list[ForecastStressHour]=Field(min_length=1,max_length=24)
    national_share:float=Field(default=.001,ge=.000001,le=.01)
    contract:Literal["merchant","baseload"]="merchant"
    contract_mw:float=Field(default=0,ge=0,le=1000)
    ppa_price:float=Field(default=80,ge=-100000,le=100000)
@app.post("/energy-risk/forecast-stress",dependencies=[Depends(auth)])
def forecast_stress(req:ForecastStressRequest):
    from forecast_stress import validate,scenario
    from wind_inference import predict_batch
    hours=[h.model_dump() for h in req.hours]
    args=(req.national_share,req.contract,req.contract_mw,req.ppa_price)
    try: validate(hours,*args)
    except ValueError as exc: raise HTTPException(422,str(exc))
    directory=os.environ.get("AETHER_WIND_MODEL_DIR")
    if not directory: raise HTTPException(503,"Experimental wind model is not provisioned")
    try:
        predictions=predict_batch(directory,hours)
        return scenario(hours,predictions,*args)
    except Exception:
        raise HTTPException(503,"Experimental wind model or scenario unavailable")


class JointScenario(BaseModel):
    generation_mwh:list[float]=Field(min_length=96,max_length=96)
    day_ahead_eur_mwh:list[float]=Field(min_length=96,max_length=96)
    surplus_eur_mwh:list[float]=Field(min_length=96,max_length=96)
    shortfall_eur_mwh:list[float]=Field(min_length=96,max_length=96)
class ContractAlternative(BaseModel):
    contract_mw:float=Field(ge=0,le=1000)
    ppa_price:float=Field(ge=-100000,le=100000)
class JointContractRequest(BaseModel):
    day_start_utc:str=Field(max_length=40)
    nomination_mwh:list[float]=Field(min_length=96,max_length=96)
    scenarios:list[JointScenario]=Field(min_length=20,max_length=120)
    contracts:list[ContractAlternative]=Field(min_length=1,max_length=8)
    cash_floor_eur:float=Field(default=0,ge=-1e9,le=1e9)
@app.post("/energy-risk/joint-contract-risk",dependencies=[Depends(auth)])
def joint_contract_risk(req:JointContractRequest):
    from joint_contract_risk import compare_contracts
    from financial_risk import time_of
    try:
        start=time_of(req.day_start_utc)
        if start.hour or start.minute:raise ValueError("Require UTC day starting at 00:00")
        paths=tuple([getattr(s,k) for s in req.scenarios] for k in ("generation_mwh","day_ahead_eur_mwh","surplus_eur_mwh","shortfall_eur_mwh"))
        return {"day_start_utc":start.isoformat(),**compare_contracts(paths,req.nomination_mwh,[c.model_dump() for c in req.contracts],req.cash_floor_eur)}
    except ValueError as exc:raise HTTPException(422,str(exc))


class MarketHistory(BaseModel):
    d2_day_utc:str=Field(max_length=40)
    d7_day_utc:str=Field(max_length=40)
    d2_da:list[float]=Field(min_length=96,max_length=96)
    d7_da:list[float]=Field(min_length=96,max_length=96)
    d2_wind:list[float]=Field(min_length=96,max_length=96)
    d7_wind:list[float]=Field(min_length=96,max_length=96)
class JointForecastRequest(BaseModel):
    day_start_utc:str=Field(max_length=40)
    hours:list[WindInferenceRequest]=Field(min_length=24,max_length=24)
    market_history:MarketHistory
    national_share:float=Field(default=.001,ge=.000001,le=.01)
    nomination_mwh:list[float]=Field(min_length=96,max_length=96)
    contracts:list[ContractAlternative]=Field(min_length=1,max_length=8)
    cash_floor_eur:float=Field(default=0,ge=-1e9,le=1e9)
@app.post("/energy-risk/joint-forecast-contract",dependencies=[Depends(auth)])
def joint_forecast_contract(req:JointForecastRequest):
    from joint_inference import validate_request,evaluate_request
    data=req.model_dump()
    try:validate_request(data)
    except ValueError as exc:raise HTTPException(422,str(exc))
    directory=os.environ.get("AETHER_JOINT_MODEL_DIR")
    if not directory:raise HTTPException(503,"Experimental joint model not provisioned")
    try:return evaluate_request(directory,data)
    except ValueError as exc:raise HTTPException(422,str(exc))
    except Exception:raise HTTPException(503,"Experimental joint model unavailable")
