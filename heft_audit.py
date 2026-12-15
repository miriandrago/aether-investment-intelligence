"""Audit a pinned HEFTcom24 data subset before training. No fabricated fallback."""
import hashlib,json,argparse,urllib.request,urllib.error,time,http.client
from pathlib import Path
RECORD="https://zenodo.org/records/13950764"
FILES={
    "dwd_icon_eu_hornsea_1_20231027_20240108.nc":"e7c5dee775923b94992125366ae9e5ea",
    "dwd_icon_eu_hornsea_1_20240129_20240519.nc":"eecef077061c45a340587936b0406259",
    "Energy_Data_20200920_20240118.csv":"52b7c2538b6c1fc0a33dfb43ecfab87c",
    "Energy_Data_20240119_20240519.csv":"12333f81f5fe052545fc26613609fd9f",
}
def download_verified(url,path,md5,attempts=4,fetch=None,sleep=None):
    """Retry transient transport errors, never accept a partial or wrong file."""
    fetch=urllib.request.urlopen if fetch is None else fetch
    sleep=time.sleep if sleep is None else sleep
    tmp=path.with_suffix(path.suffix+".part")
    for attempt in range(attempts):
        try:
            req=urllib.request.Request(url,headers={"User-Agent":"Aether-research/0.4"})
            with fetch(req,timeout=90) as src,tmp.open("wb") as dst:
                size=0;digest=hashlib.md5()
                while chunk:=src.read(1024*1024):
                    size+=len(chunk)
                    if size>80*1024*1024:raise ValueError("Unexpectedly large response")
                    digest.update(chunk);dst.write(chunk)
            if digest.hexdigest()!=md5:raise ValueError("Dataset checksum mismatch: "+path.name)
            tmp.replace(path)
            return
        except urllib.error.HTTPError as exc:
            if exc.code not in (408,429,500,502,503,504) or attempt+1==attempts:raise
        except (urllib.error.URLError,TimeoutError,ConnectionError,http.client.IncompleteRead):
            if attempt+1==attempts:raise
        finally:
            tmp.unlink(missing_ok=True)
        print(f"Transient download failure: {path.name}; retry {attempt+1}/{attempts-1}",flush=True)
        sleep(5*2**attempt)

def acquire(directory):
    directory.mkdir(parents=True,exist_ok=True)
    paths={}
    for name,md5 in FILES.items():
        path=directory/name
        if not path.exists():
            print("Download "+name,flush=True)
            download_verified(f"{RECORD}/files/{name}?download=1",path,md5)
        if hashlib.md5(path.read_bytes()).hexdigest()!=md5:raise ValueError("Dataset checksum mismatch: "+name)
        paths[name]=path
    return paths

def audit(paths):
    import pandas as pd
    import xarray as xr
    results={}
    for name,path in paths.items():
        info={"bytes":path.stat().st_size,"sha256":hashlib.sha256(path.read_bytes()).hexdigest()}
        if name.endswith(".nc"):
            with xr.open_dataset(path) as ds:
                info.update({"dimensions":dict(ds.sizes),
                    "variables":{k:{"dims":list(v.dims),"units":str(v.attrs.get("units","")),"dtype":str(v.dtype)} for k,v in ds.data_vars.items()},
                    "coordinates":{k:{"dims":list(v.dims),"dtype":str(v.dtype),"first":str(v.values.flat[0]),"last":str(v.values.flat[-1])} for k,v in ds.coords.items()}})
                # NetCDF files can store reference time as a scalar/data variable rather than a coordinate.
                info["datetime_candidates"]={k:{"dims":list(v.dims),"dtype":str(v.dtype),"first":str(v.values.flat[0]),"last":str(v.values.flat[-1])} for k,v in ds.variables.items() if "time" in k.lower() or "date" in k.lower() or "step" in k.lower()}
                info["timing_schema_verified"]=all(col in ds.variables for col in ("ref_datetime","valid_datetime"))
                print("NETCDF_SCHEMA="+json.dumps({"file":name,"dimensions":info["dimensions"],"datetime_candidates":info["datetime_candidates"]}),flush=True)
        else:
            df=pd.read_csv(path)
            info.update({"rows":len(df),"columns":list(df.columns),"first_row":{k:str(v) for k,v in df.iloc[0].items()},"last_row":{k:str(v) for k,v in df.iloc[-1].items()},"missing":{k:int(v) for k,v in df.isna().sum().items()}})
        results[name]=info
    return {"status":"source_audit_only","record":RECORD,"citation":"Browell (2025), Hybrid Energy Forecasting and Trading Competition Data, doi:10.5281/zenodo.13950764",
            "scope":"Hornsea 1 UK wind, two nonoverlapping forecast archive windows; independent of Germany",
            "files":results,"limitations":["Schema discovery only; if timing_schema_verified is false, inspect aliases/dimensions before any model training. No economic result claimed.","Use only forecast runs issued before the decision cutoff; verify generation and price units in competition documentation.","Check data and underlying provider license before commercial reuse."]}
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--directory",default="heft-data")
    p.add_argument("--output",default="heft-audit.json")
    args=p.parse_args()
    result=audit(acquire(Path(args.directory)))
    Path(args.output).write_text(json.dumps(result,indent=2),encoding="utf-8")
    print("HEFT_AUDIT="+json.dumps(result,separators=(",",":")),flush=True)
if __name__=="__main__":main()
