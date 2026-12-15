"""Aether: bounded, evidence-first energy-market investigation agent."""
import argparse
import datetime as dt
import json
import math
import statistics as st
import urllib.parse
import urllib.request
from pathlib import Path

UTC = dt.timezone.utc
BASE = 'https://www.smard.de/app/chart_data'
SERIES = {'price': 4169, 'onshore': 4067, 'offshore': 1225, 'solar': 4068,
          'load': 410, 'wind_forecast_on': 123, 'wind_forecast_off': 3791}
TOOLS = {'wind': ('onshore', 'offshore'), 'solar': ('solar',), 'demand': ('load',),
         'forecast': ('onshore', 'offshore', 'wind_forecast_on', 'wind_forecast_off'),
         'weather': (), 'exposure': ()}


def get_json(url, body=None):
    request = urllib.request.Request(url, data=body, headers={'User-Agent': 'Aether-research-demo/0.1', 'Content-Type': 'application/json'})
    with urllib.request.urlopen(request, timeout=25) as response:
        return json.load(response)


def timestamp(value):
    return int(dt.datetime.fromisoformat(value).replace(tzinfo=UTC).timestamp() * 1000)


def iso(ms):
    return dt.datetime.fromtimestamp(ms / 1000, UTC).isoformat()


def finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


class SMARD:
    def __init__(self, start, end, fetch=get_json):
        self.start, self.end, self.fetch = start, end, fetch
        self.cache, self.sources = {}, {}

    def series(self, name):
        if name in self.cache:
            return self.cache[name]
        code = SERIES[name]
        root = f'{BASE}/{code}/DE'
        index = f'{root}/index_hour.json'
        starts = sorted(set(self.fetch(index)['timestamps']))
        selected = [t for i, t in enumerate(starts) if t < self.end and (i == len(starts)-1 or starts[i+1] > self.start)]
        values, urls = {}, [index]
        for t in selected:
            url = f'{root}/{code}_DE_hour_{t}.json'
            urls.append(url)
            for ms, value in self.fetch(url)['series']:
                if self.start <= ms < self.end and finite(value):
                    if ms in values and values[ms] != value:
                        raise ValueError(f'Conflicting observation: {name} {ms}')
                    values[ms] = float(value)
        if not values:
            raise ValueError(f'No valid data for {name}')
        self.cache[name], self.sources[name] = values, urls
        return values


def combined(*series):
    keys = set.intersection(*(set(s) for s in series))
    return {t: sum(s[t] for s in series) for t in keys}


def matched_baseline(series, event):
    hour = 3_600_000
    return [v for t, v in series.items() if t < event and (event-t) % (24*hour) == 0]


def compare(series, event):
    base = matched_baseline(series, event)
    if event not in series or len(base) < 7:
        return {'status': 'insufficient_data', 'baseline_n': len(base)}
    median = st.median(base)
    return {'status': 'ok', 'observed': series[event], 'baseline_median': median,
            'difference': series[event]-median, 'baseline_n': len(base),
            'relative_change': (series[event]-median)/abs(median) if median else None}


def detect(price, since):
    candidates = []
    for t in sorted(price):
        if t < since:
            continue
        base = matched_baseline(price, t)
        if len(base) < 14:
            continue
        center = st.median(base)
        mad = st.median(abs(v-center) for v in base)
        delta = price[t]-center
        score = delta / max(1.4826*mad, 10.0)
        if score >= 3 and delta >= 40:
            candidates.append((score, t))
    return max(candidates)[1] if candidates else None


def weather(event, fetch=get_json):
    # Three illustrative locations, not a national or fleet-weighted wind estimate.
    places = {'Hamburg': (53.55, 9.99), 'Berlin': (52.52, 13.405), 'Munich': (48.14, 11.58)}
    day = iso(event)[:10]
    hour = iso(event)[:13] + ':00'
    records, sources = {}, []
    for name, (lat, lon) in places.items():
        params = {'latitude': lat, 'longitude': lon, 'start_date': day, 'end_date': day,
                  'hourly': 'wind_speed_100m,wind_gusts_10m', 'wind_speed_unit': 'ms', 'timezone': 'GMT'}
        url = 'https://archive-api.open-meteo.com/v1/archive?' + urllib.parse.urlencode(params)
        sources.append(url)
        hourly = fetch(url)['hourly']
        i = hourly['time'].index(hour)
        records[name] = {k: hourly[k][i] for k in ('wind_speed_100m','wind_gusts_10m')}
    return {'status': 'context_only', 'units': 'm/s', 'locations': records, 'sources': sources}


def next_tool(done, evidence, model=None):
    remaining = [t for t in TOOLS if t not in done]
    if not remaining:
        return None
    # All hypothesis checks are mandatory; optional LLM chooses their order only.
    if model:
        try:
            prompt = 'Choose exactly one next investigation tool from '+json.dumps(remaining)+'. Return JSON {"tool":"name"}. Evidence: '+json.dumps(evidence)
            body = json.dumps({'model': model, 'prompt': prompt, 'stream': False, 'format': 'json'}).encode()
            selected = json.loads(get_json('http://127.0.0.1:11434/api/generate', body)['response'])['tool']
            if selected in remaining:
                return selected
        except Exception:
            pass
    # Adaptive deterministic priority: investigate wind forecasts sooner after weak wind.
    if 'forecast' in remaining and (evidence.get('wind', {}).get('relative_change') or 0) < -0.2:
        return 'forecast'
    return remaining[0]


def investigate(source, since, model=None, reference_mw=10, weather_fetch=get_json):
    if not finite(reference_mw) or reference_mw <= 0:
        raise ValueError('Reference capacity must be positive')
    prices = source.series('price')
    event = detect(prices, since)
    result = {'status': 'no_event' if event is None else 'investigated', 'event_utc': iso(event) if event is not None else None,
              'evidence': {}, 'trace': [], 'sources': {}, 'limitations': ['Retrospective association, not causation or a trading signal.', 'German generation and DE-LU price zone are not identical geographies.', 'Hourly data; use historical periods before October 2025 for this version.', 'No actual asset generation, balancing, hedges or contracts are modeled.', 'Weather locations are context only; imports and plant outages are not tested.']}
    if event is None:
        result['sources'] = source.sources
        return result
    e = result['evidence']
    e['price'] = compare(prices, event)
    done = []
    while (tool := next_tool(done, e, model)) is not None:
        done.append(tool)
        try:
            if tool == 'weather':
                e[tool] = weather(event, weather_fetch)
            elif tool == 'exposure':
                delta = e['price']['difference']
                e[tool] = {'status':'scenario_only', 'reference_capacity_mw':reference_mw,
                           'one_hour_gross_revenue_delta_eur_at_capacity_factors': {str(f): round(delta*reference_mw*f, 2) for f in (.2,.5,.8)}}
            elif tool == 'forecast':
                actual = combined(source.series('onshore'), source.series('offshore'))
                forecast = combined(source.series('wind_forecast_on'), source.series('wind_forecast_off'))
                error = {t: actual[t]-forecast[t] for t in actual.keys() & forecast.keys()}
                e[tool] = compare(error, event)
                e[tool]['units'] = 'MWh; actual minus published forecast; forecast vintage not verified'
            else:
                e[tool] = compare(combined(*(source.series(n) for n in TOOLS[tool])), event)
                e[tool]['units'] = 'MWh per hour'
        except Exception as exc:
            e[tool] = {'status':'unavailable', 'reason':str(exc)[:300]}
        result['trace'].append({'tool':tool, 'status':e[tool]['status']})
    checks = [('wind', -1), ('solar', -1), ('demand', 1)]
    result['hypotheses'] = {k: ('insufficient_data' if e[k]['status'] != 'ok' or e[k]['relative_change'] is None else
                                 'directionally_consistent' if direction*e[k]['relative_change'] >= .1 else 'not_supported_by_threshold') for k,direction in checks}
    result['conclusion'] = 'The evidence is descriptive; attribution remains unresolved. Review missing factors before making investment decisions.'
    result['sources'] = source.sources
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--start', default='2024-12-09', help='UTC first date to scan')
    p.add_argument('--end', default='2024-12-16', help='UTC exclusive end date')
    p.add_argument('--model', help='Optional local Ollama model for bounded tool ordering')
    p.add_argument('--reference-mw', type=float, default=10)
    p.add_argument('--output', default='report.json')
    a = p.parse_args()
    start, end = timestamp(a.start), timestamp(a.end)
    if not start < end or end > timestamp('2025-10-01') or end-start > 31*86400000:
        p.error('Use a 1–31 day historical window ending by 2025-10-01')
    source = SMARD(start-35*86400000, end)
    report = investigate(source, start, a.model, a.reference_mw)
    Path(a.output).write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
    print(f"{report['status']}: {a.output}")


if __name__ == '__main__':
    main()
