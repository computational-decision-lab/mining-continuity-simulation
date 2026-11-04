"""Freeze public Coin Metrics daily aggregates, without inferring miner actions."""

import argparse
import csv
import json
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from urllib.parse import urlencode, parse_qsl, urlsplit
from urllib.request import Request, urlopen

BASE_URL = 'https://community-api.coinmetrics.io/v4/timeseries/asset-metrics'
METRICS = ('BlkCnt', 'FeeTotNtv', 'IssTotNtv')


def download_daily(start, end, page_size=1000):
    if page_size < 1 or start >= end:
        raise ValueError('Ordered dates and positive page size required')
    params = dict(assets='btc', metrics=','.join(METRICS), frequency='1d',
                  start_time=start, end_time=end, paging_from='start', page_size=page_size)
    pages, rows = [], []
    while True:
        request = Request(f'{BASE_URL}?{urlencode(params)}',
                          headers={'User-Agent': 'pow-participation-research/1.0'})
        with urlopen(request, timeout=45) as response:
            raw = response.read()
        payload = json.loads(raw)
        if not isinstance(payload.get('data'), list):
            raise ValueError('Response has no data list')
        pages.append(dict(params=params.copy(), response_sha256=sha256(raw).hexdigest(),
                          response_text=raw.decode('utf-8'), row_count=len(payload['data'])))
        rows.extend(payload['data'])
        if not payload.get('next_page_url'):
            break
        params = dict(parse_qsl(urlsplit(payload['next_page_url']).query))
    return rows, pages


def normalize(rows):
    normalized = []
    for row in rows:
        values = {metric: float(row[metric]) for metric in METRICS}
        if row['asset'] != 'btc' or any(value < 0 for value in values.values()):
            raise ValueError('BTC rows and nonnegative metrics required')
        normalized.append(dict(asset='btc', date=row['time'][:10], **values))
    normalized.sort(key=lambda row: row['date'])
    if len({row['date'] for row in normalized}) != len(normalized):
        raise ValueError('Duplicate daily dates')
    return normalized


def summarize(rows):
    fees = [row['FeeTotNtv'] for row in rows]
    blocks = [row['BlkCnt'] for row in rows]
    fee_per_block = [row['FeeTotNtv']/row['BlkCnt'] for row in rows if row['BlkCnt'] > 0]
    def quantile(values, q):
        ordered = sorted(values)
        if not ordered:
            return None
        position = q*(len(ordered)-1)
        low, high = int(position), min(int(position)+1, len(ordered)-1)
        weight = position-low
        return ordered[low]*(1-weight)+ordered[high]*weight
    mean_fee = sum(fees)/len(fees) if fees else None
    mean_blocks = sum(blocks)/len(blocks) if blocks else None
    variance = sum((x-mean_fee)**2 for x in fees)/len(fees) if fees else None
    pairs = list(zip(fees[:-1], fees[1:]))
    covariance = sum((a-mean_fee)*(b-mean_fee) for a,b in pairs)/len(pairs) if pairs else None
    return dict(row_count=len(rows), first_date=rows[0]['date'] if rows else None,
                last_date=rows[-1]['date'] if rows else None,
                total_fee_btc=sum(fees), total_blocks=sum(blocks),
                mean_daily_fee_btc=mean_fee, mean_daily_blocks=mean_blocks,
                fee_sd_btc=variance**0.5 if variance is not None else None,
                fee_p10_btc=quantile(fees,.1), fee_p50_btc=quantile(fees,.5),
                fee_p90_btc=quantile(fees,.9), fee_per_block_p50_btc=quantile(fee_per_block,.5),
                fee_lag1_autocorrelation=covariance/variance if variance and pairs else None)


def write_snapshot(output, rows, pages, start, end):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    normalized = normalize(rows)
    csv_path = output/'btc_daily.csv'
    with csv_path.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=['asset', 'date', *METRICS])
        writer.writeheader()
        writer.writerows(normalized)
    for index, page in enumerate(pages):
        (output/f'page_{index:03d}.json').write_text(page['response_text'], encoding='utf-8')
    manifest = dict(schema_version=1, provider='Coin Metrics community API', endpoint=BASE_URL,
                    asset='btc', metrics=list(METRICS), frequency='1d',
                    requested_start=start, requested_end=end,
                    retrieved_utc=datetime.now(timezone.utc).isoformat(),
                    pages=[{k:v for k,v in page.items() if k!='response_text'} for page in pages],
                    normalized_sha256=sha256(csv_path.read_bytes()).hexdigest(), summary=summarize(normalized),
                    limitations=['daily aggregates do not identify transaction bids, costs or miner actions',
                                 'difficulty unavailable at the unauthenticated endpoint'],
                    terms_url='https://coinmetrics.io/community-data-license/')
    (output/'manifest.json').write_text(json.dumps(manifest, indent=2, sort_keys=True)+'\n', encoding='utf-8')
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--start', default='2015-01-01')
    parser.add_argument('--end', default='2026-10-01')
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    rows, pages = download_daily(args.start, args.end)
    manifest = write_snapshot(args.output, rows, pages, args.start, args.end)
    print(json.dumps({'output':str(args.output), **manifest['summary']}, indent=2))


if __name__ == '__main__':
    main()
