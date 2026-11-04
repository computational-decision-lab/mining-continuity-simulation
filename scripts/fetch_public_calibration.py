#!/usr/bin/env python3
"""Freeze a small public cost-calibration layer for the paper.

The inputs are public ASIC specifications from ASIC Miner Value and monthly
industrial electricity prices from the U.S. Energy Information Administration
(EIA).  The output is a transparent electricity-cost proxy, not a miner-cost
estimate.  Network data and model costs are deliberately kept separate.
"""
from __future__ import annotations

import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "public_calibration"
EIA_URL = (
    "https://api.eia.gov/v2/electricity/retail-sales/data/"
    "?api_key=DEMO_KEY&frequency=monthly&data[0]=price"
    "&facets[sectorid][]=IND&facets[stateid][]=US"
    "&start=2024-01&end=2026-08&sort[0][column]=period"
    "&sort[0][direction]=asc&offset=0&length=5000"
)
ASIC_ROWS = [
    {
        "model": "Bitmain Antminer S19 Pro (110Th)",
        "manufacturer": "Bitmain",
        "hashrate_th_s": 110.0,
        "power_w": 3250.0,
        "efficiency_j_th": 29.545,
        "source_url": "https://www.asicminervalue.com/miners/bitmain/antminer-s19-pro-110th",
    },
    {
        "model": "Bitmain Antminer S21 (200Th)",
        "manufacturer": "Bitmain",
        "hashrate_th_s": 200.0,
        "power_w": 3500.0,
        "efficiency_j_th": 17.5,
        "source_url": "https://www.asicminervalue.com/miners/bitmain/antminer-s21-200th",
    },
    {
        "model": "MicroBT WhatsMiner M60S (186Th)",
        "manufacturer": "MicroBT",
        "hashrate_th_s": 186.0,
        "power_w": 3441.0,
        "efficiency_j_th": 18.5,
        "source_url": "https://www.asicminervalue.com/miners/microbt/whatsminer-m60s",
    },
]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def get_json(url: str) -> dict:
    request = Request(url, headers={"User-Agent": "pow-cost-calibration/1.0"})
    with urlopen(request, timeout=30) as response:
        return json.load(response)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    retrieved = datetime.now(timezone.utc).replace(microsecond=0).isoformat()

    asic_path = OUT / "asic_specs.csv"
    with asic_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(ASIC_ROWS[0]))
        writer.writeheader()
        writer.writerows(ASIC_ROWS)

    payload = get_json(EIA_URL)
    records = payload["response"]["data"]
    electricity_path = OUT / "eia_us_industrial_prices.csv"
    with electricity_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["period", "price_cents_kwh"])
        writer.writeheader()
        for record in records:
            writer.writerow({"period": record["period"], "price_cents_kwh": record["price"]})

    mean_price = sum(float(r["price"]) for r in records) / len(records)
    cost_path = OUT / "electricity_cost_proxy.csv"
    with cost_path.open("w", newline="", encoding="utf-8") as handle:
        fields = ["model", "efficiency_j_th", "price_cents_kwh", "electricity_cost_usd_per_th_day"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in ASIC_ROWS:
            # J/TH * TH/s * 86,400 s/day = J/day; divide by 3.6e6 for kWh.
            # The result is cents per TH/day; divide by 100 to report USD.
            proxy = row["efficiency_j_th"] * mean_price * 0.024 / 100.0
            writer.writerow({
                "model": row["model"],
                "efficiency_j_th": f"{row['efficiency_j_th']:.3f}",
                "price_cents_kwh": f"{mean_price:.6f}",
                "electricity_cost_usd_per_th_day": f"{proxy:.6f}",
            })

    manifest = {
        "retrieved_utc": retrieved,
        "asic_source": "ASIC Miner Value public model pages; specifications are a secondary registry",
        "electricity_source": "U.S. Energy Information Administration, Electricity Retail Sales API",
        "eia_url": EIA_URL,
        "eia_scope": "U.S. total, industrial sector, monthly average price, 2024-01 through 2026-08",
        "proxy_formula": "J/TH * cents/kWh * 0.00024 = USD per TH per day",
        "interpretation": "electricity-only proxy; excludes cooling, labour, hosting, maintenance, financing, curtailment, and contracts",
        "files": {
            path.name: sha256(path)
            for path in (asic_path, electricity_path, cost_path)
        },
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
