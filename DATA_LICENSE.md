# Data attribution and reuse

Creator: **Coin Metrics**. Dataset: **Community Network Data, Bitcoin daily asset metrics**, snapshot retrieved 13 October 2026. Endpoint: https://community-api.coinmetrics.io/v4/timeseries/asset-metrics. Fields: BlkCnt, FeeTotNtv, IssTotNtv. Observations: 2015-01-01–2026-10-01, 4,292 days. Transform: total daily native fees divided by 144; chronological splitting and bounded moving-block resampling.

Coin Metrics' public network-data archive at https://github.com/coinmetrics/data states that its data are generated from the Community API and released under **Creative Commons Attribution-NonCommercial 4.0 International (CC BY-NC 4.0)**. Licence terms: https://creativecommons.org/licenses/by-nc/4.0/.

This package attributes the source and identifies the normalization and simulation transformations. It makes no claim that Coin Metrics endorses the model or paper. The fee snapshot remains subject to those source terms. Software, numerical results and official template files are separate objects; the data do not acquire a software licence through inclusion in this archive. Any public deposit must retain attribution and source terms. No private data are included.
