# Reproducibility

The paper's headline design contains 80 common random paths in each of four feedback worlds (640 runs). A further 320 runs cover extended cost-order, equal-capacity, and moderate-spread controls. The event archive contains 960 run records and retained minute, block, queue-service, retarget, operator-state, revenue, and cost traces. `results/headline/` contains compact run-level outputs and verification summaries.

The event archive is maintained separately because its trace files total about 5 GB. It is staged in the Hugging Face bucket linked from the README; the bucket must be marked public before anonymous downloads are available. The compact results in this repository do not constitute a complete event-level replication package.

Coin Metrics' daily Bitcoin fee data were retrieved from the Community API and transformed as described in `DATA_LICENSE.md`. The snapshot is licensed CC BY-NC 4.0 by its provider; attribution and source terms must accompany any reuse. The ASIC/electricity proxy is electricity-only and is not a full mining operating-cost dataset.

The verification records establish consistency with the archived run artifacts and analysis code. They do not validate external economic assumptions or establish Mainnet behavior.
