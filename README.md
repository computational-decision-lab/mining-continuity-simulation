# More Active Capacity, More Concentrated Supply

Research materials for the CAAW 2027 paper, *More Active Capacity, More Concentrated Supply: Cost Dispersion and Mining Continuity under Declining Block Rewards*.

The paper studies short-run operating participation conditional on fixed installed capacity. In the 80-path headline comparison, a threefold cost-spread stress scenario raises mean active capacity mainly by reducing all-idle time, while conditional active-supply concentration also rises. The result is conditional on the model and does not estimate industry-wide costs, long-run investment, or Bitcoin security.

## Contents

- `paper/CAAW2027_Paper.pdf`: 15-page anonymous conference manuscript.
- `paper/CAAW2027_Online_Resource_1.pdf`: supplementary material.
- `paper/`: editable LaTeX sources, bibliography, tables, and figure PDFs.
- `powstudy/`, `scripts/`, `configs/`, `tests/`: simulator, analysis, validation, and plotting code.
- `results/headline/`: run-level summaries and analysis outputs for the 80-path, four-feedback-world headline design.
- `data/`: calibration inputs and public Coin Metrics snapshot, subject to the terms in `DATA_LICENSE.md`.
- Large event-level outputs (960 runs, including minute states, block and queue-service events, costs, and difficulty changes) are staged separately because they total about 5 GB. They do not yet have a public download link; the compact results in this repository remain available and auditable.

The complete event archive is staged in the Hugging Face bucket [CAAW 2027 data archive](https://huggingface.co/buckets/computational-decision-lab/caaw2027-mining-continuity). The bucket must be marked public by its owner before anonymous downloads are available.

## Quick checks

Use Python 3 and install the pinned environment in `requirements-study.txt`. Run the test suite with:

```bash
python -m unittest discover -s tests -v
```

Build the manuscript and supplement from `paper/` with `latexmk` and BibTeX; see `BUILD.md`.

## Scope

The five groups are stylized equipment-owning operators. The model fixes installed capacities and uses a local participation rule; it does not solve investment, ownership change, entry, exit, or strategic equilibrium. The threefold cost ratio is a stress scenario, not an industry calibration. Coin Metrics data are attributed and remain subject to CC BY-NC 4.0. No license is granted here for author-created code or manuscript text; third-party terms remain separate.
