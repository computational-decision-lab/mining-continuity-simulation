# Build

## Manuscript

From `paper/`, with TeX Live, `latexmk`, and BibTeX installed:

```bash
latexmk -pdf -interaction=nonstopmode -halt-on-error caaw2027_draft.tex
latexmk -pdf -interaction=nonstopmode -halt-on-error supplement.tex
```

The output is A4. The main paper is 15 pages in this release. The repository keeps the frozen submission PDFs as `CAAW2027_Paper.pdf` and `CAAW2027_Online_Resource_1.pdf`; LaTeX-generated intermediate PDFs and logs are ignored.

## Python environment

Use Python 3 and install the pinned packages:

```bash
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-study.txt
python -m unittest discover -s tests -v
```

The checked-in compact results and data support the headline analysis scripts. Full event-level results are staged separately and do not yet have a public download link; see `REPRODUCIBILITY.md`.

## Pinned headline rerun

After retrieving the archived baseline results into `results/ce_final_20261013/`, build the digest-pinned environment and run the 640-path headline factorial:

```bash
docker build -t caaw-headline:20261103 reproduction
mkdir -p results/reproduction
docker run --rm --network none \
  -v "$PWD:/study:ro" -v "$PWD/results/reproduction:/output" \
  caaw-headline:20261103 \
  python scripts/mechanism_factorial.py --output /output --replicates 80 --workers 3
```

This reruns the specified simulator from frozen inputs; it does not validate the economic assumptions against observed miner behavior.
