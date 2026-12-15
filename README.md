# Assessing periodic variability of AGN light curves
Data analysis project as part of the "Bayesian statistics and data analysis" course at ETHZ in HS26.

We fit AGN light curves from ZTF, Gaia and CRTS with red-noise models with and without a periodic signal, and compare the models with Bayes factors. The method follows [Zhu & Thrane (2020)](https://arxiv.org/abs/2004.10944).

## Setup
Requires [uv](https://docs.astral.sh/uv/). In the project folder, run:

```bash
uv sync
```

## Usage
1. **Download the light curves:** run `import_ztf.ipynb`, `import_crts.ipynb` and `import_gaia_dr4.py` in `notebooks/`. The targets are listed in `src/agn_analysis/targets.py`.
2. **Run the fits:** choose objects, models and surveys at the top of `notebooks/automated_data_analysis_parallelized.py`, then run:
   ```bash
   uv run python notebooks/automated_data_analysis_parallelized.py
   ```
3. **Look at the results:** `notebooks/data_analysis.ipynb` contains the Bayes factors and plots.

Light curves and results are saved in `data/`.

## Files
- `src/agn_analysis/`: code for loading the data, the models, fitting and plotting
- `notebooks/`: data download, fits and analysis
- `presentation/`: slides, built from the main folder with `tectonic slides-main.tex`