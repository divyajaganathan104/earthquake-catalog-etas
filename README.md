# earthquake-catalog-etas
Modern earthquake response depends on statistical forecasts of aftershocks, that assume that seismic catalogs contain most triggering events. In reality, small earthquakes are frequently missing due to catalog saturation after major shocks. This project asks: How does the absence of small earthquakes affect forecasts produced by the Hawkes process?

This project implements a spatio-temporal ETAS model with temporal (Omori-Utsu), spatial (power-law), and magnitude kernels. It does not include covariates.
Forecast performance is evaluated using:
forecast/actual ratio for 1-day and 7-day
forecasting windows
Poisson log-likelihood of the 1-day forecasts
Root Mean Square Error (RMSE) as a secondary measure

Procedure:
Download earthquake catalogs from the USGS for Southern California. Convert times to days and coordinates to kilometers.
Keep the original catalog as the control.
Create incomplete catalogs by simulating sensors missing small earthquakes after every M > 4.0 event, at 4 severeties and 2 recovery times. Repeat each 3 times.
Create 2 more catalogs with fixed cutoffs (M>3.0 and M>3.5)
Fit the ETAS model to each catalog using maximum likelihood (2014-2017):
λ(t, x, y) = μ·u(x, y) + Σ K · 10^{α(m − 2.5)} · (Δt + c)^{−p} · f(distance)
Generate conditional forecasts for 1-day and 7-day intervals for 2018-2021.
Compare every forecast to the original catalog using forecast / actual, log-likelihood, and RMSE.
Calculate 95% intervals by resampling 4-week blocks 2,000 times.

# How To Run:
Start here: open `aftershock_etas_study.m` in MATLAB. It is the main (and only) program.

Requires MATLAB. No toolboxes are needed.

1. Click the green Code button, then Download ZIP, and unzip it.
2. Open the unzipped folder in MATLAB. Keep `aftershock_etas_study.m` and `socal_M25_2010_2025.csv` in the same folder.
3. In the Command Window, run:

```matlab
aftershock_etas_study('smoke')   % short check, about 1 minute
aftershock_etas_study            % main analysis, about 7 minutes
```

Each run saves a results CSV, four figures (PNG), and a checkpoint file. If a run is interrupted, running the same command again reuses the finished fits.


| File                      | Contents         |
| `aftershock_etas_study.m` | **Main program** |
| `socal_M25_2010_2025.csv` | USGS catalog, M >= 2.5, 2010-2025 |
| `results_quick.csv` | Results from the main analysis |
| `fig1_effect_quick.png` | Forecast ratio and log-likelihood vs. missing earthquakes (%) |
| `fig2_pred_vs_obs_quick.png` | Forecasted vs. actual weekly earthquake count |
| `fig3_timeline_quick.png` | Weekly earthquake count vs. time (2018-2021) |
| `fig4_parameters_quick.png` | ETAS model parameters vs. missing earthquakes (%) |
