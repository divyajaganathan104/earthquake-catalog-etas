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
