# SKY-Piano wrist proxy (development only)

Run `python evaluation/sky_wrist_proxy.py <local-root>` with NumPy and pandas.
Run `python -m unittest discover -s evaluation -p test_sky_wrist_proxy.py`.

Compares zero, BEM single-attack geometry, training-fold scalar calibration,
and four-feature Huber IRLS (delta 10, 100 iterations). Directory group IDs use
trial directory prefix before `_T2`. Exact onset groups only; unknown-hand
attacks are barriers. Nearest motion frame; 67-1000 ms IOI. Coordinate scale
and negative pitch axis are provisional. No near-onset chord clustering,
force measurement, or independent APF accuracy evaluation. Do not redistribute
local recordings or fitted coefficients. No production model changes.

Local development run: 678 transitions, five directory groups (identity unverified). MAE/RMSE:
zero 10.299779/21.638955; BEM 15.824484/23.234826;
scaled BEM 9.939722/16.260721; Huber 8.495232/14.986945.
Repeated development evaluation, not frozen test evidence. Refs #84.
