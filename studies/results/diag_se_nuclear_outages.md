# Swedish prices during Swedish nuclear outages

> **Correction (2026-11-27):** the FI mixture figures in this file use coupling probabilities scored with analysis (realised) weather, which is not known at the origin. With issued weather, the coupling model has no skill and the mixture gains vanish. See `step3_hourly_neighbour_models.md`. The neighbour price figures are unaffected.

**Hypothesis (the user's):** SPP's neighbour prices are simplified, so the Swedish prices are poorly forecast, worst of all when Swedish supply changes. Better neighbour prices would improve the Finnish forecast.

**Short answer:**

- **Swedish prices are poorly forecast, and worst during large outages.** This holds within a season. During a ≥ 2 GW outage, the SE3 forecast error is 66 EUR/MWh in winter against 40–45 with less than 2 GW out, and 27 in summer against 10–17.
- **The Finnish error rises in the same winter hours:** 42 against 27–35.
- **Better neighbour prices would improve Finland a lot.** With actual SE1 and EE prices in the coupling mixture, the Finnish error roughly halves in every outage section.
- **But the outages are not where most of the Finnish error comes from.** The neighbour forecasts are poor in all conditions, so better neighbour models are the lever everywhere, not only during outages.

## Data

- **Outage data:** Swedish nuclear outages come from the Nord Pool UMM messages for SE3. Unit names are mapped to the six reactors (Forsmark 1–3, Ringhals 3–4, Oskarshamn 3); generator messages are summed within a reactor, and each reactor is capped at its capacity.
- **Sections:** sections from realised outages are outcome-defined. Sections from the schedule as known at the forecast origin are labelled as such.
- **Plausibility:** the reconstructed outages match the known long ones. Examples: Oskarshamn 3 from 2025-03 to 2025-11, Ringhals 3 from 2026-05 to 2026-12, Forsmark 3 from 2024-09 to 2025-02.
- **Size:** on average 1.7 GW of the 7 GW fleet was out over 2023–2026, and the quarterly mean reached 3.4 GW in 2026.
- **Price "forecasts":** the neighbour forecast is the price a week earlier (`lag168`), which is what SPP's neighbour terms carry. Forecast hours and origins are those of the harness (2024-07 … 2026-11).

## Within season (realised outage at the target hour)

MAE of the week-earlier price as a forecast; the mean price is in brackets (EUR/MWh).

| zone | season | < 1 GW out | 1–2 GW | ≥ 2 GW |
|---|---|--:|--:|--:|
| SE3 | winter | 40.0 (85) | 45.2 (61) | **66.3 (137)** |
| SE3 | May–Aug | 10.2 (14) | 17.3 (20) | **26.7 (48)** |
| SE1 | winter | 35.0 (60) | 29.5 (27) | 27.4 (31) |
| SE1 | May–Aug | 9.9 (14) | 10.6 (9) | 21.9 (24) |
| EE | winter | 62.9 (145) | 56.8 (92) | **90.2 (144)** |
| EE | May–Aug | 38.2 (100) | 33.6 (65) | 44.8 (61) |
| **FI, v2.21 recipe** | winter | 34.5 (93) | 26.5 (49) | **42.0 (63)** |

**Reading the table:**

- **A large outage raises SE3 prices, and the week-old SE3 price misses most** in those hours.
- **The effect reaches EE but hardly SE1.** SE1 is mostly cut off from SE3 by the binding SE2–SE3 constraint, and SE3 tightness reaches Estonia through SE4 and the Baltic links.
- **Finland is exposed mainly through the EE coupling.** Finland follows SE1 or EE and almost never SE3 directly.
- **Few episodes:** winter ≥ 2 GW covers 4,885 hours, which is only a handful of outage episodes.

## All seasons pooled, with the coupling mixture

Forecast MAE, EUR/MWh:

| section | hours | SE3 lag168 | SE1 lag168 | SE1 model | EE lag168 | EE model | FI recipe | FI mixture with model neighbours | **FI mixture with actual neighbours (ORACLE)** |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| known at origin: outage starts | 6,356 | 28.9 | 24.2 | 18.4 | 52.4 | 47.7 | 27.0 | 27.7 | **11.3** |
| known at origin: outage ends | 14,102 | 28.6 | 19.8 | 19.4 | 50.4 | 46.0 | 23.2 | 25.8 | **14.3** |
| known at origin: no change | 128,266 | 35.5 | 23.8 | 18.0 | 56.9 | 48.0 | 27.1 | 26.8 | **13.3** |
| realised ≥ 2 GW out | 78,081 | 34.8 | 22.8 | 17.4 | 54.1 | 46.9 | 25.8 | 25.8 | **12.8** |

- **Pooled, outages look harmless:** pooled over seasons, the outage-start sections even look easier. Planned outages are mostly in summer, when prices and errors are low, so pooling hides the effect the within-season table shows.
- **Correlation:** the Finnish recipe error correlates +0.29 with the week-old forecast error of each of SE1, SE3 and EE.
- **FI columns:** they cover only the hours that have coupling probabilities (2025-07 onwards).

## Consequence for Step 3

- **SE1 and EE models:** both neighbour price models should be hourly and driven by their own markets. The model columns above are day-level only, and they already beat the week-old price by 15–25 % (SE1) and 13–16 % (EE).
- **Outage input:** Swedish nuclear availability, known from UMM at the origin, belongs in the EE and SE3 price models, not in the Finnish model directly. Step 1's residual test of SE3 UMM against the Finnish residual found nothing, which fits: the effect reaches Finland through the coupled neighbour price.
- **Outage checks:** score the Swedish-outage sections separately, by season, as above.

Reproduce: `python studies/diag_se_nuclear_outages.py COUPLING_PROBS` (probabilities from `exp_coupling_state.py --dump`).
