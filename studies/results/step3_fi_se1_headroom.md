# Step 3: the FI–SE1 term weighted by transfer headroom

**Result: no improvement. Not adopted.**
- **What was tested:** whether import capacity, Finnish nuclear outages and the latest separation, all known at the origin, should set the weight of the FI–SE1 term.
- **Overall:** on the holdout the weighting makes the term slightly weaker on all hours: −2.4 % against −3.8 % without it, against the recipe with L3.
- **Peaks:** the top-10 % hours stay 6–12 % worse than the recipe. In the selection window the weighting overfits, with winter +7 % and top-10 % hours +21 %.

## New data

| source | content | issue-time handling |
|---|---|---|
| Nord Pool UMM, transmission (`market_umm_transmission.parquet`) | 15,550 messages, all versions with publication times. Finnish borders: SE1→FI 85, SE3→FI 100, FI→SE1 117, FI→SE3 343, FI→EE 66, EE→FI 69 | `as_known_at(origin)`. Installed capacity is the latest in a known message: SE1→FI 1,500 MW, then 1,900 MW from late 2025. The available capacity at each target hour is installed minus the largest reduction in force. |
| ENTSO-E A11 physical flows (`market_flows.parquet`) | SE1↔FI, SE3↔FI, NO4↔FI, FI↔EE, hourly from 2023 | realised, so known only up to the origin; used for checks only |

Fetch: `python studies/fetch_market_history.py --key-file <.env> --only umm_tx,flows`

## Inputs and forms (`exp_fi_se1_headroom.py`)

**Inputs**, for each target hour, known at the 06 UTC origin:
- `cap_in`: available import capacity SE1→FI plus SE3→FI. The mean was 1.9 GW in 2024, 2.2 GW in 2025 and 2.9 GW in 2026.
- `cap_ee`: available FI→EE export capacity.
- `fi_nuc_out`: Finnish nuclear unavailable, from the production UMM.
- `gap_prev`: FI − SE1 at the same hour of the latest published day.

**Forms.** FI = R + d·g with d = S1 − R:
- `gap`: g = b0 + b1·lead + b2·|d|/100 (the earlier best)
- `head`: `gap` plus d × each headroom input
- `head_l`: `head` plus the headroom inputs × lead

**Protocol:** the same as `step3_fi_se1_term.md`.

## Results (change against the base, DM t)

| arm | selection all | selection top-10 % | holdout all | holdout winter | holdout top-10 % | holdout lead day 1 |
|---|--:|--:|--:|--:|--:|--:|
| recipe + L3, MAE | 27.04 | 64.29 | 25.82 | 30.40 | 56.70 | 17.11 |
| + `gap` | **−5.0 %** (t 4.7) | +8.3 % | **−3.8 %** (t 4.5) | −2.5 % | +8.7 % | −0.5 % |
| + `head` | +0.8 % | +21.7 % | −2.4 % (t 2.5) | −1.6 % | +6.7 % | +2.9 % |
| + `head_l` | +1.9 % | +24.7 % | −2.3 % | −1.1 % | +6.8 % | +3.2 % |

The same holds against the recipe without L3. The peak-guard rule rejects every arm.

## Why headroom does not fix the peaks

These are realised quantities, so the check below is a labelled measurement, not a model input.

- **In the top-10 % hours Finland is far above SE1.** The realised FI − SE1 gap is +83 EUR/MWh, against +12 in other hours, and 87 % of these hours are separated.
- **The forecasts already know that Finland will be above SE1** (S1 − R = −61 on average). The term still pulls the forecast down by the fitted fraction g of that gap. Even a small g costs a lot when the gap is 60–80 EUR/MWh.
- **Headroom has the expected sign but is weak:**
  - with the lowest quarter of import capacity the realised gap averages 29 EUR/MWh, against 11 in the highest quarter
  - but the peak hours are not concentrated in low-capacity hours
  - Finnish nuclear outages show no clear pattern
- **What separates the prices in the peaks** is Finland's own demand against its wind and nuclear output, with the import lines full at their normal capacity. Line outages are not the main cause.
- **The previous day's separation helps somewhat:** the top quarter of |gap_prev| has a 32 EUR/MWh gap and 18 % top-10 % hours. But it correlates only 0.20 with the target-hour gap.

## Consequence

- **The direction of the disagreement carries the information.**
  - When the recipe is far above SE1, Finland is short and importing at the limit. The SE1 forecast should then have almost no weight.
  - When the two are close, or SE1 is above the recipe, the link holds the prices together and the SE1 forecast is useful.
- **Candidate form:** an asymmetric smooth weight, g falling smoothly as (R − S1) grows positive, for example through a softplus. It needs no capacity data and no threshold.
- **Capacity data stays in the store:** the UMM transmission messages may still matter for rare long outages of Aurora, Fenno-Skan or Estlink. Those should be evaluated by sections known at the origin, as with the nuclear UMM.

## Reproduce

```
python studies/fetch_market_history.py --key-file <.env> --only umm_tx,flows
python studies/exp_fi_se1_headroom.py
```

Results: `exp_fi_se1_headroom.json`. The rows parquet and the data store are not committed.
