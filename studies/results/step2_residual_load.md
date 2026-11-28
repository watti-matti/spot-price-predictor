# Step 2a: Finnish residual load in L2

**Result: does not pass.** The residual-load terms improve cheap hours but make winter and the top-10 % price hours worse, and they push the forecast's own peaks higher.

## The input

Residual load, in GW, is built only from what is known at the forecast origin:

    RL = load proxy − a · ρ · wind capacity − available nuclear

- **Load proxy:**
  - inputs: local hour × workday, heating demand and heating demand², and an annual Fourier term
  - fitted each month on the training window against Fingrid's realised consumption, which is used only as the target
  - temperature is the forecast as issued for each lead day
  - in-sample MAE is about 540 MW
- **Wind:** a times the turbine proxy ρ (issued wind) times the wind capacity at the origin. The factor a is fitted against Fingrid's realised wind (R² 0.84).
- **Available nuclear:** the 180-day reference minus the deficit input. P is the measured sustained deficit held flat, the same as production.

On realised data, price is clearly convex in RL. Since flow-based went live, the median runs from about 2 EUR/MWh in the lowest RL bin to 150 in the highest, steepening above about 4.5 GW.

## Arms

All arms build on the v2.21 recipe `WN+gate_cap_s9_dtl_b3_nwc`, with neighbour wind × FI calm, the day-type profile and the 3-anchor blend. Every RL coefficient is constrained ≥ 0.

| arm | RL columns | price-gated nuclear term |
|---|---|---|
| `_rlp` | z, z², z³ (z standardised, clipped to the training range) | kept |
| `_rlpx` | z, z², z³ | removed: nuclear enters only through RL |
| `_rlsx` | softplus hinges at the training RL quantiles 0.5 / 0.75 / 0.9 | removed |
| `_rlpx_lin` | z only (control: no curvature) | removed |

## Results

- **Method:** issued weather, monthly expanding refit, scored 2024-07 … 2026-11.
- **Scale:** 876 origins, 148,724 hours.
- **Inputs:** held nuclear deficit (P); no bias corrector or L3 in these columns.
- **Reading the table:** each entry is the change against the v2.21 recipe (26.77 overall). A positive t means the arm is better.

| segment | v2.21 recipe | rlp | rlpx | rlsx | rlpx_lin |
|---|--:|--:|--:|--:|--:|
| all hours | 26.77 | −0.9 % (t 1.3) | +0.2 % | +0.4 % | +1.6 % (t −4.1) |
| winter (Nov–Feb) | 30.92 | +1.6 % | +3.7 % (t −2.4) | +4.1 % (t −2.6) | +2.6 % |
| winter 2025/26 | 30.67 | +3.4 % | +7.2 % (t −2.6) | +7.4 % | +4.1 % |
| top-10 % price hours | 65.69 | +2.1 % (t −2.0) | +4.0 % (t −3.0) | +4.5 % (t −3.4) | +2.7 % |
| price < 20 | 18.82 | −4.7 % (t 4.3) | −4.4 % (t 3.6) | −4.3 % | +1.3 % |
| November 2026 | 47.69 | −0.8 % | −0.2 % | +0.2 % | +2.5 % |
| lead days 1–7 | | −0.3 to −1.3 % | −0.4 to +0.7 % | −0.3 to +1.0 % | +0.7 to +2.7 % |

**Bias** (EUR/MWh):

| | v2.21 recipe | rlp | rlpx | rlsx | rlpx_lin |
|---|--:|--:|--:|--:|--:|
| at the forecast's own top-10 % hours | +0.7 | +4.6 | +5.9 | +6.5 | +1.6 |
| at the actual top-10 % hours | −55.0 | −54.5 | −55.0 | −55.1 | −56.4 |

With production L3 (ARp), rlpx is 26.20 against the recipe's 26.22, the same pattern.

**Two caveats:**

- **Backfit not converged:** the RL arms hit the 10-iteration backfit cap. RL carries the temperature-driven load, so the L1 annual curve shrinks (P_week sd from 12.5 to about 5).
- **Short windows mislead:** a two-month smoke run (Oct–Nov 2026) showed rlpx −3.5 %, which did not hold over the full window.

## What it means

1. **The curvature isn't new to the model.** The gated nuclear term and the level-blended shape already give the model most of its convexity. The linear control is worse than the recipe everywhere, while the curved arms win only on cheap hours.
2. **The missing peaks aren't explained by Finnish residual load.** At the actual top-10 % hours, every arm under-forecasts by about 55 EUR/MWh. A steeper Finnish RL curve lifts the forecast on days that turn out not to spike (own-peak bias +0.7 → +6), without catching the days that do. This matches the plan's diagnosis: the November peaks were Estonian coupling on calm days, which a Finnish balance can't see.
3. **Import margin adds nothing measurable as built.** After the flow-based go-live, Fingrid's SE1/SE3 capacity series change sign convention and aren't a usable import capacity. With a fixed Swedish capacity, the margin is a constant minus RL. The one varying capacity, Estlink (reduced 34 % of the time since 2024-11), is a coupling input for Step 3.

## Reproduce

```
python studies/exp_weather_free_l1.py --dump --tag _rl \
  --fits WN+gate_cap_s9_dtl_b3_nwc,WN+gate_cap_s9_dtl_b3_nwc_rlp,WN_cap_s9_dtl_b3_nwc_rlpx,WN_cap_s9_dtl_b3_nwc_rlsx,WN_cap_s9_dtl_b3_nwc_rlpx_lin \
  --ar-fits WN+gate_cap_s9_dtl_b3_nwc,WN_cap_s9_dtl_b3_nwc_rlpx,WN_cap_s9_dtl_b3_nwc_rlsx \
  --issued-weather data_store/fi_weather_issued.parquet
```

Results: `exp_weather_free_l1_rl.json`. The per-hour rows parquet is not committed (65 MB).
