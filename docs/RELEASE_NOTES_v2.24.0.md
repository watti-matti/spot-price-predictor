# Spot Price Predictor v2.24.0 — SPP makes its own dashboard, in Finnish or English

Until now, getting a dashboard meant finding the file in your language and pasting it into Home Assistant.

## Added

- **SPP makes its dashboard itself**, at `/spp-home` in the sidebar. It is the same four views as the published example, and is updated with SPP.
- **SPP has its own language setting**, Finnish or English. Setup asks for it first. Home Assistant's system language does not matter.
- The third choice, *Ei kojelautaa / No dashboard*, leaves the dashboard out.

## Upgrade notes

- **Nothing appears until you choose.** Go to Settings → Devices & services → Spot Price Predictor → Configure → *🌐 Dashboard language / Kojelaudan kieli*.
- You can then delete a dashboard you pasted earlier. If you have edited yours, keep it: `/spp-home` cannot be edited.
- The charts need `apexcharts-card` from HACS (Frontend), as before.
- **No price model change and no calibration reset.**

## Tests

- `tests/test_own_dashboard.py`, and `tests_ha/`, which runs in CI in a real Home Assistant: Finnish chosen in setup, the language changed, the dashboard removed, and an older installation updated.

## Suomeksi

SPP tekee nyt kojelautansa itse (`/spp-home`), suomeksi tai englanniksi. Valitse kieli kohdassa Asetukset → Laitteet ja palvelut → Spot Price Predictor → Määritä → *🌐 Kojelaudan kieli / Dashboard language*. Aiemmin liittämäsi kojelaudan voit sen jälkeen poistaa.
