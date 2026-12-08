# v2.22.1 — the Fingrid key is labelled recommended

## Changed: the setup screens say what the Fingrid key is worth

The Fingrid API key was labelled "optional", and the setup step said it
"adds nuclear production information". That undersold it. Without a key:

- **The nuclear term never activates.** The model assumes all nuclear
  units are running. On the Nov–Dec 2026 holdout, while the fleet was
  short, that term cut the forecast error by 11.6 %.
- **Fingrid's day-ahead consumption, wind and solar forecasts are not
  fetched.**

## Now

- **The labels say recommended** on both the setup screen and the
  integration's settings ("suositeltu" in Finnish).
- **The setup step says what the key supplies** and what is lost
  without it. The key is free from data.fingrid.fi.
- **The key stays optional.** An empty field is still accepted and works
  as before.
- **No ENTSO-E key field.** Nothing in the integration uses ENTSO-E
  data; the ENTSO-E sources tested for v2.21.0 added nothing.

(#9)

## Upgrade notes

- No model change. The bias corrector and DtACI calibration carry over
  from v2.22.0.
- No configuration, entity or service changes. An existing key keeps
  working. To add one, open the integration and choose **Configure**.
- The repository also gains three research studies (#9). They change
  nothing in the installed integration.
