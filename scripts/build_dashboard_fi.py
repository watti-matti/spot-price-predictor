"""Builds the Finnish dashboard from the English one, and SPP's copies.

    python scripts/build_dashboard_fi.py

`docs/yaml_examples/spp_dashboard.yaml` is the source. Only texts are
translated; entities, chart code and layout are copied as they are, so the
two dashboards always show the same data. Change the English file, add the
Finnish text below, and run this script. `tests/test_dashboard_fi.py` fails
when the Finnish file is out of date or a text has no translation.
"""
from __future__ import annotations

from pathlib import Path

EXAMPLES = Path(__file__).resolve().parent.parent / "docs" / "yaml_examples"
SOURCE = EXAMPLES / "spp_dashboard.yaml"
TARGET = EXAMPLES / "spp_dashboard_fi.yaml"

#: The same two files, where SPP reads its own dashboard (dashboard.py).
SHIPPED = EXAMPLES.parents[1] / "custom_components" / "spot_price_predictor" / "dashboards"

HEADER = """\
# ════════════════════════════════════════════════════════════════════════
# Spot Price Predictor — esimerkkinäkymä suomeksi: neljä välilehteä
# Ennuste · Hinta käyttöajan mukaan · DtACI · SE1-termi
# ════════════════════════════════════════════════════════════════════════
#
# Et tarvitse tätä tiedostoa: SPP tekee saman kojelaudan itse, kun valitset
# sen asetuksissa kojelaudan kielen. Käytä tätä, jos haluat muokata sitä.
#
# Käyttöönotto:
#   1. Asenna HACSista (Frontend) kortti apexcharts-card.
#   2. Asetukset → Kojelaudat → Lisää kojelauta → Uusi kojelauta alusta.
#   3. Avaa kojelauta → kynäkuvake → ⋮ → Raakamuotoinen
#      määritysten muokkaus (Raw configuration editor).
#   4. Korvaa koko sisältö tällä tiedostolla ja tallenna.
#
# Näkymä toimii oletusasennuksella. Vaatii version v2.23.1 tai uudemman.
# Aurinkosähkön, myyntihinnan ja DtACI:n tiedot näkyvät vain, jos ne on
# otettu käyttöön integraation asetuksissa.
#
# Puuttuuko kaavio, vaikka tiedot ovat olemassa? Home Assistant on voinut
# lisätä alueen nimen päivityksessä tulleen anturin tunnukseen, esim.
# sensor.koti_spot_price_predictor_pv_power_forecast. Avaa anturi →
# asetukset → entiteetin tunnus (Entity ID) ja poista alueen nimi.
#
# Tiedosto on tehty englanninkielisestä (spp_dashboard.yaml) ohjelmalla
# scripts/build_dashboard_fi.py. Älä muokkaa tätä projektissa käsin.
# ════════════════════════════════════════════════════════════════════════
"""

#: Whole values of title:, name:, text: and label:.
VALUES = {
    "Forecast": "Ennuste",
    "Cost by duration": "Hinta käyttöajan mukaan",
    "SE1 term": "SE1-termi",
    "Now": "Nyt",
    "Electricity price, published and forecast (c/kWh)": "Sähkön hinta, julkaistu ja ennuste (c/kWh)",
    "Price (c/kWh)": "Hinta (c/kWh)",
    "Wind (m/s)": "Tuuli (m/s)",
    "Forecast 7-day average": "Ennusteen 7 päivän keskiarvo",
    "Own price 7-day average (with PV)": "Oman hinnan 7 päivän keskiarvo (aurinkosähkö mukana)",
    "Buy price, forecast (area)": "Ostohinta, ennuste (alue)",
    "Buy price, published": "Ostohinta, julkaistu",
    "Sell price, published": "Myyntihinta, julkaistu",
    "Buy price, forecast": "Ostohinta, ennuste",
    "Sell price, forecast": "Myyntihinta, ennuste",
    "Wind at 120 m (weighted over Finnish wind farms)": "Tuuli 120 m korkeudessa (Suomen tuulipuistoilla painotettu)",
    "Temperature in Finland and your PV power forecast (W)": "Suomen lämpötila ja oman aurinkosähkötehosi ennuste (W)",
    "Temperature (°C)": "Lämpötila (°C)",
    "PV power (W)": "Aurinkosähköteho (W)",
    "Temperature (weighted over Finland)": "Lämpötila (Suomen painotettu keskiarvo)",
    "Your PV power, forecast (hourly mean)": "Oma aurinkosähköteho, ennuste (tuntikeskiarvo)",
    "Temperature and solar irradiance in Finland (forecast inputs)": "Suomen lämpötila ja auringon säteily (ennusteen lähtötiedot)",
    "Solar irradiance (W/m²)": "Auringon säteily (W/m²)",
    "Solar irradiance (weighted over Finland)": "Auringon säteily (Suomen painotettu keskiarvo)",
    "Daily cost by usage duration (c/kWh)": "Päivän hinta käyttöajan mukaan (c/kWh)",
    "Daily cost by usage duration, with PV (c/kWh)": "Päivän hinta käyttöajan mukaan, aurinkosähkö mukana (c/kWh)",
    "Priciest 4 h": "Kalleimmat 4 h",
    "Day average (24 h)": "Päivän keskiarvo (24 h)",
    "Cheapest 8 h": "Halvimmat 8 h",
    "Cheapest 4 h": "Halvimmat 4 h",
    "Cheapest 1 h": "Halvin 1 h",
    "Common scale": "Yhteinen asteikko",
    '"D_cheap(k): days the actual price fell inside the band"': '"D_cheap(k): päivät, joina toteutunut hinta osui vaihteluväliin"',
    '"D_peak(k): days the actual price fell inside the band"': '"D_peak(k): päivät, joina toteutunut hinta osui vaihteluväliin"',
    "days (last 30 at most)": "päiviä (enintään 30 viimeistä)",
    "inside the band": "vaihteluvälin sisällä",
    "outside the band": "vaihteluvälin ulkopuolella",
    '"Band half-width by k (± consumer c/kWh)"': '"Vaihteluvälin puolileveys k:n mukaan (± kuluttajahinta c/kWh)"',
    "Per-k bias EMA  (consumer c/kWh)": "Ennusteen harha k:n mukaan (kuluttajahinta c/kWh)",
    "FI forecast with and without the SE1 term (EUR/MWh)": "Suomen ennuste SE1-termin kanssa ja ilman (EUR/MWh)",
    "Published spot": "Julkaistu spot-hinta",
    "FI forecast without the term": "Suomen ennuste ilman termiä",
    "FI forecast with the term": "Suomen ennuste termin kanssa",
    "SE1 forecast": "SE1-ennuste",
}

#: Texts that read the same in both languages.
SAME = {"Spot Price Predictor", "DtACI", "D_cheap", "D_peak", "± c/kWh", "Spot (EUR/MWh)"}

#: Parts of chart code and text cards, replaced wherever they occur.
PARTS = [
    ("toLocaleDateString(undefined,", "toLocaleDateString('fi-FI',"),
    ("(val === 1 ? ' day' : ' days')", "(val === 1 ? ' päivä' : ' päivää')"),
    # DtACI: key figures
    ("## DtACI Online Calibration  ·  FI bundle", "## DtACI-kalibrointi  ·  Suomi"),
    ("Adaptive conformal inference applied per D(i) order statistic. Updated daily.",
     "Oppii toteutuneista hinnoista, kuinka paljon ennuste voi erehtyä (adaptiivinen konforminen päättely). Päivittyy kerran päivässä."),
    ("| **Target** |", "| **Tavoite** |"),
    ("| **Realized** |", "| **Toteutunut peittävyys** |"),
    ("| **Mean width** |", "| **Keskileveys** |"),
    ("| **Warm** |", "| **Valmiina** |"),
    ('"collecting data"', '"kerätään tietoja"'),
    ('**Daily update:** {{ "updates so far " ~', '**Päivittäinen päivitys:** {{ "päivityksiä tähän mennessä " ~'),
    ('· last scored day {{ last or "none yet" }} ·', '· viimeksi pisteytetty päivä {{ last or "ei vielä" }} ·'),
    ("next update when {{ nxt }} begins (its forecast is recorded)",
     "seuraava päivitys, kun {{ nxt }} alkaa (päivän ennuste on tallessa)"),
    ("status needs v2.22.8", "tilatieto vaatii version v2.22.8"),
    ("no forecast recorded yet: tomorrow's is recorded at the first update before about 13:45, then scored when tomorrow begins",
     "ennustetta ei ole vielä tallessa: huominen tallennetaan ensimmäisessä päivityksessä ennen noin klo 13.45 ja pisteytetään, kun huominen alkaa"),
    # The sensor's own status text is English, so the count is shown instead.
    ('{{ state_attr(e, "dtaci_warmup_status") or "DtACI not enabled yet, or the first cycle has not run." }}',
     '{{ ("vaihteluväli on käytössä " ~ fi.n_warm_instances ~ "/" ~ fi.n_total_instances ~ " tunnusluvulla") if fi else "DtACI ei ole käytössä tai ensimmäistä päivitystä ei ole vielä tehty" }}'),
    ("· reset on {{ cold[:10] }} after a model change", "· aloitettu alusta {{ cold[:10] }}, koska hintamalli muuttui"),
    # DtACI: collecting data
    ("Band half-width chart and diagnostics table", "Vaihteluvälin puolileveys ja diagnostiikkataulukko"),
    ("Charts of days inside and outside the band", "Kaaviot päivistä vaihteluvälin sisällä ja ulkopuolella"),
    ("Bias correction applied to the forecast", "Harhan korjaus käytössä ennusteessa"),
    ("Realized coverage in %", "Toteutunut peittävyys prosentteina"),
    ('Collecting data: {{ n }} {{ "day" if n == 1 else "days" }} scored', 'Kerätään tietoja: {{ n }} {{ "päivä" if n == 1 else "päivää" }} pisteytetty'),
    ("Charts stay hidden until they have data to show.", "Kaaviot tulevat näkyviin, kun niissä on näytettävää."),
    ("| Appears when ready | Scored days | Earliest date |", "| Tulee näkyviin | Pisteytettyjä päiviä | Aikaisintaan |"),
    ("{{ n }} of {{ need }}", "{{ n }} / {{ need }}"),
    ("**The charts need SPP v2.23.1 or later.** They stay hidden on an older release.",
     "**Kaaviot vaativat SPP:n version v2.23.1 tai uudemman.** Vanhemmassa versiossa ne pysyvät piilossa."),
    ("**Bias below is provisional:** measured on", "**Alla oleva harha on alustava:** mitattu"),
    ("of the 7 scored days needed. It is not applied to the forecast yet.",
     "päivältä, kun tarvitaan 7. Sitä ei vielä käytetä ennusteen korjaamiseen."),
    # DtACI: diagnostics table
    ('"Cheap(', '"Halvimmat('),
    ('"Average(24)"', '"Keskiarvo(24)"'),
    ('"Peak(', '"Kalleimmat('),
    ("### D(k) reconciliation diagnostics · FI", "### D(k)-diagnostiikka · Suomi"),
    ("| Metric |", "| Suure |"),
    ("| n_updates |", "| päivityksiä |"),
    ("| warm? |", "| harhan korjaus käytössä? |"),
    ("| coverage % |", "| peittävyys % |"),
    ('"/7 days"', '"/7 päivää"'),
    ("| bias_ema c/kWh |", "| harha c/kWh |"),
    ("| dominant γ |", "| hallitseva γ |"),
    ("| entropy bits |", "| entropia, bittiä |"),
    ("| half-width c/kWh |", "| puolileveys c/kWh |"),
    ("Awaiting first reconciliation cycle. Each forecast/actual day-pair",
     "Odotetaan ensimmäistä pisteytystä. Jokainen päivä, jolta on sekä ennuste että"),
    ("adds one update; full warm-up takes ~14 days.", "toteutunut hinta, lisää yhden päivityksen. Alkuvaihe kestää noin 14 päivää."),
    # DtACI: thresholds
    ("### Threshold reference", "### Raja-arvot"),
    ("| Parameter | OK | Warning | Critical | Source |", "| Suure | Kunnossa | Varoitus | Hälytys | Lähde |"),
    ("| Coverage | ≥ 87 % | 85–87 % | < 85 % > 7 d |", "| Peittävyys | ≥ 87 % | 85–87 % | < 85 % yli 7 pv |"),
    (r"| \|bias_ema\| |", r"| \|harha\| |"),
    ("> 0.05 persist.", "> 0.05 jatkuvasti"),
    ("| Dominant γ |", "| Hallitseva γ |"),
    ("> 0.05 / 10× jump", "> 0.05 / 10× hyppäys"),
    ("| Width ratio | 0.5–2× base |", "| Leveyssuhde | 0.5–2× perustaso |"),
    ("| Weight entropy | < 1.5 bits | 1.5–3 bits | > 3 bits (max ≈ 3.91 for M=15) |",
     "| Painojen entropia | < 1.5 bittiä | 1.5–3 bittiä | > 3 bittiä (enintään ≈ 3.91, kun M=15) |"),
    ("Citations: Gibbs", "Lähteet: Gibbs"),
    # SE1 term
    ("## FI–SE1 coupling term · live score", "## Suomen ja SE1:n kytkentätermi · tulokset käytössä"),
    ('**Mode:** {{ t.get("mode") or "–" }}',
     '**Tila:** {{ {"on": "käytössä", "shadow": "varjotila", "off": "pois"}.get(t.get("mode"), "–") }}'),
    ('**this update:** {{ "applied" if t.get("applied") else "not applied" }}',
     '**tässä päivityksessä:** {{ "laskettu" if t.get("applied") else "ei laskettu" }}'),
    ("Scored since {{", "Pisteytetty alkaen {{"),
    ("({{ days }} days) ·", "({{ days }} päivää) ·"),
    ("forecast day(s) still maturing.", "ennustepäivää odottaa vielä toteutunutta hintaa."),
    ("| Does it help? | Needed | Now | |", "| Onko termistä hyötyä? | Vaatimus | Nyt | |"),
    ("| Scored period | ≥ 28 days | {{ days }} days |", "| Pisteytetty aika | ≥ 28 päivää | {{ days }} päivää |"),
    ("| All hours, MAE change |", "| Kaikki tunnit, MAE:n muutos |"),
    ("| Top hours, MAE change |", "| Kalliit tunnit, MAE:n muutos |"),
    ("| Segment | Hours | MAE without | MAE with | Change | Bias without | Bias with |",
     "| Ryhmä | Tunteja | MAE ilman | MAE kanssa | Muutos | Harha ilman | Harha kanssa |"),
    ('{{ seg | replace("lead_day_", "day ") }}',
     '{{ {"all": "kaikki", "top": "kalliit"}.get(seg, seg | replace("lead_day_", "päivä ")) }}'),
    ('MAE and bias in EUR/MWh against the published spot price; bias = forecast − published. "Top" = hours published at ≥ 123.5 EUR/MWh.',
     'MAE (keskimääräinen virhe) ja harha yksikössä EUR/MWh julkaistuun spot-hintaan verrattuna; harha = ennuste − julkaistu. Kalliit = tunnit, joiden julkaistu hinta on ≥ 123.5 EUR/MWh.'),
]


def build(source: str) -> str:
    """The Finnish dashboard. Raises KeyError for a text without a
    translation and ValueError for a translation that matches nothing."""
    body = source[source.index("\ntitle: ") + 1:]
    used, out = set(), []
    for line in body.split("\n"):
        key, sep, value = line.partition(": ")
        if sep and key.replace("- ", "").strip() in ("title", "name", "text", "label") and value not in SAME:
            used.add(value)
            line = key + sep + VALUES[value]
        out.append(line)
    if unused := set(VALUES) - used:
        raise ValueError(f"no such text in the English dashboard: {sorted(unused)}")
    text = "\n".join(out)
    for english, finnish in PARTS:
        if english not in text:
            raise ValueError(f"no such text in the English dashboard: {english!r}")
        text = text.replace(english, finnish)
    return HEADER + text


if __name__ == "__main__":
    TARGET.write_text(build(SOURCE.read_text(encoding="utf-8")), encoding="utf-8", newline="\n")
    SHIPPED.mkdir(exist_ok=True)
    for file, name in ((SOURCE, "en.yaml"), (TARGET, "fi.yaml")):
        text = file.read_text(encoding="utf-8")
        (SHIPPED / name).write_text(text, encoding="utf-8", newline="\n")
    print(f"wrote {TARGET.name} and {SHIPPED.name}/en.yaml, fi.yaml")
