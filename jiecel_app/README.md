# FHSIS Morbidity Dashboard (RHU Trento)

Run: `pip install -r requirements.txt` then `streamlit run app.py`.

**The app opens with the file in the `data/` folder already loaded** (`Trento_Morbidity_with_Weather_2024-2026.xlsx`). Upload other files in the sidebar to replace it; remove the sidebar files to go back to it. The folder name is `DEFAULT_DATA_DIR` in `config.py`.

## Navigation

The **menu bar is at the top of the sidebar**: one large button per menu, the open menu in solid purple with a yellow edge. The page header under the title shows *Menu n of 8*, the menu name and what it answers, and **Previous / Next buttons** at the bottom of every page walk through the menus in order. With a record-level file (reporting periods, no months) the three menus that need months are marked *(needs monthly data)* in the menu bar and open with an explanation.

Upload your data in the sidebar: **one workbook per year (2024, 2025, 2026) or one workbook with all years**. Years are read from the file name, the sheet names ("JANUARY 2024") or the year written in the sheet header. A flat table with Year, Month, Disease, Age, Sex, Cases columns also works.

## Record-level file with weather (reporting-period mode)

A workbook with one row per case, **Year** and **Reporting Period** columns but no month (for example `Trento_Morbidity_with_Weather_2024-2026.xlsx`) is read by `period_loader.py`. The dashboard then works **by reporting period** (2024, 2025, April 2026):

- Dashboard, Determinant Identification (age group and sex only), Disease Trends (Pareto and counts by period), Demographic Relationships and Data Quality work.
- Trend classification, Predictive Model, Forecasting and Decision Support need months and show a notice instead.
- Weather (total rainfall, mean daily high, mean daily low, mean temperature, weather source) is shown **only as a comparison by period** (`views/weather_period.py`, inside the Dashboard): no trend line and no correlation. Blank values are "not available", never zero, and a period from a different source is marked and not compared.
- If monthly workbooks are uploaded together with a record-level file, the monthly workbooks are used.

## Menus and the objective each one answers (objective numbers as in the revised manuscript; the panel's old Objective 5 is now Objective 4)

| Menu | Objective | What it shows |
|---|---|---|
| Dashboard | - | Overview only: KPIs, trend, yearly totals, Month Explorer (monthly files) or cases by reporting period, one-period explorer and weather by period (record-level files). Determinant scores and forecasts are in their own menus, not repeated here |
| Determinant Identification | 1 | Formula scoring (eta-squared, mutual information, permutation importance), composite, cut-off 0.50, sensitivity, Cramer's V, weather/population |
| Disease Trends | 2 | Pareto selection of major diseases, Increasing / Declining / Plateau per disease, one chart per disease and per year, interpretation by year |
| Demographic Relationships | 2 | Sex vs disease, age vs disease, age x sex pyramid, chi-square + residuals, age-profile clusters |
| Predictive Model | 3 | Cases from determinants (Random Forest, Gradient Boosting) vs baselines, time-based test, what-if |
| Forecasting | 3 | Seasonal naive, linear trend, ARIMA, Prophet with 80% range, hold-out accuracy |
| Decision Support | 4 | Monitoring vs own average, priority table, high months, reliability checklist |
| Data Quality | - | Cleaning log, monthly vs quarterly vs annual check, month coverage |

## Where to edit what

| I want to change... | Edit |
|---|---|
| a threshold (80% Pareto, 0.50 cut-off, weights, plateau band, alpha, colours) | `config.py` |
| how files are read / the year is detected | `fhisis_cleaning.py` (sheet names: `resolve_sheet`), `data_loader.py` |
| how major diseases are chosen | `disease_selection.py` |
| the trend test (Increasing/Declining/Plateau) and the yearly interpretation text | `trends.py` |
| sex/age tests, clustering | `relationships.py`, `clustering.py` |
| determinant scoring formula | `determinants.py` |
| predictive model | `predictive_model.py` |
| forecasting models | `forecasting.py` |
| decision rules | `decision_support.py` |
| weather / population (monthly) | `external_data.py` |
| weather by reporting period (record-level file) | `period_loader.py`, `views/weather_period.py`, `config.py` (PERIOD_WEATHER_*) |
| what a menu displays | `views/<menu>.py` |
| add / rename / reorder a menu | `views/__init__.py` |
| look and feel | `assets/style.css`, `.streamlit/config.toml`, `ui.py` |

Each module can be edited alone; `app.py` only wires the sidebar to the menus.

## Tests

`python -m pytest tests -q` runs unit tests on **synthetic** workbooks (`tests/make_synthetic.py`; random numbers, not real RHU data).
`python tests/smoke_views.py <folder>` runs every menu with stubs in place of Streamlit and Plotly.
`python tests/smoke_app.py [file.xlsx]` runs `app.py` itself once per menu (sidebar, menu bar, router, Previous/Next) with the same stubs; with no file it uses the `data/` folder.

## Notes

- Only monthly sheets are analysed; quarterly and annual sheets are used to cross-check. Adding all three would count every case three times.
- Months not yet reported are left out, not counted as zero.
- Weather (NASA POWER) and population are associations, not proof of cause.
