"""Central settings: colours, statistical thresholds, constants.
Change a number here and every menu uses the new value."""

APP_TITLE = "FHSIS Morbidity Dashboard"
APP_SUBTITLE = "RHU Trento | Agusan del Sur | Health Informatics Dashboard for Morbidity Monitoring"

PALETTE = {
    "purple": "#6A1B9A", "purple_dark": "#4A148C", "purple_light": "#9C4DCC",
    "yellow": "#F5C518", "yellow_dark": "#C9A000", "yellow_light": "#FFF2B3",
    "green": "#2E7D32", "red": "#C62828", "grey": "#6B5B7B", "text": "#2A1A3A",
}
SEQ_SCALE = [[0, PALETTE["yellow_light"]], [0.5, PALETTE["yellow"]], [1, PALETTE["purple"]]]
DIVERGING = [[0, "#2E5EAA"], [0.5, "#FFFFFF"], [1, "#C62828"]]
COLORS = [PALETTE["purple"], PALETTE["yellow_dark"], PALETTE["purple_light"], "#2A7F8E", "#C62828",
          "#3E0A5C", "#8D6E63", "#2E7D32", "#E67E22", "#7F8C8D"]
TREND_COLORS = {"Increasing": "#C62828", "Declining": "#2E7D32", "Plateau": "#C9A000",
                "Insufficient data": "#9E9E9E", "No cases": "#9E9E9E"}

# ---- Trento (for the online weather request) -----------------------------
TRENTO = {"lat": 8.05, "lon": 126.07, "name": "Trento, Agusan del Sur"}
CENSUS_2020_POPULATION = 54492          # PSA 2020 Census of Population and Housing

# ---- Disease selection (Pareto rule) -------------------------------------
PARETO_DEFAULT = 0.80    # keep diseases that together make up 80 % of all cases
MIN_MONTHS_DEFAULT = 6   # a disease needs >= 6 reported months to have a trend

# ---- Trend classification -------------------------------------------------
ALPHA = 0.05             # Mann-Kendall significance level
PLATEAU_BAND = 1.0       # |slope| below 1 % of the mean per month (about 12 % a year) counts as a plateau
SEX_GAP_PP = 5.0         # a sex difference must also be at least 5 percentage points to be called a pattern
MIN_POINTS_TREND = 6

# ---- Determinant scoring (must match Chapter 3, Table 7) ------------------
WEIGHTS = {"A_eta2": 0.30, "B_mutual_info": 0.30, "C_perm_importance": 0.40}
SELECT_CUTOFF = 0.50
MIN_SELECTED = 2         # at least the two best-scoring attributes are always kept

# ---- Monitoring / reliability --------------------------------------------
ALERT_PCT_DEFAULT = 20   # flag when a month is >20 % above the disease's own average
WAPE_ACCEPT = 20.0       # Lewis (1982) "good" forecast range
MIN_MONTHS_SEASONAL = 24 # fewer months than this = weak seasonal evidence


# ---- weather that comes with a record-level file (one value per reporting period) -----------
# These are compared BY PERIOD only. They are never plotted as a trend or correlated with cases,
# because 2024 and 2025 are whole-year values and 2026 is a single month from another source.
PERIOD_WEATHER_NUMERIC = ["Total Rainfall (mm)", "Mean Daily High (\u00b0C)", "Mean Daily Low (\u00b0C)", "Mean Temperature (\u00b0C)"]
PERIOD_WEATHER_SOURCE = "Weather Source"

# ---- data bundled with the app ------------------------------------------------------------------
# If nothing is uploaded in the sidebar, every .xlsx / .csv file in this folder is loaded instead.
DEFAULT_DATA_DIR = "data"
