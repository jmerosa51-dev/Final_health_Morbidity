"""Menu registry. To add or rename a menu, edit this list only.
Each view module exposes render(ctx)."""
from . import (dashboard, data_quality, decision_support, determinants, forecasting,
               predictive, relationships, trends)

MENUS = [
    ("Dashboard", dashboard),
    ("Determinant Identification", determinants),
    ("Disease Trends", trends),
    ("Demographic Relationships", relationships),
    ("Predictive Model", predictive),
    ("Forecasting", forecasting),
    ("Decision Support", decision_support),
    ("Data Quality", data_quality),
]

# One line per menu, shown in the page header under the menu bar.
MENU_INFO = {
    "Dashboard": "Overview: totals, leading diseases, age and sex, weather by period",
    "Determinant Identification": "Objective 1: which factors are most related to cases",
    "Disease Trends": "Objective 2: major diseases and how they change",
    "Demographic Relationships": "Objective 2: sex and age against disease",
    "Predictive Model": "Objective 3: expected cases from the determinants",
    "Forecasting": "Objective 3: expected cases in the coming months",
    "Decision Support": "Objective 4: where attention should go first",
    "Data Quality": "Cleaning log and control-total checks",
}

# These menus need a month for every case. With a record-level file that has only reporting periods
# they show an explanation instead of a result, so the menu bar marks them.
NEEDS_MONTHS = {"Predictive Model", "Forecasting", "Decision Support"}
