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
