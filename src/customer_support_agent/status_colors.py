"""Ticket colors shared by both GUIs: green when the ticket is closed, red otherwise."""

import pandas as pd
from pandas.io.formats.style import Styler

# Translucent, so the text stays readable in the light and the dark theme.
ROW_COLORS = {"green": "rgba(33, 195, 84, 0.20)", "red": "rgba(255, 75, 75, 0.20)"}
DOTS = {"green": "🟢", "red": "🔴"}


def status_color(status: str) -> str:
    return "green" if status == "closed" else "red"


def status_badge(status: str) -> str:
    """Markdown badge for st.markdown."""
    return f":{status_color(status)}-badge[{status}]"


def status_label(status: str) -> str:
    """Plain text with a colored dot, for table cells that can't be styled."""
    return f"{DOTS[status_color(status)]} {status}"


def color_rows(df: pd.DataFrame) -> Styler:
    """Tint every row by its "status" column."""
    return df.style.apply(
        lambda row: [f"background-color: {ROW_COLORS[status_color(row['status'])]}"] * len(row), axis=1
    )
