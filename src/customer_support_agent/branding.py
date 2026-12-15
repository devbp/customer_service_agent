"""What the support agent is for: one optional product name used in prompts and app titles.

Set SUPPORT_PRODUCT_NAME in .env (e.g. SUPPORT_PRODUCT_NAME=Acme Smart Home). Unset, every
text stays generic ("customer support"), so the agent works for any set of FAQs.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parents[2] / ".env")

PRODUCT_NAME = os.getenv("SUPPORT_PRODUCT_NAME", "").strip()


def about_product() -> str:
    """' about <product>' for prompts, or '' when no product name is set."""
    return f" about {PRODUCT_NAME}" if PRODUCT_NAME else ""


def for_product() -> str:
    """' for <product>' for prompts, or '' when no product name is set."""
    return f" for {PRODUCT_NAME}" if PRODUCT_NAME else ""


APP_TITLE = f"{PRODUCT_NAME} support chat" if PRODUCT_NAME else "Customer support chat"
