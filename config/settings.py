"""
Central configuration module.

Loads API credentials and project settings
from the environment variables.
"""

import os
from pathlib import Path
from dotenv import load_dotenv


# --------------------------------------------------
# 1. PROJECT ROOT DIRECTORY
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent


# --------------------------------------------------
# 2. LOAD ENVIRONMENT VARIABLES
# --------------------------------------------------

ENV_FILE = BASE_DIR / ".env"

load_dotenv(dotenv_path=ENV_FILE)


# --------------------------------------------------
# 3. API CREDENTIALS
# --------------------------------------------------

EXA_API_KEY = os.getenv("EXA_API_KEY")

APIFY_API_TOKEN = os.getenv("APIFY_API_TOKEN")


# --------------------------------------------------
# 4. PROJECT CONFIGURATION
# --------------------------------------------------

PROJECT_NAME = "Hengseng Sentiment Agent"

EXCHANGES = ["HKEX", "KRX"]

NEWS_PROVIDER = "exa"


# --------------------------------------------------
# 5. DATA DIRECTORIES
# --------------------------------------------------

DATA_DIR = BASE_DIR / "data"

RAW_DATA_DIR = DATA_DIR / "raw"

PROCESSED_DATA_DIR = DATA_DIR / "processed"

REPORTS_DIR = BASE_DIR / "reports"


# --------------------------------------------------
# 6. CREATE REQUIRED DIRECTORIES
# --------------------------------------------------

for directory in [
    RAW_DATA_DIR,
    PROCESSED_DATA_DIR,
    REPORTS_DIR
]:
    directory.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 7. API VALIDATION
# --------------------------------------------------

def validate_api_credentials():

    missing_keys = []

    if not EXA_API_KEY:
        missing_keys.append("EXA_API_KEY")

    if not APIFY_API_TOKEN:
        missing_keys.append("APIFY_API_TOKEN")

    if missing_keys:
        raise EnvironmentError(
            f"Missing API credentials: {', '.join(missing_keys)}"
        )

    return True