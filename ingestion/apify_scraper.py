
import os
import logging
import pandas as pd

from pathlib import Path
from dotenv import load_dotenv
from apify_client import ApifyClient


# -----------------------------------------
# 1. Configuration
# -----------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

load_dotenv(BASE_DIR / ".env")

APIFY_API_TOKEN = os.getenv("APIFY_API_TOKEN")
APIFY_ACTOR_ID = os.getenv("APIFY_ACTOR_ID")

OUTPUT_DIR = BASE_DIR / "data" / "raw"
OUTPUT_FILE = OUTPUT_DIR / "lihkg_discussions.csv"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# -----------------------------------------
# 2. Initialize Apify
# -----------------------------------------

def get_apify_client():

    if not APIFY_API_TOKEN:
        raise ValueError("Missing APIFY_API_TOKEN in .env")

    if not APIFY_ACTOR_ID:
        raise ValueError("Missing APIFY_ACTOR_ID in .env")

    return ApifyClient(APIFY_API_TOKEN)


# -----------------------------------------
# 3. Collect LIHKG discussions
# -----------------------------------------

def scrape_lihkg():

    client = get_apify_client()

    # Input based on our successful Apify test
    run_input = {
        "mode": "search",
        "maxItems": 10,
        "maxReplies": 20,
        "keywords": [
            "Tencent"
        ],
        "order": "desc_reply_time"
    }

    logger.info("Starting LIHKG scraper...")

    run = client.actor(APIFY_ACTOR_ID).call(
        run_input=run_input
    )

    if not run:
        raise RuntimeError("Apify actor execution failed.")

    dataset_id = run.default_dataset_id

    if not dataset_id:
        raise RuntimeError("No dataset ID returned.")

    # Retrieve scraped records
    dataset = client.dataset(dataset_id)

    results = dataset.list_items(clean=True).items

    logger.info("Collected %d records.", len(results))

    return results


# -----------------------------------------
# 4. Save discussions
# -----------------------------------------

def save_discussions(results):

    if not results:
        logger.warning("No discussion records collected.")
        return

    new_df = pd.DataFrame(results)

    if OUTPUT_FILE.exists():

        old_df = pd.read_csv(OUTPUT_FILE)

        combined_df = pd.concat(
            [old_df, new_df],
            ignore_index=True
        )

    else:
        combined_df = new_df

    # Remove duplicate threads
    if "thread_id" in combined_df.columns:

        combined_df = combined_df.drop_duplicates(
            subset=["thread_id"],
            keep="last"
        )

    combined_df.to_csv(
        OUTPUT_FILE,
        index=False,
        encoding="utf-8-sig"
    )

    logger.info("Saved %d unique records.", len(combined_df))
    logger.info("Output: %s", OUTPUT_FILE)


# -----------------------------------------
# 5. Main execution
# -----------------------------------------

def main():

    try:

        results = scrape_lihkg()

        save_discussions(results)

        print("\nLIHKG collection completed!")

    except Exception:

        logger.exception("LIHKG collection failed.")


if __name__ == "__main__":
    main()
