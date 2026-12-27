import os
import logging
import pandas as pd
from datetime import datetime
from dotenv import load_dotenv
from exa_py import Exa

# Load environment variables
load_dotenv()

# Initialize Exa API
EXA_API_KEY = os.getenv("EXA_API_KEY")

if not EXA_API_KEY:
    raise ValueError("EXA_API_KEY not found in .env file")

exa = Exa(api_key=EXA_API_KEY)

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def collect_news(query, num_results=10):
    """
    Collect financial news using Exa API.
    """

    try:
        logger.info(f"Searching news for: {query}")

        response = exa.search_and_contents(
            query,
            type="auto",
            num_results=num_results,
            text=True
        )

        news_data = []

        for result in response.results:

            news_data.append({
                "title": result.title,
                "url": result.url,
                "published_date": getattr(result, "published_date", None),
                "content": getattr(result, "text", None),
                "query": query,
                "collected_at": datetime.now().isoformat()
            })

        return news_data

    except Exception as e:
        logger.error(f"News collection failed: {e}")
        return []


def save_news(news_data):

    if not news_data:
        logger.warning("No news data collected.")
        return

    os.makedirs("data/raw", exist_ok=True)

    df = pd.DataFrame(news_data)

    filename = f"data/raw/news_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"

    df.to_csv(filename, index=False, encoding="utf-8-sig")

    logger.info(f"News saved successfully: {filename}")


if __name__ == "__main__":

    QUERIES = [
        "Hong Kong stock market latest financial news",
        "South Korea stock market latest financial news",
        "Tencent Alibaba HSBC Samsung Electronics SK Hynix stock news"
    ]

    all_news = []

    for query in QUERIES:
        results = collect_news(query, num_results=10)
        all_news.extend(results)

    save_news(all_news)

    logger.info(f"Total news collected: {len(all_news)}")