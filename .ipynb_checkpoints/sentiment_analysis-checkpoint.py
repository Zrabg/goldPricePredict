import pandas as pd
import requests
import json
import time
import os
from dotenv import load_dotenv

load_dotenv()  # می‌خواند از فایل .env کنار همین اسکریپت‌ها

GAPGPT_API_KEY = os.environ.get("GAPGPT_API_KEY")
GAPGPT_BASE_URL = os.environ.get("GAPGPT_BASE_URL", "https://api.gapgpt.app/v1").rstrip("/") + "/chat/completions"
MODEL_NAME = os.environ.get("MODEL_NAME", "gpt-4o-mini")

if not GAPGPT_API_KEY:
    raise ValueError("GAPGPT_API_KEY در فایل .env تنظیم نشده است.")

SENTIMENT_PROMPT = """You are a financial news analyst specialized in gold markets.
Given the news headline below, output ONLY a JSON object (no extra text) with:
- "score": a float from -1.0 (very bearish for gold) to +1.0 (very bullish for gold), 0 means neutral/no impact
- "reason": a short one-sentence reason in Persian

Headline: "{headline}"

JSON:"""


def score_headline(headline, model=None, retries=3):
    """
    یک تیتر خبر را به LLM می‌دهد و امتیاز -1 تا +1 به همراه دلیل کوتاه برمی‌گرداند
    """
    model = model or MODEL_NAME
    headers = {
        "Authorization": f"Bearer {GAPGPT_API_KEY}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": SENTIMENT_PROMPT.format(headline=headline)}],
        "temperature": 0,
        "max_tokens": 150,
    }

    for attempt in range(retries):
        try:
            resp = requests.post(GAPGPT_BASE_URL, headers=headers, json=payload, timeout=30)
            resp.raise_for_status()
            content = resp.json()["choices"][0]["message"]["content"]
            content = content.strip().strip("```json").strip("```").strip()
            parsed = json.loads(content)
            return float(parsed.get("score", 0.0)), parsed.get("reason", "")
        except Exception as e:
            print(f"تلاش {attempt + 1} ناموفق برای تیتر '{headline[:40]}...': {e}")
            time.sleep(2)

    # اگر بعد از چند تلاش هم جواب نگرفتیم، امتیاز خنثی برمی‌گردانیم
    return 0.0, "خطا در دریافت امتیاز"


def score_news_dataframe(news_df, headline_col="Headline", cache_path="data/news_scored.csv"):
    """
    به تمام سطرهای دیتافریم اخبار امتیاز احساسات اضافه می‌کند.
    نتیجه کش می‌شود چون هر بار صدا زدن API هزینه و زمان دارد.
    """
    if os.path.exists(cache_path):
        print(f"نسخه امتیازدهی‌شده از قبل موجود است: {cache_path}")
        return pd.read_csv(cache_path, parse_dates=["Date"])

    scores, reasons = [], []
    for i, headline in enumerate(news_df[headline_col]):
        score, reason = score_headline(headline)
        scores.append(score)
        reasons.append(reason)
        if (i + 1) % 10 == 0:
            print(f"{i + 1}/{len(news_df)} خبر امتیازدهی شد")

    news_df = news_df.copy()
    news_df["sentiment_score"] = scores
    news_df["sentiment_reason"] = reasons

    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    news_df.to_csv(cache_path, index=False)
    return news_df


def aggregate_daily_sentiment(scored_news_df, date_col="Date"):
    """
    امتیازهای چند خبر در یک روز را با میانگین به یک عدد در روز تبدیل می‌کند
    """
    daily = scored_news_df.groupby(date_col)["sentiment_score"].mean().reset_index()
    daily.rename(columns={"sentiment_score": "daily_sentiment"}, inplace=True)
    return daily


def generate_explanation(price_summary, sentiment_summary, predicted_price, model=None):
    """
    یک توضیح متنی طبیعی برای پیش‌بینی نهایی تولید می‌کند
    price_summary و sentiment_summary باید رشته‌های کوتاه توصیفی باشند
    """
    model = model or MODEL_NAME
    prompt = f"""شما یک تحلیلگر بازار طلا هستید. با توجه به اطلاعات زیر یک توضیح کوتاه
و روان به فارسی (حداکثر ۳ جمله) درباره پیش‌بینی قیمت طلا بنویسید:

روند اخیر قیمت: {price_summary}
وضعیت احساسات اخبار اخیر: {sentiment_summary}
قیمت پیش‌بینی‌شده برای روز بعد: {predicted_price:.2f} دلار

توضیح:"""

    headers = {
        "Authorization": f"Bearer {GAPGPT_API_KEY}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.4,
        "max_tokens": 200,
    }
    try:
        resp = requests.post(GAPGPT_BASE_URL, headers=headers, json=payload, timeout=30)
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"].strip()
    except Exception as e:
        return f"(خطا در تولید توضیح: {e})"
