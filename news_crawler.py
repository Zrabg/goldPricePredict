import pandas as pd
import yfinance as yf
import os


def fetch_gold_news_yahoo(ticker="GC=F", max_records=50):
    """
    دریافت اخبار اخیر مرتبط با طلا از یاهو فایننس.
    توجه: یاهو فقط اخبار روزهای/هفته‌های اخیر را می‌دهد، نه آرشیو تاریخی دلخواه.
    """
    t = yf.Ticker(ticker)
    news_items = t.news or []

    rows = []
    for item in news_items[:max_records]:
        content = item.get("content", item)  # ساختار پاسخ گاهی nested است
        title = content.get("title") or item.get("title")
        pub_date = content.get("pubDate") or item.get("providerPublishTime")
        url = (content.get("canonicalUrl", {}) or {}).get("url") or item.get("link", "")
        source = (content.get("provider", {}) or {}).get("displayName", "")

        if pub_date is None or title is None:
            continue
        try:
            date = pd.to_datetime(pub_date)
        except Exception:
            continue

        rows.append({"Date": date.normalize(), "Headline": title, "Source": source, "URL": url})

    return pd.DataFrame(rows, columns=["Date", "Headline", "Source", "URL"])


def fetch_news_for_all_dates(dates=None, output_path="data/news_raw.csv"):
    """
    dates دیگر استفاده نمی‌شود (برای سازگاری با فراخوانی‌های قبلی نگه داشته شده)،
    چون یاهو فقط اخبار اخیر می‌دهد، نه بر اساس بازه‌ی دلخواه تاریخی.
    """
    if os.path.exists(output_path):
        print(f"فایل اخبار از قبل موجود است: {output_path} — از کش استفاده می‌شود.")
        return pd.read_csv(output_path, parse_dates=["Date"])

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    news_df = fetch_gold_news_yahoo()
    if news_df.empty:
        print("هیچ خبری دریافت نشد.")
        return news_df

    news_df.drop_duplicates(subset=["Headline"], inplace=True)
    news_df.to_csv(output_path, index=False)
    print(f"مجموع {len(news_df)} خبر ذخیره شد در {output_path}")
    return news_df


if __name__ == "__main__":
    from dataSet import load_local_data

    try:
        df = load_local_data()
        news = fetch_news_for_all_dates(df.index)
        print("\nنمونه اخبار جمع‌آوری شده:")
        print(news.head())
    except Exception as e:
        print(f"خطا در اجرای ماژول اخبار: {e}")