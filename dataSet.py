import os
import pandas as pd
import yfinance as yf
from datetime import datetime, timedelta


def download_gold_data(start_date=None, end_date=None, output_path="data/gold_data.csv"):
    if end_date is None:
        end_date = datetime.today().strftime("%Y-%m-%d")
    if start_date is None:
        start_date = (datetime.today() - timedelta(days=365)).strftime("%Y-%m-%d")

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    print(f"در حال دانلود دیتای طلا از {start_date} تا {end_date}...")

    try:
        data = yf.download("GC=F", start=start_date, end=end_date, progress=True, timeout=30)
    except Exception as e:
        print(f"خطای اتصال یا دانلود: {e}")
        raise

    print(f"شکل دیتای دانلود شده: {data.shape}")

    if data.empty:
        raise ValueError("دیتافریم خالیه. اتصال اینترنت، فیلترشکن، یا نسخه yfinance رو چک کن.")

    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)

    data.index.name = "Date"
    data.to_csv(output_path)
    print(f"دیتا با موفقیت ذخیره شد. تعداد ردیف‌ها: {len(data)}")
    return data


def load_local_data(file_path="data/gold_data.csv"):
    """
    بارگذاری دیتای ذخیره شده از فایل CSV. اگر فایل نبود، ابتدا آن را دانلود می‌کند.
    """
    if not os.path.exists(file_path):
        return download_gold_data(output_path=file_path)

    df = pd.read_csv(file_path, index_col=0)
    df.index = pd.to_datetime(df.index, errors="coerce")
    df = df[df.index.notna()]
    df.index.name = "Date"
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


if __name__ == "__main__":
    download_gold_data()