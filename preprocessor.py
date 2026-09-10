import re
import pandas as pd


PATTERN = re.compile(
    r'^(\d{1,2}/\d{1,2}/\d{2,4},\s\d{1,2}:\d{2}(?:\s?[APMapm]{2})?\s-\s)',
    re.MULTILINE
)


def preprocess(data, day_first=True):
    """
    Parse WhatsApp exported chat text
    Supports:
    12/08/2026, 21:30 - User: Message

    and

    12/08/2026, 9:30 PM - User: Message
    """

    messages = re.split(PATTERN, data)[1:]

    dates = messages[0::2]
    texts = messages[1::2]

    rows = []

    for date_str, text in zip(dates, texts):

        text = text.strip()

        user_match = re.match(r'^([^:]+):\s(.*)', text, flags=re.S)

        if user_match:
            user = user_match.group(1).strip()
            message = user_match.group(2).strip()
        else:
            user = "group_notification"
            message = text

        rows.append(
            {
                "raw_date": date_str.replace(" - ", "").strip(),
                "user": user,
                "message": message
            }
        )

    df = pd.DataFrame(rows)

    if df.empty:
        return pd.DataFrame()

    df["date"] = pd.to_datetime(
        df["raw_date"],
        dayfirst=day_first,
        errors="coerce"
    )

    df = df.dropna(subset=["date"]).reset_index(drop=True)

    df["only_date"] = df["date"].dt.date

    df["year"] = df["date"].dt.year
    df["month_num"] = df["date"].dt.month
    df["month"] = df["date"].dt.month_name()

    df["day"] = df["date"].dt.day
    df["day_name"] = df["date"].dt.day_name()

    df["hour"] = df["date"].dt.hour
    df["minute"] = df["date"].dt.minute

    periods = []

    for hour in df["hour"]:

        start = f"{hour:02d}"
        end = f"{(hour + 1) % 24:02d}"

        periods.append(f"{start}-{end}")

    df["period"] = periods

    return df