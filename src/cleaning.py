
import re
import string


def clean_duplicates_and_missing(df, split_name):
    initial_count = len(df)

    # Remove rows with missing values
    df = df.dropna(subset=["text", "label"]).copy()
    missing_removed = initial_count - len(df)

    # Remove empty or whitespace only texts
    empty_mask = df["text"].str.strip().eq("")
    empty_removed = empty_mask.sum()
    df = df[~empty_mask].copy()

    # Remove duplicate texts, even if their labels are different
    duplicate_mask = df.duplicated(subset=["text"], keep="first")
    duplicates_removed = duplicate_mask.sum()
    df = df[~duplicate_mask].copy()

    total_removed = initial_count - len(df)

    print(f"\n{split_name}")
    print(f"Initial messages: {initial_count}")
    print(f"Missing values removed: {missing_removed}")
    print(f"Empty texts removed: {empty_removed}")
    print(f"Duplicate texts removed: {duplicates_removed}")
    print(f"Total messages removed: {total_removed}")
    print(f"Remaining messages: {len(df)}")

    return df


def clean_text(text):
    # 1. Convert to lowercase
    text = text.lower()

    # 2. Remove URLs and mentions
    text = re.sub(r"https?://\S+|www\.\S+", "", text)
    text = re.sub(r"@\w+", "", text)

    # 3. Remove punctuation and digits
    text = re.sub(rf"[{re.escape(string.punctuation)}\d]", "", text)

    # 4. Normalize extra whitespace
    text = re.sub(r"\s+", " ", text).strip()

    return text
