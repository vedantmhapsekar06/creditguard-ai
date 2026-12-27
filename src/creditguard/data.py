"""Download, verify and clean the UCI "Default of Credit Card Clients" dataset."""

import hashlib
import io
import urllib.request
import zipfile

import pandas as pd

from . import config as c

EDUCATION = {1: "Graduate school", 2: "University", 3: "High school"}  # rest -> Other
MARRIAGE = {1: "Married", 2: "Single"}  # rest -> Other
SEX = {1: "Male", 2: "Female"}


def download() -> None:
    """Fetch the raw archive once and check it is the file this project was built on."""
    if not c.RAW_ZIP.exists():
        c.RAW_ZIP.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(c.DATA_URL, timeout=120) as response:
            c.RAW_ZIP.write_bytes(response.read())
    digest = hashlib.sha256(c.RAW_ZIP.read_bytes()).hexdigest()
    if digest != c.DATA_SHA256:
        raise ValueError(f"Unexpected checksum for {c.RAW_ZIP}: {digest}")


def read_raw() -> pd.DataFrame:
    with zipfile.ZipFile(c.RAW_ZIP) as archive:
        content = archive.read(archive.namelist()[0])
    return pd.read_excel(io.BytesIO(content), header=1)


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    """Rename columns, fold undocumented category codes into "Other", drop duplicates.

    The source names the September status PAY_0 and the August one PAY_2; here months run 1-6.
    """
    names = {"ID": "id", "LIMIT_BAL": "limit_bal", "SEX": "sex", "EDUCATION": "education",
             "MARRIAGE": "marriage", "AGE": "age", "default payment next month": c.TARGET,
             "PAY_0": "pay_status_1"}
    names |= {f"PAY_{m}": f"pay_status_{m}" for m in c.MONTHS[1:]}
    names |= {f"BILL_AMT{m}": f"bill_amt_{m}" for m in c.MONTHS}
    names |= {f"PAY_AMT{m}": f"pay_amt_{m}" for m in c.MONTHS}
    df = raw.rename(columns=names)

    # Documented codes are 1-4 (education) and 1-3 (marriage); 0, 5 and 6 are unexplained.
    df["education"] = df["education"].map(EDUCATION).fillna("Other")
    df["marriage"] = df["marriage"].map(MARRIAGE).fillna("Other")
    df["sex"] = df["sex"].map(SEX)

    # Same values in every column except the row id: a copy that could sit on both sides
    # of the train/test split.
    df = df.drop_duplicates(subset=[col for col in df.columns if col != "id"])
    return df.reset_index(drop=True)


def split_flags(df: pd.DataFrame) -> pd.Series:
    """Stratified hold-out split. Stored with the data so that every stage agrees on it."""
    from sklearn.model_selection import train_test_split

    _, test = train_test_split(
        df.index, test_size=c.TEST_SIZE, stratify=df[c.TARGET], random_state=c.SEED
    )
    return pd.Series(df.index.isin(test), index=df.index).map({True: "test", False: "train"})


def prepare() -> pd.DataFrame:
    download()
    df = clean(read_raw())
    df["split"] = split_flags(df)
    c.CLIENTS_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(c.CLIENTS_CSV, index=False, compression={"method": "gzip", "mtime": 0})
    return df


def load() -> pd.DataFrame:
    if not c.CLIENTS_CSV.exists():
        raise FileNotFoundError("Run `python -m creditguard.pipeline data` first.")
    return pd.read_csv(c.CLIENTS_CSV)
