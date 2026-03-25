"""
Data loading and preprocessing utilities.

Main responsibilities
---------------------
- Read topic-level Weibo CSV files.
- Standardize column names and parse timestamps.
- Map user types with `UserTypeMapper`.

The returned DataFrame contains at least:
- mid, user_name, verify_typ, publish_time, content
- forward_num, comment_num, like_num
- user_type (mainstream/wemedia/public/government/other)
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Optional

from .user_mapper import UserTypeMapper, map_user_types_batch

logger = logging.getLogger(__name__)

REQUIRED_COLUMNS = [
    "mid",
    "user_name",
    "verify_typ",
    "publish_time",
    "content",
    "forward_num",
    "comment_num",
    "like_num",
]


def _ensure_pandas():
    try:
        import pandas as pd  # type: ignore
    except ImportError as exc:  # pragma: no cover - explicit runtime dependency error
        raise ImportError("pandas is required to load empirical data; please install pandas first") from exc
    return pd


def load_topic_dataset(
    path: Path | str,
    mapper: Optional[UserTypeMapper] = None,
    user_meta_path: Optional[Path | str] = None,
    limit: Optional[int] = None,
    drop_empty: bool = True,
    parse_dates: bool = True,
):
    """
    Load and preprocess a topic-level CSV file.

    Parameters
    ----------
    path : Path | str
        CSV file path
    mapper : UserTypeMapper, optional
        User-type mapper; defaults to the built-in rules
    limit : int, optional
        Read only the first N rows for debugging
    drop_empty : bool
        Whether to drop rows with empty content
    parse_dates : bool
        Whether to parse publish_time as datetime

    Returns
    -------
    pd.DataFrame
    """
    pd = _ensure_pandas()
    path = Path(path)
    mapper = mapper or UserTypeMapper()

    df = pd.read_csv(path, nrows=limit)
    # Remove BOM prefixes from column names.
    df = df.rename(columns={c: c.lstrip("\ufeff") for c in df.columns})

    # Ensure the standard columns exist, filling missing ones with None.
    for col in REQUIRED_COLUMNS:
        if col not in df.columns:
            df[col] = None

    # Optionally backfill verify_typ / user_type from user_meta for sources
    # that do not include authentication fields. user_meta may be CSV or JSONL
    # and is keyed by uid or user_link.
    uid_to_verify: dict[str, str] = {}
    uid_to_user_type: dict[str, str] = {}
    if user_meta_path:
        meta_path = Path(user_meta_path)
        if meta_path.exists():
            uid_to_verify, uid_to_user_type = _load_user_meta(meta_path, pd)
            if ("uid" not in df.columns) and ("user_link" in df.columns or "weibo_link" in df.columns):
                uid_user = df["user_link"].apply(_safe_extract_uid) if "user_link" in df.columns else None
                uid_weibo = df["weibo_link"].apply(_safe_extract_uid) if "weibo_link" in df.columns else None

                if uid_user is None and uid_weibo is None:
                    pass
                elif uid_user is None:
                    df["uid"] = uid_weibo
                elif uid_weibo is None:
                    df["uid"] = uid_user
                else:
                    df["uid"] = uid_user
                    fallback = df["uid"].isna() & uid_weibo.notna()
                    if fallback.any():
                        df.loc[fallback, "uid"] = uid_weibo[fallback]
                        logger.warning(
                            "uid parsing: %d user_link values failed; backfilled from weibo_link",
                            int(fallback.sum()),
                        )
                    missing = df["uid"].isna()
                    if missing.any():
                        logger.warning("uid parsing: still missing %d/%d rows", int(missing.sum()), int(len(df)))

            if "uid" in df.columns and uid_to_verify:
                uid_series = df["uid"].astype(str)
                uid_ok = df["uid"].notna() & (uid_series != "nan") & (uid_series.str.strip() != "")
                verify_missing = df["verify_typ"].isna() | (df["verify_typ"].astype(str).str.strip().isin(["", "unknown"]))
                mask = uid_ok & verify_missing & uid_series.isin(uid_to_verify)
                if mask.any():
                    df.loc[mask, "verify_typ"] = uid_series.map(uid_to_verify)

    if drop_empty:
        df = df[df["content"].notna() & (df["content"].str.strip() != "")]

    if parse_dates:
        # publish_time may mix multiple formats across sources; prefer pandas>=2.0 mixed parsing.
        try:
            df["publish_time"] = pd.to_datetime(df["publish_time"], errors="coerce", format="mixed")
        except TypeError:
            df["publish_time"] = pd.to_datetime(df["publish_time"], errors="coerce")

    # Map user types.
    user_types = map_user_types_batch(
        df["verify_typ"].fillna("unknown").tolist(),
        df["user_name"].fillna("").tolist(),
        mapper=mapper,
    )
    df["user_type"] = user_types

    # If user_meta already provides user_type, treat it as the final override.
    if "uid" in df.columns and uid_to_user_type:
        uid_series = df["uid"].astype(str)
        uid_ok = df["uid"].notna() & (uid_series != "nan") & (uid_series.str.strip() != "")
        mask = uid_ok & uid_series.isin(uid_to_user_type)
        if mask.any():
            df.loc[mask, "user_type"] = uid_series.map(uid_to_user_type)

    return df.reset_index(drop=True)


_UID_RE = re.compile(r"weibo\.com/(?:u/)?(\d+)", re.IGNORECASE)


def _safe_extract_uid(value) -> Optional[str]:
    if value is None:
        return None
    try:
        if str(value) == "nan":
            return None
    except Exception:
        pass
    s = str(value).strip()
    if not s:
        return None
    m = _UID_RE.search(s)
    if not m:
        return None
    return m.group(1)


def _load_user_meta(meta_path: Path, pd):
    """
    Load user metadata from CSV or JSONL and return two mappings:
    - uid -> verify_typ
    - uid -> user_type
    """
    uid_to_verify: dict[str, str] = {}
    uid_to_user_type: dict[str, str] = {}

    def _non_empty_value(v) -> Optional[str]:
        if v is None:
            return None
        s = str(v).strip()
        if not s:
            return None
        if s.lower() == "nan":
            return None
        return s

    def put(rec: dict):
        # Skip failed/error rows so that stringified NaN values do not overwrite valid user_type entries.
        err = _non_empty_value(rec.get("error"))
        if err:
            return
        uid = rec.get("uid") or rec.get("user_id") or rec.get("id")
        if not uid:
            uid = _safe_extract_uid(rec.get("user_link") or rec.get("url") or "")
        uid = str(uid).strip() if uid is not None else ""
        if not uid or uid == "nan":
            return
        vt = _non_empty_value(rec.get("verify_typ") or rec.get("verify_type") or rec.get("verified_type"))
        if vt is not None:
            uid_to_verify[uid] = vt
        ut = _non_empty_value(rec.get("user_type"))
        if ut is not None:
            uid_to_user_type[uid] = ut

    suf = meta_path.suffix.lower()
    if suf == ".jsonl":
        with meta_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                if isinstance(obj, dict):
                    put(obj)
        return uid_to_verify, uid_to_user_type

    # Default to CSV parsing.
    dfm = pd.read_csv(meta_path)
    dfm = dfm.rename(columns={c: c.lstrip("\ufeff") for c in dfm.columns})
    for _, row in dfm.iterrows():
        put(row.to_dict())
    return uid_to_verify, uid_to_user_type
