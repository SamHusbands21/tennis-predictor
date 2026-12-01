"""
Download historical ATP match data compiled by Jeff Sackmann (tennis_atp).

Each year CSV includes match results, serve statistics, player rankings, and
court surface. We collect from 2000 onward to allow Elo ratings to stabilise
before the 2005 training window starts.

The original repo (github.com/JeffSackmann/tennis_atp) was removed from GitHub
in 2026; its last commit was 712be0c ("thru 8 jun 2026"). The data is now read
from archival mirrors of that final snapshot, tried in order (all three serve
byte-identical files):

  1. github.com/Aneeshers/tennis-sackmann-archive  (atp/ folder)
  2. huggingface.co/datasets/Aneeshers/tennis-sackmann-archive  (same archive)
  3. github.com/Kadantte/tennis_atp pinned to upstream commit 712be0c

Because the snapshot is frozen, results after Sackmann's last match come from
tennis-data.co.uk (see download_all(supplement=True)).

Data by Jeff Sackmann / Tennis Abstract, licensed CC BY-NC-SA 4.0
(https://creativecommons.org/licenses/by-nc-sa/4.0/). Non-commercial use only.
"""

import io
import time
import logging
from datetime import datetime
from pathlib import Path

from typing import Optional

import pandas as pd
import requests

logger = logging.getLogger(__name__)

RAW_DIR = Path(__file__).parents[2] / "data" / "raw" / "sackmann"

# Final upstream commit of JeffSackmann/tennis_atp before the repo was removed.
UPSTREAM_FINAL_COMMIT = "712be0c5ade693cdab9e69c23a71a0edf5a23c44"

# Base URLs under which atp_matches_YYYY.csv can be found, in priority order.
MIRRORS: tuple[str, ...] = (
    "https://raw.githubusercontent.com/Aneeshers/tennis-sackmann-archive/main/atp",
    "https://huggingface.co/datasets/Aneeshers/tennis-sackmann-archive/resolve/main/atp",
    f"https://raw.githubusercontent.com/Kadantte/tennis_atp/{UPSTREAM_FINAL_COMMIT}",
)
BASE_URL = MIRRORS[0]

START_YEAR = 2000
_GITHUB_API_URL = "https://api.github.com/repos/Aneeshers/tennis-sackmann-archive/contents/atp"


def _latest_available_year() -> int:
    """Find the most recent atp_matches_YYYY.csv on the mirrors.

    Lists the primary mirror via the GitHub API; if that fails (rate limit,
    outage), probes each mirror for the current and previous calendar years.
    """
    try:
        r = requests.get(_GITHUB_API_URL, timeout=15)
        r.raise_for_status()
        years = []
        for item in r.json():
            name = item.get("name", "") if isinstance(item, dict) else ""
            if name.startswith("atp_matches_") and name.endswith(".csv"):
                try:
                    years.append(int(name[len("atp_matches_"):-len(".csv")]))
                except ValueError:
                    pass
        if years:
            return max(years)
    except Exception as exc:
        logger.debug(f"Mirror listing failed: {exc}")

    this_year = datetime.now().year
    for year in (this_year, this_year - 1):
        for base in MIRRORS:
            try:
                r = requests.head(f"{base}/atp_matches_{year}.csv", timeout=15, allow_redirects=True)
                if r.ok:
                    return year
            except Exception:
                continue
    return this_year - 1


CURRENT_YEAR = _latest_available_year()

# Approximate day offset from tournament start date per round.
# Used to construct a match date (Sackmann gives only tournament start date).
ROUND_OFFSETS: dict[str, int] = {
    "RR": 0, "R128": 0, "R64": 1, "R32": 2, "R16": 3,
    "QF": 4, "SF": 5, "F": 6, "BR": 5,
}

COLS_KEEP = [
    "tourney_id", "tourney_name", "surface", "tourney_level", "tourney_date",
    "match_num", "winner_id", "winner_name", "winner_hand", "winner_ioc",
    "winner_age", "loser_id", "loser_name", "loser_hand", "loser_ioc",
    "loser_age", "score", "best_of", "round", "minutes",
    "w_ace", "w_df", "w_svpt", "w_1stIn", "w_1stWon", "w_2ndWon",
    "w_SvGms", "w_bpSaved", "w_bpFaced",
    "l_ace", "l_df", "l_svpt", "l_1stIn", "l_1stWon", "l_2ndWon",
    "l_SvGms", "l_bpSaved", "l_bpFaced",
    "winner_rank", "winner_rank_points", "loser_rank", "loser_rank_points",
]

NUMERIC_COLS = [
    "winner_id", "loser_id", "winner_rank", "loser_rank",
    "winner_rank_points", "loser_rank_points", "minutes", "best_of",
    "w_ace", "w_df", "w_svpt", "w_1stIn", "w_1stWon", "w_2ndWon",
    "w_SvGms", "w_bpSaved", "w_bpFaced",
    "l_ace", "l_df", "l_svpt", "l_1stIn", "l_1stWon", "l_2ndWon",
    "l_SvGms", "l_bpSaved", "l_bpFaced",
]


def _year_url(year: int, base: str = BASE_URL) -> str:
    return f"{base}/atp_matches_{year}.csv"


def _fetch_year_csv(year: int, retries: int = 3) -> str:
    """Return the raw CSV text for a year from the first mirror that serves it."""
    errors = []
    for base in MIRRORS:
        url = _year_url(year, base)
        for attempt in range(retries):
            try:
                response = requests.get(url, timeout=60)
                if response.status_code == 404:
                    errors.append(f"{url}: 404")
                    break  # not on this mirror — try the next one
                response.raise_for_status()
                logger.debug(f"  {year} fetched from {base}")
                return response.text
            except Exception as exc:
                errors.append(f"{url}: {exc}")
                if attempt < retries - 1:
                    time.sleep(2 ** attempt)
    raise RuntimeError(f"atp_matches_{year}.csv unavailable on all mirrors: {errors}")


def _download_year(year: int, retries: int = 3) -> pd.DataFrame:
    text = _fetch_year_csv(year, retries=retries)
    df = pd.read_csv(io.StringIO(text), low_memory=False)
    cols = [c for c in COLS_KEEP if c in df.columns]
    df = df[cols].copy()

    # tourney_date is an integer like 20240101 — parse to datetime
    df["tourney_date"] = pd.to_datetime(
        df["tourney_date"].astype(str).str[:8],
        format="%Y%m%d",
        errors="coerce",
    )
    # Approximate match date = tournament start + round offset
    df["round"] = df["round"].fillna("RR").astype(str)
    df["_round_offset"] = df["round"].map(ROUND_OFFSETS).fillna(0).astype(int)
    df["date"] = df["tourney_date"] + pd.to_timedelta(df["_round_offset"], unit="D")
    df = df.drop(columns=["_round_offset"])

    df = df.dropna(subset=["date", "winner_id", "loser_id"])
    df["year"] = year

    for col in NUMERIC_COLS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Drop walkovers and retirements with no score
    df = df[df["score"].notna()]
    df = df[~df["score"].astype(str).str.contains("W/O", na=False)]

    logger.info(f"  Downloaded {year}: {len(df)} matches")
    return df


def _matches_after(
    td_df: pd.DataFrame,
    sackmann_df: pd.DataFrame,
    last_tourney: pd.Timestamp,
    overlap_days: int = 21,
) -> pd.DataFrame:
    """Keep tennis-data rows not already covered by the Sackmann snapshot.

    Tournaments starting before Sackmann's last tourney_date are assumed
    complete there. Rows from the boundary tournaments (tennis-data dates are
    real match dates, so e.g. a Slam's second week falls after last_tourney)
    are dropped when the same player pair already appears in Sackmann's final
    weeks.
    """
    if td_df.empty:
        return td_df
    td_df = td_df[td_df["date"] >= last_tourney]

    recent = sackmann_df[sackmann_df["tourney_date"] >= last_tourney - pd.Timedelta(days=overlap_days)]
    seen = {
        frozenset((int(w), int(l)))
        for w, l in zip(recent["winner_id"], recent["loser_id"])
    }
    pairs = [frozenset((int(w), int(l))) for w, l in zip(td_df["winner_id"], td_df["loser_id"])]
    in_window = td_df["date"] <= last_tourney + pd.Timedelta(days=overlap_days)
    dup = in_window & pd.Series([p in seen for p in pairs], index=td_df.index)
    if dup.any():
        logger.info(f"  Dropped {int(dup.sum())} tennis-data matches already in Sackmann")
    return td_df[~dup]


def download_all(
    start_year: int = START_YEAR,
    end_year: Optional[int] = None,
    force_current: bool = True,
    supplement: bool = True,
) -> pd.DataFrame:
    """
    Download all years from start_year to end_year inclusive from the Sackmann
    tennis_atp mirrors (see MIRRORS), then automatically supplement with
    tennis-data.co.uk for matches after Sackmann's last tournament.

    Args:
        supplement: If True (default), append tennis-data.co.uk rows dated after
                    Sackmann's last tournament.  Set False to use only
                    Sackmann data (e.g. for historical-only backtests).
    """
    if end_year is None:
        end_year = CURRENT_YEAR

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    frames = []

    for year in range(start_year, end_year + 1):
        cache_path = RAW_DIR / f"atp_matches_{year}.csv"
        is_current = year == CURRENT_YEAR
        should_download = not cache_path.exists() or (force_current and is_current)

        if not should_download:
            logger.info(f"  Using cached {cache_path.name}")
            df = pd.read_csv(cache_path, parse_dates=["date", "tourney_date"], low_memory=False)
        else:
            try:
                logger.info(f"  Downloading {year}...")
                df = _download_year(year)
                df.to_csv(cache_path, index=False)
            except Exception as exc:
                logger.warning(f"  Skipping {year}: {exc}")
                if cache_path.exists():
                    logger.warning(f"  Falling back to cached {year}")
                    df = pd.read_csv(cache_path, parse_dates=["date", "tourney_date"], low_memory=False)
                else:
                    continue

        frames.append(df)

    if not frames:
        raise RuntimeError("No ATP match data could be loaded.")

    sackmann_df = pd.concat(frames, ignore_index=True)
    sackmann_df = sackmann_df.sort_values("date").reset_index(drop=True)
    logger.info(f"Sackmann ATP matches loaded: {len(sackmann_df)} (up to {CURRENT_YEAR})")

    # Supplement with tennis-data.co.uk for matches after Sackmann's last
    # tournament. The Sackmann snapshot is frozen mid-season (8 Jun 2026), so
    # this is date-based rather than "the years after Sackmann's last year".
    if supplement:
        last_tourney = sackmann_df["tourney_date"].max()
        supplement_from = last_tourney.year
        current_cal_year = datetime.now().year
        if supplement_from <= current_cal_year:
            logger.info(
                f"Supplementing with tennis-data.co.uk after {last_tourney.date()} "
                f"({supplement_from}–{current_cal_year})..."
            )
            from src.collect.tennis_data_co_uk import (
                build_name_lookup,
                download_supplement,
            )
            name_to_id = build_name_lookup(sackmann_df)
            td_df = download_supplement(
                from_year=supplement_from,
                name_to_id=name_to_id,
                force_current=force_current,
            )
            td_df = _matches_after(td_df, sackmann_df, last_tourney)
            if not td_df.empty:
                logger.info(f"tennis-data.co.uk added {len(td_df)} matches")
                sackmann_df = pd.concat([sackmann_df, td_df], ignore_index=True)
                sackmann_df = sackmann_df.sort_values("date").reset_index(drop=True)
            else:
                logger.warning(
                    f"No tennis-data.co.uk matches after {last_tourney.date()}; "
                    "data ends with the Sackmann snapshot."
                )

    logger.info(f"Total ATP matches loaded: {len(sackmann_df)}")
    return sackmann_df


def load_cached() -> pd.DataFrame:
    """Load all cached year CSVs without re-downloading."""
    frames = []
    for path in sorted(RAW_DIR.glob("atp_matches_*.csv")):
        frames.append(pd.read_csv(path, parse_dates=["date", "tourney_date"], low_memory=False))
    if not frames:
        raise FileNotFoundError(
            f"No cached data found in {RAW_DIR}. Run download_all() first."
        )
    combined = pd.concat(frames, ignore_index=True)
    return combined.sort_values("date").reset_index(drop=True)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    df = download_all()
    print(df.head())
    print(f"\nShape: {df.shape}")
    print(f"Date range: {df['date'].min().date()} → {df['date'].max().date()}")
    print(f"Surfaces:\n{df['surface'].value_counts()}")
    print(f"Tournament levels:\n{df['tourney_level'].value_counts()}")
