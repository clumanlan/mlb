"""
Historical player-prop odds backfill from The Odds API, for real-odds
backtests. One season at a time, any set of prop markets.

Credits reset on the 1st of every month and don't roll over, so this is
meant to be re-run each month during the off-season. It resumes from S3,
the record of what's already been paid for: each (market, date) is bought
once, and a date only requests the markets it's still missing. It stops
before dipping into --reserve.

Per date: list games (10 credits), cross-check the count against
raw_data/games/schedule/{year}/ BEFORE spending on props, then 10 credits
per market per game. A day whose listing doesn't match the schedule is
logged and skipped, not paid for. Each market is written to its own
raw_data/odds/historical/{market}/{year}/{date}.parquet as soon as the
date is fetched, so a crash costs at most the in-flight day.

One-off backfill script, not a Lambda. Run from repo root, e.g.:
    python src/data/scripts/backfill/historical_props.py --markets batter_hits
    python src/data/scripts/backfill/historical_props.py --markets pitcher_walks pitcher_outs
Requires AWS credentials with read access to SSM /mlb/odds-api/api-key.
"""
import argparse
import logging
import os
import sys
from collections import OrderedDict

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../modules"))

PLAN_LIMIT = 20_000
DEFAULT_RESERVE = 500
COMPLETED_STATUSES = {"Final", "Completed Early", "Completed Early: Rain"}
BUCKET = "mlbdk"
PROP_COLUMNS = ["date", "market", "event_id", "away_team", "home_team", "commence_time",
                "player_name", "side", "line", "price", "bookmaker"]

logger = logging.getLogger(__name__)


def expected_games_by_date(schedule):
    done = schedule[(schedule.game_type == "R") & (schedule.status.isin(COMPLETED_STATUSES))]
    done = done.drop_duplicates("game_id", keep="last")
    return {str(d): int(n) for d, n in done.groupby("game_date").size().items()}


def s3_prefix_for(market, year):
    return f"raw_data/odds/historical/{market}/{year}/"


def s3_key_for(market, date):
    return f"{s3_prefix_for(market, date[:4])}{date}.parquet"


def saved_dates_from_keys(keys):
    return {k.rsplit("/", 1)[-1].removesuffix(".parquet") for k in keys}


def missing_markets_by_date(expected, saved_by_market, markets):
    todo = OrderedDict()
    for date in sorted(expected):
        missing = [m for m in markets if date not in saved_by_market.get(m, set())]
        if missing:
            todo[date] = missing
    return todo


def day_cost(n_games, n_markets=1):
    return 10 + 10 * n_markets * n_games


def has_budget_for(n_games, n_markets, used, limit=PLAN_LIMIT, reserve=DEFAULT_RESERVE):
    return limit - used - day_cost(n_games, n_markets) >= reserve


def listing_matches_schedule(n_listed, n_expected):
    return n_listed >= n_expected - 1


def flatten_props_by_market(date, game_props, markets):
    """One flat frame per requested market: one row per (player, side,
    bookmaker). A market with no lines still gets an empty frame with the
    full schema, so it can be saved and recorded as paid-for."""
    rows = {m: [] for m in markets}
    for entry in game_props:
        game = entry["game"]
        for bookmaker in entry["props"].get("bookmakers", []):
            for market in bookmaker.get("markets", []):
                if market["key"] not in rows:
                    continue
                for outcome in market["outcomes"]:
                    rows[market["key"]].append({
                        "date": date,
                        "market": market["key"],
                        "event_id": game["id"],
                        "away_team": game["away_team"],
                        "home_team": game["home_team"],
                        "commence_time": game["commence_time"],
                        "player_name": outcome.get("description"),
                        "side": outcome["name"],
                        "line": outcome.get("point"),
                        "price": outcome["price"],
                        "bookmaker": bookmaker["key"],
                    })
    return {m: pd.DataFrame(r, columns=PROP_COLUMNS) for m, r in rows.items()}


def _get_api_key():
    import boto3
    ssm = boto3.client("ssm", region_name="us-east-2")
    return ssm.get_parameter(Name="/mlb/odds-api/api-key", WithDecryption=True)["Parameter"]["Value"]


def main(markets, year, reserve):
    import awswrangler as wr
    from odds_fetch import get_all_historical_player_props, get_historical_games, get_last_usage

    api_key = _get_api_key()
    schedule = wr.s3.read_parquet(
        f"s3://{BUCKET}/raw_data/games/schedule/{year}/",
        columns=["game_id", "game_date", "game_type", "status"],
    )
    expected = expected_games_by_date(schedule)
    saved = {m: saved_dates_from_keys(wr.s3.list_objects(f"s3://{BUCKET}/{s3_prefix_for(m, year)}"))
             for m in markets}
    todo = missing_markets_by_date(expected, saved, markets)
    logger.info(f"{len(expected)} season dates; {len(todo)} need at least one of {markets}")

    used = None
    flagged = []
    for date, missing in todo.items():
        n_expected = expected[date]
        if used is not None and not has_budget_for(n_expected, len(missing), used, reserve=reserve):
            logger.info(f"Budget stop before {date}: used={used}, next day ~{day_cost(n_expected, len(missing))}")
            break

        games = get_historical_games(date, f"{date}T11:00:00Z", api_key)
        used = get_last_usage()
        if not listing_matches_schedule(len(games), n_expected):
            logger.warning(f"{date}: listing has {len(games)} games, schedule has {n_expected} -- skipping props")
            flagged.append((date, len(games), n_expected))
            continue
        if not has_budget_for(len(games), len(missing), used, reserve=reserve):
            logger.info(f"Budget stop at {date}: used={used}")
            break

        game_props = get_all_historical_player_props(date, api_key, games=games, markets=missing)
        frames = flatten_props_by_market(date, game_props, missing)
        for market, df in frames.items():
            wr.s3.to_parquet(df, f"s3://{BUCKET}/{s3_key_for(market, date)}", index=False)
        used = get_last_usage()
        summary = ", ".join(f"{m}={len(df)}" for m, df in frames.items())
        logger.info(f"{date}: {len(games)}/{n_expected} games listed, rows {summary}, used={used}")

    logger.info(f"Done. used={used}. Flagged (not paid for): {flagged}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--markets", nargs="+", required=True)
    parser.add_argument("--year", type=int, default=2025)
    parser.add_argument("--reserve", type=int, default=DEFAULT_RESERVE)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    main(args.markets, args.year, args.reserve)
