import pandas as pd

from historical_props import (
    PROP_COLUMNS,
    day_cost,
    expected_games_by_date,
    flatten_props_by_market,
    has_budget_for,
    listing_matches_schedule,
    missing_markets_by_date,
    s3_key_for,
    saved_dates_from_keys,
)


def _sched(rows):
    return pd.DataFrame(rows, columns=["game_id", "game_date", "game_type", "status"])


def _game_props(event_id, markets):
    """One API entry: {game, props} with one DraftKings market per key."""
    return {
        "game": {"id": event_id, "away_team": "A", "home_team": "B", "commence_time": "2025-04-09T17:05:00Z"},
        "props": {"bookmakers": [{
            "key": "draftkings",
            "markets": [
                {"key": m, "outcomes": [
                    {"name": "Over", "description": f"{m} guy", "price": -110, "point": 1.5},
                    {"name": "Under", "description": f"{m} guy", "price": -110, "point": 1.5},
                ]}
                for m in markets
            ],
        }]},
    }


class TestExpectedGamesByDate:
    def test_counts_only_completed_regular_season_games(self):
        sched = _sched([
            (1, "2025-04-01", "R", "Final"),
            (2, "2025-04-01", "R", "Completed Early: Rain"),
            (3, "2025-04-01", "R", "Postponed"),
            (4, "2025-04-01", "S", "Final"),
            (5, "2025-04-02", "R", "Final"),
        ])
        assert expected_games_by_date(sched) == {"2025-04-01": 2, "2025-04-02": 1}

    def test_dedupes_a_game_seen_in_multiple_daily_files(self):
        sched = _sched([(1, "2025-04-01", "R", "Final"), (1, "2025-04-01", "R", "Final")])
        assert expected_games_by_date(sched) == {"2025-04-01": 1}


class TestS3Layout:
    def test_key_is_per_market_and_date_partitioned(self):
        assert s3_key_for("batter_hits", "2025-04-09") == \
            "raw_data/odds/historical/batter_hits/2025/2025-04-09.parquet"

    def test_saved_dates_parsed_from_listed_keys(self):
        keys = ["s3://mlbdk/raw_data/odds/historical/batter_hits/2025/2025-04-09.parquet"]
        assert saved_dates_from_keys(keys) == {"2025-04-09"}


class TestMissingMarketsByDate:
    def test_only_buys_the_markets_a_date_is_missing(self):
        # walks already saved for 04-01 (e.g. a run stopped mid-way) -> only outs
        # is bought there; a date with both saved is dropped entirely.
        expected = {"2025-04-02": 15, "2025-04-01": 15, "2025-04-03": 15}
        saved = {"pitcher_walks": {"2025-04-01", "2025-04-03"}, "pitcher_outs": {"2025-04-03"}}
        todo = missing_markets_by_date(expected, saved, ["pitcher_walks", "pitcher_outs"])
        assert list(todo.items()) == [
            ("2025-04-01", ["pitcher_outs"]),
            ("2025-04-02", ["pitcher_walks", "pitcher_outs"]),
        ]


class TestBudget:
    def test_cost_scales_with_markets(self):
        assert day_cost(15, n_markets=1) == 160
        assert day_cost(15, n_markets=2) == 310

    def test_stops_when_day_would_dip_into_reserve(self):
        assert has_budget_for(15, 2, used=19_190, limit=20_000, reserve=500) is True   # 810 left, needs 310+500
        assert has_budget_for(15, 2, used=19_200, limit=20_000, reserve=500) is False  # 800 left


class TestListingMatchesSchedule:
    def test_one_short_tolerated_bigger_gap_flagged(self):
        assert listing_matches_schedule(15, 15) is True
        assert listing_matches_schedule(14, 15) is True
        assert listing_matches_schedule(8, 15) is False


class TestFlattenPropsByMarket:
    def test_one_frame_per_requested_market_with_shared_schema(self):
        game_props = [_game_props("e1", ["pitcher_walks", "pitcher_outs"])]
        out = flatten_props_by_market("2025-04-09", game_props, ["pitcher_walks", "pitcher_outs"])
        assert set(out) == {"pitcher_walks", "pitcher_outs"}
        for market, df in out.items():
            assert list(df.columns) == PROP_COLUMNS
            assert len(df) == 2
            assert (df.market == market).all()
            assert (df.player_name == f"{market} guy").all()

    def test_market_with_no_lines_still_gets_an_empty_frame_with_schema(self):
        # recorded as paid-for, so a rerun never re-buys it
        out = flatten_props_by_market("2025-04-09", [_game_props("e1", ["batter_hits"])],
                                      ["batter_hits", "pitcher_outs"])
        assert len(out["pitcher_outs"]) == 0
        assert list(out["pitcher_outs"].columns) == PROP_COLUMNS

    def test_unrequested_markets_in_response_are_ignored(self):
        out = flatten_props_by_market("2025-04-09", [_game_props("e1", ["batter_hits", "batter_home_runs"])],
                                      ["batter_hits"])
        assert set(out) == {"batter_hits"}
        assert (out["batter_hits"].market == "batter_hits").all()
