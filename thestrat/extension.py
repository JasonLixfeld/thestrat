"""Extending higher-timeframe rows the caller already loaded with new source minutes."""

from math import isclose
from typing import TypedDict, TypeGuard

import polars as pl

from thestrat.frames import KEY, PRICES


def tag_prior(sources: pl.DataFrame, incoming: pl.DataFrame) -> pl.DataFrame:
    """Final source set; each row carries the prior snapshot of its key in ``__old_*`` columns."""
    kept = sources.join(incoming.select(KEY), on=KEY, how="anti", nulls_equal=True)
    final = pl.concat([kept, incoming]) if incoming.height else kept
    prior = sources.select("symbol", "timestamp", *(pl.col(n).alias(f"__old_{n}") for n in PRICES))
    return final.join(prior, on=["symbol", "timestamp"], how="left", nulls_equal=True)


def window_stats(mapped: pl.DataFrame, *, tracked: bool) -> pl.DataFrame:
    """Per window: aggregate of the final minutes (``new_*``) and, when tracked, of their prior snapshots (``old_*``)."""
    final = [
        pl.col("open").first().alias("new_open"),
        pl.col("high").max().alias("new_high"),
        pl.col("low").min().alias("new_low"),
        pl.col("close").last().alias("new_close"),
        pl.col("volume").sum().alias("new_volume"),
    ]
    grouped = mapped.sort("timestamp").group_by("symbol", "__window")
    if not tracked:
        return grouped.agg(*final)
    unchanged = pl.all_horizontal(*(pl.col(n) == pl.col(f"__old_{n}") for n in PRICES)).fill_null(False)
    return grouped.agg(
        *final,
        pl.col("__old_open").drop_nulls().first().alias("old_open"),
        pl.col("__old_high").max().alias("old_high"),
        pl.col("__old_low").min().alias("old_low"),
        pl.col("__old_close").drop_nulls().last().alias("old_close"),
        pl.col("__old_volume").sum().alias("old_volume"),
        pl.col("__old_open").count().alias("retained"),
        (~unchanged).any().alias("touched"),
    )


class WindowStats(TypedDict):
    held_open: float
    held_high: float
    held_low: float
    held_close: float
    held_volume: float
    retained: int
    old_open: float | None
    old_high: float | None
    old_low: float | None
    old_close: float | None
    old_volume: float
    new_open: float
    new_high: float
    new_low: float
    new_close: float
    new_volume: float


def is_window_stats(row: dict[str, object]) -> TypeGuard[WindowStats]:
    return (
        isinstance(row["retained"], int)
        and all(isinstance(row[f"{group}_{name}"], float) for group in ("held", "new") for name in PRICES)
        and isinstance(row["old_volume"], float)
        and all(isinstance(row[f"old_{name}"], float | None) for name in ("open", "high", "low", "close"))
    )


def extend_window(window: WindowStats) -> dict[str, float]:
    """OHLCV for a window with a loaded row (``held_*``) that a submitted minute changed.

    Retained minutes that reproduce the loaded row are the whole window and are recalculated.
    Otherwise the new minutes are added to the loaded row.
    """
    if (
        window["retained"]
        and window["held_open"] == window["old_open"]
        and window["held_high"] == window["old_high"]
        and window["held_low"] == window["old_low"]
        and window["held_close"] == window["old_close"]
        and isclose(window["held_volume"], window["old_volume"], rel_tol=1e-9, abs_tol=1e-6)
    ):
        return {
            "open": window["new_open"],
            "high": window["new_high"],
            "low": window["new_low"],
            "close": window["new_close"],
            "volume": window["new_volume"],
        }
    return {
        "open": window["held_open"],
        "high": max(window["held_high"], window["new_high"]),
        "low": min(window["held_low"], window["new_low"]),
        "close": window["new_close"],
        "volume": window["held_volume"] + window["new_volume"] - window["old_volume"],
    }
