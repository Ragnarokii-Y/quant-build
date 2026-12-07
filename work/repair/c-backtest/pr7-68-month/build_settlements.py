"""Combine the PR #6 action table with the PR #7 event review."""

import argparse
import json
from pathlib import Path

import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    here = Path(__file__).resolve().parent
    base = json.loads((here.parent / "estimated-68-month/settlements.json").read_text(encoding="utf-8-sig"))
    updates = json.loads((here / "events.json").read_text(encoding="utf-8"))
    marks = [event["successor_mark"] for event in updates if "permno" in event.get("successor_mark", {})]
    quotes = pd.read_parquet(
        args.panel, columns=["permno", "date", "prc"],
        filters=[("permno", "in", sorted({mark["permno"] for mark in marks}))],
    )
    quotes["date"] = pd.to_datetime(quotes["date"])

    for event in updates:
        mark = event.get("successor_mark", {})
        if "permno" not in mark:
            continue
        permno = mark["permno"]
        on_mark_date = quotes["date"].eq(pd.Timestamp(mark["mark_date"]))
        observed = quotes.loc[quotes["permno"].eq(permno) & on_mark_date, "prc"]
        if len(observed) != 1 or not 0 < float(observed.iloc[0]) < float("inf"):
            raise ValueError(f"Expected a positive close for {event['ticker']}'s successor on {mark['mark_date']}.")
        price = float(observed.iloc[0])
        mark["price_usd"] = price
        event["positions"].insert(0, {"permno": permno, "usd_per_old_share": round(price * mark["ratio"], 10)})

    events = {event["permno"]: event for event in base}
    events.update((event["permno"], event) for event in updates)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(list(events.values()), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(events)} settlement records with {len(marks)} locally read successor marks.")


if __name__ == "__main__":
    main()
