"""Offline paper replay. No broker credentials or external order endpoints."""
import argparse
from pathlib import Path

from app.backtesting.data_loader import HistoricalDataLoader
from app.backtesting.engine import BacktestEngine


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, help="Completed start-labelled bars")
    parser.add_argument("--mode", choices=BacktestEngine.STRATEGY_MODES, default="CHRONOS_TIMESFM")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    engine = BacktestEngine()
    engine.set_strategy_mode(args.mode)
    frame = HistoricalDataLoader().load_csv(args.csv)
    result = engine.run(frame)
    result.to_json(args.output)
    print("PAPER ONLY", args.mode, "trades", result.metrics.total_trades,
          "net", result.metrics.net_pnl, "unresolved", result.unresolved)
    return result


if __name__ == "__main__":
    main()
