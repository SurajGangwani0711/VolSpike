"""Command-line entry point: `volspike <command>`."""

import argparse
import warnings
from dataclasses import replace
from pathlib import Path

warnings.filterwarnings("ignore", category=FutureWarning)


def cmd_collect(args: argparse.Namespace) -> None:
    from .collector import Collector
    from .config import load_settings

    settings = load_settings()
    overrides = {
        k: v
        for k, v in {
            "ticker": args.ticker and args.ticker.upper(),
            "poll_seconds": args.interval,
            "strikes_each_side": args.strikes,
            "max_dte": args.max_dte,
            "iv_threshold_pct": args.threshold,
        }.items()
        if v is not None
    }
    collector = Collector(replace(settings, **overrides))
    if args.once:
        collector.snapshot()
    else:
        collector.run(always=args.always)


def cmd_report(args: argparse.Namespace) -> None:
    from .analytics import spike_report
    from .datasets import read_snapshots

    report = spike_report(read_snapshots(args.file), args.threshold)
    out = args.output or Path(args.file).with_name(f"{Path(args.file).stem}_iv_spikes.xlsx")
    report.to_excel(out, index=False)
    print(f"{len(report)} IV moves > {args.threshold}% written to {out}")


def cmd_analyze(args: argparse.Namespace) -> None:
    from .pipeline import analyze

    a = analyze(args.file, args.threshold)
    print(f"== {a.ticker}  ({args.file})")
    for k, v in a.stats.items():
        print(f"  {k:22} {v}")
    f = a.forecast
    print("\n== Spike forecaster (next-snapshot, chronological split)")
    if f.note:
        print(f"  {f.note}")
    else:
        print(f"  ROC-AUC {f.roc_auc:.3f} | PR-AUC {f.pr_auc:.3f} | base rate {f.base_rate:.3f}")
        print(f"  top features: {', '.join(f.importance.head(4).index)}")
    print(f"\n== Top ML anomalies ({a.anomalies.shape[0]} flagged)")
    cols = ["timestamp", "details.ticker", "implied_volatility", "iv_pct_change", "volume_change"]
    print(a.anomalies[cols].head(5).round(3).to_string(index=False))


def cmd_brief(args: argparse.Namespace) -> None:
    from .ai_analyst import generate_brief, is_configured
    from .pipeline import analyze, brief_context

    if not is_configured():
        raise SystemExit("Set ANTHROPIC_API_KEY to generate AI briefs.")
    a = analyze(args.file, args.threshold)
    print(generate_brief(brief_context(a, args.threshold)))


def cmd_dashboard(_: argparse.Namespace) -> None:
    import subprocess
    import sys

    app = Path(__file__).with_name("dashboard.py")
    subprocess.run([sys.executable, "-m", "streamlit", "run", str(app)], check=False)


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="volspike", description="Options implied-volatility spike monitor"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("collect", help="poll Polygon and log near-the-money snapshots")
    p.add_argument("--ticker")
    p.add_argument("--interval", type=int, help="seconds between snapshots")
    p.add_argument("--strikes", type=int, help="strikes on each side of ATM")
    p.add_argument("--max-dte", type=int, help="only expiries within N days")
    p.add_argument("--threshold", type=float, help="IV %% change that counts as a spike")
    p.add_argument("--once", action="store_true", help="take a single snapshot and exit")
    p.add_argument("--always", action="store_true", help="poll outside market hours too")
    p.set_defaults(func=cmd_collect)

    for name, func, text in [
        ("report", cmd_report, "export IV-spike rows from a log to Excel"),
        ("analyze", cmd_analyze, "print insights, anomalies and model scores"),
        ("brief", cmd_brief, "generate an AI market brief with Claude"),
    ]:
        p = sub.add_parser(name, help=text)
        p.add_argument("file", help="snapshot log (.xlsx or .csv)")
        p.add_argument("--threshold", type=float, default=19.0)
        if name == "report":
            p.add_argument("-o", "--output")
        p.set_defaults(func=func)

    sub.add_parser("dashboard", help="launch the Streamlit dashboard").set_defaults(
        func=cmd_dashboard
    )

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
