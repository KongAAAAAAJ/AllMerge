"""Re-render saved comparative results without importing the simulation runner."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .reporting import generate_paper_outputs, write_paper_table
from .metrics import PROTOCOL, PAPER_PROTOCOL


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--tables-only", action="store_true", help="Regenerate tables from a saved V4 summary; no episode files or plots required")
    parser.add_argument("--episode-root", type=Path, help="Evaluation root containing episodes/")
    parser.add_argument("--manifest", type=Path, help="Defaults to run_manifest.json beside evaluation root")
    parser.add_argument("--figure-scenarios", help="Comma-separated representative scenarios")
    parser.add_argument("--figure-seed", type=int)
    args = parser.parse_args(argv)
    summary = json.loads(args.summary.read_text(encoding="utf-8"))
    if summary.get("evaluation_protocol") != PROTOCOL or summary.get("paper_protocol") != PAPER_PROTOCOL:
        parser.error("This summary uses the old evaluation protocol; rerun the comparison.")
    root = args.episode_root or args.summary.resolve().parent.parent
    manifest_path = args.manifest or root / "run_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}
    labels = {m: manifest.get("methods", {}).get(m, {}).get("label", m)
              for m in summary["methods"]}
    if args.tables_only:
        write_paper_table(summary, labels, args.output_dir)
        return 0
    scenarios = (args.figure_scenarios.split(",") if args.figure_scenarios
                 else manifest.get("representative_scenarios"))
    seed = args.figure_seed if args.figure_seed is not None else manifest.get("figure_seed")
    if not scenarios or seed is None:
        parser.error("Provide --figure-scenarios and --figure-seed when the manifest has no selection.")
    scenarios = [s.strip() for s in scenarios if s.strip()]
    if not scenarios or not set(scenarios).issubset(summary["scenarios"]):
        parser.error("Representative scenarios must be nonempty and present in the saved summary.")
    generate_paper_outputs(summary, labels, scenarios, seed, args.output_dir, episode_root=root)
    (args.output_dir / "replot_source.json").write_text(json.dumps({
        "summary": str(args.summary.resolve()), "episode_root": str(root.resolve()),
        "manifest": str(manifest_path.resolve()), "representative_scenarios": scenarios,
        "figure_seed": seed, "note": "Re-render only; no new experiment or completeness claim.",
    }, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

