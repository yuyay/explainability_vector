"""Aggregate scripts/evaluate.py results into the paper's main table.

Example:
    python scripts/summarize.py outputs/eval.jsonl

Prints a markdown table and the LaTeX rows. For each metric, the best method among the proposed
method and the baselines (the oracle row is excluded) is bold and underlined. Methods with no
significant difference from the best (paired t-test over the 10 targets, p >= 0.05) are bold.
"""
import argparse
import logging
from pathlib import Path
from typing import List

import pandas as pd
from scipy.stats import ttest_rel

logger = logging.getLogger("summarize")

METRICS = ["top1", "e_rmse", "kendall", "iou@1", "iou@5", "iou@10"]
LOWER_IS_BETTER = {"e_rmse"}
ORDER = ["base", "src_ft", "src_ft_star", "tgt_ft", "proposed", "oracle"]
COMPARED = ["base", "src_ft", "src_ft_star", "tgt_ft", "proposed"]
LABELS = {
    "base": ("Zero-shot", r"$\btheta_{\rm base}$"),
    "src_ft": ("Finetuned on ImageNet", r"$\btheta^{\rm S}_{\rm ft}$"),
    "src_ft_star": ("Finetuned on ImageNet+X", r"$\btheta^{\rm S}_{\rm ft\star}$"),
    "tgt_ft": ("Finetuned on target", r"$\btheta^{\rm T}_{\rm ft}$"),
    "proposed": ("Proposed", r"$\tilde{\btheta}^{\rm T}_{\rm ft\star}$"),
    "oracle": ("Finetuned on target+X", r"$\btheta^{\rm T}_{\rm ft\star}$"),
}
HEADERS = ["Accuracy", "E-RMSE", "Rank corr.", "IoU@1", "IoU@5", "IoU@10"]
P_THRESHOLD = 0.05


def summarize(rows: pd.DataFrame) -> pd.DataFrame:
    """Return a table indexed by method with columns (metric, {mean, std, best, tie})."""
    rows = rows.drop_duplicates(subset=["target", "method"], keep="last")
    wide = {m: rows.pivot(index="target", columns="method", values=m).reindex(columns=ORDER) for m in METRICS}
    targets = wide[METRICS[0]].index
    present = wide[METRICS[0]].notna()
    missing = [f"{t}/{m}" for t in targets for m in ORDER if not present.loc[t, m]]
    if missing:
        raise ValueError(f"missing evaluation results (target/method): {', '.join(missing)}")
    cols = {}
    for metric in METRICS:
        w = wide[metric].loc[targets]
        means = w.mean()
        cols[(metric, "mean")] = means
        cols[(metric, "std")] = w.std()  # pandas default ddof=1, as in the original summary
        compared = means[COMPARED]
        best = compared.idxmin() if metric in LOWER_IS_BETTER else compared.idxmax()
        cols[(metric, "best")] = pd.Series({m: m == best for m in ORDER})
        tie = {}
        for m in ORDER:
            if m == best or m not in COMPARED:
                tie[m] = False
            else:
                tie[m] = bool(ttest_rel(w[best].values, w[m].values).pvalue >= P_THRESHOLD)
        cols[(metric, "tie")] = pd.Series(tie)
    out = pd.DataFrame(cols).loc[ORDER]
    out.columns = pd.MultiIndex.from_tuples(out.columns)
    return out


def _cell(s: pd.DataFrame, method: str, metric: str) -> str:
    text = f"{s.loc[method, (metric, 'mean')]:.3f} \\pm {s.loc[method, (metric, 'std')]:.3f}"
    if s.loc[method, (metric, "best")]:
        return f"\\underline{{$\\bf {text}$}}"
    if s.loc[method, (metric, "tie")]:
        return f"$\\bf {text}$"
    return f"${text}$"


def to_latex(s: pd.DataFrame) -> str:
    """Render the LaTeX body rows of the table."""
    lines = []
    for m in ORDER:
        name, param = LABELS[m]
        lines.append(" & ".join([name, param] + [_cell(s, m, k) for k in METRICS]) + r" \\")
    return "\n".join(lines)


def to_markdown(s: pd.DataFrame) -> str:
    """Render a plain markdown table (best marked with **, ties with *)."""
    lines = ["| Method | " + " | ".join(HEADERS) + " |", "|---" * (len(HEADERS) + 1) + "|"]
    for m in ORDER:
        cells = []
        for k in METRICS:
            text = f"{s.loc[m, (k, 'mean')]:.3f} ± {s.loc[m, (k, 'std')]:.3f}"
            mark = "**" if s.loc[m, (k, "best")] else ("*" if s.loc[m, (k, "tie")] else "")
            cells.append(f"{mark}{text}{mark}")
        lines.append(f"| {LABELS[m][0]} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main(argv: List[str] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results", type=Path, nargs="+", help="JSONL files written by scripts/evaluate.py")
    args = ap.parse_args(argv)
    rows = pd.concat([pd.read_json(p, lines=True) for p in args.results], ignore_index=True)
    s = summarize(rows)
    logger.info("\n%s\n\n%s", to_markdown(s), to_latex(s))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
