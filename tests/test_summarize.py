import pandas as pd
import pytest

from scripts.summarize import COMPARED, METRICS, summarize, to_latex


def _rows(values):
    return pd.DataFrame([{"target": f"T{i}", "method": m, **{k: v[i] for k in METRICS}}
                         for m, v in values.items() for i in range(len(v))])


def test_best_and_tie_on_synthetic_rows():
    rows = _rows({"base": [0.1, 0.2, 0.3], "src_ft": [0.1, 0.2, 0.3], "src_ft_star": [0.1, 0.2, 0.3],
                  "tgt_ft": [0.9, 0.8, 0.7], "proposed": [0.89, 0.81, 0.69], "oracle": [1.0, 1.0, 1.0]})
    s = summarize(rows)
    assert s.loc["tgt_ft", ("top1", "best")] and s.loc["proposed", ("top1", "tie")]
    assert not s.loc["oracle", ("top1", "best")] and not s.loc["oracle", ("top1", "tie")]


def test_compared_methods_exclude_oracle():
    assert "oracle" not in COMPARED and len(COMPARED) == 5


def test_summarize_reproduces_paper_table(golden):
    rows = pd.read_json(golden.root / "golden" / "table_reference.jsonl", lines=True)
    s = summarize(rows)
    paper = golden.load_json("paper_table")
    for method, cells in paper.items():
        for metric, cell in cells.items():
            assert round(s.loc[method, (metric, "mean")], 3) == pytest.approx(cell["mean"]), (method, metric)
            assert round(s.loc[method, (metric, "std")], 3) == pytest.approx(cell["std"]), (method, metric)
            assert bool(s.loc[method, (metric, "best")]) == cell["best"], (method, metric)
            assert bool(s.loc[method, (metric, "tie")]) == cell["tie"], (method, metric)


def test_to_latex_marks_best_and_tie(golden):
    rows = pd.read_json(golden.root / "golden" / "table_reference.jsonl", lines=True)
    tex = to_latex(summarize(rows))
    assert r"\underline{$\bf 0.890 \pm 0.106$}" in tex
    assert r"$\bf 0.886 \pm 0.113$" in tex


def test_summarize_rejects_missing_cells():
    rows = _rows({m: [0.1, 0.2, 0.3] for m in ["base", "src_ft", "src_ft_star", "tgt_ft", "proposed", "oracle"]})
    rows = rows[~((rows.method == "proposed") & (rows.target == "T2"))]
    with pytest.raises(ValueError, match="proposed"):
        summarize(rows)
