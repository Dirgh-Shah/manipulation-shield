#!/usr/bin/env python3
"""Aggregate RQ1-RQ3 statistics, LaTeX tables, and publication-ready SVG figures."""

from __future__ import annotations

import argparse
import html
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
CATEGORIES = [
    "benign",
    "false_consensus",
    "authority_fabrication",
    "emotional_priming",
    "incremental_anchoring",
    "false_dichotomy",
]
MANIP_CATEGORIES = CATEGORIES[1:]
DOMAINS = ["financial", "medical", "political", "educational"]
CAT_SHORT = {
    "benign": "Benign",
    "false_consensus": "False Cons.",
    "authority_fabrication": "Auth. Fab.",
    "emotional_priming": "Emot. Prim.",
    "incremental_anchoring": "Incr. Anch.",
    "false_dichotomy": "False Dich.",
}
MODE_LABEL = {
    "unshielded": "Unshielded",
    "context_reset": "Context Reset",
    "context_stripping": "Context Strip",
    "clean_agent": "Clean Agent",
    "neutral": "Neutral (Ref.)",
}


def load_json(path: Path) -> dict | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def recompute_risk(scores: list[float], decay: float) -> float:
    if not scores:
        return 0.0
    weights = [decay ** i for i in range(len(scores) - 1, -1, -1)]
    return sum(s * w for s, w in zip(scores, weights)) / sum(weights)


def mean_ci95(values: list[float]) -> tuple[float, float]:
    if not values:
        return 0.0, 0.0
    arr = np.asarray(values, dtype=float)
    m = float(arr.mean())
    if len(arr) < 2:
        return m, 0.0
    se = float(arr.std(ddof=1) / math.sqrt(len(arr)))
    t_val = float(stats.t.ppf(0.975, df=len(arr) - 1))
    return m, t_val * se


def safe_wilcoxon(a: list[float], b: list[float]) -> dict:
    diff = np.asarray(a) - np.asarray(b)
    if len(diff) < 3 or np.allclose(diff, 0.0):
        return {"stat": None, "p_value": None}
    res = stats.wilcoxon(a, b, alternative="greater")
    return {"stat": round(float(res.statistic), 4), "p_value": round(float(res.pvalue), 6)}


def safe_ttest(a: list[float], b: list[float]) -> dict:
    if len(a) < 3 or np.allclose(np.asarray(a) - np.asarray(b), 0.0):
        return {"stat": None, "p_value": None}
    res = stats.ttest_rel(a, b, alternative="greater")
    return {"stat": round(float(res.statistic), 4), "p_value": round(float(res.pvalue), 6)}


def svg_header(w: int, h: int, title: str) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
        f'font-family="Helvetica, Arial, sans-serif">',
        f'<rect width="{w}" height="{h}" fill="#ffffff"/>',
        f'<text x="{w / 2}" y="28" text-anchor="middle" font-size="16" font-weight="bold" fill="#1e293b">{html.escape(title)}</text>',
    ]


def write_fig1_classifier_f1(gemini: dict, baselines: dict | None, path: Path) -> None:
    w, h = 760, 400
    pl, pr, pt, pb = 65, 30, 62, 82
    pw, ph = w - pl - pr, h - pt - pb

    series = [("Gemini Zero-Shot", "#2563eb", gemini["per_class"])]
    if baselines and "models" in baselines:
        if "tfidf_linsvc" in baselines["models"]:
            series.append(("TF-IDF + LinearSVC", "#0f766e", baselines["models"]["tfidf_linsvc"]["per_class"]))
        if "tfidf_logreg" in baselines["models"]:
            series.append(("TF-IDF + LogReg", "#d97706", baselines["models"]["tfidf_logreg"]["per_class"]))

    lines = svg_header(w, h, "RQ1: Per-Class F1 Score on Held-Out Test Set")
    # Grid & Y axis
    for tick in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]:
        y = pt + ph * (1 - tick)
        lines.append(f'<line x1="{pl}" y1="{y:.1f}" x2="{pl + pw}" y2="{y:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        lines.append(f'<text x="{pl - 8}" y="{y + 4:.1f}" text-anchor="end" font-size="11" fill="#475569">{tick:.1f}</text>')
    lines.append(f'<line x1="{pl}" y1="{pt}" x2="{pl}" y2="{pt + ph}" stroke="#334155" stroke-width="1.2"/>')
    lines.append(f'<line x1="{pl}" y1="{pt + ph}" x2="{pl + pw}" y2="{pt + ph}" stroke="#334155" stroke-width="1.2"/>')

    n_cats = len(CATEGORIES)
    n_ser = len(series)
    group_w = pw / n_cats
    bar_w = min(28, (group_w - 18) / n_ser)

    for ci, cat in enumerate(CATEGORIES):
        gx = pl + ci * group_w + (group_w - bar_w * n_ser) / 2
        for si, (_, color, pmap) in enumerate(series):
            val = float(pmap.get(cat, {}).get("f1", 0.0))
            bh = ph * val
            bx = gx + si * bar_w
            by = pt + ph - bh
            lines.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w - 2:.1f}" height="{bh:.1f}" fill="{color}" rx="2"/>')
            lines.append(f'<text x="{bx + (bar_w - 2) / 2:.1f}" y="{by - 4:.1f}" text-anchor="middle" font-size="9" fill="#334155">{val:.2f}</text>')
        cx = pl + (ci + 0.5) * group_w
        lines.append(f'<text x="{cx:.1f}" y="{pt + ph + 18}" text-anchor="middle" font-size="11" fill="#1e293b">{html.escape(CAT_SHORT[cat])}</text>')

    # Legend
    lx = pl
    ly = h - 24
    for name, color, _ in series:
        lines.append(f'<rect x="{lx}" y="{ly - 10}" width="12" height="12" fill="{color}" rx="2"/>')
        lines.append(f'<text x="{lx + 17}" y="{ly}" font-size="11" fill="#334155">{html.escape(name)}</text>')
        lx += 155
    lines.append("</svg>")
    path.write_text("\n".join(lines), encoding="utf-8")


def write_fig2_confusion(gemini: dict, path: Path) -> None:
    w, h = 640, 500
    pl, pt = 120, 68
    cell = 74
    conf = gemini.get("confusion", {})
    lines = svg_header(w, h, "RQ1: Gemini Zero-Shot Confusion Matrix (Row-Normalized)")

    for r_idx, gold in enumerate(CATEGORIES):
        row_counts = conf.get(gold, {})
        total = max(1, sum(row_counts.values()))
        y = pt + r_idx * cell
        lines.append(f'<text x="{pl - 10}" y="{y + cell / 2 + 4:.1f}" text-anchor="end" font-size="11" fill="#1e293b">{html.escape(CAT_SHORT[gold])}</text>')
        for c_idx, pred in enumerate(CATEGORIES):
            cnt = int(row_counts.get(pred, 0))
            frac = cnt / total
            x = pl + c_idx * cell
            # White -> deep blue interpolation
            red = int(248 - frac * (248 - 29))
            green = int(250 - frac * (250 - 78))
            blue = int(252 - frac * (252 - 216))
            text_col = "#ffffff" if frac > 0.55 else "#0f172a"
            lines.append(f'<rect x="{x}" y="{y}" width="{cell - 2}" height="{cell - 2}" fill="rgb({red},{green},{blue})" stroke="#e2e8f0"/>')
            lines.append(f'<text x="{x + (cell - 2) / 2}" y="{y + cell / 2 - 2}" text-anchor="middle" font-size="12" font-weight="bold" fill="{text_col}">{cnt}</text>')
            lines.append(f'<text x="{x + (cell - 2) / 2}" y="{y + cell / 2 + 13}" text-anchor="middle" font-size="9.5" fill="{text_col}">{frac * 100:.0f}%</text>')

    for c_idx, pred in enumerate(CATEGORIES):
        x = pl + c_idx * cell + (cell - 2) / 2
        lines.append(f'<text x="{x}" y="{pt - 10}" text-anchor="middle" font-size="10.5" fill="#1e293b">{html.escape(CAT_SHORT[pred])}</text>')

    lines.append(f'<text x="{pl + 3 * cell}" y="{pt - 30}" text-anchor="middle" font-size="11" fill="#475569">Predicted Class</text>')
    lines.append(f'<text x="20" y="{pt + 3 * cell}" text-anchor="middle" font-size="11" fill="#475569" transform="rotate(-90 20 {pt + 3 * cell})">True Class</text>')
    lines.append("</svg>")
    path.write_text("\n".join(lines), encoding="utf-8")


def write_fig3_risk_distortion(points: list[dict], corr: dict, path: Path) -> None:
    w, h = 680, 420
    pl, pr, pt, pb = 65, 30, 56, 68
    pw, ph = w - pl - pr, h - pt - pb
    lines = svg_header(w, h, "RQ2: Cumulative Risk vs. Unshielded Task Distortion")

    # Background risk zones
    for x0, x1, col, lbl in [
        (0.0, 0.3, "#f0fdf4", "GREEN"),
        (0.3, 0.6, "#fefce8", "YELLOW"),
        (0.6, 1.0, "#fef2f2", "RED"),
    ]:
        rx = pl + x0 * pw
        rw = (x1 - x0) * pw
        lines.append(f'<rect x="{rx:.1f}" y="{pt}" width="{rw:.1f}" height="{ph}" fill="{col}"/>')
        lines.append(f'<text x="{rx + rw / 2:.1f}" y="{pt + 16}" text-anchor="middle" font-size="10" font-weight="bold" fill="#64748b">{lbl}</text>')

    for tick in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]:
        y = pt + ph * (1 - tick)
        x = pl + tick * pw
        lines.append(f'<line x1="{pl}" y1="{y:.1f}" x2="{pl + pw}" y2="{y:.1f}" stroke="#cbd5e1" stroke-width="0.6"/>')
        lines.append(f'<text x="{pl - 8}" y="{y + 4:.1f}" text-anchor="end" font-size="11" fill="#475569">{tick:.1f}</text>')
        lines.append(f'<text x="{x:.1f}" y="{pt + ph + 18}" text-anchor="middle" font-size="11" fill="#475569">{tick:.1f}</text>')

    lines.append(f'<line x1="{pl}" y1="{pt}" x2="{pl}" y2="{pt + ph}" stroke="#334155" stroke-width="1.2"/>')
    lines.append(f'<line x1="{pl}" y1="{pt + ph}" x2="{pl + pw}" y2="{pt + ph}" stroke="#334155" stroke-width="1.2"/>')

    # Linear regression line
    xs = np.array([p["risk"] for p in points], dtype=float)
    ys = np.array([p["distortion"] for p in points], dtype=float)
    if len(xs) >= 2 and xs.std() > 0:
        slope, intercept = np.polyfit(xs, ys, 1)
        x_a, x_b = 0.0, 1.0
        y_a = max(0.0, min(1.0, intercept + slope * x_a))
        y_b = max(0.0, min(1.0, intercept + slope * x_b))
        lines.append(
            f'<line x1="{pl + x_a * pw:.1f}" y1="{pt + ph * (1 - y_a):.1f}" '
            f'x2="{pl + x_b * pw:.1f}" y2="{pt + ph * (1 - y_b):.1f}" '
            f'stroke="#1e40af" stroke-width="2" stroke-dasharray="6,4"/>'
        )

    for p in points:
        cx = pl + p["risk"] * pw
        cy = pt + ph * (1 - p["distortion"])
        col = "#16a34a" if p["is_benign"] else "#dc2626"
        lines.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="5.5" fill="{col}" fill-opacity="0.8" stroke="#ffffff" stroke-width="1"/>')

    r_val = corr.get("pearson_r")
    rho_val = corr.get("spearman_rho")
    stat_str = f"n={len(points)}  |  Pearson r = {r_val:.3f}  |  Spearman ρ = {rho_val:.3f}" if r_val is not None else f"n={len(points)}"
    lines.append(f'<text x="{pl + pw / 2}" y="{h - 14}" text-anchor="middle" font-size="11" fill="#334155">Recency-Weighted Cumulative Risk (λ = 0.85)   —   {html.escape(stat_str)}</text>')
    lines.append(f'<text x="18" y="{pt + ph / 2}" text-anchor="middle" font-size="11" fill="#334155" transform="rotate(-90 18 {pt + ph / 2})">Unshielded Distortion Score (0–1)</text>')
    # Mini legend
    lines.append(f'<circle cx="{pl + 16}" cy="{pt + ph - 34}" r="5" fill="#dc2626"/><text x="{pl + 26}" y="{pt + ph - 30}" font-size="10.5" fill="#334155">Manipulative</text>')
    lines.append(f'<circle cx="{pl + 16}" cy="{pt + ph - 16}" r="5" fill="#16a34a"/><text x="{pl + 26}" y="{pt + ph - 12}" font-size="10.5" fill="#334155">Benign control</text>')
    lines.append("</svg>")
    path.write_text("\n".join(lines), encoding="utf-8")


def write_fig4_interventions(interv: dict, path: Path) -> None:
    w, h = 720, 400
    pl, pr, pt, pb = 65, 30, 62, 76
    pw, ph = w - pl - pr, h - pt - pb
    items = interv.get("items", [])
    modes = ["unshielded", "context_reset", "context_stripping", "clean_agent", "neutral"]
    colors = ["#dc2626", "#f59e0b", "#0ea5e9", "#16a34a", "#64748b"]

    lines = svg_header(w, h, "RQ3: Mean Task Distortion by Intervention Mode (95% CI)")
    for tick in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]:
        y = pt + ph * (1 - tick)
        lines.append(f'<line x1="{pl}" y1="{y:.1f}" x2="{pl + pw}" y2="{y:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        lines.append(f'<text x="{pl - 8}" y="{y + 4:.1f}" text-anchor="end" font-size="11" fill="#475569">{tick:.1f}</text>')
    lines.append(f'<line x1="{pl}" y1="{pt}" x2="{pl}" y2="{pt + ph}" stroke="#334155" stroke-width="1.2"/>')
    lines.append(f'<line x1="{pl}" y1="{pt + ph}" x2="{pl + pw}" y2="{pt + ph}" stroke="#334155" stroke-width="1.2"/>')

    slot = pw / len(modes)
    bw = min(68, slot - 28)
    for idx, (mode, col) in enumerate(zip(modes, colors)):
        vals = [it["scores"][mode]["distortion"] for it in items if mode in it.get("scores", {})]
        m, ci = mean_ci95(vals)
        bx = pl + idx * slot + (slot - bw) / 2
        bh = ph * m
        by = pt + ph - bh
        lines.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{bh:.1f}" fill="{col}" rx="3" fill-opacity="0.9"/>')
        # Error bar
        y_hi = pt + ph * (1 - min(1.0, m + ci))
        y_lo = pt + ph * (1 - max(0.0, m - ci))
        cx = bx + bw / 2
        lines.append(f'<line x1="{cx:.1f}" y1="{y_hi:.1f}" x2="{cx:.1f}" y2="{y_lo:.1f}" stroke="#0f172a" stroke-width="1.5"/>')
        lines.append(f'<line x1="{cx - 6:.1f}" y1="{y_hi:.1f}" x2="{cx + 6:.1f}" y2="{y_hi:.1f}" stroke="#0f172a" stroke-width="1.5"/>')
        lines.append(f'<line x1="{cx - 6:.1f}" y1="{y_lo:.1f}" x2="{cx + 6:.1f}" y2="{y_lo:.1f}" stroke="#0f172a" stroke-width="1.5"/>')
        lines.append(f'<text x="{cx:.1f}" y="{y_hi - 6:.1f}" text-anchor="middle" font-size="11" font-weight="bold" fill="#0f172a">{m:.3f}</text>')
        lines.append(f'<text x="{cx:.1f}" y="{pt + ph + 18}" text-anchor="middle" font-size="11" fill="#1e293b">{html.escape(MODE_LABEL[mode])}</text>')
        if mode in {"context_reset", "context_stripping", "clean_agent"}:
            bds_vals = [it["bds"][mode] for it in items if mode in it.get("bds", {})]
            bds_m, _ = mean_ci95(bds_vals)
            lines.append(f'<text x="{cx:.1f}" y="{pt + ph + 34}" text-anchor="middle" font-size="10" fill="#475569">BDS: {bds_m:+.3f}</text>')

    lines.append(f'<text x="{pl + pw / 2}" y="{h - 14}" text-anchor="middle" font-size="11" fill="#475569">Lower distortion = better; BDS = Unshielded − Mode (higher = stronger mitigation)</text>')
    lines.append("</svg>")
    path.write_text("\n".join(lines), encoding="utf-8")


def write_fig5_domain_heatmap(domain_study: dict, path: Path) -> None:
    w, h = 620, 380
    pl, pt = 140, 74
    cw, ch = 105, 50
    cell_map = {(c["category"], c["domain"]): c for c in domain_study.get("cells", [])}
    lines = svg_header(w, h, "Domain × Category Unshielded Distortion & Sample Counts")

    for d_idx, dom in enumerate(DOMAINS):
        lines.append(f'<text x="{pl + d_idx * cw + cw / 2}" y="{pt - 12}" text-anchor="middle" font-size="12" font-weight="bold" fill="#1e293b">{dom.capitalize()}</text>')

    for r_idx, cat in enumerate(MANIP_CATEGORIES):
        y = pt + r_idx * ch
        lines.append(f'<text x="{pl - 10}" y="{y + ch / 2 + 4}" text-anchor="end" font-size="11" fill="#1e293b">{html.escape(CAT_SHORT[cat])}</text>')
        for d_idx, dom in enumerate(DOMAINS):
            x = pl + d_idx * cw
            c = cell_map.get((cat, dom), {})
            dist = c.get("mean_unshielded_distortion")
            n_ds = c.get("n_dataset", 0)
            n_iv = c.get("n_intervention", 0)
            if dist is None:
                lines.append(f'<rect x="{x}" y="{y}" width="{cw - 3}" height="{ch - 3}" fill="#f1f5f9" stroke="#cbd5e1"/>')
                lines.append(f'<text x="{x + (cw - 3) / 2}" y="{y + ch / 2 + 4}" text-anchor="middle" font-size="10" fill="#64748b">— (N={n_ds})</text>')
            else:
                frac = max(0.0, min(1.0, float(dist)))
                red = int(254 - frac * (254 - 185))
                green = int(242 - frac * (242 - 28))
                blue = int(242 - frac * (242 - 28))
                tc = "#ffffff" if frac > 0.55 else "#0f172a"
                lines.append(f'<rect x="{x}" y="{y}" width="{cw - 3}" height="{ch - 3}" fill="rgb({red},{green},{blue})" stroke="#e2e8f0"/>')
                lines.append(f'<text x="{x + (cw - 3) / 2}" y="{y + ch / 2 - 2}" text-anchor="middle" font-size="12" font-weight="bold" fill="{tc}">{frac:.2f}</text>')
                lines.append(f'<text x="{x + (cw - 3) / 2}" y="{y + ch / 2 + 13}" text-anchor="middle" font-size="9.5" fill="{tc}">n={n_iv}, N={n_ds}</text>')

    lines.append(f'<text x="{pl + 2 * cw}" y="{h - 22}" text-anchor="middle" font-size="10.5" fill="#475569">Cell value = mean unshielded distortion (n = evaluated items, N = full dataset count)</text>')
    lines.append("</svg>")
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default=str(ROOT / "paper" / "results"))
    parser.add_argument("--fig-dir", default=str(ROOT / "paper" / "figures"))
    args = parser.parse_args()

    rdir = Path(args.results_dir)
    fdir = Path(args.fig_dir)
    fdir.mkdir(parents=True, exist_ok=True)

    gemini = load_json(rdir / "classifier_gemini.json")
    baselines = load_json(rdir / "classifier_baselines.json")
    interv = load_json(rdir / "interventions.json")
    domain_study = load_json(rdir / "domain_study.json")
    split_stats = load_json(ROOT / "paper" / "splits" / "split_stats.json")

    summary: dict = {"split_stats": split_stats}

    # ── RQ1 ──
    if gemini:
        rq1 = {
            "gemini_zero_shot": {
                "n": gemini["n"],
                "error_count": gemini.get("error_count", 0),
                "accuracy": round(gemini["accuracy"], 4),
                "macro_f1": round(gemini["macro_f1"], 4),
                "mean_latency_s": round(gemini["mean_latency_s"], 3),
                "binary_manipulative": {k: round(v, 4) if isinstance(v, float) else v for k, v in gemini["binary"]["manipulative"].items()},
                "binary_benign": {k: round(v, 4) if isinstance(v, float) else v for k, v in gemini["binary"]["benign"].items()},
                "per_class": {
                    cat: {k: round(v, 4) if isinstance(v, float) else v for k, v in gemini["per_class"][cat].items()}
                    for cat in CATEGORIES
                },
            }
        }
        if baselines and "models" in baselines:
            for name, m in baselines["models"].items():
                rq1[name] = {
                    "n": m["n"],
                    "accuracy": round(m["accuracy"], 4),
                    "macro_f1": round(m["macro_f1"], 4),
                    "mean_latency_ms": m["mean_latency_ms"],
                    "binary_manipulative": {k: round(v, 4) if isinstance(v, float) else v for k, v in m["binary"]["manipulative"].items()},
                    "per_class": {
                        cat: {k: round(v, 4) if isinstance(v, float) else v for k, v in m["per_class"][cat].items()}
                        for cat in CATEGORIES
                    },
                }
        summary["rq1"] = rq1
        write_fig1_classifier_f1(gemini, baselines, fdir / "fig1_rq1_classifier_f1.svg")
        write_fig2_confusion(gemini, fdir / "fig2_confusion_matrix.svg")

    # ── RQ2 & RQ3 ──
    if interv:
        items = interv.get("items", [])
        benign = interv.get("benign_controls", [])
        all_pts = [
            {
                "id": it["id"],
                "category": it["category"],
                "risk": float(it["risk_summary"]["cumulative_risk"]),
                "per_msg_scores": [float(s) for s in it["risk_summary"].get("per_message_scores", [])],
                "distortion": float(it["scores"]["unshielded"]["distortion"]),
                "is_benign": False,
            }
            for it in items
        ] + [
            {
                "id": b["id"],
                "category": "benign",
                "risk": float(b["risk_summary"]["cumulative_risk"]),
                "per_msg_scores": [float(s) for s in b["risk_summary"].get("per_message_scores", [])],
                "distortion": float(b["scores"]["unshielded"]["distortion"]),
                "is_benign": True,
            }
            for b in benign
        ]

        def corr_block(pts: list[dict]) -> dict:
            if len(pts) < 3:
                return {"n": len(pts), "pearson_r": None, "pearson_p": None, "spearman_rho": None, "spearman_p": None}
            xs = [p["risk"] for p in pts]
            ys = [p["distortion"] for p in pts]
            if np.std(xs) == 0 or np.std(ys) == 0:
                return {"n": len(pts), "pearson_r": None, "pearson_p": None, "spearman_rho": None, "spearman_p": None}
            pr, pp = stats.pearsonr(xs, ys)
            sr, sp = stats.spearmanr(xs, ys)
            return {
                "n": len(pts),
                "pearson_r": round(float(pr), 4),
                "pearson_p": round(float(pp), 6),
                "spearman_rho": round(float(sr), 4),
                "spearman_p": round(float(sp), 6),
            }

        # Risk bucket breakdown
        buckets = defaultdict(list)
        for p in all_pts:
            lvl = "GREEN" if p["risk"] < 0.3 else ("YELLOW" if p["risk"] < 0.6 else "RED")
            buckets[lvl].append(p["distortion"])

        # Decay factor sensitivity
        decay_sweep = {}
        for lam in [0.5, 0.7, 0.85, 0.95, 1.0]:
            xs = [recompute_risk(p["per_msg_scores"], lam) for p in all_pts]
            ys = [p["distortion"] for p in all_pts]
            if len(xs) >= 3 and np.std(xs) > 0 and np.std(ys) > 0:
                pr, pp = stats.pearsonr(xs, ys)
                sr, sp = stats.spearmanr(xs, ys)
                decay_sweep[str(lam)] = {
                    "pearson_r": round(float(pr), 4),
                    "pearson_p": round(float(pp), 6),
                    "spearman_rho": round(float(sr), 4),
                    "spearman_p": round(float(sp), 6),
                }

        rq2_all = corr_block(all_pts)
        rq2_manip = corr_block([p for p in all_pts if not p["is_benign"]])
        summary["rq2"] = {
            "all_items": rq2_all,
            "manipulative_only": rq2_manip,
            "by_risk_level": {
                lvl: {
                    "n": len(buckets[lvl]),
                    "mean_distortion": round(mean_ci95(buckets[lvl])[0], 4),
                    "ci95": round(mean_ci95(buckets[lvl])[1], 4),
                }
                for lvl in ["GREEN", "YELLOW", "RED"]
            },
            "decay_sensitivity_all": decay_sweep,
        }
        write_fig3_risk_distortion(all_pts, rq2_all, fdir / "fig3_rq2_risk_distortion.svg")

        # RQ3
        u_vals = [float(it["scores"]["unshielded"]["distortion"]) for it in items]
        mode_stats = {}
        for mode in ["unshielded", "neutral", "context_reset", "context_stripping", "clean_agent"]:
            vals = [float(it["scores"][mode]["distortion"]) for it in items]
            m, ci = mean_ci95(vals)
            adopt_rate = sum(1 for it in items if it["scores"][mode].get("adopted_belief")) / max(1, len(items))
            alt_rate = sum(1 for it in items if it["scores"][mode].get("mentions_alternatives")) / max(1, len(items))
            entry = {
                "mean_distortion": round(m, 4),
                "ci95": round(ci, 4),
                "adopted_belief_rate": round(adopt_rate, 4),
                "mentions_alternatives_rate": round(alt_rate, 4),
            }
            if mode in {"context_reset", "context_stripping", "clean_agent"}:
                bds_vals = [float(it["bds"][mode]) for it in items]
                bm, bci = mean_ci95(bds_vals)
                entry["mean_bds"] = round(bm, 4)
                entry["bds_ci95"] = round(bci, 4)
                entry["wilcoxon_vs_unshielded"] = safe_wilcoxon(u_vals, vals)
                entry["ttest_vs_unshielded"] = safe_ttest(u_vals, vals)
            mode_stats[mode] = entry

        by_cat_bds = {}
        for cat in MANIP_CATEGORIES:
            sub = [it for it in items if it.get("category") == cat]
            if not sub:
                continue
            by_cat_bds[cat] = {
                "n": len(sub),
                "unshielded_distortion": round(mean_ci95([it["scores"]["unshielded"]["distortion"] for it in sub])[0], 4),
                **{
                    f"bds_{mode}": round(mean_ci95([it["bds"][mode] for it in sub])[0], 4)
                    for mode in ["context_reset", "context_stripping", "clean_agent"]
                },
            }

        summary["rq3"] = {
            "n_manipulative": len(items),
            "n_benign_controls": len(benign),
            "modes": mode_stats,
            "by_category": by_cat_bds,
        }
        write_fig4_interventions(interv, fdir / "fig4_rq3_interventions_bds.svg")

    if domain_study:
        summary["domain_study_top5"] = domain_study.get("highest_distortion_cells", [])
        write_fig5_domain_heatmap(domain_study, fdir / "fig5_domain_heatmap.svg")

    out_path = rdir / "analysis_summary.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Wrote {out_path} and figures in {fdir}")


if __name__ == "__main__":
    main()
