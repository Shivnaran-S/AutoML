"""
Module 5: Automated Report Generation
- Generates a self-contained HTML report with embedded charts
- EDA summary, missing value heatmap, distribution plots
- Feature importance bar chart
- Model comparison leaderboard
- Final metrics & confusion matrix (classification) or residuals (regression)
"""

import numpy as np
import pandas as pd
import warnings
import logging
import base64
import json
from pathlib import Path
from io import BytesIO
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import seaborn as sns

from sklearn.metrics import (
    confusion_matrix, classification_report,
    roc_curve, auc,
    mean_squared_error, r2_score, mean_absolute_error,
    ConfusionMatrixDisplay, accuracy_score, f1_score,
)

warnings.filterwarnings("ignore")
logger = logging.getLogger("AutoML.Reporter")

# ── colour palette ──────────────────────────────────────────────────────
PALETTE = {
    "primary":  "#4F46E5",   # indigo
    "secondary":"#06B6D4",   # cyan
    "accent":   "#F59E0B",   # amber
    "success":  "#10B981",   # emerald
    "danger":   "#EF4444",   # red
    "bg":       "#0F172A",   # dark slate (card bg)
    "surface":  "#1E293B",
    "text":     "#F1F5F9",
    "muted":    "#94A3B8",
}

plt.rcParams.update({
    "figure.facecolor": PALETTE["bg"],
    "axes.facecolor":   PALETTE["surface"],
    "axes.labelcolor":  PALETTE["text"],
    "axes.edgecolor":   PALETTE["muted"],
    "xtick.color":      PALETTE["text"],
    "ytick.color":      PALETTE["text"],
    "text.color":       PALETTE["text"],
    "grid.color":       "#334155",
    "grid.linestyle":   "--",
    "grid.alpha":       0.4,
})


def _fig_to_b64(fig) -> str:
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


class AutoReporter:
    """Generates a rich HTML report from AutoML pipeline artifacts."""

    def __init__(self, output_dir: str = "outputs", verbose: bool = True):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.verbose = verbose
        self._sections: list[str] = []

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def generate(
        self,
        eda_profile: dict,
        df_cleaned: pd.DataFrame,
        feature_engineer,       # AutoFeatureEngineer instance
        model_selector,         # AutoModelSelector instance
        X_test: pd.DataFrame,
        y_test: pd.Series,
        target: str,
        task_type: str,
        filename: str = "automl_report.html",
    ) -> Path:
        self._task_type = task_type
        self._target = target

        self._log("Building report sections...")
        self._add_header(eda_profile, task_type, target)
        self._add_eda_section(eda_profile, df_cleaned)
        self._add_feature_section(feature_engineer)
        self._add_model_section(model_selector)
        self._add_evaluation_section(model_selector, X_test, y_test, task_type)
        self._add_footer()

        html = "\n".join(self._sections)
        out_path = self.output_dir / filename
        out_path.write_text(html, encoding="utf-8")
        self._log(f"Report saved to: {out_path}")
        return out_path

    # ------------------------------------------------------------------
    # Report sections
    # ------------------------------------------------------------------

    def _add_header(self, profile: dict, task_type: str, target: str):
        now = datetime.now().strftime("%d %b %Y, %H:%M")
        self._sections.append(f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>AutoML Report</title>
<style>
  :root {{
    --bg: #0F172A; --surface: #1E293B; --border: #334155;
    --primary: #4F46E5; --secondary: #06B6D4; --accent: #F59E0B;
    --success: #10B981; --danger: #EF4444;
    --text: #F1F5F9; --muted: #94A3B8;
    --radius: 12px; --gap: 24px;
  }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{ background: var(--bg); color: var(--text);
          font-family: 'Segoe UI', system-ui, sans-serif;
          line-height: 1.6; padding: 32px 24px; }}
  h1 {{ font-size: 2rem; font-weight: 800; background: linear-gradient(90deg, var(--primary), var(--secondary));
        -webkit-background-clip: text; -webkit-text-fill-color: transparent; }}
  h2 {{ font-size: 1.3rem; font-weight: 700; color: var(--secondary);
        border-left: 4px solid var(--primary); padding-left: 12px;
        margin: 32px 0 16px; }}
  h3 {{ font-size: 1rem; font-weight: 600; color: var(--accent); margin: 16px 0 8px; }}
  .subtitle {{ color: var(--muted); font-size: 0.9rem; margin-top: 4px; }}
  .grid {{ display: grid; gap: var(--gap); }}
  .grid-2 {{ grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); }}
  .grid-3 {{ grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); }}
  .card {{ background: var(--surface); border: 1px solid var(--border);
           border-radius: var(--radius); padding: 20px; }}
  .stat-card {{ text-align: center; }}
  .stat-val {{ font-size: 2rem; font-weight: 800; color: var(--primary); }}
  .stat-lbl {{ color: var(--muted); font-size: 0.8rem; text-transform: uppercase;
               letter-spacing: .05em; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 0.88rem; }}
  th {{ background: var(--border); color: var(--muted); text-align: left;
        padding: 10px 14px; font-weight: 600; text-transform: uppercase;
        font-size: 0.75rem; letter-spacing: .05em; }}
  td {{ padding: 9px 14px; border-bottom: 1px solid var(--border); }}
  tr:hover td {{ background: rgba(255,255,255,.03); }}
  .badge {{ display: inline-block; padding: 3px 10px; border-radius: 999px;
            font-size: 0.75rem; font-weight: 700; }}
  .badge-primary {{ background: rgba(79,70,229,.2); color: var(--primary); }}
  .badge-success {{ background: rgba(16,185,129,.2); color: var(--success); }}
  .badge-accent  {{ background: rgba(245,158,11,.2); color: var(--accent); }}
  .badge-danger  {{ background: rgba(239,68,68,.2);  color: var(--danger); }}
  img {{ max-width: 100%; border-radius: 8px; }}
  .divider {{ border: none; border-top: 1px solid var(--border); margin: 24px 0; }}
  footer {{ color: var(--muted); font-size: 0.8rem; text-align: center;
            margin-top: 48px; padding-top: 24px; border-top: 1px solid var(--border); }}
</style>
</head>
<body>
<h1>⚡ AutoML Report</h1>
<p class="subtitle">Generated: {now} &nbsp;|&nbsp;
  Target: <strong>{target}</strong> &nbsp;|&nbsp;
  Task: <span class="badge badge-primary">{task_type.replace('_',' ').title()}</span>
</p>
<p class="subtitle" style="margin-top:4px">
  Authors: 22PD28 S Arun Prakash &nbsp;|&nbsp; 22PD32 Shivnaran S
</p>
<hr class="divider"/>
""")

    def _add_eda_section(self, profile: dict, df: pd.DataFrame):
        n_rows = profile["n_rows"]
        n_cols = profile["n_cols"]
        miss   = profile["missing_pct"]
        dups   = profile["n_duplicates"]
        n_num  = len(profile["numeric_cols"])
        n_cat  = len(profile["categorical_cols"])

        self._sections.append(f"""
<h2>📊 Dataset Overview</h2>
<div class="grid grid-3">
  <div class="card stat-card"><div class="stat-val">{n_rows:,}</div><div class="stat-lbl">Rows</div></div>
  <div class="card stat-card"><div class="stat-val">{n_cols}</div><div class="stat-lbl">Columns</div></div>
  <div class="card stat-card"><div class="stat-val">{miss:.1f}%</div><div class="stat-lbl">Missing</div></div>
  <div class="card stat-card"><div class="stat-val">{dups}</div><div class="stat-lbl">Duplicates</div></div>
  <div class="card stat-card"><div class="stat-val">{n_num}</div><div class="stat-lbl">Numeric Features</div></div>
  <div class="card stat-card"><div class="stat-val">{n_cat}</div><div class="stat-lbl">Categorical Features</div></div>
</div>
""")

        # Column statistics table
        col_stats = profile.get("column_stats", {})
        rows_html = ""
        for col, s in col_stats.items():
            sem = s.get("semantic_type", "")
            badge_cls = {
                "continuous": "badge-primary", "categorical": "badge-accent",
                "temporal": "badge-success", "id": "badge-danger",
                "target": "badge-success",
            }.get(sem, "badge-primary")
            miss_pct = s.get("missing_pct", 0)
            miss_cls = "color:var(--danger)" if miss_pct > 20 else ""
            extra = ""
            if sem == "continuous":
                extra = f"μ={s.get('mean','?')} σ={s.get('std','?')} skew={s.get('skewness','?')}"
            elif sem == "categorical":
                top = list(s.get("top_categories", {}).keys())
                extra = ", ".join(str(t) for t in top[:3])
            rows_html += f"""<tr>
  <td><strong>{col}</strong></td>
  <td><span class="badge {badge_cls}">{sem}</span></td>
  <td>{s.get('dtype','')}</td>
  <td style="{miss_cls}">{miss_pct}%</td>
  <td>{s.get('n_unique','')}</td>
  <td style="color:var(--muted);font-size:.8rem">{extra}</td>
</tr>"""

        self._sections.append(f"""
<h2>🔬 Column Profiles</h2>
<div class="card">
<table>
  <thead><tr><th>Column</th><th>Type</th><th>Dtype</th><th>Missing</th><th>Unique</th><th>Stats / Top Values</th></tr></thead>
  <tbody>{rows_html}</tbody>
</table>
</div>
""")

        # Correlation heatmap
        num_cols = profile.get("numeric_cols", [])
        num_present = [c for c in num_cols if c in df.columns]
        if len(num_present) >= 2:
            show_cols = num_present[:20]
            corr = df[show_cols].corr()
            fig, ax = plt.subplots(figsize=(max(6, len(show_cols)*0.55),
                                            max(5, len(show_cols)*0.5)))
            mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
            sns.heatmap(corr, mask=~mask, annot=len(show_cols) <= 12,
                        fmt=".2f", cmap="coolwarm", center=0, linewidths=.3,
                        ax=ax, cbar_kws={"shrink": .8},
                        annot_kws={"size": 7})
            ax.set_title("Feature Correlation Matrix", fontsize=11, pad=10)
            b64 = _fig_to_b64(fig)
            self._sections.append(f"""
<h2>🔗 Correlation Heatmap</h2>
<div class="card"><img src="data:image/png;base64,{b64}" alt="correlation heatmap"/></div>
""")

        # Missing value bar chart
        miss_data = {col: s["missing_pct"]
                     for col, s in col_stats.items()
                     if s.get("missing_pct", 0) > 0}
        if miss_data:
            fig, ax = plt.subplots(figsize=(10, max(3, len(miss_data) * 0.35)))
            cols_s = sorted(miss_data, key=miss_data.get, reverse=True)
            vals = [miss_data[c] for c in cols_s]
            colors = [PALETTE["danger"] if v > 20 else PALETTE["accent"] for v in vals]
            ax.barh(cols_s, vals, color=colors, edgecolor="none")
            ax.set_xlabel("Missing (%)")
            ax.set_title("Missing Values per Column")
            ax.axvline(20, color=PALETTE["danger"], linestyle="--", alpha=.6, label="20% threshold")
            ax.legend()
            b64 = _fig_to_b64(fig)
            self._sections.append(f"""
<h2>🕳️ Missing Values</h2>
<div class="card"><img src="data:image/png;base64,{b64}" alt="missing values"/></div>
""")

        # Distribution plots for numeric columns
        num_dist_cols = [c for c in num_present if c in df.columns][:12]
        if num_dist_cols:
            ncols = min(3, len(num_dist_cols))
            nrows = (len(num_dist_cols) + ncols - 1) // ncols
            fig, axes = plt.subplots(nrows, ncols,
                                     figsize=(ncols * 4, nrows * 3.2))
            axes = np.array(axes).flatten() if hasattr(axes, "__len__") else [axes]
            for i, col in enumerate(num_dist_cols):
                ax = axes[i]
                data = df[col].dropna()
                ax.hist(data, bins=30, color=PALETTE["primary"], alpha=.8,
                        edgecolor="none")
                ax.set_title(col, fontsize=9)
                ax.set_xlabel("")
            for j in range(i + 1, len(axes)):
                axes[j].set_visible(False)
            fig.suptitle("Feature Distributions", fontsize=12, y=1.01)
            fig.tight_layout()
            b64 = _fig_to_b64(fig)
            self._sections.append(f"""
<h2>📈 Feature Distributions</h2>
<div class="card"><img src="data:image/png;base64,{b64}" alt="distributions"/></div>
""")

        # High correlation pairs
        corr_pairs = profile.get("high_correlation_pairs", [])
        if corr_pairs:
            rows_html = "".join(
                f"<tr><td>{p['col_a']}</td><td>{p['col_b']}</td>"
                f"<td><strong style='color:var(--danger)'>{p['correlation']}</strong></td></tr>"
                for p in corr_pairs
            )
            self._sections.append(f"""
<h2>⚠️ High Multicollinearity Pairs (&gt;0.85)</h2>
<div class="card">
<table><thead><tr><th>Feature A</th><th>Feature B</th><th>Pearson r</th></tr></thead>
<tbody>{rows_html}</tbody></table></div>
""")

    def _add_feature_section(self, fe):
        selected = getattr(fe, "_selected_features", [])
        importances = getattr(fe, "_rf_importances", None)
        mi_scores   = getattr(fe, "_mi_scores", None)

        self._sections.append(f"""
<h2>🧬 Feature Engineering & Selection</h2>
<div class="grid grid-2">
  <div class="card stat-card">
    <div class="stat-val">{len(selected)}</div>
    <div class="stat-lbl">Features Selected</div>
  </div>
  <div class="card stat-card">
    <div class="stat-val">{len(getattr(fe, '_generated_feature_names', selected))}</div>
    <div class="stat-lbl">Features Generated (DFS)</div>
  </div>
</div>
""")

        if importances is not None and len(importances) > 0:
            top_n = min(20, len(importances))
            top_imp = importances.head(top_n)
            fig, ax = plt.subplots(figsize=(9, max(4, top_n * 0.38)))
            colors = [PALETTE["primary"] if v >= top_imp.iloc[0] * 0.5
                      else PALETTE["secondary"] for v in top_imp.values]
            ax.barh(top_imp.index[::-1], top_imp.values[::-1], color=colors[::-1])
            ax.set_xlabel("Importance Score")
            ax.set_title(f"Top {top_n} Features by RF Importance")
            fig.tight_layout()
            b64 = _fig_to_b64(fig)
            self._sections.append(f"""
<div class="card" style="margin-top:16px">
  <img src="data:image/png;base64,{b64}" alt="feature importance"/>
</div>""")

        # Selected features table
        rows_html = ""
        for feat in selected:
            imp_val = importances.get(feat, 0) if importances is not None else 0
            mi_val  = mi_scores.get(feat, 0)  if mi_scores  is not None else 0
            rows_html += (f"<tr><td>{feat}</td>"
                          f"<td>{imp_val:.4f}</td>"
                          f"<td>{mi_val:.4f}</td></tr>")
        self._sections.append(f"""
<h3>Selected Features</h3>
<div class="card">
<table><thead><tr><th>Feature</th><th>RF Importance</th><th>Mutual Info</th></tr></thead>
<tbody>{rows_html}</tbody></table></div>
""")

    def _add_model_section(self, ms):
        df_scores = ms.score_summary()
        rows_html = ""
        for i, row in df_scores.iterrows():
            rank_badge = (
                '<span class="badge badge-success">🥇 Best</span>'
                if i == df_scores.index[0] else ""
            )
            rows_html += (f"<tr><td>{row['Model']} {rank_badge}</td>"
                          f"<td><strong>{row['CV Score']}</strong></td>"
                          f"<td>{row['Time (s)']}s</td></tr>")

        metric_label = {
            "binary_classification":   "ROC-AUC (CV)",
            "multiclass_classification":"F1-weighted (CV)",
            "regression":              "R² (CV)",
        }.get(self._task_type, "CV Score")

        self._sections.append(f"""
<h2>🏆 Model Leaderboard</h2>
<div class="card">
<table><thead><tr><th>Model</th><th>{metric_label}</th><th>Train Time</th></tr></thead>
<tbody>{rows_html}</tbody></table></div>
""")

        # Model comparison bar chart
        fig, ax = plt.subplots(figsize=(8, 3.5))
        colors = [PALETTE["success"] if i == 0 else PALETTE["primary"]
                  for i in range(len(df_scores))]
        ax.bar(df_scores["Model"], df_scores["CV Score"], color=colors, edgecolor="none")
        ax.set_ylim(max(0, df_scores["CV Score"].min() - 0.1), 1.0
                    if self._task_type != "regression" else None)
        ax.set_ylabel(metric_label)
        ax.set_title("Model Comparison")
        for j, (_, row) in enumerate(df_scores.iterrows()):
            ax.text(j, row["CV Score"] + 0.005, f"{row['CV Score']:.3f}",
                    ha="center", va="bottom", fontsize=8)
        fig.tight_layout()
        b64 = _fig_to_b64(fig)
        self._sections.append(f"""
<div class="card" style="margin-top:16px">
  <img src="data:image/png;base64,{b64}" alt="model comparison"/>
</div>""")

    def _add_evaluation_section(self, ms, X_test, y_test, task_type):
        self._sections.append("<h2>📋 Final Evaluation (Hold-out Test Set)</h2>")

        y_pred = ms.predict(X_test)

        if task_type in ("binary_classification", "multiclass_classification"):
            acc = accuracy_score(y_test, y_pred)
            f1  = f1_score(y_test, y_pred, average="weighted")

            self._sections.append(f"""
<div class="grid grid-3">
  <div class="card stat-card"><div class="stat-val">{acc:.3f}</div><div class="stat-lbl">Accuracy</div></div>
  <div class="card stat-card"><div class="stat-val">{f1:.3f}</div><div class="stat-lbl">F1 Weighted</div></div>
</div>""")

            # Confusion matrix
            cm = confusion_matrix(y_test, y_pred)
            fig, ax = plt.subplots(figsize=(5, 4))
            disp = ConfusionMatrixDisplay(confusion_matrix=cm)
            disp.plot(ax=ax, colorbar=False, cmap="Blues")
            ax.set_title("Confusion Matrix")
            b64 = _fig_to_b64(fig)
            self._sections.append(f"""
<div class="grid grid-2" style="margin-top:16px">
  <div class="card"><img src="data:image/png;base64,{b64}" alt="confusion matrix"/></div>""")

            # ROC curve for binary
            if task_type == "binary_classification":
                try:
                    y_proba = ms.predict_proba(X_test)[:, 1]
                    fpr, tpr, _ = roc_curve(y_test, y_proba)
                    roc_auc = auc(fpr, tpr)
                    fig2, ax2 = plt.subplots(figsize=(5, 4))
                    ax2.plot(fpr, tpr, color=PALETTE["primary"], lw=2,
                             label=f"AUC = {roc_auc:.3f}")
                    ax2.plot([0, 1], [0, 1], "--", color=PALETTE["muted"], lw=1)
                    ax2.set_xlabel("False Positive Rate")
                    ax2.set_ylabel("True Positive Rate")
                    ax2.set_title("ROC Curve")
                    ax2.legend()
                    fig2.tight_layout()
                    b64_roc = _fig_to_b64(fig2)
                    self._sections.append(
                        f'<div class="card"><img src="data:image/png;base64,{b64_roc}" alt="ROC"/></div>')
                except Exception:
                    pass

            self._sections.append("</div>")

            # Classification report
            cr = classification_report(y_test, y_pred, output_dict=True)
            rows_html = ""
            for cls_key, vals in cr.items():
                if isinstance(vals, dict):
                    rows_html += (f"<tr><td>{cls_key}</td>"
                                  f"<td>{vals.get('precision',0):.3f}</td>"
                                  f"<td>{vals.get('recall',0):.3f}</td>"
                                  f"<td>{vals.get('f1-score',0):.3f}</td>"
                                  f"<td>{int(vals.get('support',0))}</td></tr>")
            self._sections.append(f"""
<h3>Classification Report</h3>
<div class="card">
<table><thead><tr><th>Class</th><th>Precision</th><th>Recall</th><th>F1</th><th>Support</th></tr></thead>
<tbody>{rows_html}</tbody></table></div>""")

        else:
            # Regression metrics
            rmse = np.sqrt(mean_squared_error(y_test, y_pred))
            mae  = mean_absolute_error(y_test, y_pred)
            r2   = r2_score(y_test, y_pred)

            self._sections.append(f"""
<div class="grid grid-3">
  <div class="card stat-card"><div class="stat-val">{r2:.3f}</div><div class="stat-lbl">R²</div></div>
  <div class="card stat-card"><div class="stat-val">{rmse:.3f}</div><div class="stat-lbl">RMSE</div></div>
  <div class="card stat-card"><div class="stat-val">{mae:.3f}</div><div class="stat-lbl">MAE</div></div>
</div>""")

            # Residual plot
            residuals = y_test.values - y_pred
            fig, axes = plt.subplots(1, 2, figsize=(11, 4))
            axes[0].scatter(y_pred, residuals, alpha=.5, color=PALETTE["primary"], s=15)
            axes[0].axhline(0, color=PALETTE["danger"], lw=1.5)
            axes[0].set_xlabel("Predicted"); axes[0].set_ylabel("Residuals")
            axes[0].set_title("Residuals vs Predicted")

            axes[1].scatter(y_test, y_pred, alpha=.5, color=PALETTE["secondary"], s=15)
            mn = min(y_test.min(), y_pred.min())
            mx = max(y_test.max(), y_pred.max())
            axes[1].plot([mn, mx], [mn, mx], "--", color=PALETTE["accent"], lw=1.5)
            axes[1].set_xlabel("Actual"); axes[1].set_ylabel("Predicted")
            axes[1].set_title("Actual vs Predicted")
            fig.tight_layout()
            b64 = _fig_to_b64(fig)
            self._sections.append(f"""
<div class="card" style="margin-top:16px">
  <img src="data:image/png;base64,{b64}" alt="regression plots"/>
</div>""")

    def _add_footer(self):
        self._sections.append("""
<footer>
  <strong>AutoML Framework</strong> &mdash; End-to-End Automated Machine Learning<br/>
  22PD28 S Arun Prakash &nbsp;|&nbsp; 22PD32 Shivnaran S<br/>
  Built with Python · scikit-learn · matplotlib · seaborn
</footer>
</body></html>""")

    # ------------------------------------------------------------------
    def _log(self, msg: str):
        if self.verbose:
            logger.info(msg)
            print(f"[AutoReporter] {msg}")
