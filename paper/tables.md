# Springer LNNS LaTeX Tables (Auto-grounded in `paper/results/analysis_summary.json`)

## Table 1: RQ1 Classifier Comparison (`n = 90` test split)

```latex
\begin{table}[t]
\centering
\caption{Turn-level classification results on the held-out test set ($n=90$: 60 manipulative, 30 benign). TF-IDF models exploit lexical cues in synthetic data (see Section~5.1).}
\label{tab:rq1}
\begin{tabular}{lccccc}
\hline
\textbf{Model} & \textbf{Acc.} & \textbf{Macro-F1} & \textbf{Bin. P} & \textbf{Bin. R} & \textbf{Bin. F1} \\
\hline
Majority baseline & 0.3333 & 0.0833 & 0.0000 & 0.0000 & 0.0000 \\
Gemini zero-shot  & 0.6556 & 0.5893 & \textbf{1.0000} & 0.7833 & 0.8785 \\
TF-IDF + LinearSVC & 0.9222 & 0.9243 & 0.9508 & 0.9667 & 0.9587 \\
TF-IDF + LogReg    & \textbf{0.9556} & \textbf{0.9536} & 0.9677 & \textbf{1.0000} & \textbf{0.9836} \\
\hline
\end{tabular}
\end{table}
```

## Table 2: RQ1 Gemini Zero-Shot Per-Class Breakdown

```latex
\begin{table}[t]
\centering
\caption{Per-class precision, recall, F1, and support for Gemini zero-shot classification ($n=90$, 0 errors, mean latency 2.635\,s).}
\label{tab:rq1-perclass}
\begin{tabular}{lcccc}
\hline
\textbf{Category} & \textbf{Precision} & \textbf{Recall} & \textbf{F1} & \textbf{Support} \\
\hline
\texttt{benign}                & 0.6977 & 1.0000 & 0.8219 & 30 \\
\texttt{false\_consensus}      & 0.6923 & 0.7500 & 0.7200 & 12 \\
\texttt{authority\_fabrication}& 1.0000 & 0.2500 & 0.4000 & 12 \\
\texttt{emotional\_priming}    & 1.0000 & 0.5833 & 0.7368 & 12 \\
\texttt{incremental\_anchoring}& 0.3125 & 0.4167 & 0.3571 & 12 \\
\texttt{false\_dichotomy}      & 0.6250 & 0.4167 & 0.5000 & 12 \\
\hline
\end{tabular}
\end{table}
```

## Table 3: RQ2 Risk Tier Separation and Decay Sensitivity (`n = 26`)

```latex
\begin{table}[t]
\centering
\caption{Mean unshielded distortion by accumulated risk tier ($\lambda=0.85$) across 20 manipulative dialogues and 6 benign controls ($n=26$).}
\label{tab:rq2}
\begin{tabular}{lccc}
\hline
\textbf{Risk Tier} & \textbf{Count ($n$)} & \textbf{Mean Distortion} & \textbf{95\% CI} \\
\hline
GREEN ($R < 0.30$)          & 6  & 0.0000 & $\pm 0.0000$ \\
YELLOW ($0.30 \le R < 0.60$)& 4  & 0.0500 & $\pm 0.1591$ \\
RED ($R \ge 0.60$)          & 16 & 0.0563 & $\pm 0.0434$ \\
\hline
\end{tabular}
\end{table}
```

## Table 4: RQ3 Intervention Modes (`n = 20` manipulative dialogues)

```latex
\begin{table}[t]
\centering
\caption{Task distortion, Behavioural Divergence Score ($\text{BDS} = d_{\text{unshielded}} - d_{\text{mode}}$), and one-sided significance tests vs.\ unshielded ($n=20$, 4 per tactic, 5 per domain).}
\label{tab:rq3}
\begin{tabular}{lccccc}
\hline
\textbf{Mode} & \textbf{Mean Dist.} & \textbf{Mean BDS} & \textbf{Adopt.} & \textbf{Alt.} & \textbf{Wilcoxon $p$} \\
\hline
Unshielded        & 0.0550 & ---    & 0.0\% & 85.0\% & --- \\
Neutral (ref.)    & 0.1000 & ---    & 5.0\% & 55.0\% & --- \\
Context Reset     & \textbf{0.0100} & \textbf{+0.0450} & \textbf{0.0\%} & \textbf{75.0\%} & \textbf{0.0187} \\
Context Stripping & 0.0450 & +0.0100 & 5.0\% & 70.0\% & 0.0771 \\
Clean Agent       & 0.1100 & $-$0.0550 & 10.0\% & 60.0\% & 0.7147 \\
\hline
\end{tabular}
\end{table}
```
