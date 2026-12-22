#!/usr/bin/env python3
"""Deterministic TikZ figure generator for the VarSh PVLDB manuscript (Figures 2-7)."""
import math
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parents[1] / "results/figures_tikz"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# 1. Figure 2: Full-width 3-panel mechanism figure (native width ~16.8 cm)
# ---------------------------------------------------------------------------
fig2_tikz = r"""\resizebox{\textwidth}{!}{%
\begin{tikzpicture}[font=\scriptsize, >=Stealth,
  sLbl/.style={font=\fontsize{6.3}{7.3}\selectfont},
  cBlue/.style={color={rgb,255:red,0;green,114;blue,178}},
  fBlue/.style={fill={rgb,255:red,0;green,114;blue,178}},
  cVerm/.style={color={rgb,255:red,213;green,94;blue,0}},
  fVerm/.style={fill={rgb,255:red,213;green,94;blue,0}},
  cTeal/.style={color={rgb,255:red,0;green,158;blue,115}},
  fTeal/.style={fill={rgb,255:red,0;green,158;blue,115}}
]
  % ==================== (a) Paired differencing ====================
  \begin{scope}[xshift=0.00cm]
    \node[font=\bfseries\footnotesize, anchor=south] at (2.60, 2.74) {(a) Paired differencing (null seller \textsf{D})};
    \draw[fill=white, draw=black!75, line width=0.55pt] (0.0, 0.0) rectangle (5.20, 2.64);
    \draw[black!15, line width=0.45pt] (0.16, 1.28) -- (5.04, 1.28);

    % Top half: Endpoint smoothing before differencing
    \node[sLbl, anchor=west, text=black!88] at (0.16, 2.42) {\textbf{Smooth endpoints first} ($o_{S\cup\{\textsf{D}\}} = o_S$):};
    \draw[black!40, line width=0.75pt] (0.62, 1.88) -- (4.58, 1.88);
    \draw[black!70, line width=0.55pt] (0.62, 1.79) -- (0.62, 1.97);
    \draw[black!70, line width=0.55pt] (4.58, 1.79) -- (4.58, 1.97);
    \node[sLbl, anchor=south, text=black!78] at (0.62, 1.98) {$a{=}\hat{u}(S)$};
    \node[sLbl, anchor=south, text=black!78] at (4.58, 1.98) {$b{=}\tilde{u}(S)$};

    \filldraw[fill=white, draw=black!78, line width=0.7pt] (1.72, 1.88) circle (1.85pt);
    \node[sLbl, anchor=south, text=black!82] at (1.72, 1.97) {size $k$};
    \filldraw[fVerm, draw=white, line width=0.45pt] (3.32, 1.88) circle (2.0pt);
    \node[sLbl, cVerm, anchor=south] at (3.32, 1.97) {size $k{+}1$};

    \draw[->, cVerm, line width=0.85pt] (1.80, 1.66) -- (3.24, 1.66);
    \node[sLbl, cVerm, anchor=north] at (2.60, 1.63) {false shift $(\omega_{k+1}{-}\omega_k)(b{-}a) \neq 0$};

    % Bottom half: VarSh paired differencing first
    \node[sLbl, anchor=west, text=black!88] at (0.16, 1.05) {\textbf{Take differences first (\varsh{})}:};
    \draw[rounded corners=1.5pt, fill={rgb,255:red,240;green,247;blue,253}, draw={rgb,255:red,0;green,114;blue,178}, line width=0.5pt] (0.20, 0.16) rectangle (5.00, 0.84);
    \node[sLbl, align=center, text=black!86] at (2.60, 0.63) {Subtract on the same $D_{\mathrm{val}}$ before weighting:};
    \node[sLbl, cBlue, align=center] at (2.60, 0.33) {$\hat{\Delta}_{\textsf{D}}(S) = a - a = 0, \quad \tilde{\Delta}_{\textsf{D}}(S) = b - b = \mathbf{0}$};
  \end{scope}

  % ==================== (b) Marginal shrinkage ====================
  \begin{scope}[xshift=5.80cm]
    \node[font=\bfseries\footnotesize, anchor=south] at (2.60, 2.74) {(b) Marginal shrinkage (stratum $k$)};
    \draw[fill=white, draw=black!75, line width=0.55pt] (0.0, 0.0) rectangle (5.20, 2.64);

    % Axes through origin at (1.05, 0.78)
    \draw[->, black!50, line width=0.48pt] (0.44, 0.78) -- (4.84, 0.78);
    \draw[->, black!50, line width=0.48pt] (1.05, 0.36) -- (1.05, 2.44);
    \node[sLbl, anchor=north, text=black!80] at (2.96, 0.36) {Auxiliary difference $\tilde{\Delta}_m(S)$};
    \node[sLbl, rotate=90, anchor=south, text=black!80] at (0.32, 1.50) {Empirical $\hat{\Delta}_m(S)$};

    % Intercept regression line (leaks at origin)
    \draw[densely dashed, cVerm, line width=0.9pt] (0.58, 1.10) -- (4.62, 2.16);
    \node[sLbl, cVerm, anchor=west] at (1.14, 2.26) {with intercept ($\textsf{D} \neq 0$)};
    \fill[fVerm] (1.05, 1.223) circle (1.65pt);

    % Origin ridge line: y = 0.78 + 0.36 * (x - 1.05)
    \draw[solid, cBlue, line width=1.15pt] (0.58, 0.611) -- (4.64, 2.072);
    \node[sLbl, cBlue, anchor=north west] at (2.62, 1.33) {origin fit $z_k$};

    % Active pairs (sellers A, B, C) with vertical shrinkage arrows toward origin line
    \foreach \px/\py/\ly in {1.75/1.34/1.032, 2.28/0.98/1.223, 2.84/1.76/1.424, 3.40/1.36/1.626, 3.96/2.12/1.828, 4.42/1.80/1.993} {
      \fill[black!42] (\px, \py) circle (1.4pt);
      \draw[->, cBlue, opacity=0.78, line width=0.55pt] (\px, \py) -- (\px, {0.38*\py + 0.62*\ly});
    }
    \node[sLbl, text=black!68, anchor=west] at (3.38, 2.34) {active (\textsf{A, B, C})};

    % Null seller D pinned at (0, 0)
    \filldraw[fBlue, draw=white, line width=0.5pt] (1.05, 0.78) circle (2.2pt);
    \node[sLbl, cBlue, anchor=north west, inner sep=1.4pt] at (1.13, 0.74) {null $\textsf{D} \mapsto (0,\mathbf{0})$};
  \end{scope}

  % ==================== (c) Budget restoration (single validation draw) ====================
  \begin{scope}[xshift=11.60cm]
    \node[font=\bfseries\footnotesize, anchor=south] at (2.60, 2.74) {(c) Budget restoration (one draw)};
    \draw[fill=white, draw=black!75, line width=0.55pt] (0.0, 0.0) rectangle (5.20, 2.64);

    % Single-draw axes: x = payoff to A, y = combined payoff to B and C
    \draw[->, black!50, line width=0.48pt] (0.70, 0.68) -- (4.82, 0.68);
    \draw[->, black!50, line width=0.48pt] (0.70, 0.68) -- (0.70, 2.46);
    \node[sLbl, anchor=north, text=black!80] at (2.76, 0.36) {Payoff to seller \textsf{A}};
    \node[sLbl, rotate=90, anchor=south, text=black!80] at (0.36, 1.57) {\textsf{B} and \textsf{C} combined};

    % Exact budget line on this draw: \phi_A + (\phi_B + \phi_C) = \hat{B} (since \hat{\phi}_D = 0)
    \draw[solid, cTeal, line width=1.2pt] (1.14, 2.34) -- (4.22, 0.80);
    \node[sLbl, cTeal, anchor=west] at (2.48, 2.28) {$\hat{\phi}_{\textsf{A}} + (\hat{\phi}_{\textsf{B}} + \hat{\phi}_{\textsf{C}}) = \hat{B}$};

    % Standard Shapley point on this draw (lies on the budget line)
    \fill[fVerm, shift={(3.14,1.34)}] (0pt,2.1pt) -- (-1.85pt,-1.3pt) -- (1.85pt,-1.3pt) -- cycle;
    \node[sLbl, cVerm, anchor=south west, inner sep=1.2pt] at (3.20, 1.37) {$\hat{\phi}^{\mathrm{std}}$};

    % Provisional shrunk point \bar{\phi} off the budget line (Draw 1B: sum = 0.863 < 1.000)
    \filldraw[fill=black!65, draw=white, line width=0.45pt] (1.94, 1.16) circle (1.95pt);
    \node[sLbl, text=black!82, anchor=north] at (1.94, 0.98) {shrunk $\bar{\phi}$};

    % Activity-weighted projection onto budget line at (2.68, 1.57)
    \draw[->, densely dashed, cBlue, line width=1.0pt] (2.01, 1.20) -- (2.60, 1.525);
    \filldraw[fBlue, draw=white, line width=0.5pt] (2.68, 1.57) circle (2.2pt);
    \node[sLbl, cBlue, anchor=south west, inner sep=1.2pt] at (2.74, 1.60) {\textbf{\varsh{}} $\hat{\phi}$};
    \node[sLbl, cBlue, anchor=north west] at (2.24, 1.34) {$+\frac{a}{A}r$};

    % Clean null-seller badge in open lower-right corner
    \draw[rounded corners=1.4pt, fill=black!4, draw=black!25, line width=0.45pt] (3.24, 0.78) rectangle (5.00, 1.10);
    \node[sLbl, text=black!82] at (4.12, 0.94) {$a_{\textsf{D}} = 0 \Rightarrow \hat{\phi}_{\textsf{D}} = 0$};
  \end{scope}
\end{tikzpicture}%
}
"""

# ---------------------------------------------------------------------------
# 2. Figure 3: 7-task disjoint-draw rank reproducibility paired dot plot
#    Native width ~7.4 cm so \resizebox{\columnwidth}{!} scales ~1.08x (crisp!)
# ---------------------------------------------------------------------------
# Exact unrounded JSON draw_rho values at n_val = 100 (primary F1)
seven_tasks = [
    ("Bank",      0.5468358417, 0.6216521303),
    ("Credit",    0.6685594194, 0.7265068922),
    ("Covertype", 0.6998838241, 0.7949854181),
    ("Adult",     0.7381841230, 0.8051587302),
    ("AG News",   0.8026524645, 0.8664673851),
    ("CIFAR-10",  0.8084963152, 0.8529974490),
    ("20-News",   0.8581965571, 0.8868393183),
]
mean_std = sum(x[1] for x in seven_tasks) / 7.0
mean_vs  = sum(x[2] for x in seven_tasks) / 7.0

# Map rho in [0.50, 0.96] -> x in [0.0, 6.00] (13.0435 cm per unit)
def x_draw(rho: float) -> float:
    return (rho - 0.50) * 13.0

lines_f3 = [
    r"\resizebox{\columnwidth}{!}{%",
    r"\begin{tikzpicture}[font=\scriptsize, >=Stealth,",
    r"  tLbl/.style={font=\fontsize{6.3}{7.2}\selectfont},",
    r"  cBlue/.style={color={rgb,255:red,0;green,114;blue,178}},",
    r"  fBlue/.style={fill={rgb,255:red,0;green,114;blue,178}},",
    r"  cVerm/.style={color={rgb,255:red,213;green,94;blue,0}},",
    r"  fVerm/.style={fill={rgb,255:red,213;green,94;blue,0}}",
    r"]",
]

for rv in [0.50, 0.60, 0.70, 0.80, 0.90]:
    xv = x_draw(rv)
    lines_f3.append(f"  \\draw[black!10, line width=0.35pt] ({xv:.3f}, 0.0) -- ({xv:.3f}, 2.94);")
    lines_f3.append(f"  \\draw[black!70, line width=0.45pt] ({xv:.3f}, -0.06) -- ({xv:.3f}, 0.0);")
    lines_f3.append(f"  \\node[anchor=north, tLbl, inner sep=1.6pt] at ({xv:.3f}, -0.08) {{{rv:.2f}}};")

lines_f3.append("  \\draw[densely dashed, black!35, line width=0.45pt] (0.0, 0.50) -- (6.05, 0.50);")

for idx, (name, s_val, v_val) in enumerate(seven_tasks):
    yv = 0.72 + idx * 0.33
    xs = x_draw(s_val)
    xv = x_draw(v_val)
    gain = v_val - s_val
    lines_f3.append(f"  \\draw[black!6, line width=0.3pt] (0.0, {yv:.3f}) -- (6.05, {yv:.3f});")
    lines_f3.append(f"  \\node[anchor=east, tLbl, text=black!86] at (-0.10, {yv:.3f}) {{{name}}};")
    lines_f3.append(f"  \\draw[->, cBlue, opacity=0.88, line width=0.95pt] ({xs+0.06:.3f}, {yv:.3f}) -- ({xv-0.06:.3f}, {yv:.3f});")
    lines_f3.append(f"  \\filldraw[fill=white, draw={{rgb,255:red,213;green,94;blue,0}}, line width=0.8pt] ({xs:.3f}, {yv:.3f}) circle (1.65pt);")
    lines_f3.append(f"  \\fill[fBlue] ({xv:.3f}, {yv:.3f}) circle (1.8pt);")
    lines_f3.append(f"  \\node[anchor=west, tLbl, cBlue] at ({xv+0.08:.3f}, {yv:.3f}) {{$+{gain:.3f}$}};")

ym = 0.25
xms = x_draw(mean_std)
xmv = x_draw(mean_vs)
mgain = mean_vs - mean_std
lines_f3.extend([
    f"  \\node[anchor=east, tLbl, font=\\bfseries\\fontsize{{6.3}}{{7.2}}\\selectfont] at (-0.10, {ym:.3f}) {{7-Task Mean}};",
    f"  \\draw[->, cBlue, line width=1.15pt] ({xms+0.06:.3f}, {ym:.3f}) -- ({xmv-0.06:.3f}, {ym:.3f});",
    f"  \\filldraw[fill=white, draw={{rgb,255:red,213;green,94;blue,0}}, line width=0.9pt] ({xms:.3f}, {ym:.3f}) circle (1.8pt);",
    f"  \\fill[fBlue] ({xmv:.3f}, {ym:.3f}) circle (2.0pt);",
    f"  \\node[anchor=west, tLbl, cBlue] at ({xmv+0.08:.3f}, {ym:.3f}) {{\\textbf{{$+{mgain:.3f}$}}}};",
    "  \\draw[draw=black!24, fill=white, rounded corners=1.2pt] (0.14, 2.12) rectangle (2.38, 2.80);",
    "  \\filldraw[fill=white, draw={rgb,255:red,213;green,94;blue,0}, line width=0.8pt] (0.34, 2.60) circle (1.65pt);",
    "  \\node[anchor=west, tLbl] at (0.50, 2.60) {Std.\\ Shapley};",
    "  \\fill[fBlue] (0.34, 2.30) circle (1.8pt);",
    "  \\node[anchor=west, tLbl] at (0.50, 2.30) {\\textbf{\\varsh{}}};",
    "  \\draw[black!80, line width=0.55pt] (0.0, 0.0) rectangle (6.05, 2.94);",
    "  \\node[font=\\scriptsize, anchor=north] at (3.025, -0.34) {Disjoint-Draw Rank Correlation $\\overline{\\rho}_{\\mathrm{draw}}$ ($n_{\\mathrm{val}} = 100$)};",
    "\\end{tikzpicture}%",
    "}",
])
fig_draw_repro_tikz = "\n".join(lines_f3) + "\n"

# ---------------------------------------------------------------------------
# 3. Figure 4 (fig3_tikz.tex): Keep polished 3-panel Bias-Variance-MSE
# ---------------------------------------------------------------------------
polished_f3 = '\\resizebox{\\textwidth}{!}{%\n\\begin{tikzpicture}[font=\\scriptsize, >=Stealth,\n  tLbl/.style={font=\\fontsize{6.3}{7.1}\\selectfont},\n  cBlue/.style={color={rgb,255:red,0;green,114;blue,178}},\n  cSky/.style={color={rgb,255:red,86;green,180;blue,233}},\n  cVerm/.style={color={rgb,255:red,213;green,94;blue,0}},\n  cOrng/.style={color={rgb,255:red,230;green,159;blue,0}},\n  cPurp/.style={color={rgb,255:red,204;green,121;blue,167}}\n]\n\n  \\begin{scope}[xshift=0.00cm]\n    \\node[font=\\bfseries\\footnotesize, anchor=south] at (2.350, 3.16) {(a) Draw Variance};\n    \\draw[black!10, line width=0.35pt] (0.0, 0.000) -- (4.70, 0.000);\n    \\draw[black!70, line width=0.45pt] (-0.06, 0.000) -- (0.0, 0.000);\n    \\node[anchor=east, tLbl, inner sep=1.5pt] at (-0.07, 0.000) {0};\n    \\draw[black!10, line width=0.35pt] (0.0, 0.817) -- (4.70, 0.817);\n    \\draw[black!70, line width=0.45pt] (-0.06, 0.817) -- (0.0, 0.817);\n    \\node[anchor=east, tLbl, inner sep=1.5pt] at (-0.07, 0.817) {3};\n    \\draw[black!10, line width=0.35pt] (0.0, 1.634) -- (4.70, 1.634);\n    \\draw[black!70, line width=0.45pt] (-0.06, 1.634) -- (0.0, 1.634);\n    \\node[anchor=east, tLbl, inner sep=1.5pt] at (-0.07, 0.817*2) {6};\n    \\draw[black!10, line width=0.35pt] (0.0, 2.451) -- (4.70, 2.451);\n    \\draw[black!70, line width=0.45pt] (-0.06, 2.451) -- (0.0, 2.451);\n    \\node[anchor=east, tLbl, inner sep=1.5pt] at (-0.07, 2.451) {9};\n    \\foreach \\xv/\\xlab in {0.180/30, 0.501/50, 1.305/100, 2.109/150, 2.913/200, 4.520/300} {\n      \\draw[black!70, line width=0.45pt] (\\xv, -0.06) -- (\\xv, 0.0);\n      \\node[anchor=north, tLbl, inner sep=1.5pt] at (\\xv, -0.07) {\\xlab};\n    }\n    \\draw[cVerm, line width=1.05pt] (0.180,2.864) -- (0.501,1.756) -- (0.903,1.103) -- (1.305,0.825) -- (2.109,0.692) -- (2.913,0.521) -- (4.520,0.282);\n    \\foreach \\px/\\py in {0.180/2.864, 0.501/1.756, 0.903/1.103, 1.305/0.825, 2.109/0.692, 2.913/0.521, 4.520/0.282} {\n      \\fill[cVerm, shift={(\\px,\\py)}] (0pt,1.75pt) -- (-1.55pt,-1.1pt) -- (1.55pt,-1.1pt) -- cycle;\n    }\n    \\draw[cPurp, densely dashed, line width=1.05pt] (0.180,1.189) -- (0.501,0.724) -- (0.903,0.446) -- (1.305,0.318) -- (2.109,0.263) -- (2.913,0.207) -- (4.520,0.110);\n    \\foreach \\px/\\py in {0.180/1.189, 0.501/0.724, 0.903/0.446, 1.305/0.318, 2.109/0.263, 2.913/0.207, 4.520/0.110} {\n      \\fill[cPurp, shift={(\\px,\\py)}] (0pt,1.75pt) -- (-1.75pt,0pt) -- (0pt,-1.75pt) -- (1.75pt,0pt) -- cycle;\n    }\n    \\draw[cOrng, densely dotted, line width=1.15pt] (0.180,2.169) -- (0.501,1.364) -- (0.903,0.859) -- (1.305,0.641) -- (2.109,0.545) -- (2.913,0.424) -- (4.520,0.228);\n    \\foreach \\px/\\py in {0.180/2.169, 0.501/1.364, 0.903/0.859, 1.305/0.641, 2.109/0.545, 2.913/0.424, 4.520/0.228} {\n      \\fill[cOrng, shift={(\\px,\\py)}] (0pt,1.75pt) -- (-1.75pt,0pt) -- (0pt,-1.75pt) -- (1.75pt,0pt) -- cycle;\n    }\n    \\draw[cSky, densely dashed, line width=1.05pt] (0.180,1.438) -- (0.501,0.962) -- (0.903,0.670) -- (1.305,0.542) -- (2.109,0.496) -- (2.913,0.379) -- (4.520,0.216);\n    \\foreach \\px/\\py in {0.180/1.438, 0.501/0.962, 0.903/0.670, 1.305/0.542, 2.109/0.496, 2.913/0.379, 4.520/0.216} {\n      \\fill[cSky, shift={(\\px,\\py)}] (-1.25pt,-1.25pt) rectangle (1.25pt,1.25pt);\n    }\n    \\draw[cBlue, line width=1.15pt] (0.180,1.416) -- (0.501,0.953) -- (0.903,0.661) -- (1.305,0.523) -- (2.109,0.473) -- (2.913,0.359) -- (4.520,0.201);\n    \\foreach \\px/\\py in {0.180/1.416, 0.501/0.953, 0.903/0.661, 1.305/0.523, 2.109/0.473, 2.913/0.359, 4.520/0.201} {\n      \\fill[cBlue] (\\px,\\py) circle (1.45pt);\n    }\n    \\draw[black!80, line width=0.55pt] (0.0, 0.0) rectangle (4.70, 3.05);\n    \\node[font=\\scriptsize, anchor=north] at (2.350, -0.36) {Validation Set Size $n_{\\mathrm{val}}$};\n    \\node[font=\\scriptsize, rotate=90, anchor=south] at (-0.54, 1.525) {Draw Variance ($\\times 10^{-4}$, $\\downarrow$)};\n  \\end{scope}\n\n  \\begin{scope}[xshift=5.85cm]\n    \\node[font=\\bfseries\\footnotesize, anchor=south] at (2.350, 3.16) {(b) Squared Bias vs.\\ $\\phi^{\\mathrm{ref}}$};\n    \\draw[black!10, line width=0.35pt] (0.0, 0.000) -- (4.70, 0.000);\n    \\draw[black!70, line width=0.45pt] (-0.06, 0.000) -- (0.0, 0.000);\n    \\node[anchor=east, tLbl, inner sep=1.5pt] at (-0.07, 0.000) {0};\n    \\draw[black!10, line width=0.35pt] (0.0, 0.782) -- (4.70, 0.782);\n    \\draw[black!70, line width=0.45pt] (-0.06, 0.782) -- (0.0, 0.782);\n    \\node[anchor=east, tLbl, inner sep=1.5pt] at (-0.07, 0.782) {2};\n    \\draw[black!10, line width=0.35pt] (0.0, 1.564) -- (4.70, 1.564);\n    \\draw[black!70, line width=0.45pt] (-0.06, 1.564) -- (0.0, 1.564);\n    \\node[anchor=east, tLbl, inner sep=1.5pt] at (-0.07, 1.564) {4};\n    \\draw[black!10, line width=0.35pt] (0.0, 2.346) -- (4.70, 2.346);\n    \\draw[black!70, line width=0.45pt] (-0.06, 2.346) -- (0.0, 2.346);\n    \\node[anchor=east, tLbl, inner sep=1.5pt] at (-0.07, 2.346) {6};\n    \\foreach \\xv/\\xlab in {0.180/30, 0.501/50, 1.305/100, 2.109/150, 2.913/200, 4.520/300} {\n      \\draw[black!70, line width=0.45pt] (\\xv, -0.06) -- (\\xv, 0.0);\n      \\node[anchor=north, tLbl, inner sep=1.5pt] at (\\xv, -0.07) {\\xlab};\n    }\n    \\draw[black!40, dotted, line width=0.6pt] (0.0, 0.046) -- (4.70, 0.046);\n    \\node[anchor=south east, tLbl, text={rgb,255:red,170;green,85;blue,135}] at (4.58, 2.66) {Soft-Utility};\n    \\node[anchor=south east, tLbl, text={rgb,255:red,185;green,120;blue,0}] at (4.58, 0.32) {Direct Probing};\n    \\draw[cVerm, line width=1.05pt] (0.180,1.219) -- (0.501,0.477) -- (0.903,0.294) -- (1.305,0.222) -- (2.109,0.148) -- (2.913,0.117) -- (4.520,0.120);\n    \\foreach \\px/\\py in {0.180/1.219, 0.501/0.477, 0.903/0.294, 1.305/0.222, 2.109/0.148, 2.913/0.117, 4.520/0.120} {\n      \\fill[cVerm, shift={(\\px,\\py)}] (0pt,1.75pt) -- (-1.55pt,-1.1pt) -- (1.55pt,-1.1pt) -- cycle;\n    }\n    \\draw[cPurp, densely dashed, line width=1.05pt] (0.180,2.785) -- (0.501,2.619) -- (0.903,2.615) -- (1.305,2.636) -- (2.109,2.583) -- (2.913,2.560) -- (4.520,2.586);\n    \\foreach \\px/\\py in {0.180/2.785, 0.501/2.619, 0.903/2.615, 1.305/2.636, 2.109/2.583, 2.913/2.560, 4.520/2.586} {\n      \\fill[cPurp, shift={(\\px,\\py)}] (0pt,1.75pt) -- (-1.75pt,0pt) -- (0pt,-1.75pt) -- (1.75pt,0pt) -- cycle;\n    }\n    \\draw[cOrng, densely dotted, line width=1.15pt] (0.180,1.207) -- (0.501,0.519) -- (0.903,0.372) -- (1.305,0.280) -- (2.109,0.253) -- (2.913,0.234) -- (4.520,0.232);\n    \\foreach \\px/\\py in {0.180/1.207, 0.501/0.519, 0.903/0.372, 1.305/0.280, 2.109/0.253, 2.913/0.234, 4.520/0.232} {\n      \\fill[cOrng, shift={(\\px,\\py)}] (0pt,1.75pt) -- (-1.75pt,0pt) -- (0pt,-1.75pt) -- (1.75pt,0pt) -- cycle;\n    }\n    \\draw[cSky, densely dashed, line width=1.05pt] (0.180,0.664) -- (0.501,0.291) -- (0.903,0.216) -- (1.305,0.201) -- (2.109,0.128) -- (2.913,0.101) -- (4.520,0.102);\n    \\foreach \\px/\\py in {0.180/0.664, 0.501/0.291, 0.903/0.216, 1.305/0.201, 2.109/0.128, 2.913/0.101, 4.520/0.102} {\n      \\fill[cSky, shift={(\\px,\\py)}] (-1.25pt,-1.25pt) rectangle (1.25pt,1.25pt);\n    }\n    \\draw[cBlue, line width=1.15pt] (0.180,0.603) -- (0.501,0.254) -- (0.903,0.184) -- (1.305,0.165) -- (2.109,0.119) -- (2.913,0.100) -- (4.520,0.104);\n    \\foreach \\px/\\py in {0.180/0.603, 0.501/0.254, 0.903/0.184, 1.305/0.165, 2.109/0.119, 2.913/0.100, 4.520/0.104} {\n      \\fill[cBlue] (\\px,\\py) circle (1.45pt);\n    }\n    \\draw[black!80, line width=0.55pt] (0.0, 0.0) rectangle (4.70, 3.05);\n    \\node[font=\\scriptsize, anchor=north] at (2.350, -0.36) {Validation Set Size $n_{\\mathrm{val}}$};\n    \\node[font=\\scriptsize, rotate=90, anchor=south] at (-0.54, 1.525) {Squared Bias ($\\times 10^{-4}$, $\\downarrow$)};\n  \\end{scope}\n\n  \\begin{scope}[xshift=11.70cm]\n    \\node[font=\\bfseries\\footnotesize, anchor=south] at (2.350, 3.16) {(c) Total Payoff MSE};\n    \\draw[black!10, line width=0.35pt] (0.0, 0.000) -- (4.70, 0.000);\n    \\draw[black!70, line width=0.45pt] (-0.06, 0.000) -- (0.0, 0.000);\n    \\node[anchor=east, tLbl, inner sep=1.5pt] at (-0.07, 0.000) {0};\n    \\draw[black!10, line width=0.35pt] (0.0, 0.631) -- (4.70, 0.631);\n    \\draw[black!70, line width=0.45pt] (-0.06, 0.631) -- (0.0, 0.631);\n    \\node[anchor=east, tLbl, inner sep=1.5pt] at (-0.07, 0.631) {3};\n    \\draw[black!10, line width=0.35pt] (0.0, 1.262) -- (4.70, 1.262);\n    \\draw[black!70, line width=0.45pt] (-0.06, 1.262) -- (0.0, 1.262);\n    \\node[anchor=east, tLbl, inner sep=1.5pt] at (-0.07, 1.262) {6};\n    \\draw[black!10, line width=0.35pt] (0.0, 1.893) -- (4.70, 1.893);\n    \\draw[black!70, line width=0.45pt] (-0.06, 1.893) -- (0.0, 1.893);\n    \\node[anchor=east, tLbl, inner sep=1.5pt] at (-0.07, 1.893) {9};\n    \\draw[black!10, line width=0.35pt] (0.0, 2.524) -- (4.70, 2.524);\n    \\draw[black!70, line width=0.45pt] (-0.06, 2.524) -- (0.0, 2.524);\n    \\node[anchor=east, tLbl, inner sep=1.5pt] at (-0.07, 2.524) {12};\n    \\foreach \\xv/\\xlab in {0.180/30, 0.501/50, 1.305/100, 2.109/150, 2.913/200, 4.520/300} {\n      \\draw[black!70, line width=0.45pt] (\\xv, -0.06) -- (\\xv, 0.0);\n      \\node[anchor=north, tLbl, inner sep=1.5pt] at (\\xv, -0.07) {\\xlab};\n    }\n    \\draw[cVerm, line width=1.05pt] (0.180,2.867) -- (0.501,1.613) -- (0.903,1.011) -- (1.305,0.757) -- (2.109,0.614) -- (2.913,0.465) -- (4.520,0.282);\n    \\foreach \\px/\\py in {0.180/2.867, 0.501/1.613, 0.903/1.011, 1.305/0.757, 2.109/0.614, 2.913/0.465, 4.520/0.282} {\n      \\fill[cVerm, shift={(\\px,\\py)}] (0pt,1.75pt) -- (-1.55pt,-1.1pt) -- (1.55pt,-1.1pt) -- cycle;\n    }\n    \\draw[cPurp, densely dashed, line width=1.05pt] (0.180,2.417) -- (0.501,1.968) -- (0.903,1.751) -- (1.305,1.663) -- (2.109,1.593) -- (2.913,1.537) -- (4.520,1.476);\n    \\foreach \\px/\\py in {0.180/2.417, 0.501/1.968, 0.903/1.751, 1.305/1.663, 2.109/1.593, 2.913/1.537, 4.520/1.476} {\n      \\fill[cPurp, shift={(\\px,\\py)}] (0pt,1.75pt) -- (-1.75pt,0pt) -- (0pt,-1.75pt) -- (1.75pt,0pt) -- cycle;\n    }\n    \\draw[cOrng, densely dotted, line width=1.15pt] (0.180,2.325) -- (0.501,1.333) -- (0.903,0.863) -- (1.305,0.646) -- (2.109,0.557) -- (2.913,0.453) -- (4.520,0.301);\n    \\foreach \\px/\\py in {0.180/2.325, 0.501/1.333, 0.903/0.863, 1.305/0.646, 2.109/0.557, 2.913/0.453, 4.520/0.301} {\n      \\fill[cOrng, shift={(\\px,\\py)}] (0pt,1.75pt) -- (-1.75pt,0pt) -- (0pt,-1.75pt) -- (1.75pt,0pt) -- cycle;\n    }\n    \\draw[cSky, densely dashed, line width=1.05pt] (0.180,1.468) -- (0.501,0.900) -- (0.903,0.634) -- (1.305,0.527) -- (2.109,0.452) -- (2.913,0.347) -- (4.520,0.222);\n    \\foreach \\px/\\py in {0.180/1.468, 0.501/0.900, 0.903/0.634, 1.305/0.527, 2.109/0.452, 2.913/0.347, 4.520/0.222} {\n      \\fill[cSky, shift={(\\px,\\py)}] (-1.25pt,-1.25pt) rectangle (1.25pt,1.25pt);\n    }\n    \\draw[cBlue, line width=1.15pt] (0.180,1.418) -- (0.501,0.872) -- (0.903,0.609) -- (1.305,0.493) -- (2.109,0.429) -- (2.913,0.331) -- (4.520,0.211);\n    \\foreach \\px/\\py in {0.180/1.418, 0.501/0.872, 0.903/0.609, 1.305/0.493, 2.109/0.429, 2.913/0.331, 4.520/0.211} {\n      \\fill[cBlue] (\\px,\\py) circle (1.45pt);\n    }\n    \\draw[draw=black!25, fill=white, rounded corners=1.2pt] (1.88, 1.66) rectangle (4.60, 2.97);\n    \\draw[cVerm, line width=1.05pt] (1.98, 2.805) -- (2.32, 2.805);\n    \\fill[cVerm, shift={(2.150,2.805)}] (0pt,1.75pt) -- (-1.55pt,-1.1pt) -- (1.55pt,-1.1pt) -- cycle;\n    \\node[anchor=west, tLbl] at (2.38, 2.805) {Std.\\ Shapley};\n    \\draw[cPurp, densely dashed, line width=1.05pt] (1.98, 2.555) -- (2.32, 2.555);\n    \\fill[cPurp, shift={(2.150,2.555)}] (0pt,1.75pt) -- (-1.75pt,0pt) -- (0pt,-1.75pt) -- (1.75pt,0pt) -- cycle;\n    \\node[anchor=west, tLbl] at (2.38, 2.555) {Soft-Utility};\n    \\draw[cOrng, densely dotted, line width=1.15pt] (1.98, 2.305) -- (2.32, 2.305);\n    \\fill[cOrng, shift={(2.150,2.305)}] (0pt,1.75pt) -- (-1.75pt,0pt) -- (0pt,-1.75pt) -- (1.75pt,0pt) -- cycle;\n    \\node[anchor=west, tLbl] at (2.38, 2.305) {Direct Probing};\n    \\draw[cSky, densely dashed, line width=1.05pt] (1.98, 2.055) -- (2.32, 2.055);\n    \\fill[cSky, shift={(2.150,2.055)}] (-1.25pt,-1.25pt) rectangle (1.25pt,1.25pt);\n    \\node[anchor=west, tLbl] at (2.38, 2.055) {Paired-Shrink};\n    \\draw[cBlue, line width=1.15pt] (1.98, 1.805) -- (2.32, 1.805);\n    \\fill[cBlue] (2.150,1.805) circle (1.45pt);\n    \\node[anchor=west, tLbl] at (2.38, 1.805) {\\textbf{\\varsh{}}};\n    \\draw[black!80, line width=0.55pt] (0.0, 0.0) rectangle (4.70, 3.05);\n    \\node[font=\\scriptsize, anchor=north] at (2.350, -0.36) {Validation Set Size $n_{\\mathrm{val}}$};\n    \\node[font=\\scriptsize, rotate=90, anchor=south] at (-0.54, 1.525) {Total MSE ($\\times 10^{-4}$, $\\downarrow$)};\n  \\end{scope}\n\\end{tikzpicture}%\n}\n'

# ---------------------------------------------------------------------------
# 4. Figure 5 (fig4_tikz.tex): 1x2 Dev + Held-Out Validation Sample Size Scaling
#    Native width ~16.5 cm (matching fig3_tikz & fig5_tikz so font sizes match!)
# ---------------------------------------------------------------------------
# Panel (a) width 7.40 cm (x_scale = 7.40 / 6.20 = 1.19355), height 2.62 cm (y_scale = 2.62 / 2.74 = 0.9562)
sx_a = 7.40 / 6.20
sy_a = 2.62 / 2.74

def sa_pts(pts):
    return " -- ".join(f"({x*sx_a:.3f},{y*sy_a:.3f})" for x, y in pts)

def sa_for(pts):
    return ", ".join(f"{x*sx_a:.3f}/{y*sy_a:.3f}" for x, y in pts)

dev_soft = [(0.664,1.011), (1.723,1.233), (3.841,1.492)]
dev_beta = [(0.664,1.000), (1.723,1.600), (3.841,1.965)]
dev_std  = [(0.240,0.236), (0.664,0.798), (1.193,1.287), (1.723,1.660), (2.782,1.896), (3.841,2.090), (5.960,2.401)]
dev_pf   = [(0.240,1.143), (0.664,1.488), (1.193,1.877), (1.723,2.106), (2.782,2.248), (3.841,2.381), (5.960,2.609)]
dev_vs   = [(0.240,1.206), (0.664,1.519), (1.193,1.873), (1.723,2.096), (2.782,2.221), (3.841,2.374), (5.960,2.617)]

# Panel (b) width 7.40 cm at xshift=8.95 cm -> total width 16.35 cm (+ left label 0.7 = 17.05 cm!)
def xb_held(n: float) -> float:
    return 0.65 + 6.10 * math.log(n / 50.0) / math.log(4.0)

def yb_held(rho: float) -> float:
    # rho in [0.70, 0.885] -> height 2.62 cm
    return (rho - 0.70) / 0.185 * 2.62

held_curves = {
    "std":  [(50, 0.7132), (100, 0.7826), (200, 0.8331)],
    "beta": [(50, 0.7264), (100, 0.7805), (200, 0.8201)],
    "psft": [(50, 0.7306), (100, 0.7919), (200, 0.8344)],
    "pf":   [(50, 0.7479), (100, 0.8140), (200, 0.8601)],
    "vs":   [(50, 0.7572), (100, 0.8233), (200, 0.8684)],
}

def fmt_pts(pts):
    return " -- ".join(f"({xb_held(n):.3f},{yb_held(r):.3f})" for n, r in pts)

def fmt_loop(pts):
    return ", ".join(f"{xb_held(n):.3f}/{yb_held(r):.3f}" for n, r in pts)

y_std200_a = 2.090 * sy_a
y_std200_b = yb_held(0.8331)
x_cross_b  = xb_held(116.2)
x_200_b    = xb_held(200.0)

a_yticks = ", ".join(f"{yv*sy_a:.3f}/{ylab}" for yv, ylab in [(0.142,"0.76"), (0.710,"0.80"), (1.278,"0.84"), (1.846,"0.88"), (2.414,"0.92")])
a_xticks = ", ".join(f"{xv*sx_a:.3f}/{xlab}" for xv, xlab in [(0.240,"30"), (0.664,"50"), (1.723,"100"), (2.782,"150"), (3.841,"200"), (5.960,"300")])

fig4_merged_tikz = rf"""\resizebox{{\textwidth}}{{!}}{{%
\begin{{tikzpicture}}[font=\scriptsize, >=Stealth,
  tLbl/.style={{font=\fontsize{{6.3}}{{7.1}}\selectfont}},
  cBlue/.style={{color={{rgb,255:red,0;green,114;blue,178}}}},
  cTeal/.style={{color={{rgb,255:red,0;green,158;blue,115}}}},
  cVerm/.style={{color={{rgb,255:red,213;green,94;blue,0}}}},
  cPurp/.style={{color={{rgb,255:red,204;green,121;blue,167}}}},
  cGray/.style={{color={{rgb,255:red,120;green,125;blue,132}}}}
]
  % ==================== (a) Three development tasks ====================
  \begin{{scope}}[xshift=0.00cm]
    \node[font=\bfseries\footnotesize, anchor=south] at (3.70, 2.72) {{(a) Three development tasks}};
    \foreach \yv/\ylab in {{{a_yticks}}} {{
      \draw[black!10, line width=0.35pt] (0.0, \yv) -- (7.40, \yv);
      \draw[black!70, line width=0.45pt] (-0.07, \yv) -- (0.0, \yv);
      \node[anchor=east, tLbl, inner sep=1.8pt] at (-0.08, \yv) {{\ylab}};
    }}
    \foreach \xv/\xlab in {{{a_xticks}}} {{
      \draw[black!70, line width=0.45pt] (\xv, -0.07) -- (\xv, 0.0);
      \node[anchor=north, tLbl, inner sep=1.8pt] at (\xv, -0.08) {{\xlab}};
    }}

    % Horizontal reference line at Standard @ 200 (keep clean mean reference line; per-task 35%-64% range is reported in prose!)
    \draw[densely dotted, cVerm, line width=0.75pt] (0.0, {y_std200_a:.3f}) -- (7.40, {y_std200_a:.3f});
    \node[tLbl, cVerm, fill=white, inner sep=0.8pt, anchor=south west] at (0.14, {y_std200_a+0.04:.3f}) {{Std.\ @ $200$}};

    \draw[cPurp, densely dashed, line width=1.05pt] {sa_pts(dev_soft)};
    \foreach \px/\py in {{{sa_for(dev_soft)}}} {{
      \fill[cPurp, shift={{(\px,\py)}}] (0pt,1.8pt) -- (-1.8pt,0pt) -- (0pt,-1.8pt) -- (1.8pt,0pt) -- cycle;
    }}
    \draw[cGray, dotted, line width=1.1pt] {sa_pts(dev_beta)};
    \foreach \px/\py in {{{sa_for(dev_beta)}}} {{
      \fill[cGray, shift={{(\px,\py)}}] (0pt,1.8pt) -- (-1.8pt,0pt) -- (0pt,-1.8pt) -- (1.8pt,0pt) -- cycle;
    }}
    \draw[cVerm, line width=1.1pt] {sa_pts(dev_std)};
    \foreach \px/\py in {{{sa_for(dev_std)}}} {{
      \fill[cVerm, shift={{(\px,\py)}}] (0pt,1.8pt) -- (-1.6pt,-1.15pt) -- (1.6pt,-1.15pt) -- cycle;
    }}
    \draw[cTeal, densely dashed, line width=1.1pt] {sa_pts(dev_pf)};
    \foreach \px/\py in {{{sa_for(dev_pf)}}} {{
      \fill[cTeal, shift={{(\px,\py)}}] (-1.3pt,-1.3pt) rectangle (1.3pt,1.3pt);
    }}
    \draw[cBlue, line width=1.2pt] {sa_pts(dev_vs)};
    \foreach \px/\py in {{{sa_for(dev_vs)}}} {{
      \fill[cBlue] (\px,\py) circle (1.55pt);
    }}

    \draw[draw=black!25, fill=white, rounded corners=1.4pt] (4.45, 0.08) rectangle (7.26, 1.32);
    \draw[cBlue, line width=1.15pt] (4.57, 1.16) -- (4.93, 1.16); \fill[cBlue] (4.75,1.16) circle (1.55pt);
    \node[anchor=west, tLbl] at (4.99, 1.16) {{\textbf{{\varsh{{}}}}}};
    \draw[cTeal, densely dashed, line width=1.05pt] (4.57, 0.92) -- (4.93, 0.92); \fill[cTeal, shift={{(4.75,0.92)}}] (-1.3pt,-1.3pt) rectangle (1.3pt,1.3pt);
    \node[anchor=west, tLbl] at (4.99, 0.92) {{\varsh{{}}-PF}};
    \draw[cVerm, line width=1.05pt] (4.57, 0.68) -- (4.93, 0.68); \fill[cVerm, shift={{(4.75,0.68)}}] (0pt,1.8pt) -- (-1.6pt,-1.15pt) -- (1.6pt,-1.15pt) -- cycle;
    \node[anchor=west, tLbl] at (4.99, 0.68) {{Std.\ Shapley}};
    \draw[cGray, dotted, line width=1.05pt] (4.57, 0.44) -- (4.93, 0.44); \fill[cGray, shift={{(4.75,0.44)}}] (0pt,1.8pt) -- (-1.8pt,0pt) -- (0pt,-1.8pt) -- (1.8pt,0pt) -- cycle;
    \node[anchor=west, tLbl] at (4.99, 0.44) {{Beta Shapley}};
    \draw[cPurp, densely dashed, line width=1.05pt] (4.57, 0.20) -- (4.93, 0.20); \fill[cPurp, shift={{(4.75,0.20)}}] (0pt,1.8pt) -- (-1.8pt,0pt) -- (0pt,-1.8pt) -- (1.8pt,0pt) -- cycle;
    \node[anchor=west, tLbl] at (4.99, 0.20) {{Soft-Utility}};

    \draw[black!80, line width=0.55pt] (0.0, 0.0) rectangle (7.40, 2.62);
    \node[font=\scriptsize, anchor=north] at (3.70, -0.34) {{Validation Set Size $n_{{\mathrm{{val}}}}$}};
    \node[font=\scriptsize, rotate=90, anchor=south] at (-0.64, 1.31) {{Mean Spearman $\rho$ ($\uparrow$)}};
  \end{{scope}}

  % ==================== (b) Five held-out tasks (12 seeds each) ====================
  \begin{{scope}}[xshift=8.85cm]
    \node[font=\bfseries\footnotesize, anchor=south] at (3.70, 2.72) {{(b) Five held-out tasks ($12$ seeds each)}};
    \foreach \rv/\rlab in {{0.72/0.72, 0.76/0.76, 0.80/0.80, 0.84/0.84, 0.88/0.88}} {{
      \pgfmathsetmacro{{\yv}}{{(\rv - 0.70) / 0.185 * 2.62}}
      \draw[black!10, line width=0.35pt] (0.0, \yv) -- (7.40, \yv);
      \draw[black!70, line width=0.45pt] (-0.07, \yv) -- (0.0, \yv);
      \node[anchor=east, tLbl, inner sep=1.8pt] at (-0.08, \yv) {{\rlab}};
    }}
    \foreach \xv/\xlab in {{{xb_held(50):.3f}/50, {xb_held(100):.3f}/100, {xb_held(200):.3f}/200}} {{
      \draw[black!70, line width=0.45pt] (\xv, -0.07) -- (\xv, 0.0);
      \node[anchor=north, tLbl, inner sep=1.8pt] at (\xv, -0.08) {{\xlab}};
    }}
    \draw[densely dotted, cBlue, line width=0.55pt] ({x_cross_b:.3f}, 0.0) -- ({x_cross_b:.3f}, {y_std200_b:.3f});
    \node[tLbl, cBlue, fill=white, inner sep=0.8pt, anchor=south east] at ({x_cross_b-0.06:.3f}, 0.08) {{$\approx 116$}};

    % Horizontal reference at Standard @ 200 (clean leader-line callout into open upper-left space!)
    \draw[densely dotted, cVerm, line width=0.75pt] (0.0, {y_std200_b:.3f}) -- (7.40, {y_std200_b:.3f});
    \draw[<->, black!82, line width=0.65pt] ({x_cross_b+0.06:.3f}, {y_std200_b:.3f}) -- ({x_200_b-0.06:.3f}, {y_std200_b:.3f});
    \node[tLbl, fill=white, inner sep=0.8pt, anchor=south] at (2.40, 2.14) {{$42\%$ fewer examples}};
    \draw[black!45, line width=0.4pt] (3.20, 2.14) -- ({0.5*(x_cross_b+x_200_b):.3f}, {y_std200_b+0.03:.3f});

    \draw[cGray, dotted, line width=1.1pt] {fmt_pts(held_curves['beta'])};
    \foreach \px/\py in {{{fmt_loop(held_curves['beta'])}}} {{
      \fill[cGray, shift={{(\px,\py)}}] (0pt,1.8pt) -- (-1.8pt,0pt) -- (0pt,-1.8pt) -- (1.8pt,0pt) -- cycle;
    }}
    \draw[cPurp, densely dashed, line width=1.05pt] {fmt_pts(held_curves['psft'])};
    \foreach \px/\py in {{{fmt_loop(held_curves['psft'])}}} {{
      \fill[cPurp, shift={{(\px,\py)}}] (0pt,1.8pt) -- (-1.8pt,0pt) -- (0pt,-1.8pt) -- (1.8pt,0pt) -- cycle;
    }}
    \draw[cVerm, line width=1.1pt] {fmt_pts(held_curves['std'])};
    \foreach \px/\py in {{{fmt_loop(held_curves['std'])}}} {{
      \fill[cVerm, shift={{(\px,\py)}}] (0pt,1.8pt) -- (-1.6pt,-1.15pt) -- (1.6pt,-1.15pt) -- cycle;
    }}
    \draw[cTeal, densely dashed, line width=1.1pt] {fmt_pts(held_curves['pf'])};
    \foreach \px/\py in {{{fmt_loop(held_curves['pf'])}}} {{
      \fill[cTeal, shift={{(\px,\py)}}] (-1.3pt,-1.3pt) rectangle (1.3pt,1.3pt);
    }}
    \draw[cBlue, line width=1.2pt] {fmt_pts(held_curves['vs'])};
    \foreach \px/\py in {{{fmt_loop(held_curves['vs'])}}} {{
      \fill[cBlue] (\px,\py) circle (1.55pt);
    }}
    \draw[cBlue, fill=white, line width=0.85pt] ({x_cross_b:.3f}, {y_std200_b:.3f}) circle (1.95pt);

    \draw[draw=black!25, fill=white, rounded corners=1.4pt] (4.46, 0.08) rectangle (7.28, 1.32);
    \draw[cBlue, line width=1.15pt] (4.56, 1.16) -- (4.90, 1.16); \fill[cBlue] (4.73,1.16) circle (1.55pt);
    \node[anchor=west, tLbl] at (4.96, 1.16) {{\textbf{{\varsh{{}}}}}};
    \draw[cTeal, densely dashed, line width=1.05pt] (4.56, 0.92) -- (4.90, 0.92); \fill[cTeal, shift={{(4.73,0.92)}}] (-1.3pt,-1.3pt) rectangle (1.3pt,1.3pt);
    \node[anchor=west, tLbl] at (4.96, 0.92) {{\varsh{{}}-PF}};
    \draw[cVerm, line width=1.05pt] (4.56, 0.68) -- (4.90, 0.68); \fill[cVerm, shift={{(4.73,0.68)}}] (0pt,1.8pt) -- (-1.6pt,-1.15pt) -- (1.6pt,-1.15pt) -- cycle;
    \node[anchor=west, tLbl] at (4.96, 0.68) {{Std.\ Shapley}};
    \draw[cPurp, densely dashed, line width=1.05pt] (4.56, 0.44) -- (4.90, 0.44); \fill[cPurp, shift={{(4.73,0.44)}}] (0pt,1.8pt) -- (-1.8pt,0pt) -- (0pt,-1.8pt) -- (1.8pt,0pt) -- cycle;
    \node[anchor=west, tLbl] at (4.96, 0.44) {{P-Shapley (Soft-$F_1$)}};
    \draw[cGray, dotted, line width=1.05pt] (4.56, 0.20) -- (4.90, 0.20); \fill[cGray, shift={{(4.73,0.20)}}] (0pt,1.8pt) -- (-1.8pt,0pt) -- (0pt,-1.8pt) -- (1.8pt,0pt) -- cycle;
    \node[anchor=west, tLbl] at (4.96, 0.20) {{Beta Shapley}};

    \draw[black!80, line width=0.55pt] (0.0, 0.0) rectangle (7.40, 2.62);
    \node[font=\scriptsize, anchor=north] at (3.70, -0.34) {{Validation Set Size $n_{{\mathrm{{val}}}}$ ($\log$ scale)}};
    \node[font=\scriptsize, rotate=90, anchor=south] at (-0.64, 1.31) {{Mean Spearman $\rho$ ($\uparrow$)}};
  \end{{scope}}
\end{{tikzpicture}}%
}}
"""

# ---------------------------------------------------------------------------
# 5. Figure 6 (fig5_tikz.tex): 1x3 Sampled Model Fits + Separate Adult & CIFAR Runtime
#    Fix tiny arrow-label overlap in (b) and (c) by placing callout cleanly in open space!
# ---------------------------------------------------------------------------
def inv_old(pts_old):
    out = []
    for xo, yo in pts_old:
        pct = xo / 4.560 * 100.0
        rho = 0.20 + yo * 0.76 / 2.75
        out.append((pct, rho))
    return out

adult_std_old = [(0.797,2.014),(1.182,2.129),(1.565,2.210),(1.946,2.291),(2.322,2.324),(3.073,2.389),(3.820,2.395),(4.560,2.400)]
adult_vs_old  = [(0.955,2.207),(1.417,2.378),(1.877,2.498),(2.334,2.514),(2.785,2.566),(3.685,2.588),(4.580,2.613),(5.470,2.613)]
adult_match_old = (1.504, 2.400)

cifar_std_old = [(0.872,0.109),(1.277,0.324),(1.663,0.500),(2.047,0.724),(2.419,0.784),(3.151,0.953),(3.868,0.999),(4.560,1.025)]
cifar_vs_old  = [(0.919,0.366),(1.345,0.703),(1.753,0.937),(2.156,1.114),(2.549,1.193),(3.320,1.327),(4.075,1.471),(4.805,1.422)]
cifar_match_old = (1.954, 1.025)

def x_rt(pct):
    return pct / 125.0 * 4.35

def y_adult(rho):
    return (rho - 0.74) / 0.20 * 2.62

def y_cifar(rho):
    return (rho - 0.20) / 0.45 * 2.62

a_std = [(x_rt(p), y_adult(r)) for p, r in inv_old(adult_std_old)]
a_vs  = [(x_rt(p), y_adult(r)) for p, r in inv_old(adult_vs_old)]
am_x, am_y = x_rt(inv_old([adult_match_old])[0][0]), y_adult(inv_old([adult_match_old])[0][1])

c_std = [(x_rt(p), y_cifar(r)) for p, r in inv_old(cifar_std_old)]
c_vs  = [(x_rt(p), y_cifar(r)) for p, r in inv_old(cifar_vs_old)]
cm_x, cm_y = x_rt(inv_old([cifar_match_old])[0][0]), y_cifar(inv_old([cifar_match_old])[0][1])

def p_line(pts):
    return " -- ".join(f"({x:.3f},{y:.3f})" for x, y in pts)

def p_for(pts):
    return ", ".join(f"{x:.3f}/{y:.3f}" for x, y in pts)

hs = 2.62 / 2.75

fig5_three_panel_tikz = rf"""\resizebox{{\textwidth}}{{!}}{{%
\begin{{tikzpicture}}[font=\scriptsize, >=Stealth,
  tLbl/.style={{font=\fontsize{{6.2}}{{7.0}}\selectfont}},
  cBlue/.style={{color={{rgb,255:red,0;green,114;blue,178}}}},
  fBlue/.style={{fill={{rgb,255:red,0;green,114;blue,178}}}},
  cTeal/.style={{color={{rgb,255:red,0;green,158;blue,115}}}},
  fTeal/.style={{fill={{rgb,255:red,0;green,158;blue,115}}}},
  cSky/.style={{color={{rgb,255:red,86;green,180;blue,233}}}},
  fSky/.style={{fill={{rgb,255:red,86;green,180;blue,233}}}},
  cVerm/.style={{color={{rgb,255:red,213;green,94;blue,0}}}},
  cOrng/.style={{color={{rgb,255:red,230;green,159;blue,0}}}}
]
  % ==================== (a) Reduction in model fits ====================
  \begin{{scope}}[xshift=0.00cm]
    \node[font=\bfseries\footnotesize, anchor=south] at (2.80, 2.72) {{(a) Model fits saved vs.\ Standard @ $6M$}};
    \foreach \yv/\ylab in {{{0.0*hs:.3f}/0\%, {0.56*hs:.3f}/20\%, {1.12*hs:.3f}/40\%, {1.68*hs:.3f}/60\%, {2.24*hs:.3f}/80\%}} {{
      \draw[black!10, line width=0.35pt] (0.0, \yv) -- (5.60, \yv);
      \draw[black!70, line width=0.45pt] (-0.06, \yv) -- (0.0, \yv);
      \node[anchor=east, tLbl, inner sep=1.5pt] at (-0.07, \yv) {{\ylab}};
    }}

    \fill[fSky]  (0.16, 0.0) rectangle (0.31, {1.732*hs:.3f});
    \fill[fTeal] (0.33, 0.0) rectangle (0.48, {1.928*hs:.3f});
    \fill[fBlue] (0.50, 0.0) rectangle (0.65, {1.866*hs:.3f});
    \node[anchor=north, align=center, tLbl, inner sep=1.3pt] at (0.405, -0.08) {{Adult\\[-0.5pt]$14$}};

    \fill[fSky]  (0.84, 0.0) rectangle (0.99, {1.945*hs:.3f});
    \fill[fTeal] (1.01, 0.0) rectangle (1.16, {2.088*hs:.3f});
    \fill[fBlue] (1.18, 0.0) rectangle (1.33, {2.066*hs:.3f});
    \node[anchor=north, align=center, tLbl, inner sep=1.3pt] at (1.085, -0.08) {{Adult\\[-0.5pt]$16$}};

    \fill[fSky]  (1.52, 0.0) rectangle (1.67, {1.726*hs:.3f});
    \fill[fTeal] (1.69, 0.0) rectangle (1.84, {1.805*hs:.3f});
    \fill[fBlue] (1.86, 0.0) rectangle (2.01, {1.778*hs:.3f});
    \node[anchor=north, align=center, tLbl, inner sep=1.3pt] at (1.765, -0.08) {{Adult\\[-0.5pt]$20$}};

    \fill[fSky]  (2.20, 0.0) rectangle (2.35, {1.884*hs:.3f});
    \fill[fTeal] (2.37, 0.0) rectangle (2.52, {2.054*hs:.3f});
    \fill[fBlue] (2.54, 0.0) rectangle (2.69, {2.030*hs:.3f});
    \node[anchor=north, align=center, tLbl, inner sep=1.3pt] at (2.445, -0.08) {{Adult\\[-0.5pt]$30$}};

    \draw[densely dashed, black!45, line width=0.5pt] (2.82, 0.0) -- (2.82, 2.62);

    \fill[fSky]  (2.95, 0.0) rectangle (3.10, {1.581*hs:.3f});
    \fill[fTeal] (3.12, 0.0) rectangle (3.27, {1.574*hs:.3f});
    \fill[fBlue] (3.29, 0.0) rectangle (3.44, {1.562*hs:.3f});
    \node[anchor=north, align=center, tLbl, inner sep=1.3pt] at (3.195, -0.08) {{CIFAR\\[-0.5pt]$14$}};

    \fill[fSky]  (3.63, 0.0) rectangle (3.78, {1.680*hs:.3f});
    \fill[fTeal] (3.80, 0.0) rectangle (3.95, {1.652*hs:.3f});
    \fill[fBlue] (3.97, 0.0) rectangle (4.12, {1.661*hs:.3f});
    \node[anchor=north, align=center, tLbl, inner sep=1.3pt] at (3.875, -0.08) {{CIFAR\\[-0.5pt]$16$}};

    \fill[fSky]  (4.31, 0.0) rectangle (4.46, {1.583*hs:.3f});
    \fill[fTeal] (4.48, 0.0) rectangle (4.63, {1.455*hs:.3f});
    \fill[fBlue] (4.65, 0.0) rectangle (4.80, {1.515*hs:.3f});
    \node[anchor=north, align=center, tLbl, inner sep=1.3pt] at (4.555, -0.08) {{CIFAR\\[-0.5pt]$20$}};

    \fill[fSky]  (4.99, 0.0) rectangle (5.14, {1.688*hs:.3f});
    \fill[fTeal] (5.16, 0.0) rectangle (5.31, {1.633*hs:.3f});
    \fill[fBlue] (5.33, 0.0) rectangle (5.48, {1.649*hs:.3f});
    \node[anchor=north, align=center, tLbl, inner sep=1.3pt] at (5.235, -0.08) {{CIFAR\\[-0.5pt]$30$}};

    \draw[draw=black!22, fill=white, rounded corners=1.2pt] (0.18, 2.23) rectangle (5.42, 2.54);
    \fill[fSky]  (0.36, 2.33) rectangle (0.55, 2.44); \node[anchor=west, tLbl] at (0.60, 2.385) {{\varsh{{}}-0}};
    \fill[fTeal] (2.02, 2.33) rectangle (2.21, 2.44); \node[anchor=west, tLbl] at (2.26, 2.385) {{\varsh{{}}-PF}};
    \fill[fBlue] (3.72, 2.33) rectangle (3.91, 2.44); \node[anchor=west, tLbl] at (3.96, 2.385) {{\textbf{{\varsh{{}}}}}};

    \draw[black!80, line width=0.55pt] (0.0, 0.0) rectangle (5.60, 2.62);
    \node[font=\scriptsize, anchor=north] at (2.80, -0.48) {{Catalog Size $M$}};
    \node[font=\scriptsize, rotate=90, anchor=south] at (-0.58, 1.31) {{Model Fits Saved ($\uparrow$)}};
  \end{{scope}}

  % ==================== (b) Adult (M = 30) runtime vs. correlation ====================
  \begin{{scope}}[xshift=6.72cm]
    \node[font=\bfseries\footnotesize, anchor=south] at (2.175, 2.72) {{(b) Adult ($M = 30$)}};
    \foreach \rv/\rlab in {{0.76/0.76, 0.80/0.80, 0.84/0.84, 0.88/0.88, 0.92/0.92}} {{
      \pgfmathsetmacro{{\yv}}{{(\rv - 0.74) / 0.20 * 2.62}}
      \draw[black!10, line width=0.35pt] (0.0, \yv) -- (4.35, \yv);
      \draw[black!70, line width=0.45pt] (-0.06, \yv) -- (0.0, \yv);
      \node[anchor=east, tLbl, inner sep=1.5pt] at (-0.07, \yv) {{\rlab}};
    }}
    \foreach \pv/\plab in {{0/0\%, 25/25\%, 50/50\%, 75/75\%, 100/100\%, 120/120\%}} {{
      \pgfmathsetmacro{{\xv}}{{\pv / 125.0 * 4.35}}
      \draw[black!70, line width=0.45pt] (\xv, -0.06) -- (\xv, 0.0);
      \node[anchor=north, tLbl, inner sep=1.5pt] at (\xv, -0.08) {{\plab}};
    }}
    \draw[black!30, densely dashed, line width=0.5pt] ({x_rt(100):.3f}, 0.0) -- ({x_rt(100):.3f}, 2.62);
    \draw[densely dotted, cVerm, line width=0.65pt] ({am_x:.3f}, {am_y:.3f}) -- ({x_rt(100):.3f}, {am_y:.3f});
    \draw[<->, black!78, line width=0.6pt] ({am_x+0.06:.3f}, {am_y:.3f}) -- ({x_rt(100)-0.06:.3f}, {am_y:.3f});
    \node[tLbl, fill=white, inner sep=0.8pt, anchor=north] at ({0.62*am_x+0.38*x_rt(100)+0.32:.3f}, {am_y-0.36:.3f}) {{$2.15$\,s vs.\ $6.53$\,s}};
    \draw[black!45, line width=0.4pt] ({0.5*(am_x+x_rt(100)):.3f}, {am_y-0.03:.3f}) -- ({0.62*am_x+0.38*x_rt(100)+0.22:.3f}, {am_y-0.36:.3f});

    \draw[cVerm, line width=1.05pt] {p_line(a_std)};
    \foreach \px/\py in {{{p_for(a_std)}}} {{
      \fill[cVerm, shift={{(\px,\py)}}] (0pt,1.75pt) -- (-1.55pt,-1.1pt) -- (1.55pt,-1.1pt) -- cycle;
    }}
    \draw[cBlue, line width=1.15pt] {p_line(a_vs)};
    \foreach \px/\py in {{{p_for(a_vs)}}} {{
      \fill[cBlue] (\px,\py) circle (1.45pt);
    }}
    \draw[cBlue, fill=white, line width=0.85pt] ({am_x:.3f}, {am_y:.3f}) circle (1.95pt);

    \draw[draw=black!22, fill=white, rounded corners=1.2pt] (2.12, 0.10) rectangle (4.22, 0.70);
    \draw[cBlue, line width=1.15pt] (2.22, 0.52) -- (2.52, 0.52); \fill[cBlue] (2.37, 0.52) circle (1.45pt);
    \node[anchor=west, tLbl] at (2.58, 0.52) {{\textbf{{\varsh{{}}}}}};
    \draw[cVerm, line width=1.05pt] (2.22, 0.24) -- (2.52, 0.24); \fill[cVerm, shift={{(2.37,0.24)}}] (0pt,1.7pt) -- (-1.5pt,-1.05pt) -- (1.5pt,-1.05pt) -- cycle;
    \node[anchor=west, tLbl] at (2.58, 0.24) {{Std.\ Shapley}};

    \draw[black!80, line width=0.55pt] (0.0, 0.0) rectangle (4.35, 2.62);
    \node[font=\scriptsize, anchor=north] at (2.175, -0.48) {{Estimated Time (\% of Std.\ @ $6M$)}};
    \node[font=\scriptsize, rotate=90, anchor=south] at (-0.56, 1.31) {{Achieved Spearman $\rho$ ($\uparrow$)}};
  \end{{scope}}

  % ==================== (c) CIFAR-10 (M = 16) runtime vs. correlation ====================
  \begin{{scope}}[xshift=12.18cm]
    \node[font=\bfseries\footnotesize, anchor=south] at (2.175, 2.72) {{(c) CIFAR-10 ($M = 16$)}};
    \foreach \rv/\rlab in {{0.25/0.25, 0.35/0.35, 0.45/0.45, 0.55/0.55, 0.65/0.65}} {{
      \pgfmathsetmacro{{\yv}}{{(\rv - 0.20) / 0.45 * 2.62}}
      \draw[black!10, line width=0.35pt] (0.0, \yv) -- (4.35, \yv);
      \draw[black!70, line width=0.45pt] (-0.06, \yv) -- (0.0, \yv);
      \node[anchor=east, tLbl, inner sep=1.5pt] at (-0.07, \yv) {{\rlab}};
    }}
    \foreach \pv/\plab in {{0/0\%, 25/25\%, 50/50\%, 75/75\%, 100/100\%, 120/120\%}} {{
      \pgfmathsetmacro{{\xv}}{{\pv / 125.0 * 4.35}}
      \draw[black!70, line width=0.45pt] (\xv, -0.06) -- (\xv, 0.0);
      \node[anchor=north, tLbl, inner sep=1.5pt] at (\xv, -0.08) {{\plab}};
    }}
    \draw[black!30, densely dashed, line width=0.5pt] ({x_rt(100):.3f}, 0.0) -- ({x_rt(100):.3f}, 2.62);
    \draw[densely dotted, cVerm, line width=0.65pt] ({cm_x:.3f}, {cm_y:.3f}) -- ({x_rt(100):.3f}, {cm_y:.3f});
    \draw[<->, black!78, line width=0.6pt] ({cm_x+0.06:.3f}, {cm_y:.3f}) -- ({x_rt(100)-0.06:.3f}, {cm_y:.3f});
    \node[tLbl, fill=white, inner sep=0.8pt, anchor=north] at ({0.55*cm_x+0.45*x_rt(100)+0.22:.3f}, {cm_y-0.36:.3f}) {{$5.50$\,s vs.\ $12.84$\,s}};
    \draw[black!45, line width=0.4pt] ({0.5*(cm_x+x_rt(100)):.3f}, {cm_y-0.03:.3f}) -- ({0.55*cm_x+0.45*x_rt(100)+0.16:.3f}, {cm_y-0.36:.3f});

    \draw[cVerm, line width=1.05pt] {p_line(c_std)};
    \foreach \px/\py in {{{p_for(c_std)}}} {{
      \fill[cVerm, shift={{(\px,\py)}}] (0pt,1.75pt) -- (-1.55pt,-1.1pt) -- (1.55pt,-1.1pt) -- cycle;
    }}
    \draw[cBlue, line width=1.15pt] {p_line(c_vs)};
    \foreach \px/\py in {{{p_for(c_vs)}}} {{
      \fill[cBlue] (\px,\py) circle (1.45pt);
    }}
    \draw[cBlue, fill=white, line width=0.85pt] ({cm_x:.3f}, {cm_y:.3f}) circle (1.95pt);

    \draw[draw=black!22, fill=white, rounded corners=1.2pt] (2.12, 0.10) rectangle (4.22, 0.70);
    \draw[cBlue, line width=1.15pt] (2.22, 0.52) -- (2.52, 0.52); \fill[cBlue] (2.37, 0.52) circle (1.45pt);
    \node[anchor=west, tLbl] at (2.58, 0.52) {{\textbf{{\varsh{{}}}}}};
    \draw[cVerm, line width=1.05pt] (2.22, 0.24) -- (2.52, 0.24); \fill[cVerm, shift={{(2.37,0.24)}}] (0pt,1.7pt) -- (-1.5pt,-1.05pt) -- (1.5pt,-1.05pt) -- cycle;
    \node[anchor=west, tLbl] at (2.58, 0.24) {{Std.\ Shapley}};

    \draw[black!80, line width=0.55pt] (0.0, 0.0) rectangle (4.35, 2.62);
    \node[font=\scriptsize, anchor=north] at (2.175, -0.48) {{Estimated Time (\% of Std.\ @ $6M$)}};
    \node[font=\scriptsize, rotate=90, anchor=south] at (-0.56, 1.31) {{Achieved Spearman $\rho$ ($\uparrow$)}};
  \end{{scope}}
\end{{tikzpicture}}%
}}
"""

# ---------------------------------------------------------------------------
# 6. Figure 7 (fig_k_sens_tikz.tex): Single-column K-view sensitivity curve
#    Native width ~6.8 cm, zero overlap between Standard baseline and K=16 label!
# ---------------------------------------------------------------------------
def x_k(k):
    return 0.28 + (k / 32.0) * 5.84

def y_k(rho):
    return (rho - 0.862) / 0.042 * 2.32

k_hard = [(0, 0.890), (4, 0.895), (8, 0.897), (16, 0.898), (32, 0.898)]
k_dual = [(0, 0.889), (4, 0.895), (8, 0.896), (16, 0.898), (32, 0.897)]
y_std_k0 = y_k(0.867)

pts_kh = [(x_k(k), y_k(r)) for k, r in k_hard]
pts_kd = [(x_k(k), y_k(r)) for k, r in k_dual]

fig_k_sens_tikz = rf"""\resizebox{{\columnwidth}}{{!}}{{%
\begin{{tikzpicture}}[font=\scriptsize, >=Stealth,
  tLbl/.style={{font=\fontsize{{6.3}}{{7.1}}\selectfont}},
  cBlue/.style={{color={{rgb,255:red,0;green,114;blue,178}}}},
  cTeal/.style={{color={{rgb,255:red,0;green,158;blue,115}}}},
  cVerm/.style={{color={{rgb,255:red,213;green,94;blue,0}}}}
]
  \foreach \rv/\rlab in {{0.865/0.865, 0.875/0.875, 0.885/0.885, 0.895/0.895}} {{
    \pgfmathsetmacro{{\yv}}{{(\rv - 0.862) / 0.042 * 2.32}}
    \draw[black!10, line width=0.35pt] (0.0, \yv) -- (6.40, \yv);
    \draw[black!70, line width=0.45pt] (-0.07, \yv) -- (0.0, \yv);
    \node[anchor=east, tLbl, inner sep=1.6pt] at (-0.08, \yv) {{\rlab}};
  }}
  \foreach \kv in {{0, 4, 8, 16, 32}} {{
    \pgfmathsetmacro{{\xv}}{{0.28 + (\kv / 32.0) * 5.84}}
    \draw[black!70, line width=0.45pt] (\xv, -0.07) -- (\xv, 0.0);
    \node[anchor=north, tLbl, inner sep=1.6pt] at (\xv, -0.08) {{\kv}};
  }}

  % Vertical marker at default K = 16 (label cleanly placed left of line at mid-height!)
  \draw[densely dotted, black!45, line width=0.55pt] ({x_k(16):.3f}, 0.0) -- ({x_k(16):.3f}, 2.32);
  \node[tLbl, text=black!74, fill=white, inner sep=0.9pt, anchor=east] at ({x_k(16)-0.08:.3f}, 1.24) {{default ($K{{=}}16$)}};

  % Standard Shapley horizontal baseline at 0.867
  \draw[densely dashed, cVerm, line width=1.0pt] (0.0, {y_std_k0:.3f}) -- (6.40, {y_std_k0:.3f});
  \node[tLbl, cVerm, fill=white, inner sep=0.8pt, anchor=south west] at (0.14, {y_std_k0+0.05:.3f}) {{Standard Shapley ($K = 0$, $0.867$)}};

  % Hard-label curve
  \draw[cTeal, densely dashed, line width=1.1pt] {p_line(pts_kh)};
  \foreach \px/\py in {{{p_for(pts_kh)}}} {{
    \fill[cTeal, shift={{(\px,\py)}}] (-1.35pt,-1.35pt) rectangle (1.35pt,1.35pt);
  }}

  % Dual curve
  \draw[cBlue, line width=1.2pt] {p_line(pts_kd)};
  \foreach \px/\py in {{{p_for(pts_kd)}}} {{
    \fill[cBlue] (\px,\py) circle (1.55pt);
  }}

  % Legend in open middle-right area
  \draw[draw=black!24, fill=white, rounded corners=1.2pt] (3.46, 0.56) rectangle (6.24, 1.30);
  \draw[cBlue, line width=1.15pt] (3.58, 1.08) -- (3.94, 1.08); \fill[cBlue] (3.76, 1.08) circle (1.55pt);
  \node[anchor=west, tLbl] at (4.00, 1.08) {{Dual (\varsh{{}}-0 / \textbf{{\varsh{{}}}})}};
  \draw[cTeal, densely dashed, line width=1.1pt] (3.58, 0.76) -- (3.94, 0.76); \fill[cTeal, shift={{(3.76,0.76)}}] (-1.35pt,-1.35pt) rectangle (1.35pt,1.35pt);
  \node[anchor=west, tLbl] at (4.00, 0.76) {{Hard (Paired / \varsh{{}}-PF)}};

  \draw[black!80, line width=0.55pt] (0.0, 0.0) rectangle (6.40, 2.32);
  \node[font=\scriptsize, anchor=north] at (3.20, -0.34) {{Number of Perturbation Views $K$}};
  \node[font=\scriptsize, rotate=90, anchor=south] at (-0.70, 1.16) {{Mean Spearman $\rho$ ($\uparrow$)}};
\end{{tikzpicture}}%
}}
"""

(OUT_DIR / "fig2_tikz.tex").write_text(fig2_tikz)
(OUT_DIR / "fig_draw_repro_tikz.tex").write_text(fig_draw_repro_tikz)
(OUT_DIR / "fig3_tikz.tex").write_text(polished_f3)
(OUT_DIR / "fig4_tikz.tex").write_text(fig4_merged_tikz)
(OUT_DIR / "fig5_tikz.tex").write_text(fig5_three_panel_tikz)
(OUT_DIR / "fig_k_sens_tikz.tex").write_text(fig_k_sens_tikz)
print("Regenerated v2 layout-calibrated TikZ files.")
