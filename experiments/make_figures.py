"""``results/*.json``으로 그래프(``figures/``)와 요약표(``results/summary.md``)를 만든다.

사용법:  python experiments/make_figures.py

E2(해석해 비교)와 E6(맞대결)는 추가 학습 없이 E1에 저장된 정책으로 여기서 계산한다.
그래프 글자는 한글 글꼴이 없는 환경에서도 깨지지 않도록 영어로 쓴다.
"""

from __future__ import annotations

import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from kuhn.cfr import solve_cfr  # noqa: E402
from kuhn.game import (  # noqa: E402
    H_B, H_P, H_PB, H_ROOT, analytic_equilibrium, expected_value, exploitability,
    uniform_policy, value_vs,
)

RES = os.path.join(ROOT, "results")
FIG = os.path.join(ROOT, "figures")
os.makedirs(FIG, exist_ok=True)

COLORS = {"Q-learning (greedy)": "#d1495b", "Q-learning (average)": "#8f2d56", "REINFORCE (current)": "#edae49",
          "REINFORCE (average)": "#00798c", "NFSP (average)": "#30638e",
          "CFR+": "#555555", "CFR": "#999999"}
LINES = []  # summary.md에 쓸 마크다운 줄


def load(name):
    """결과 파일을 읽는다. 없으면 None (해당 실험만 건너뛴다)."""
    p = os.path.join(RES, name)
    if not os.path.exists(p):
        return None
    with open(p) as f:
        return json.load(f)


def mean_ci(arr, axis=0):
    """seed 평균과 95% 신뢰구간 반폭 (t 분포)."""
    arr = np.asarray(arr, float)
    k = arr.shape[axis]
    m = arr.mean(axis)
    if k < 2:
        return m, np.zeros_like(m)
    se = arr.std(axis, ddof=1) / np.sqrt(k)
    return m, stats.t.ppf(0.975, k - 1) * se


def fmt(m, c, d=4):
    """'평균 ± CI' 문자열."""
    return f"{m:.{d}f} ± {c:.{d}f}"


def curves(runs, algo, key="exploitability", **filt):
    """조건(lr, eta, n 등)에 맞는 실행들의 학습 곡선을 (평가 시점, seed x 시점 배열)로 모은다."""
    sel = [r for r in runs if r["algo"] == algo and all(
        (r["hp"].get(k) == v if k in ("lr", "eta") else r[k] == v) for k, v in filt.items())]
    if not sel:
        return None, None
    x = np.array(sel[0]["episodes"])
    y = np.array([r[key] for r in sel])
    return x, y


def band(ax, x, y, label, logy=True):
    """평균 곡선과 95% 신뢰구간 띠를 그린다."""
    m, c = mean_ci(y)
    col = COLORS.get(label)
    ax.plot(x, m, label=label, color=col, lw=1.8)
    lo = np.maximum(m - c, 1e-6) if logy else m - c
    ax.fill_between(x, lo, m + c, color=col, alpha=0.2, lw=0)


# ---------------------------------------------------------------------------

def table_e0(d):
    """E0 튜닝 결과 표."""
    LINES.append("## E0. 하이퍼파라미터 튜닝 (튜닝 전용 seed 100~102, N = 3, 3·10⁶ hands)\n")
    LINES.append("평가에 쓰는 seed(0~9)와 분리된 seed에서, 각 방법이 내놓는 정책(평균 정책이 있으면 평균 정책)의 "
                 "최종 exploitability가 가장 낮은 설정을 골랐다. 선택된 학습률이 모두 탐색 범위의 안쪽 값이 되도록 "
                 "범위를 넓혔다(가장자리 값이 최적이면 범위 밖에 더 좋은 값이 있을 수 있기 때문).\n")
    LINES.append("| 방법 | 설정 | 최종 exploitability (seed 3개 평균) | 선택 |")
    LINES.append("|---|---|---|---|")
    for t in d["table"]:
        hp = ", ".join(f"{k}={v}" for k, v in t["hp"].items())
        mark = "✓" if t["hp"] == d["best"][t["algo"]] else ""
        LINES.append(f"| {t['algo']} | {hp} | {t['mean']:.4f} | {mark} |")
    LINES.append("")


def fig_e1(d):
    """E1 학습 곡선(왼쪽)과 CFR 참고선(오른쪽), 시점별 표와 통계 검정."""
    runs = d["runs"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), gridspec_kw={"width_ratios": [2, 1]})
    ax = axes[0]
    series = [
        ("Q-learning (greedy)", "qlearning", "exploitability"),
        ("Q-learning (average)", "qlearning", "exploitability_avg"),
        ("REINFORCE (current)", "reinforce", "exploitability"),
        ("REINFORCE (average)", "reinforce", "exploitability_avg"),
        ("NFSP (average)", "nfsp", "exploitability"),
    ]
    hp = d.get("hp", {})
    LINES.append("## E1. 알고리즘 비교 (N = 3, 평가 seed 0~9, 평균 ± 95% CI, E0에서 고른 설정)\n")
    LINES.append("사용한 설정: " + "; ".join(
        f"{a} " + ", ".join(f"{k}={v}" for k, v in h.items()) for a, h in hp.items()) + "\n")
    LINES.append("| 방법 | 10⁴ hands | 10⁵ hands | 10⁶ hands | 3·10⁶ hands |")
    LINES.append("|---|---|---|---|---|")
    for label, algo, key in series:
        x, y = curves(runs, algo, key)
        band(ax, x, y, label)
        row = [label]
        for t in (1e4, 1e5, 1e6, x[-1]):
            i = min(np.searchsorted(x, t), len(x) - 1)
            row.append(fmt(*mean_ci(y[:, i])))
        LINES.append("| " + " | ".join(row) + " |")
    # 평균 정책을 쓰는 두 방법의 통계 비교 (평균 차이: Welch t-검정, 편차 차이: Levene 검정)
    _, yn = curves(runs, "nfsp", "exploitability")
    _, yr = curves(runs, "reinforce", "exploitability_avg")
    a, b = yn[:, -1], yr[:, -1]
    t = stats.ttest_ind(a, b, equal_var=False)
    lev = stats.levene(a, b)
    LINES.append("")
    LINES.append(f"- NFSP vs REINFORCE(평균) 최종값: 평균 {a.mean():.4f} vs {b.mean():.4f}, "
                 f"Welch t-test p = {t.pvalue:.3f}")
    LINES.append(f"- seed 간 표준편차: NFSP {a.std(ddof=1):.4f} vs REINFORCE(평균) {b.std(ddof=1):.4f}, "
                 f"Levene 등분산 검정 p = {lev.pvalue:.3f}")
    xs = np.array(runs[0]["episodes"])
    sel = xs >= xs[-1] / 10
    for label, algo, key in series:
        x, y = curves(runs, algo, key)
        m = y.mean(0)
        slope = np.polyfit(np.log10(x[sel]), np.log10(m[sel]), 1)[0]
        LINES.append(f"- 마지막 10배 구간 log-log 기울기, {label}: {slope:+.2f}")
    LINES.append("")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("training hands"); ax.set_ylabel("exploitability (chips / hand)")
    ax.set_title("Sample-based self-play, N=3 (tuned hyper-parameters)")
    ax.grid(alpha=0.3, which="both"); ax.legend(fontsize=11)

    ax = axes[1]
    for name, key in (("CFR", "cfr"), ("CFR+", "cfr_plus")):
        c = np.array(d[key])
        ax.plot(c[:, 0], np.maximum(c[:, 1], 1e-9), label=name, color=COLORS[name])
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("iterations (full tree traversal)")
    ax.set_title("Reference: full-model CFR")
    ax.grid(alpha=0.3, which="both"); ax.legend(fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "e1_exploitability.png"), dpi=150)
    plt.close(fig)


E2_ROWS = [  # (label, history, card, theory) ; theory: float, "a", "3a" or "a+"
    ("P1 J: bet (블러프) = α", H_ROOT, 0, "a"),
    ("P1 Q: bet", H_ROOT, 1, 0.0),
    ("P1 K: bet = 3α", H_ROOT, 2, "3a"),
    ("P1 Q: check 후 콜 = α + 1/3", H_PB, 1, "a+"),
    ("P1 J: check 후 콜", H_PB, 0, 0.0),
    ("P1 K: check 후 콜", H_PB, 2, 1.0),
    ("P2 J: check에 bet (블러프)", H_P, 0, 1 / 3),
    ("P2 Q: check에 bet", H_P, 1, 0.0),
    ("P2 K: check에 bet", H_P, 2, 1.0),
    ("P2 J: bet에 콜", H_B, 0, 0.0),
    ("P2 Q: bet에 콜", H_B, 1, 1 / 3),
    ("P2 K: bet에 콜", H_B, 2, 1.0),
]
E2_SHORT = ["P1 J bet", "P1 Q bet", "P1 K bet", "P1 Q call", "P1 J call", "P1 K call",
            "P2 J bet", "P2 Q bet", "P2 K bet", "P2 J call", "P2 Q call", "P2 K call"]


def _e2_method(label, pols):
    """한 방법의 E2 표를 추가하고 (학습값 평균, 신뢰구간, 이론값)을 돌려준다."""
    alpha = pols[:, H_ROOT, 0]
    LINES.append(f"### {label}\n")
    LINES.append("| 정보 집합 | 학습값 (평균 ± 95% CI) | 이론값 | 평균 절대 오차 |")
    LINES.append("|---|---|---|---|")
    lm, lc, th = [], [], []
    for name, h, c, t in E2_ROWS:
        vals = pols[:, h, c]
        tv = {"a": alpha, "3a": 3 * alpha, "a+": alpha + 1 / 3}.get(t) if isinstance(t, str) \
            else np.full_like(vals, t)
        m, ci = mean_ci(vals)
        err = "— (α̂의 정의)" if t == "a" else f"{np.abs(vals - tv).mean():.3f}"
        LINES.append(f"| {name} | {fmt(m, ci, 3)} | {np.mean(tv):.3f} | {err} |")
        lm.append(m); lc.append(ci); th.append(np.mean(tv))
    vals = np.array([expected_value(p) for p in pols])
    LINES.append(f"\n- 학습된 프로파일의 P1 기대값: {fmt(*mean_ci(vals))} (이론값 −1/18 = {-1/18:.4f})")
    LINES.append(f"- 추정된 α̂: {fmt(*mean_ci(alpha), 3)} (seed별: "
                 + ", ".join(f"{a:.2f}" for a in alpha) + ")")
    best = []
    grid = np.linspace(0, 1 / 3, 301)
    for p in pols:
        best.append(min(np.abs(p - analytic_equilibrium(a)).max() for a in grid))
    LINES.append(f"- 해석해 균형족까지의 최대 확률 오차(가장 가까운 α 기준): {fmt(*mean_ci(best), 3)}\n")
    return lm, lc, th


def fig_e2(d):
    """N = 3에서 학습된 전략을 쿤의 해석해 균형족과 비교한다."""
    LINES.append("## E2. 학습된 전략 vs 쿤의 해석해 (N = 3, 평가 seed 10개)\n")
    LINES.append("이론값의 α는 각 seed에서 학습된 P1 J 블러프 빈도(α̂)를 대입해 계산했다.\n")
    methods = [
        ("NFSP (average)", np.array([r["policy"] for r in d["runs"] if r["algo"] == "nfsp"])),
        ("REINFORCE (average)", np.array([r["avg_policy"] for r in d["runs"]
                                          if r["algo"] == "reinforce"])),
    ]
    fig, axes = plt.subplots(2, 1, figsize=(11, 7.5), sharex=True)
    xs = np.arange(len(E2_ROWS))
    for ax, (label, pols) in zip(axes, methods):
        lm, lc, th = _e2_method(label, pols)
        ax.bar(xs - 0.2, lm, 0.4, yerr=lc, capsize=3, label=f"{label}, learned", color=COLORS[label])
        ax.bar(xs + 0.2, th, 0.4, label="Kuhn equilibrium (α = α̂)", color="#bbbbbb")
        ax.set_ylabel("P(bet / call)"); ax.grid(axis="y", alpha=0.3); ax.legend(fontsize=11)
        ax.set_title(f"{label} vs closed-form equilibrium (N=3)")
    axes[-1].set_xticks(xs)
    axes[-1].set_xticklabels(E2_SHORT, rotation=40, ha="right")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "e2_strategy_vs_theory.png"), dpi=150)
    plt.close(fig)


def fig_e3(d):
    """E3 N=13 균형 히트맵, N별 게임 가치, N별 최종 exploitability와 통계 검정."""
    ns = sorted(int(k) for k in d["cfr"])
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.2), gridspec_kw={"width_ratios": [2.0, 1, 1]})
    # 가장 큰 N에서 CFR+ 균형 전략 히트맵
    nmax = max(ns)
    pol = np.array(d["cfr"][str(nmax)]["policy"])
    ax = axes[0]
    order = [H_ROOT, H_PB, H_P, H_B]
    im = ax.imshow(pol[order], cmap="Blues", vmin=0, vmax=1, aspect="auto")
    ax.set_yticks(range(4))
    ax.set_yticklabels(["P1: bet", "P1: call after check-bet", "P2: bet after check", "P2: call a bet"])
    ax.set_xticks(range(nmax)); ax.set_xticklabels([str(i + 1) for i in range(nmax)])
    ax.set_xlabel("card rank (1 = lowest)")
    for i in range(4):
        for j in range(nmax):
            v = pol[order][i, j]
            ax.text(j, i, f"{v:.2f}".lstrip("0") if 0 < v < 1 else f"{v:.0f}",
                    ha="center", va="center", fontsize=10, color="white" if v > 0.6 else "black")
    ax.set_title(f"CFR+ equilibrium strategy, N={nmax}")
    fig.colorbar(im, ax=ax, fraction=0.03)

    ax = axes[1]
    vals = [d["cfr"][str(n)]["value_p1"] for n in ns]
    ax.plot(ns, vals, "o-", color="#333333")
    ax.axhline(-1 / 18, ls=":", color="grey")
    ax.set_xticks(ns)
    ax.set_xlabel("deck size N"); ax.set_ylabel("game value for P1 (chips / hand)")
    ax.set_title("Equilibrium value vs N"); ax.grid(alpha=0.3)

    ax = axes[2]
    LINES.append("## E3. 덱 크기 N에 따른 변화 (seed 5개, 3·10⁶ hands)\n")
    LINES.append("| N | 정보 집합 수 | CFR+ 게임 가치(P1) | CFR+ exploitability | NFSP 최종 exploitability | REINFORCE(평균) 최종 exploitability | 차이 검정 (Welch p) |")
    LINES.append("|---|---|---|---|---|---|---|")
    finals = {}
    nf, rf = [], []
    for n in ns:
        _, y1 = curves(d["runs"], "nfsp", "exploitability", n=n)
        _, y2 = curves(d["runs"], "reinforce", "exploitability_avg", n=n)
        nf.append(mean_ci(y1[:, -1])); rf.append(mean_ci(y2[:, -1]))
        finals[n] = (y1[:, -1], y2[:, -1])
        pval = stats.ttest_ind(y1[:, -1], y2[:, -1], equal_var=False).pvalue
        c = d["cfr"][str(n)]
        LINES.append(f"| {n} | {4 * n} | {c['value_p1']:.4f} | {c['exploitability']:.1e} | "
                     f"{fmt(*nf[-1])} | {fmt(*rf[-1])} | {pval:.3f} |")
    LINES.append("")
    # 덱이 커질 때 각 방법이 나빠지는 정도: 가장 작은 N과 가장 큰 N 비교
    n0, n1 = min(ns), max(ns)
    for k, lab in ((0, "NFSP"), (1, "REINFORCE(평균)")):
        a, b = finals[n0][k], finals[n1][k]
        p = stats.ttest_ind(a, b, equal_var=False).pvalue
        LINES.append(f"- {lab}: N={n0} → N={n1}에서 {a.mean():.4f} → {b.mean():.4f} "
                     f"({b.mean() / a.mean():.1f}배, Welch p = {p:.3f})")
    # 격차가 N에 따라 커지는지: seed별 로그 비율 log(NFSP / REINFORCE)을 N에 회귀
    xs_, ys_ = [], []
    for n in ns:
        for a, b in zip(*finals[n]):
            xs_.append(n); ys_.append(np.log(a / b))
    reg = stats.linregress(xs_, ys_)
    LINES.append(f"- 격차의 추세: log(NFSP / REINFORCE 평균)을 N에 회귀한 기울기 = {reg.slope:+.3f} "
                 f"(p = {reg.pvalue:.3f}, seed별 짝 {len(xs_)}개)")
    LINES.append("")
    for lab, arr in (("NFSP (average)", nf), ("REINFORCE (average)", rf)):
        m = np.array([a[0] for a in arr]); c = np.array([a[1] for a in arr])
        ax.errorbar(ns, m, yerr=c, fmt="o-", capsize=3, label=lab, color=COLORS[lab])
    ax.set_xticks(ns)
    ax.set_xlabel("deck size N"); ax.set_ylabel("final exploitability")
    ax.set_title("Final exploitability vs N (3M hands)"); ax.grid(alpha=0.3); ax.legend(fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "e3_scaling.png"), dpi=150)
    plt.close(fig)

    # 가장 큰 N의 균형에서 블러프하는 카드 정리
    p2_bluff = [i + 1 for i in range(nmax) if pol[H_P, i] > 0.05 and i < nmax // 2]
    p1_bluff = [i + 1 for i in range(nmax) if pol[H_ROOT, i] > 0.05 and i < nmax // 2]
    LINES.append(f"- N={nmax} 균형에서 블러프(하위 절반 카드로 bet)하는 카드: P1 {p1_bluff}, P2 {p2_bluff}\n")


def fig_e4(d):
    """E4 NFSP (lr x η) 히트맵, REINFORCE 학습률별 곡선, Q-learning 학습률 표."""
    runs = d["runs"]
    lrs, etas = (0.05, 0.01, 0.002), (0.05, 0.1, 0.25, 0.5)
    grid_m = np.zeros((len(lrs), len(etas))); grid_c = np.zeros_like(grid_m)
    for i, lr in enumerate(lrs):
        for j, eta in enumerate(etas):
            _, y = curves(runs, "nfsp", "exploitability", lr=lr, eta=eta)
            grid_m[i, j], grid_c[i, j] = mean_ci(y[:, -1])
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    ax = axes[0]
    im = ax.imshow(grid_m, cmap="viridis_r")
    ax.set_xticks(range(len(etas))); ax.set_xticklabels([str(e) for e in etas])
    ax.set_yticks(range(len(lrs))); ax.set_yticklabels([str(l) for l in lrs])
    ax.set_xlabel("anticipatory parameter η"); ax.set_ylabel("Q learning rate")
    for i in range(len(lrs)):
        for j in range(len(etas)):
            ax.text(j, i, f"{grid_m[i, j]:.4f}\n±{grid_c[i, j]:.4f}", ha="center", va="center",
                    fontsize=11, color="white" if grid_m[i, j] > grid_m.mean() else "black")
    ax.set_title("NFSP final exploitability (N=3, 3M hands)")
    fig.colorbar(im, ax=ax, fraction=0.04)

    ax = axes[1]
    for lr, col in zip((0.2, 0.05, 0.01, 0.002), ("#d1495b", "#edae49", "#00798c", "#30638e")):
        for key, ls, lab in (("exploitability", ":", "current"), ("exploitability_avg", "-", "average")):
            x, y = curves(runs, "reinforce", key, lr=lr)
            m, _ = mean_ci(y)
            ax.plot(x, m, ls=ls, color=col, label=f"lr={lr} ({lab})")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("training hands"); ax.set_ylabel("exploitability")
    ax.set_title("REINFORCE learning rate (N=3)"); ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=9, ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "e4_hparams.png"), dpi=150)
    plt.close(fig)

    LINES.append("## E4. 하이퍼파라미터 민감도 (N = 3, seed 5개, 3·10⁶ hands)\n")
    LINES.append("NFSP 최종 exploitability (행: Q 학습률, 열: η)\n")
    LINES.append("| lr \\ η | " + " | ".join(str(e) for e in etas) + " |")
    LINES.append("|---" * (len(etas) + 1) + "|")
    for i, lr in enumerate(lrs):
        LINES.append(f"| {lr} | " + " | ".join(fmt(grid_m[i, j], grid_c[i, j]) for j in range(len(etas))) + " |")
    LINES.append("\nREINFORCE 최종 exploitability\n")
    LINES.append("| lr | 현재 정책 | 평균 정책 |")
    LINES.append("|---|---|---|")
    for lr in (0.2, 0.05, 0.01, 0.002):
        _, y1 = curves(runs, "reinforce", "exploitability", lr=lr)
        _, y2 = curves(runs, "reinforce", "exploitability_avg", lr=lr)
        LINES.append(f"| {lr} | {fmt(*mean_ci(y1[:, -1]))} | {fmt(*mean_ci(y2[:, -1]))} |")
    LINES.append("\nQ-learning 최종 exploitability\n")
    LINES.append("| lr | greedy 정책 | 평균 정책 |")
    LINES.append("|---|---|---|")
    for lr in (0.05, 0.01, 0.002):
        _, y1 = curves(runs, "qlearning", "exploitability", lr=lr)
        _, y2 = curves(runs, "qlearning", "exploitability_avg", lr=lr)
        LINES.append(f"| {lr} | {fmt(*mean_ci(y1[:, -1]))} | {fmt(*mean_ci(y2[:, -1]))} |")
    LINES.append("")


def fig_e5(d):
    """E5 고정 상대 착취: 균형 전략 / 학습한 착취 전략(ε 고정·감소) / 정확한 최선 응답."""
    summ = d["summary"]
    LINES.append("## E5. 고정된 약한 상대 착취 (seed 5개, 10⁶ hands, chips/hand)\n")
    LINES.append("| N | 상대 | 균형 전략(CFR+) | Exploiter-Q, ε 고정 | Exploiter-Q, ε 감소 | 정확한 최선 응답 |")
    LINES.append("|---|---|---|---|---|---|")
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    for ax, n in zip(axes, (3, 13)):
        rows = [s for s in summ if s["n"] == n]
        names = [s["opponent"] for s in rows]
        eqv = [s["equilibrium_value"] for s in rows]
        brv = [s["best_response_value"] for s in rows]
        res = {}
        for decay in (0, 10_000):
            lm, lc = [], []
            for nm in names:
                v = [r["value"][-1] for r in d["runs"] if r["n"] == n and r["opponent"] == nm
                     and r.get("eps_decay", 0) == decay]
                m, c = mean_ci(v); lm.append(m); lc.append(c)
            res[decay] = (lm, lc)
        for i, s in enumerate(rows):
            LINES.append(f"| {n} | {s['opponent']} | {round(s['equilibrium_value'], 4) + 0.0:.4f} | "
                         f"{fmt(res[0][0][i], res[0][1][i])} | {fmt(res[10_000][0][i], res[10_000][1][i])} | "
                         f"{s['best_response_value']:.4f} |")
        xs = np.arange(len(names))
        w = 0.2
        ax.bar(xs - 1.5 * w, eqv, w, label="equilibrium (CFR+)", color="#bbbbbb")
        ax.bar(xs - 0.5 * w, res[10_000][0], w, yerr=res[10_000][1], capsize=3,
               label="Q-learning exploiter, decaying ε", color="#8fb8de")
        ax.bar(xs + 0.5 * w, res[0][0], w, yerr=res[0][1], capsize=3,
               label="Q-learning exploiter, constant ε", color="#30638e")
        ax.bar(xs + 1.5 * w, brv, w, label="exact best response", color="#00798c")
        ax.set_xticks(xs); ax.set_xticklabels(names)
        ax.set_ylabel("chips / hand vs opponent"); ax.set_title(f"Exploiting fixed opponents, N={n}")
        ax.grid(axis="y", alpha=0.3)
        if n == 3:
            ax.legend(fontsize=10)
    LINES.append("")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "e5_exploitation.png"), dpi=150)
    plt.close(fig)


def fig_e6(d):
    """E6. 학습된 에이전트끼리 맞대결 (N = 3, E1의 seed별 최종 정책 사용).

    value_vs로 두 좌석을 반씩 앉는 경우의 정확한 판당 기대 손익을 계산한다
    (무한히 많은 판을 붙인 결과와 같으며 샘플링 노이즈가 없다).
    학습자끼리는 같은 seed 번호끼리 짝지어 seed 10쌍의 평균 ± 95% CI를 낸다.
    """
    runs = sorted(d["runs"], key=lambda r: (r["algo"], r["seed"]))

    def pols(algo, key):
        """한 방법의 seed별 최종 정책 목록 (seed 순서)."""
        return [np.array(r[key]) for r in runs if r["algo"] == algo]

    eq, _ = solve_cfr(3, 20_000, plus=True)
    k = len(pols("nfsp", "policy"))
    agents = [
        ("REINFORCE (avg)", pols("reinforce", "avg_policy")),
        ("NFSP (avg)", pols("nfsp", "policy")),
        ("Q-learning (avg)", pols("qlearning", "avg_policy")),
        ("REINFORCE (current)", pols("reinforce", "policy")),
        ("Q-learning (greedy)", pols("qlearning", "policy")),
        ("CFR+ equilibrium", [eq] * k),
        ("Random", [uniform_policy(3)] * k),
    ]
    names = [a[0] for a in agents]
    m = np.full((len(agents), len(agents)), np.nan)
    c = np.zeros_like(m)
    for i, (_, A) in enumerate(agents):
        for j, (_, B) in enumerate(agents):
            if i == j:
                continue
            v = [value_vs(a, b) for a, b in zip(A, B)]
            m[i, j], c[i, j] = mean_ci(v)

    fig, ax = plt.subplots(figsize=(10, 7.2))
    lim = np.nanmax(np.abs(m))
    im = ax.imshow(np.nan_to_num(m), cmap="RdBu", vmin=-lim, vmax=lim)
    for i in range(len(names)):
        for j in range(len(names)):
            if i == j:
                ax.text(j, i, "—", ha="center", va="center", fontsize=12)
                continue
            ax.text(j, i, f"{m[i, j]:+.3f}", ha="center", va="center", fontsize=11.5,
                    color="white" if abs(m[i, j]) > 0.6 * lim else "black")
    ax.set_xticks(range(len(names))); ax.set_xticklabels(names, rotation=35, ha="right")
    ax.set_yticks(range(len(names))); ax.set_yticklabels(names)
    ax.set_xlabel("opponent"); ax.set_ylabel("agent")
    ax.set_title("Head-to-head: expected chips/hand of row vs column (N=3, both seats)")
    fig.colorbar(im, ax=ax, fraction=0.04, label="chips / hand (row player)")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "e6_head_to_head.png"), dpi=150)
    plt.close(fig)

    LINES.append("## E6. 학습된 에이전트끼리 맞대결 (N = 3, 행 에이전트가 열 에이전트를 상대로 얻는 판당 기대 칩)\n")
    LINES.append("두 좌석을 반씩 앉는다고 보고 정확히 계산했다(무한히 많은 판을 붙인 것과 같음). "
                 "학습자끼리는 같은 seed 번호끼리 짝지어 10쌍의 평균 ± 95% CI.\n")
    LINES.append("| 행 \\ 열 | " + " | ".join(names) + " |")
    LINES.append("|---" * (len(names) + 1) + "|")
    for i, nm in enumerate(names):
        cells = ["—" if i == j else f"{m[i, j]:+.4f} ± {c[i, j]:.4f}" for j in range(len(names))]
        LINES.append(f"| {nm} | " + " | ".join(cells) + " |")
    LINES.append("\n| 에이전트 | 모든 상대 평균 수익 | 최악의 상대에게 수익 (안전성) | exploitability (참고) |")
    LINES.append("|---|---|---|---|")
    for i, (nm, A) in enumerate(agents):
        row = np.delete(m[i], i)
        ex = np.mean([exploitability(a) for a in A])
        LINES.append(f"| {nm} | {row.mean():+.4f} | {row.min():+.4f} | {ex:.4f} |")
    LINES.append("")


def main():
    """결과 파일이 있는 실험만 골라 그래프와 summary.md를 만든다."""
    plt.rcParams.update({"font.size": 13, "axes.titlesize": 14, "legend.fontsize": 11})
    d0 = load("e0_tuning.json")
    if d0:
        table_e0(d0)
    d1 = load("e1_algorithms.json")
    if d1:
        fig_e1(d1); fig_e2(d1)
    d3 = load("e3_scaling.json")
    if d3:
        fig_e3(d3)
    d4 = load("e4_hparams.json")
    if d4:
        fig_e4(d4)
    d5 = load("e5_exploit.json")
    if d5:
        fig_e5(d5)
    if d1:
        fig_e6(d1)
    with open(os.path.join(RES, "summary.md"), "w") as f:
        f.write("# 실험 결과 요약 (자동 생성: experiments/make_figures.py)\n\n")
        f.write("\n".join(LINES) + "\n")
    print("figures/ and results/summary.md written")


if __name__ == "__main__":
    main()
