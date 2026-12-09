"""모든 실험을 실행하고 원시 결과를 ``results/``에 저장한다.

사용법
------
    python experiments/run_experiments.py              # 전체 (2코어 기준 약 35분)
    python experiments/run_experiments.py --exp e0 e1  # 일부만
    python experiments/run_experiments.py --quick      # 동작 확인용 축소 실행 (약 1분)

실험 목록
---------
E0  하이퍼파라미터 튜닝. 평가와 *다른* seed(100~102)에서 방법별 설정 하나를 고르고,
    E1과 E3는 그 설정을 쓴다 (평가 seed로 튜닝하면 결과가 낙관적으로 나오기 때문)
E1  원래 쿤 포커(N = 3)에서 방법 비교, 평가 seed 10개(0~9)
E2  학습된 전략 vs 쿤의 해석해 (E1 결과로 계산, 추가 학습 없음)
E3  덱 크기 N ∈ {3, 5, 7, 9, 13}에 따른 변화
E4  하이퍼파라미터 민감도 (세 방법 모두, 평가 seed 0~4)
E5  고정된 약한 상대 착취 (단일 에이전트 Q-learning, 탐험 스케줄 비교)
E6  학습된 에이전트끼리 맞대결 (E1 결과로 계산, 추가 학습 없음)

E2와 E6는 학습이 필요 없어서 ``experiments/make_figures.py``에서 계산한다.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from multiprocessing import Pool

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from kuhn.agents import ExploiterQ  # noqa: E402
from kuhn.cfr import solve_cfr  # noqa: E402
from kuhn.game import (  # noqa: E402
    H_B, H_P, H_PB, H_ROOT, best_response_p1, best_response_p2,
    expected_value, exploitability, value_vs,
)
from kuhn.train import eval_points, run  # noqa: E402

RESULTS = os.path.join(ROOT, "results")


def _to_jsonable(r):
    """numpy 배열을 리스트로 바꿔 JSON으로 저장할 수 있게 한다."""
    out = {}
    for k, v in r.items():
        if isinstance(v, np.ndarray):
            out[k] = v.tolist()
        else:
            out[k] = v
    return out


def _run_job(job):
    algo, n, episodes, seed, hp = job
    return _to_jsonable(run(algo, n, episodes, seed, **hp))


def _pool_map(jobs, workers):
    """여러 학습을 CPU 코어 수만큼 병렬로 돌린다 (결과 순서는 jobs 순서와 같다)."""
    with Pool(workers) as p:
        return list(p.imap(_run_job, jobs))


def _save(name, obj):
    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(RESULTS, name), "w") as f:
        json.dump(obj, f)
    print(f"  저장: results/{name}", flush=True)


# ---------------------------------------------------------------------------
# E0. 하이퍼파라미터 튜닝
# ---------------------------------------------------------------------------

ALGOS = ("qlearning", "reinforce", "nfsp")
# 선택된 학습률이 탐색 범위의 가장자리(가장 작거나 큰 값)가 되지 않을 때까지
# 범위를 넓혔다. 가장자리 값이 최적이면 범위 밖에 더 좋은 값이 있을 수 있기 때문이다.
TUNING_GRID = {
    "qlearning": [{"lr": lr} for lr in (0.05, 0.01, 0.002, 0.0005)],
    "reinforce": [{"lr": lr} for lr in (0.2, 0.05, 0.02, 0.01, 0.005, 0.002)],
    "nfsp": [{"lr": lr, "eta": eta} for lr in (0.05, 0.01, 0.002, 0.001, 0.0005)
             for eta in (0.05, 0.1, 0.25)],
}
TUNING_SEEDS = (100, 101, 102)


def _final_score(r):
    """선택 기준: 각 방법이 최종적으로 내놓는 정책의 마지막 exploitability.

    평균 정책이 있는 방법(Q-learning, REINFORCE)은 평균 정책 기준이다.
    """
    if r["exploitability_avg"] is not None:
        return r["exploitability_avg"][-1]
    return r["exploitability"][-1]


def tuned_hparams():
    """E0에서 고른 방법별 설정을 읽는다."""
    path = os.path.join(RESULTS, "e0_tuning.json")
    if not os.path.exists(path):
        raise SystemExit("E0를 먼저 실행하세요:  python experiments/run_experiments.py --exp e0")
    with open(path) as f:
        return json.load(f)["best"]


def exp0(cfg):
    print("E0: 하이퍼파라미터 튜닝 (seed 100~102, N=3)", flush=True)
    jobs = [(a, 3, cfg["episodes"], s, hp)
            for a in ALGOS for hp in TUNING_GRID[a] for s in TUNING_SEEDS[:cfg["tune_seeds"]]]
    runs = _pool_map(jobs, cfg["workers"])
    table, best = [], {}
    for a in ALGOS:
        for hp in TUNING_GRID[a]:
            sc = [_final_score(r) for r in runs if r["algo"] == a and r["hp"] == hp]
            table.append({"algo": a, "hp": hp, "mean": float(np.mean(sc)), "scores": sc})
        rows = [t for t in table if t["algo"] == a]
        best[a] = min(rows, key=lambda t: t["mean"])["hp"]   # seed 평균이 가장 낮은 설정
        print(f"  {a}: 선택 {best[a]}", flush=True)
    _save("e0_tuning.json", {"table": table, "best": best, "seeds": list(TUNING_SEEDS)})


# ---------------------------------------------------------------------------
# E1. 방법 비교 / E3. 덱 크기 / E4. 민감도
# ---------------------------------------------------------------------------

def exp1(cfg):
    print("E1: 방법 비교, N=3 (E0에서 고른 설정)", flush=True)
    best = tuned_hparams()
    jobs = [(a, 3, cfg["episodes"], s, best[a])
            for a in ALGOS for s in range(cfg["seeds"])]
    runs = _pool_map(jobs, cfg["workers"])
    # 게임 모델을 쓰는 기준선 (강화학습 아님)
    _, curve_plus = solve_cfr(3, cfg["cfr_iters"], plus=True, eval_every=10)
    _, curve_van = solve_cfr(3, cfg["cfr_iters"], plus=False, eval_every=10)
    _save("e1_algorithms.json", {"runs": runs, "hp": best,
                                 "cfr_plus": curve_plus, "cfr": curve_van})


def exp3(cfg):
    print("E3: 덱 크기에 따른 변화", flush=True)
    out = {"cfr": {}, "runs": []}
    for n in cfg["ns"]:
        # 해석해가 없는 N에 대해서는 CFR+로 정답(근사 균형)을 만든다
        pol, curve = solve_cfr(n, cfg["cfr_iters_big"], plus=True, eval_every=100)
        out["cfr"][str(n)] = {
            "policy": pol.tolist(), "value_p1": expected_value(pol),
            "exploitability": exploitability(pol), "curve": curve,
        }
        print(f"  CFR+ N={n}: 게임 가치={expected_value(pol):.5f} "
              f"exploitability={exploitability(pol):.2e}", flush=True)
    best = tuned_hparams()   # N = 3에서 튜닝한 값을 그대로 사용 (README 한계에 명시)
    jobs = [(a, n, cfg["episodes"], s, best[a])
            for n in cfg["ns"] for a in ("nfsp", "reinforce")
            for s in range(cfg["seeds_small"])]
    out["runs"] = _pool_map(jobs, cfg["workers"])
    out["hp"] = best
    _save("e3_scaling.json", out)


def exp4(cfg):
    print("E4: 하이퍼파라미터 민감도, N=3", flush=True)
    jobs = []
    for lr in (0.05, 0.01, 0.002):
        for eta in (0.05, 0.1, 0.25, 0.5):
            for s in range(cfg["seeds_small"]):
                jobs.append(("nfsp", 3, cfg["episodes"], s, {"lr": lr, "eta": eta}))
    for lr in (0.2, 0.05, 0.01, 0.002):
        for s in range(cfg["seeds_small"]):
            jobs.append(("reinforce", 3, cfg["episodes"], s, {"lr": lr}))
    for lr in (0.05, 0.01, 0.002):
        for s in range(cfg["seeds_small"]):
            jobs.append(("qlearning", 3, cfg["episodes"], s, {"lr": lr}))
    _save("e4_hparams.json", {"runs": _pool_map(jobs, cfg["workers"])})


# ---------------------------------------------------------------------------
# E5. 고정된 약한 상대 착취
# ---------------------------------------------------------------------------

def opponent_profiles(n):
    """직접 설계한 약한 상대 3종 (두 좌석 모두의 전략).

    * calling station : 가장 높은 카드로만 벳하고, 상대 벳에는 무조건 콜
    * nit             : 가장 높은 카드로만 벳하고, 가장 높은 카드가 아니면 상대 벳에 폴드
    * maniac          : 항상 벳/콜 (P1이 체크-벳을 받는 경우만 상위 절반 카드로 콜)
    """
    top = n - 1
    half = n // 2
    ranks = np.arange(n)
    calling_station = np.zeros((4, n))
    calling_station[H_ROOT] = (ranks == top)          # 가장 높은 카드로만 벳
    calling_station[H_P] = (ranks == top)
    calling_station[H_B] = 1.0                        # 모든 벳에 콜
    calling_station[H_PB] = 1.0
    nit = np.zeros((4, n))
    nit[H_ROOT] = (ranks == top)
    nit[H_P] = (ranks == top)
    nit[H_B] = (ranks == top)                         # 가장 높은 카드가 아니면 폴드
    nit[H_PB] = (ranks == top)
    maniac = np.ones((4, n))                          # 항상 벳/콜
    maniac[H_PB] = (ranks >= half)
    return {"calling station": calling_station, "nit": nit, "maniac": maniac}


def _exploit_job(job):
    n, name, opp, hands, seed, eps_decay = job
    opp = np.array(opp)
    L = ExploiterQ(n, seed, opp, eps_decay=eps_decay)
    pts = eval_points(hands, 40)
    vals, k = [], 0
    for ep in range(1, hands + 1):
        L.train_hand()
        if ep == pts[k]:
            vals.append(value_vs(L.policy(), opp))    # 상대에게서 얻는 판당 기대 수익
            k += 1
            if k == len(pts):
                break
    return {"n": n, "opponent": name, "seed": seed, "eps_decay": eps_decay,
            "episodes": pts.tolist(), "value": vals}


def exp5(cfg):
    print("E5: 고정된 상대 착취", flush=True)
    out = {"summary": [], "runs": []}
    jobs = []
    for n in (3, 13):
        eq, _ = solve_cfr(n, cfg["cfr_iters_big"], plus=True)
        for name, opp in opponent_profiles(n).items():
            br = 0.5 * (best_response_p1(opp)[0] + best_response_p2(opp)[0])
            out["summary"].append({
                "n": n, "opponent": name,
                "equilibrium_value": value_vs(eq, opp),   # 균형 전략으로 얻는 수익
                "best_response_value": br,                # 이론상 최대 수익
            })
            # 탐험률 고정(0) vs self-play처럼 감소(10,000)
            for decay in (0, 10_000):
                for s in range(cfg["seeds_small"]):
                    jobs.append((n, name, opp.tolist(), cfg["exploit_hands"], s, decay))
    with Pool(cfg["workers"]) as p:
        out["runs"] = list(p.imap(_exploit_job, jobs))
    _save("e5_exploit.json", out)


# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description="E0~E5 실험 실행")
    ap.add_argument("--exp", nargs="*", default=["e0", "e1", "e3", "e4", "e5"],
                    help="실행할 실험 (e0 e1 e3 e4 e5 중 선택). E2, E6는 E1 결과로 "
                         "make_figures.py에서 계산. E1, E3는 E0 결과가 필요")
    ap.add_argument("--quick", action="store_true", help="아주 작은 규모로 동작만 확인")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1,
                    help="병렬 프로세스 수 (기본: CPU 코어 수)")
    args = ap.parse_args()

    cfg = dict(episodes=3_000_000, seeds=10, seeds_small=5, cfr_iters=2_000,
               cfr_iters_big=20_000, ns=(3, 5, 7, 9, 13),
               exploit_hands=1_000_000, tune_seeds=3, workers=args.workers)
    if args.quick:
        cfg.update(episodes=20_000, seeds=2, seeds_small=2, cfr_iters=200,
                   cfr_iters_big=500, exploit_hands=10_000, tune_seeds=1)
    for e in args.exp:
        {"e0": exp0, "e1": exp1, "e3": exp3, "e4": exp4, "e5": exp5}[e.lower()](cfg)


if __name__ == "__main__":
    main()
