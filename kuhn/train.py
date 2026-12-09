"""모든 샘플 기반 학습자가 공유하는 학습 루프와 명령줄 실행.

명령줄 예시 (알고리즘 하나 학습):

    python -m kuhn.train --algo nfsp --n 3 --episodes 300000 --seed 0
    python -m kuhn.train --algo reinforce --n 13 --lr 0.005

옵션을 생략하면 실험 E0에서 고른 하이퍼파라미터가 기본값으로 쓰인다.
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from .agents import ALGORITHMS
from .game import expected_value, exploitability


def eval_points(episodes: int, n_points: int = 60, start: int = 100) -> np.ndarray:
    """정책을 평가할 시점(판 수). 로그 간격이라 초반 변화도 잘 보인다."""
    pts = np.unique(np.geomspace(start, episodes, n_points).astype(int))
    return pts


def run(algo: str, n: int, episodes: int, seed: int, n_points: int = 60, **hp):
    """``algo``를 ``episodes``판 학습시키면서 exploitability를 기록한다.

    반환값 (dict):
      episodes           평가 시점 (판 수)
      exploitability     각 시점의 현재 정책 exploitability (칩/판). NFSP는 평균 정책
      exploitability_avg 시간 평균 정책의 exploitability (Q-learning, REINFORCE만)
      value              현재 정책끼리 붙었을 때 P1의 기대 손익
      policy, avg_policy 최종 정책 (4, N)
      seconds            걸린 시간
    """
    learner = ALGORITHMS[algo](n, seed, **hp)
    pts = eval_points(episodes, n_points)
    expl, value, expl_avg = [], [], []
    has_avg = hasattr(learner, "average_policy")
    t0 = time.time()
    k = 0
    for ep in range(1, episodes + 1):
        learner.train_hand()
        if ep == pts[k]:                         # 평가 시점이면 정확한 평가기로 채점
            pol = learner.policy()
            expl.append(exploitability(pol))
            value.append(expected_value(pol))
            if has_avg:
                expl_avg.append(exploitability(learner.average_policy()))
            k += 1
            if k == len(pts):
                break
    return {
        "algo": algo, "n": n, "seed": seed, "hp": hp,
        "episodes": pts, "exploitability": np.array(expl),
        "value": np.array(value), "policy": learner.policy(),
        "exploitability_avg": np.array(expl_avg) if has_avg else None,
        "avg_policy": learner.average_policy() if has_avg else None,
        "seconds": time.time() - t0,
    }


def main():
    ap = argparse.ArgumentParser(description="N장 쿤 포커에서 학습자 하나를 학습시킨다")
    ap.add_argument("--algo", choices=sorted(ALGORITHMS), default="nfsp")
    ap.add_argument("--n", type=int, default=3, help="카드 수 N (2 이상)")
    ap.add_argument("--episodes", type=int, default=300_000, help="학습할 판 수")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lr", type=float, help="학습률 (모든 알고리즘)")
    ap.add_argument("--eps", type=float, help="초기 탐험률 ε (qlearning, nfsp)")
    ap.add_argument("--eta", type=float, help="최선 응답 모드 확률 η (nfsp)")
    args = ap.parse_args()
    hp = {k: v for k, v in (("lr", args.lr), ("eps", args.eps), ("eta", args.eta))
          if v is not None}
    r = run(args.algo, args.n, args.episodes, args.seed, **hp)
    np.set_printoptions(precision=3, suppress=True)
    print(f"{args.algo}  N={args.n}  판 수={args.episodes}  seed={args.seed}  "
          f"설정={hp or '기본값 (E0 튜닝 결과)'}  ({r['seconds']:.1f}초)")
    label = "평균 정책" if args.algo == "nfsp" else "현재 정책"
    print(f"exploitability ({label}): {r['exploitability'][-1]:.4f} 칩/판")
    pol = r["policy"]
    if r["avg_policy"] is not None:
        print(f"exploitability (평균 정책): {r['exploitability_avg'][-1]:.4f} 칩/판")
        pol = r["avg_policy"]
    print("학습된 전략 = 벳/콜 확률 (왼쪽부터 낮은 카드 → 높은 카드)")
    for name, h in (("P1 첫 행동에서 벳", 0), ("P1 체크-벳에 콜", 3),
                    ("P2 체크 뒤 벳", 1), ("P2 벳에 콜", 2)):
        print(f"  {name}: {pol[h]}")


if __name__ == "__main__":
    main()
