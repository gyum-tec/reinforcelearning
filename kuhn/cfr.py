"""CFR / CFR+ (반사실적 후회 최소화): 정답(균형) 계산용 기준 해법.

CFR은 이 프로젝트에서 비교하는 강화학습 방법이 *아니다*. 게임 규칙 전체(게임 모델)를
알아야 쓸 수 있기 때문에 다음 두 용도로만 사용한다.
  1. 해석해가 없는 N > 3 쿤 포커의 정답(근사 내시 균형) 생성
  2. "규칙을 다 알면 어디까지 갈 수 있나"를 보여주는 참고선

모든 반사실적 가치는 샘플링 없이 수식으로 계산하며, :mod:`kuhn.game`과 같은
history 번호를 쓴다.
"""

from __future__ import annotations

import numpy as np

from .game import H_B, H_P, H_PB, H_ROOT, exploitability


def _regret_matching(R: np.ndarray) -> np.ndarray:
    """후회 매칭: 누적 후회 R (4, N, 2) 중 양수인 부분에 비례해 행동 확률을 정한다.

    반환값은 BET 확률 (4, N). 양수 후회가 하나도 없으면 50:50.
    """
    pos = np.maximum(R, 0.0)
    tot = pos.sum(-1)
    p = np.where(tot > 0, pos[..., 1] / np.where(tot > 0, tot, 1.0), 0.5)
    return p


def solve_cfr(n: int, iterations: int = 20_000, plus: bool = True,
              eval_every: int = 0):
    """CFR(plus=False) 또는 CFR+(plus=True)를 반복하고 평균 전략을 돌려준다.

    반환값: (평균 전략 (4, N), 학습 곡선)
    학습 곡선은 ``eval_every`` > 0일 때 (반복 횟수, exploitability) 목록이다.
    """
    idx = np.arange(n)
    S = np.sign(idx[:, None] - idx[None, :]).astype(float)
    M = 1.0 - np.eye(n)
    R = np.zeros((4, n, 2))
    num = np.zeros((4, n))   # 자기 도달 확률로 가중한 BET 확률의 합
    den = np.zeros((4, n))   # 자기 도달 확률의 합
    curve = []
    for t in range(1, iterations + 1):
        wt = t if plus else 1.0          # CFR+는 최근 반복에 더 큰 가중치(선형 평균)
        # 교대 업데이트: P1의 후회를 먼저 갱신하고, P2는 갱신된 P1 전략을 상대로 갱신
        # (CFR+의 표준 방식이며 일반 CFR에도 유효하다)
        for player in (0, 1):
            p = _regret_matching(R)
            b0, cpb, bp, cb = p[H_ROOT], p[H_PB], p[H_P], p[H_B]
            B0, CPB = b0[:, None], cpb[:, None]
            BP, CB = bp[None, :], cb[None, :]
            if player == 0:
                # ---- P1, "pb" (체크 뒤 상대 벳): 상대가 여기까지 올 확률 = P2 벳 확률
                q_call = (BP * 2 * S * M).sum(1)
                q_fold = (BP * -1.0 * M).sum(1)
                v_pb = cpb * q_call + (1 - cpb) * q_fold
                # ---- P1, 첫 행동
                u_bet = CB * 2 * S + (1 - CB) * 1.0
                u_pass = (1 - BP) * S + BP * (CPB * 2 * S + (1 - CPB) * -1.0)
                q_bet = (u_bet * M).sum(1)
                q_pass = (u_pass * M).sum(1)
                v_root = b0 * q_bet + (1 - b0) * q_pass
                R[H_ROOT, :, 1] += q_bet - v_root
                R[H_ROOT, :, 0] += q_pass - v_root
                R[H_PB, :, 1] += q_call - v_pb
                R[H_PB, :, 0] += q_fold - v_pb
                # 평균 전략용 자기 도달 확률: 첫 행동은 1, "pb"는 자기가 체크할 확률
                num[H_ROOT] += wt * b0
                den[H_ROOT] += wt
                num[H_PB] += wt * (1 - b0) * cpb
                den[H_PB] += wt * (1 - b0)
            else:
                # ---- P2, "p" (P1 체크 뒤): 상대가 여기까지 올 확률 = P1 체크 확률
                w = (1 - B0) * M
                q2_bet = (w * -(CPB * 2 * S + (1 - CPB) * -1.0)).sum(0)
                q2_chk = (w * -S).sum(0)
                v_p = bp * q2_bet + (1 - bp) * q2_chk
                # ---- P2, "b" (P1 벳 뒤): 상대가 여기까지 올 확률 = P1 벳 확률
                w = B0 * M
                q2_call = (w * -2 * S).sum(0)
                q2_fold = (w * -1.0).sum(0)
                v_b = cb * q2_call + (1 - cb) * q2_fold
                R[H_P, :, 1] += q2_bet - v_p
                R[H_P, :, 0] += q2_chk - v_p
                R[H_B, :, 1] += q2_call - v_b
                R[H_B, :, 0] += q2_fold - v_b
                num[H_P] += wt * bp
                den[H_P] += wt
                num[H_B] += wt * cb
                den[H_B] += wt
            if plus:
                np.maximum(R, 0.0, out=R)   # CFR+: 음수 후회는 0으로 잘라낸다

        if eval_every and (t % eval_every == 0 or t == 1):
            avg = np.where(den > 0, num / np.where(den > 0, den, 1), 0.5)
            curve.append((t, exploitability(avg)))

    avg = np.where(den > 0, num / np.where(den > 0, den, 1), 0.5)
    return avg, curve
