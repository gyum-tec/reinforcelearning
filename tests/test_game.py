"""게임 환경과 정확한 평가기의 정확성 테스트.

실행:  python -m pytest -q
"""

import itertools

import numpy as np
import pytest

from kuhn.cfr import solve_cfr
from kuhn.game import (
    BET, H_P, OWNER, KuhnEnv, analytic_equilibrium,
    best_response_p1, best_response_p2, expected_value, exploitability,
    uniform_policy, value_vs,
)


@pytest.mark.parametrize("alpha", [0.0, 0.1, 0.2, 1 / 3])
def test_kuhn_equilibrium_value_and_exploitability(alpha):
    """쿤의 해석해는 모든 α에서 P1 기대값 -1/18, exploitability 0이어야 한다."""
    pol = analytic_equilibrium(alpha)
    assert expected_value(pol) == pytest.approx(-1 / 18, abs=1e-12)
    assert exploitability(pol) == pytest.approx(0.0, abs=1e-12)


def test_deviation_from_equilibrium_is_exploitable():
    """균형에서 한 칸만 바꿔도(P2가 J 블러프를 안 함) 착취 가능해져야 한다."""
    pol = analytic_equilibrium(0.1)
    pol[H_P, 0] = 0.0
    assert exploitability(pol) > 1e-3


def _pure_policies_for(player, n):
    """한 플레이어가 고를 수 있는 모든 순수(결정론적) 전략을 나열한다."""
    rows = [h for h in range(4) if OWNER[h] == player]
    for bits in itertools.product([0.0, 1.0], repeat=len(rows) * n):
        yield rows, np.array(bits).reshape(len(rows), n)


@pytest.mark.parametrize("n", [3, 4])
def test_best_response_matches_brute_force(n):
    """최선 응답 계산 = 모든 순수 전략을 하나씩 대입해 찾은 최댓값 (전수 조사)."""
    rng = np.random.default_rng(0)
    for _ in range(5):
        pol = rng.random((4, n))
        br1, _, _ = best_response_p1(pol)
        br2, _, _ = best_response_p2(pol)
        best1 = best2 = -np.inf
        for rows, vals in _pure_policies_for(0, n):
            q = pol.copy(); q[list(rows)] = vals
            best1 = max(best1, expected_value(q))
        for rows, vals in _pure_policies_for(1, n):
            q = pol.copy(); q[list(rows)] = vals
            best2 = max(best2, -expected_value(q))
        assert br1 == pytest.approx(best1, abs=1e-12)
        assert br2 == pytest.approx(best2, abs=1e-12)


def test_env_monte_carlo_matches_exact_value():
    """환경(KuhnEnv)으로 20만 판 돌린 평균 = 수식으로 계산한 기대값."""
    n = 5
    rng = np.random.default_rng(1)
    pol = rng.random((4, n))
    env = KuhnEnv(n, rng)
    total, episodes = 0.0, 200_000
    for _ in range(episodes):
        env.reset()
        done = False
        while not done:
            h, c = env.obs()
            a = BET if rng.random() < pol[h, c] else 0
            done, r = env.step(a)
        total += r
    est = total / episodes
    # 표준오차가 0.004 미만이므로 5 표준오차 이내면 통과
    assert est == pytest.approx(expected_value(pol), abs=0.02)


def test_uniform_policy_is_exploitable():
    """무작위 전략은 착취당해야 한다 (지표의 크기 감각 확인)."""
    assert 0.2 < exploitability(uniform_policy(3)) < 0.6


def test_value_vs_is_antisymmetric():
    """맞대결 손익: 같은 전략끼리는 0, 자리를 바꾸면 부호만 바뀐다."""
    rng = np.random.default_rng(2)
    a, b = rng.random((4, 5)), rng.random((4, 5))
    assert value_vs(a, a) == pytest.approx(0.0, abs=1e-12)
    assert value_vs(a, b) == pytest.approx(-value_vs(b, a), abs=1e-12)
    # 균형 전략은 누구를 상대로도 지지 않는다 (2인 제로섬 게임의 성질)
    eq = analytic_equilibrium(0.2)
    assert value_vs(eq, b[:, :3]) >= -1e-12


@pytest.mark.parametrize("n", [3, 5])
def test_cfr_plus_reaches_equilibrium(n):
    """정답 생성에 쓰는 CFR+가 균형에 도달하고, N = 3에서 -1/18을 재현해야 한다."""
    pol, _ = solve_cfr(n, 2_000, plus=True)
    assert exploitability(pol) < 1e-3
    if n == 3:
        assert expected_value(pol) == pytest.approx(-1 / 18, abs=1e-3)
