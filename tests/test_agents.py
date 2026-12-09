"""학습자 동작 테스트 (짧게 학습시켜 확인, 전체 몇 초)."""

import random

import numpy as np

from kuhn.agents import ExploiterQ, play_hand
from kuhn.game import (
    best_response_p1, best_response_p2, expected_value, value_vs,
)
from kuhn.train import run


def test_same_seed_gives_identical_results():
    """같은 seed면 학습 결과가 완전히 같아야 한다 (재현성)."""
    a = run("nfsp", 3, 20_000, seed=7)
    b = run("nfsp", 3, 20_000, seed=7)
    assert np.array_equal(a["exploitability"], b["exploitability"])


def test_nfsp_improves_over_uniform_play():
    """학습하면 처음(거의 무작위)보다 exploitability가 확실히 줄어야 한다."""
    r = run("nfsp", 3, 200_000, seed=0, lr=0.01)
    assert r["exploitability"][-1] < 0.05 < r["exploitability"][0]


def test_exploiter_reaches_exact_best_response():
    """고정 상대(K로만 벳, 모든 벳에 콜)를 상대로 Q-learning이 정확한 최선 응답 값에 도달."""
    opp = np.zeros((4, 3))
    opp[0, 2] = opp[1, 2] = 1.0      # K일 때만 벳
    opp[2] = opp[3] = 1.0            # 벳에는 항상 콜
    L = ExploiterQ(3, seed=0, opp_policy=opp)
    for _ in range(200_000):
        L.train_hand()
    learned = value_vs(L.policy(), opp)
    exact = 0.5 * (best_response_p1(opp)[0] + best_response_p2(opp)[0])
    assert abs(learned - exact) < 1e-9


def test_training_loop_matches_exact_value():
    """학습에 실제로 쓰는 시뮬레이터(play_hand)도 정확한 기대값과 일치해야 한다.

    즉 학습과 평가가 같은 게임을 다룬다는 확인이다.
    """
    n = 5
    rng = np.random.default_rng(3)
    pol = rng.random((4, n))
    rnd = random.Random(3)
    act = lambda p, h, c: 1 if rnd.random() < pol[h, c] else 0  # noqa: E731
    total, hands = 0.0, 200_000
    for _ in range(hands):
        _, r = play_hand(n, rnd, act)
        total += r
    assert abs(total / hands - expected_value(pol)) < 0.02
