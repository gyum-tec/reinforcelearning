"""N장 쿤 포커를 학습하는 샘플 기반(모델 프리) 학습자들.

모든 학습자는 실제 플레이어가 아는 정보만 사용한다.
  - 내 카드, 지금까지의 베팅 순서, 그리고 판이 끝났을 때의 칩 손익
게임 모델(규칙의 수식)은 전혀 쓰지 않는다. :mod:`kuhn.game`의 정확한 평가기는
학습된 전략이 얼마나 좋은지 *측정할 때만* 사용한다.

한 플레이어 관점의 MDP 정의
--------------------------
* State   : 정보 집합 (history 번호, 내 카드) → 표(table) 크기 4 x N
            (각 플레이어는 그중 2 x N개를 사용)
* Action  : 0 = PASS (체크/폴드), 1 = BET (벳/콜)
* Reward  : 판 중간에는 0, 판이 끝나면 순손익 (±1 또는 ±2칩)
* Episode : 한 판 (P1은 최대 2번, P2는 1번 행동), 할인율 γ = 1

학습자 목록
-----------
* ``QLearningSelfPlay`` - 서로 독립인 ε-greedy Q-learning 두 개
                           (+ "평균만 내면 되는가" 확인용 greedy 정책의 시간 평균)
* ``ReinforceSelfPlay``  - 정보 집합별 로지스틱(2행동 softmax) 정책을 쓰는
                           REINFORCE 두 개, 상태별 baseline 사용
* ``NFSP``               - Neural Fictitious Self-Play의 표(tabular) 버전:
                           Q-learning 최선 응답 + 그 행동들의 평균 정책
* ``ExploiterQ``         - *고정된* 상대를 상대로 하는 단일 에이전트 Q-learning
                           (착취 실험 E5용)

self-play 학습자의 기본 하이퍼파라미터는 실험 E0에서 고른 값이다
(튜닝 전용 seed 100~102, N = 3). 그래서 옵션 없이
``python -m kuhn.train --algo <이름>``으로 실행하면 보고서와 같은 설정이 된다.

속도를 위해 표는 numpy 배열 대신 파이썬 리스트를 쓴다
(순수 파이썬 반복문 안에서는 작은 numpy 배열의 원소 접근이 훨씬 느리다).
"""

from __future__ import annotations

import math
import random

import numpy as np

from .game import H_ROOT, OWNER, next_history, terminal_payoff_p1


def play_hand(n, rnd, act):
    """한 판을 진행한다. ``act(플레이어, history, 카드)``가 0/1 행동을 고른다.

    반환값: (trajectories, P1 손익)
    trajectories[p]는 플레이어 p가 거친 (history, 카드, 행동)의 순서 있는 목록이다.
    """
    c1, c2 = rnd.sample(range(n), 2)   # 서로 다른 카드 2장 배분
    cards = (c1, c2)
    traj = ([], [])
    h = H_ROOT
    while True:
        p = OWNER[h]
        c = cards[p]
        a = act(p, h, c)
        traj[p].append((h, c, a))
        nh, term = next_history(h, a)
        if term is not None:
            return traj, terminal_payoff_p1(term, c1, c2)
        h = nh


def q_update(Q, traj, reward, lr):
    """한 플레이어의 trajectory를 따라 Q-learning 업데이트 (γ = 1).

    자기 차례가 다시 오는 경우는 P1이 처음에 체크하고 상대가 벳해서 "pb"에서
    다시 결정할 때뿐이다. 이때 첫 행동의 목표값은 max_a Q("pb", 카드)이고,
    나머지 행동의 목표값은 최종 보상이다. 뒤에서부터 처리해서, 첫 행동의 목표값에
    이번 판의 "pb" 결과가 이미 반영되도록 한다.
    """
    for i in range(len(traj) - 1, -1, -1):
        h, c, a = traj[i]
        if i == len(traj) - 1:
            target = reward                       # 마지막 행동: 실제 보상
        else:
            nh, nc, _ = traj[i + 1]
            qn = Q[nh][nc]
            target = qn[0] if qn[0] > qn[1] else qn[1]   # 다음 내 상태의 최대 Q
        q = Q[h][c]
        q[a] += lr * (target - q[a])


def eps_schedule(eps0, t, decay):
    """탐험률 ε_t = ε0 / sqrt(1 + t / decay). decay <= 0이면 ε을 고정한다."""
    if decay <= 0:
        return eps0
    return eps0 / math.sqrt(1.0 + t / decay)


def _new_q(n):
    """Q[h][카드][행동] = 0으로 초기화한 표."""
    return [[[0.0, 0.0] for _ in range(n)] for _ in range(4)]


def _greedy_prob(q):
    """Q값이 큰 행동을 고르는 greedy 정책의 BET 확률 (동점이면 0.5)."""
    if q[1] > q[0]:
        return 1.0
    if q[1] < q[0]:
        return 0.0
    return 0.5


class Learner:
    """모든 학습자의 공통 틀."""

    name = "base"

    def __init__(self, n, seed):
        self.n = n
        self.rnd = random.Random(seed)   # seed가 같으면 결과가 완전히 같다

    def train_hand(self):
        """한 판을 플레이하고 그 경험으로 학습한다."""
        raise NotImplementedError

    def policy(self) -> np.ndarray:
        """정확한 평가기로 채점할 전략 프로파일 (4, N)."""
        raise NotImplementedError


class QLearningSelfPlay(Learner):
    """서로 독립인 ε-greedy Q-learning 두 개가 self-play로 학습한다.

    평가하는 정책:
      * ``policy()``         - 현재 greedy 정책 (항상 한 행동만 고르는 결정론적 정책).
                               쿤 포커의 균형은 확률을 섞어야 하므로 여기 도달할 수 없다.
      * ``average_policy()`` - greedy 정책을 방문할 때마다 누적한 시간 평균
                               (ablation: "평균만 내면 균형에 가는가?")
    """

    name = "Q-learning"

    def __init__(self, n, seed, lr=0.002, eps=0.1, eps_decay=10_000):
        super().__init__(n, seed)
        self.lr, self.eps0, self.eps_decay = lr, eps, eps_decay
        self.eps = eps
        self.t = 0
        self.Q = _new_q(n)
        self.avg_num = [[0.0] * n for _ in range(4)]   # 누적한 BET 확률
        self.avg_den = [[0.0] * n for _ in range(4)]   # 방문 횟수

    def _act(self, p, h, c):
        r = self.rnd.random
        if r() < self.eps:                       # 탐험: 무작위 행동
            return 1 if r() < 0.5 else 0
        q = self.Q[h][c]
        if q[0] == q[1]:                         # 동점이면 무작위
            return 1 if r() < 0.5 else 0
        return 1 if q[1] > q[0] else 0           # 활용: Q값이 큰 행동

    def train_hand(self):
        self.t += 1
        self.eps = eps_schedule(self.eps0, self.t, self.eps_decay)
        traj, r = play_hand(self.n, self.rnd, self._act)
        for tr in traj:                          # REINFORCE와 같은 방식의 시간 평균
            for h, c, _ in tr:
                self.avg_num[h][c] += _greedy_prob(self.Q[h][c])
                self.avg_den[h][c] += 1.0
        q_update(self.Q, traj[0], r, self.lr)    # P1은 r, P2는 -r을 보상으로 받는다
        q_update(self.Q, traj[1], -r, self.lr)

    def policy(self):
        return np.array([[_greedy_prob(self.Q[h][c]) for c in range(self.n)]
                         for h in range(4)])

    def average_policy(self):
        return np.array([[self.avg_num[h][c] / self.avg_den[h][c]
                          if self.avg_den[h][c] > 0 else 0.5
                          for c in range(self.n)] for h in range(4)])


class ReinforceSelfPlay(Learner):
    """정보 집합별 로지스틱 정책을 쓰는 REINFORCE (상태별 baseline 포함).

    π(BET | s) = sigmoid(θ[s]),   ∇log π(a | s) = (a - π(BET | s))
    업데이트: θ[s] += lr * (G - b[s]) * (a - π(BET | s))
      G    : 이번 판의 최종 손익 (중간 보상이 없으므로 모든 행동의 반환값이 같다)
      b[s] : 상태별 평균 반환값 (분산을 줄이기 위한 baseline)

    평가하는 정책:
      * ``policy()``         - 현재 정책
      * ``average_policy()`` - 방문할 때마다 그 시점의 정책을 누적한 시간 평균
    """

    name = "REINFORCE"

    def __init__(self, n, seed, lr=0.01, lr_baseline=0.05):
        super().__init__(n, seed)
        self.lr, self.lr_b = lr, lr_baseline
        self.theta = [[0.0] * n for _ in range(4)]     # 로짓 (처음엔 50:50)
        self.base = [[0.0] * n for _ in range(4)]      # 상태별 baseline
        # 시간 평균 정책 (방문 횟수로 가중 ≈ 그 상태에 도달하는 빈도)
        self.avg_num = [[0.0] * n for _ in range(4)]
        self.avg_den = [[0.0] * n for _ in range(4)]

    @staticmethod
    def _sig(x):
        """오버플로 없는 시그모이드."""
        if x >= 0:
            return 1.0 / (1.0 + math.exp(-x))
        e = math.exp(x)
        return e / (1.0 + e)

    def _act(self, p, h, c):
        return 1 if self.rnd.random() < self._sig(self.theta[h][c]) else 0

    def train_hand(self):
        traj, r = play_hand(self.n, self.rnd, self._act)
        for tr, G in ((traj[0], r), (traj[1], -r)):
            for h, c, a in tr:
                pb = self._sig(self.theta[h][c])
                self.avg_num[h][c] += pb                  # 업데이트 전 정책을 평균에 누적
                self.avg_den[h][c] += 1.0
                adv = G - self.base[h][c]                 # 어드밴티지 = 반환값 - baseline
                self.theta[h][c] += self.lr * adv * (a - pb)
                self.base[h][c] += self.lr_b * (G - self.base[h][c])

    def policy(self):
        return np.array([[self._sig(self.theta[h][c]) for c in range(self.n)]
                         for h in range(4)])

    def average_policy(self):
        return np.array([[self.avg_num[h][c] / self.avg_den[h][c]
                          if self.avg_den[h][c] > 0 else 0.5
                          for c in range(self.n)] for h in range(4)])


class NFSP(Learner):
    """Neural Fictitious Self-Play (Heinrich & Silver, 2016)의 표(tabular) 버전.

    플레이어마다 두 부분이 있다.
      * 최선 응답 부분: 자기가 겪은 *모든* 경험으로 Q-learning을 한다.
        상대는 대부분 평균 정책으로 플레이하므로, 결국 "상대의 평균 전략에 대한
        최선 응답"을 배운다 (= fictitious play).
      * 평균 정책 부분: 최선 응답 모드에서 실제로 한 행동의 횟수를 센다.
        원 논문의 지도학습 + reservoir 버퍼를 표에서 정확히 구현한 것이다.
    매 판 시작 때 각 플레이어는 확률 ``eta``(anticipatory 파라미터)로 최선 응답
    모드, 나머지 확률로 평균 정책 모드로 플레이한다. 평가하는 정책은 평균 정책이다.
    """

    name = "NFSP"

    def __init__(self, n, seed, lr=0.002, eps=0.1, eps_decay=10_000, eta=0.1):
        super().__init__(n, seed)
        self.lr, self.eps0, self.eps_decay, self.eta = lr, eps, eps_decay, eta
        self.eps = eps
        self.t = 0
        self.Q = _new_q(n)                                           # 최선 응답용 Q표
        self.cnt = [[[0.0, 0.0] for _ in range(n)] for _ in range(4)]  # 평균 정책용 행동 횟수
        self._br = [False, False]                                    # 이번 판의 모드

    def _act(self, p, h, c):
        r = self.rnd.random
        if self._br[p]:
            # 최선 응답 모드: ε-greedy로 고르고, 고른 행동을 평균 정책에 기록
            if r() < self.eps:
                a = 1 if r() < 0.5 else 0
            else:
                q = self.Q[h][c]
                a = (1 if r() < 0.5 else 0) if q[0] == q[1] else (1 if q[1] > q[0] else 0)
            self.cnt[h][c][a] += 1.0
            return a
        # 평균 정책 모드: 지금까지 센 행동 비율대로 고른다 (기록이 없으면 50:50)
        k = self.cnt[h][c]
        tot = k[0] + k[1]
        pb = k[1] / tot if tot > 0 else 0.5
        return 1 if r() < pb else 0

    def train_hand(self):
        self.t += 1
        self.eps = eps_schedule(self.eps0, self.t, self.eps_decay)
        r = self.rnd.random
        self._br[0] = r() < self.eta      # 두 플레이어가 각자 독립적으로 모드 결정
        self._br[1] = r() < self.eta
        traj, pay = play_hand(self.n, self.rnd, self._act)
        q_update(self.Q, traj[0], pay, self.lr)
        q_update(self.Q, traj[1], -pay, self.lr)

    def policy(self):
        """평균 정책 (행동 횟수의 비율)."""
        out = np.empty((4, self.n))
        for h in range(4):
            for c in range(self.n):
                k = self.cnt[h][c]
                tot = k[0] + k[1]
                out[h, c] = k[1] / tot if tot > 0 else 0.5
        return out


class ExploiterQ(Learner):
    """*고정된* 상대 전략을 상대로 하는 단일 에이전트 Q-learning (실험 E5).

    매 판 학습자의 좌석(P1/P2)을 무작위로 정하고, 상대는 ``opp_policy`` (4, N)의
    자기 행을 따라 플레이한다. 상대가 변하지 않으므로 일반적인 강화학습 문제가 되고,
    greedy 정책은 정확한 최선 응답에 가까워져야 한다.

    탐험률은 기본적으로 고정(``eps_decay=0``)이다. 고정 상대를 상대로는 탐험을 계속해도
    평가하는 greedy 정책에 손해가 없지만, ε을 줄이면 드문 상황에서 좋은 행동을 충분히
    시도하기 전에 차선의 행동에 굳을 수 있다 (E5에서 두 설정을 모두 비교).
    """

    name = "Exploiter-Q"

    def __init__(self, n, seed, opp_policy, lr=0.05, eps=0.1, eps_decay=0):
        super().__init__(n, seed)
        self.opp = [list(map(float, row)) for row in opp_policy]
        self.lr, self.eps0, self.eps_decay, self.eps = lr, eps, eps_decay, eps
        self.t = 0
        self.Q = _new_q(n)
        self.seat = 0

    def _act(self, p, h, c):
        r = self.rnd.random
        if p != self.seat:                       # 상대 차례: 고정 전략대로
            return 1 if r() < self.opp[h][c] else 0
        if r() < self.eps:
            return 1 if r() < 0.5 else 0
        q = self.Q[h][c]
        if q[0] == q[1]:
            return 1 if r() < 0.5 else 0
        return 1 if q[1] > q[0] else 0

    def train_hand(self):
        self.t += 1
        self.eps = eps_schedule(self.eps0, self.t, self.eps_decay)
        self.seat = 0 if self.rnd.random() < 0.5 else 1
        traj, pay = play_hand(self.n, self.rnd, self._act)
        mine = traj[self.seat]
        q_update(self.Q, mine, pay if self.seat == 0 else -pay, self.lr)

    def policy(self):
        return np.array([[_greedy_prob(self.Q[h][c]) for c in range(self.n)]
                         for h in range(4)])


# 명령줄과 실험 스크립트에서 이름으로 고를 수 있는 self-play 학습자
ALGORITHMS = {
    "qlearning": QLearningSelfPlay,
    "reinforce": ReinforceSelfPlay,
    "nfsp": NFSP,
}
