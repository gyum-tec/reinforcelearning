"""N장 쿤 포커: 게임 환경과 정확한 평가 도구.

게임 규칙 (일반화된 쿤 포커)
----------------------------
* 카드 N장, 랭크 0 .. N-1 (높은 랭크가 이김). N = 3이 원래 쿤 포커(J, Q, K).
* 두 플레이어가 각자 앤티 1칩을 내고 비공개 카드 1장씩 받는다.
* 베팅 라운드는 한 번, 베팅 크기는 1칩으로 고정:
    - P1(선)이 체크(p) 또는 벳(b).
    - P1이 체크하면 P2가 체크(바로 쇼다운) 또는 벳. P2가 벳하면 P1이 콜 또는 폴드.
    - P1이 벳하면 P2가 콜(쇼다운) 또는 폴드.

모든 결정이 둘 중 하나라서 행동을 다음처럼 표현한다.
    0 = PASS   (체크 / 폴드)
    1 = BET    (벳 / 콜)

정보 집합 (information set)
---------------------------
플레이어가 아는 정보는 (내 카드, 지금까지의 베팅 순서)뿐이다.
결정이 일어나는 베팅 순서(history)는 4가지다.

    번호  history  행동하는 사람  의미
    0     ""       P1            첫 행동
    1     "p"      P2            P1이 체크한 뒤
    2     "b"      P2            P1이 벳한 뒤
    3     "pb"     P1            P1 체크 → P2 벳 한 뒤

따라서 두 플레이어의 전략 전체(전략 프로파일)는 (4, N) 배열 ``policy``로 나타낸다.
``policy[h, c]`` = history ``h``에서 카드 ``c``를 들고 있을 때 BET(1)을 고를 확률.
0, 3번 행은 P1의 전략, 1, 2번 행은 P2의 전략이다.
"""

from __future__ import annotations

import numpy as np

PASS, BET = 0, 1
HISTORIES = ("", "p", "b", "pb")
H_ROOT, H_P, H_B, H_PB = 0, 1, 2, 3
OWNER = (0, 1, 1, 0)  # 각 history에서 행동하는 플레이어 (0 = P1, 1 = P2)
P1_HISTS = (H_ROOT, H_PB)
P2_HISTS = (H_P, H_B)

# 게임이 끝나는 history와 P1의 손익
#   "pp"  -> 체크-체크, 쇼다운으로 1칩     "bp"  -> P2 폴드, P1이 1칩 획득
#   "bb"  -> 벳-콜, 쇼다운으로 2칩         "pbp" -> P1 폴드, P1이 1칩 손실
#   "pbb" -> 체크-벳-콜, 쇼다운으로 2칩


def next_history(h: int, action: int):
    """history ``h``에서 ``action``을 했을 때 다음 상태를 돌려준다.

    반환값: (다음 history 번호 또는 None, 끝난 경우 종료 history 이름 또는 None)
    """
    if h == H_ROOT:
        return (H_B, None) if action == BET else (H_P, None)
    if h == H_P:
        return (H_PB, None) if action == BET else (None, "pp")
    if h == H_B:
        return (None, "bb") if action == BET else (None, "bp")
    if h == H_PB:
        return (None, "pbb") if action == BET else (None, "pbp")
    raise ValueError(h)


def terminal_payoff_p1(terminal: str, c1: int, c2: int) -> float:
    """종료 history에서 P1의 순손익(칩). P2의 손익은 이 값의 음수다."""
    s = 1.0 if c1 > c2 else -1.0  # 쇼다운에서 P1이 이기면 +1, 지면 -1
    if terminal == "pp":
        return s
    if terminal == "bb" or terminal == "pbb":
        return 2.0 * s
    if terminal == "bp":
        return 1.0
    if terminal == "pbp":
        return -1.0
    raise ValueError(terminal)


class KuhnEnv:
    """한 턴씩 진행하는 기본 게임 환경 (테스트와 외부 사용용).

    * ``reset()``      : 서로 다른 카드 2장을 나눠주고 첫 관측을 돌려준다.
    * ``obs()``        : 지금 행동할 플레이어의 정보 집합 ``(history 번호, 내 카드)``.
    * ``step(action)`` : 게임을 한 단계 진행하고 ``(종료 여부, P1 손익)``을 돌려준다.
                         손익은 게임이 끝날 때까지 0이다.

    학습 루프는 속도 때문에 같은 규칙 함수(``next_history``, ``terminal_payoff_p1``)를
    직접 쓰는 ``kuhn.agents.play_hand``를 사용한다. 두 경로가 같은 게임인지는
    ``tests/``에서 각각 정확한 기대값과 대조해 확인한다.
    """

    def __init__(self, n_cards: int = 3, rng: np.random.Generator | None = None):
        if n_cards < 2:
            raise ValueError("카드는 최소 2장이어야 합니다")
        self.n = n_cards
        self.rng = rng if rng is not None else np.random.default_rng()
        self.cards = (0, 1)
        self.h = H_ROOT

    def reset(self, cards=None):
        if cards is None:
            c = self.rng.choice(self.n, size=2, replace=False)
            cards = (int(c[0]), int(c[1]))
        self.cards = cards
        self.h = H_ROOT
        return self.obs()

    @property
    def player(self) -> int:
        return OWNER[self.h]

    def obs(self):
        return self.h, self.cards[self.player]

    def step(self, action: int):
        nh, term = next_history(self.h, action)
        if term is not None:
            return True, terminal_payoff_p1(term, *self.cards)
        self.h = nh
        return False, 0.0


# ---------------------------------------------------------------------------
# 정확한 평가: 가능한 모든 카드 배분 N*(N-1)가지를 행렬 연산으로 한 번에 계산
# (샘플링이 없으므로 평가 결과에 노이즈가 없다)
# ---------------------------------------------------------------------------

def _sign_matrix(n: int) -> np.ndarray:
    """S[c1, c2] = 쇼다운에서 P1이 이기면 +1, 지면 -1 (같은 카드는 0)."""
    idx = np.arange(n)
    s = np.sign(idx[:, None] - idx[None, :]).astype(float)
    return s


def _valid_mask(n: int) -> np.ndarray:
    """같은 카드를 두 사람이 받는 불가능한 배분(대각선)을 제외하는 마스크."""
    return 1.0 - np.eye(n)


def expected_value(policy: np.ndarray) -> float:
    """두 플레이어가 ``policy``를 따를 때 P1의 판당 기대 손익(칩)."""
    n = policy.shape[1]
    S, M = _sign_matrix(n), _valid_mask(n)
    b0 = policy[H_ROOT][:, None]   # P1 벳 확률 (행 = P1 카드)
    cpb = policy[H_PB][:, None]    # P1이 체크-벳에 콜할 확률
    bp = policy[H_P][None, :]      # P2가 체크 뒤 벳할 확률 (열 = P2 카드)
    cb = policy[H_B][None, :]      # P2가 벳에 콜할 확률
    # P1 벳 → (P2 콜: 쇼다운 2칩 / 폴드: +1)
    # P1 체크 → (P2 체크: 쇼다운 1칩 / P2 벳 → P1 콜: 쇼다운 2칩, 폴드: -1)
    v = b0 * (cb * 2 * S + (1 - cb) * 1.0) + (1 - b0) * (
        (1 - bp) * S + bp * (cpb * 2 * S + (1 - cpb) * -1.0)
    )
    return float((v * M).sum() / (n * (n - 1)))


def best_response_p1(policy: np.ndarray):
    """P2의 전략(``policy``의 1, 2번 행)에 대한 P1의 최선 응답.

    반환값: (P1이 얻는 기대값, 최선 응답의 벳 여부, 최선 응답의 콜 여부)
    """
    n = policy.shape[1]
    S, M = _sign_matrix(n), _valid_mask(n)
    bp = policy[H_P][None, :]
    cb = policy[H_B][None, :]
    # "pb"에서의 결정: P2 카드 c2로 여기까지 올 가중치는 bp[c2]
    # (P1 자신의 체크 확률은 P1이 정하는 것이므로 가중치에 넣지 않는다)
    call_v = (bp * 2 * S * M).sum(1)
    fold_v = (bp * -1.0 * M).sum(1)
    call_pb = (call_v > fold_v).astype(float)
    pb_v = np.maximum(call_v, fold_v)
    # 첫 행동: 벳했을 때 vs 체크했을 때 (체크 뒤에는 위에서 고른 최선의 콜/폴드)
    bet_v = ((cb * 2 * S + (1 - cb) * 1.0) * M).sum(1)
    pass_v = ((1 - bp) * S * M).sum(1) + pb_v
    bet0 = (bet_v > pass_v).astype(float)
    value = np.maximum(bet_v, pass_v).sum() / (n * (n - 1))
    return float(value), bet0, call_pb


def best_response_p2(policy: np.ndarray):
    """P1의 전략(``policy``의 0, 3번 행)에 대한 P2의 최선 응답.

    반환값: (P2가 얻는 기대값, 체크 뒤 벳 여부, 벳에 콜 여부)
    """
    n = policy.shape[1]
    S, M = _sign_matrix(n), _valid_mask(n)
    b0 = policy[H_ROOT][:, None]
    cpb = policy[H_PB][:, None]
    # "p"에서의 결정: P1 카드 c1로 여기까지 올 가중치는 (1 - b0[c1]), P2 손익 = -P1 손익
    w = (1 - b0) * M
    bet_v = (w * -(cpb * 2 * S + (1 - cpb) * -1.0)).sum(0)
    chk_v = (w * -S).sum(0)
    # "b"에서의 결정: 가중치는 b0[c1]
    w = b0 * M
    call_v = (w * -2 * S).sum(0)
    fold_v = (w * -1.0).sum(0)
    bet_p = (bet_v > chk_v).astype(float)
    call_b = (call_v > fold_v).astype(float)
    value = (np.maximum(bet_v, chk_v) + np.maximum(call_v, fold_v)).sum() / (n * (n - 1))
    return float(value), bet_p, call_b


def exploitability(policy: np.ndarray) -> float:
    """전략을 완벽히 파악한 최선 응답자가 얻는 평균 이득 (칩/판).

    exploitability = (BR1(σ2) + BR2(σ1)) / 2   (NashConv / 2)
    내시 균형에서 정확히 0이고, 클수록 상대에게 더 많이 털릴 수 있는 전략이다.
    """
    v1, _, _ = best_response_p1(policy)
    v2, _, _ = best_response_p2(policy)
    return 0.5 * (v1 + v2)


def value_vs(me: np.ndarray, opp: np.ndarray) -> float:
    """전략 ``me``가 전략 ``opp``를 상대로 얻는 판당 기대 손익 (칩).

    두 좌석(P1, P2)을 반씩 번갈아 앉는다고 보고 평균한다. 같은 전략끼리면 0이고,
    value_vs(a, b) = -value_vs(b, a)가 성립한다.
    """
    as_p1 = opp.copy()
    as_p1[[H_ROOT, H_PB]] = me[[H_ROOT, H_PB]]   # 내가 P1, 상대가 P2
    as_p2 = opp.copy()
    as_p2[[H_P, H_B]] = me[[H_P, H_B]]           # 상대가 P1, 내가 P2
    return 0.5 * (expected_value(as_p1) - expected_value(as_p2))


def uniform_policy(n: int) -> np.ndarray:
    """모든 상황에서 50% 확률로 벳/콜하는 무작위 전략."""
    return np.full((4, n), 0.5)


def analytic_equilibrium(alpha: float = 0.0) -> np.ndarray:
    """쿤(1950)이 구한 3장 쿤 포커의 내시 균형족.

    alpha (0 ≤ α ≤ 1/3)는 P1이 J로 블러프하는 확률이다. P1의 균형은 α에 따라
    무한히 많지만, P2의 균형은 하나뿐이다.
    """
    if not 0.0 <= alpha <= 1.0 / 3.0 + 1e-12:
        raise ValueError("alpha는 [0, 1/3] 범위여야 합니다")
    J, Q, K = 0, 1, 2
    pol = np.zeros((4, 3))
    pol[H_ROOT, J] = alpha            # J로 블러프
    pol[H_ROOT, Q] = 0.0              # Q는 항상 체크
    pol[H_ROOT, K] = 3 * alpha        # K로 벳 (나머지는 슬로우플레이)
    pol[H_PB, J] = 0.0                # J는 상대 벳에 폴드
    pol[H_PB, Q] = alpha + 1.0 / 3.0  # Q는 일부만 콜
    pol[H_PB, K] = 1.0                # K는 항상 콜
    pol[H_P, J] = 1.0 / 3.0           # P2: J로 1/3 블러프
    pol[H_P, Q] = 0.0
    pol[H_P, K] = 1.0
    pol[H_B, J] = 0.0
    pol[H_B, Q] = 1.0 / 3.0           # P2: Q로 1/3 콜
    pol[H_B, K] = 1.0
    return pol
