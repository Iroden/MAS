"""Протокол переговоров, арбитража, санкций и расчёта справедливости"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List

from .bus import MessageBus
from .models import MessageType


@dataclass
class RerollBid:
    player_id: str
    check_id: str
    roll_id: str
    is_critical: bool
    success_index: float
    bad_streak: int
    reputation: float
    tokens_used: int
    is_greedy: bool
    is_justified: bool  # Обоснованность заявки (критичная проверка или серия неудач)
    arrival_order: int


@dataclass
class ResolutionOutcome:
    winners: List[RerollBid]
    losers: List[RerollBid]
    conceded_players: List[str]
    sanctioned_players: List[str]
    resolved_without_arbitration: bool


def jains_fairness_index(values: List[float]) -> float:
    """Индекс справедливости Джейна: (sum(x)^2) / (n * sum(x^2)), от 0 до 1."""
    if not values:
        return 1.0
    total = sum(values)
    sq_total = sum(v * v for v in values)
    if sq_total == 0:
        return 1.0
    return (total * total) / (len(values) * sq_total)


def resolve_fcfs(
    bids: List[RerollBid],
    tokens_available: int,
    bus: MessageBus,
    director_id: str,
    timestamp: float,
) -> ResolutionOutcome:
    """
    Режим «До» (naive_fcfs): выдача жетонов строго в порядке поступления заявок,
    без переговоров, без учёта критичности, Индекса успешности и репутации.
    """
    ordered = sorted(bids, key=lambda b: b.arrival_order)
    winners = ordered[:tokens_available]
    losers = ordered[tokens_available:]

    for b in winners:
        bus.send(
            director_id,
            b.player_id,
            MessageType.REROLL_GRANT,
            {"check_id": b.check_id, "mode": "fcfs"},
            timestamp=timestamp,
        )
    for b in losers:
        bus.send(
            director_id,
            b.player_id,
            MessageType.REROLL_DENY,
            {"check_id": b.check_id, "reason": "no_tokens_fcfs"},
            timestamp=timestamp,
        )

    return ResolutionOutcome(
        winners=winners,
        losers=losers,
        conceded_players=[],
        sanctioned_players=[],
        resolved_without_arbitration=False,
    )


def compute_priority(
    bid: RerollBid,
    w_crit: float = 0.45,
    w_luck: float = 0.30,
    w_rep: float = 0.20,
    w_used: float = 0.15,
) -> float:
    """Формула приоритета заявки при арбитраже Координатора."""
    crit_score = 1.0 if bid.is_critical else 0.0
    luck_need = max(0.0, min(1.0, 1.0 - bid.success_index / 100.0))
    rep_score = max(0.0, min(1.5, bid.reputation))
    return (
        w_crit * crit_score
        + w_luck * luck_need
        + w_rep * rep_score
        - w_used * bid.tokens_used
    )


def resolve_negotiation_and_arbitration(
    bids: List[RerollBid],
    tokens_available: int,
    reputation_map: Dict[str, float],
    bus: MessageBus,
    director_id: str,
    timestamp: float,
) -> ResolutionOutcome:
    """
    Режим «После» (negotiation_arbitration):
    1. Горизонтальные переговоры между игроками (NEGOTIATE_TOKEN / CONCEDE).
       Кооперативные агенты уступают более нуждающимся и получают бонус к репутации.
    2. Репутационные санкции за необоснованные «жадные» заявки при конфликте.
    3. Арбитраж Координатора по формуле приоритета P_i.
    """
    if len(bids) <= tokens_available:
        for b in bids:
            bus.send(
                director_id,
                b.player_id,
                MessageType.REROLL_GRANT,
                {"check_id": b.check_id, "mode": "no_conflict"},
                timestamp=timestamp,
            )
        return ResolutionOutcome(
            winners=list(bids),
            losers=[],
            conceded_players=[],
            sanctioned_players=[],
            resolved_without_arbitration=True,
        )

    # Этап 1: Горизонтальные переговоры (обмен контекстом между претендентами)
    for b1 in bids:
        for b2 in bids:
            if b1.player_id != b2.player_id:
                bus.send(
                    b1.player_id,
                    b2.player_id,
                    MessageType.NEGOTIATE_TOKEN,
                    {
                        "is_critical": b1.is_critical,
                        "success_index": round(b1.success_index, 1),
                        "tokens_used": b1.tokens_used,
                    },
                    timestamp=timestamp,
                    is_overhead=True,
                )

    active_bids = list(bids)
    conceded_players: List[str] = []
    sanctioned_players: List[str] = []

    has_critical_competitor = any(b.is_critical for b in active_bids)
    min_luck_in_round = min(b.success_index for b in active_bids)

    remaining: List[RerollBid] = []
    for b in active_bids:
        if len(remaining) + (len(active_bids) - len(conceded_players) - len(remaining)) <= tokens_available:
            remaining.append(b)
            continue

        should_concede = (
            not b.is_greedy
            and (
                (not b.is_critical and has_critical_competitor)
                or (b.success_index > min_luck_in_round + 20.0)
            )
        )
        if should_concede and (len(active_bids) - len(conceded_players) > tokens_available):
            conceded_players.append(b.player_id)
            reputation_map[b.player_id] = min(1.5, round(reputation_map.get(b.player_id, 1.0) + 0.10, 2))
            bus.send(
                b.player_id,
                director_id,
                MessageType.CONCEDE,
                {"check_id": b.check_id, "new_reputation": reputation_map[b.player_id]},
                timestamp=timestamp + 0.02,
                is_overhead=True,
            )
        else:
            remaining.append(b)

    resolved_without_arb = len(remaining) <= tokens_available

    # Этап 2: Санкции за необоснованные «жадные» заявки в условиях дефицита
    for b in remaining:
        if b.is_greedy and not b.is_justified:
            sanctioned_players.append(b.player_id)
            reputation_map[b.player_id] = max(0.1, round(reputation_map.get(b.player_id, 1.0) - 0.20, 2))
            b.reputation = reputation_map[b.player_id]
            bus.send(
                director_id,
                b.player_id,
                MessageType.SANCTION,
                {"reason": "unjustified_greedy_bid", "new_reputation": reputation_map[b.player_id]},
                timestamp=timestamp + 0.03,
                is_overhead=True,
            )

    # Этап 3: Арбитраж Координатора по приоритету P_i
    ranked = sorted(remaining, key=compute_priority, reverse=True)
    winners = ranked[:tokens_available]
    losers = ranked[tokens_available:]

    for b in winners:
        bus.send(
            director_id,
            b.player_id,
            MessageType.REROLL_GRANT,
            {"check_id": b.check_id, "priority": round(compute_priority(b), 3)},
            timestamp=timestamp + 0.04,
        )
    for b in losers:
        bus.send(
            director_id,
            b.player_id,
            MessageType.REROLL_DENY,
            {"check_id": b.check_id, "reason": "lower_priority"},
            timestamp=timestamp + 0.04,
        )

    return ResolutionOutcome(
        winners=winners,
        losers=losers,
        conceded_players=conceded_players,
        sanctioned_players=sanctioned_players,
        resolved_without_arbitration=resolved_without_arb,
    )