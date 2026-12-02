"""Модели данных, правила предметной области (d20, модификаторы, исходы) и сообщения."""

from __future__ import annotations
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, Optional


class Stat(str, Enum):
    STRENGTH = "Сила"
    AGILITY = "Ловкость"
    SPEED = "Скорость"
    INTUITION = "Предчувствие"
    PERCEPTION = "Внимательность"


class Specialization(str, Enum):
    PHYSICAL = "physical"
    INTELLECTUAL = "intellectual"


STAT_TO_SPEC: Dict[Stat, Specialization] = {
    Stat.STRENGTH: Specialization.PHYSICAL,
    Stat.AGILITY: Specialization.PHYSICAL,
    Stat.SPEED: Specialization.PHYSICAL,
    Stat.INTUITION: Specialization.INTELLECTUAL,
    Stat.PERCEPTION: Specialization.INTELLECTUAL,
}


class OutcomeCategory(str, Enum):
    CRIT_FAIL = "Критический провал"
    FAIL_BAD = "Провал с плохими последствиями"
    FAIL_NEUTRAL = "Провал без последствий"
    SUCCESS = "Успех"
    SUCCESS_BONUS = "Успех с дополнительным эффектом"
    CRIT_SUCCESS = "Критический успех"

    @property
    def is_success(self) -> bool:
        return self in (
            OutcomeCategory.SUCCESS,
            OutcomeCategory.SUCCESS_BONUS,
            OutcomeCategory.CRIT_SUCCESS,
        )


class MessageType(str, Enum):
    ACT_START = "ACT_START"
    ROLL_REQUEST = "ROLL_REQUEST"
    ROLL_OFFER = "ROLL_OFFER"
    ROLL_ASSIGN = "ROLL_ASSIGN"
    ROLL_RESULT = "ROLL_RESULT"
    LUCK_ALERT = "LUCK_ALERT"
    REROLL_BID = "REROLL_BID"
    REROLL_GRANT = "REROLL_GRANT"
    REROLL_DENY = "REROLL_DENY"
    ROLL_VOID = "ROLL_VOID"
    NEGOTIATE_TOKEN = "NEGOTIATE_TOKEN"
    CONCEDE = "CONCEDE"
    SANCTION = "SANCTION"
    SECURITY_ALERT = "SECURITY_ALERT"
    REASSIGN_ROLL = "REASSIGN_ROLL"
    AGENT_QUARANTINE = "AGENT_QUARANTINE"
    QUEST_STATUS = "QUEST_STATUS"


COORDINATION_MSG_TYPES = {
    MessageType.ROLL_REQUEST,
    MessageType.ROLL_OFFER,
    MessageType.ROLL_ASSIGN,
}


@dataclass
class Message:
    msg_id: str
    sender_id: str
    receiver_id: str
    msg_type: MessageType
    payload: Dict[str, Any]
    timestamp: float
    is_overhead: bool = False  # Служебное сообщение координации


@dataclass
class CheckSpec:
    check_id: str
    act_id: int
    player_id: str
    stat: Stat
    perm_mod: int
    act_mod: int
    temp_mod: int
    created_at: float
    is_reroll: bool = False


@dataclass
class RollResult:
    roll_id: str
    check_id: str
    act_id: int
    player_id: str
    dice_agent_id: str
    stat: Stat
    base_roll: int
    perm_mod: int
    act_mod: int
    temp_mod: int
    total_value: int
    outcome: OutcomeCategory
    is_critical: bool
    completed_at: float
    voided: bool = False


def evaluate_roll(base_roll: int, perm_mod: int, act_mod: int, temp_mod: int) -> tuple[int, OutcomeCategory, bool]:
    """
    Вычисляет итоговое значение и категорию исхода по правилам из ЛР №1:
    - 1 и 20 на базовом d20 — критический провал/успех (модификаторы не учитываются).
    - Иначе категория определяется по итоговому значению:
      <= 4: Провал с плохими последствиями
      5..9: Провал без последствий
      10..15: Успех
      >= 16: Успех с дополнительным эффектом
    """
    if base_roll == 1:
        return 1, OutcomeCategory.CRIT_FAIL, True
    if base_roll == 20:
        return 20, OutcomeCategory.CRIT_SUCCESS, True

    total = base_roll + perm_mod + act_mod + temp_mod
    if total <= 4:
        return total, OutcomeCategory.FAIL_BAD, False
    if total <= 9:
        return total, OutcomeCategory.FAIL_NEUTRAL, False
    if total <= 15:
        return total, OutcomeCategory.SUCCESS, False
    return total, OutcomeCategory.SUCCESS_BONUS, False
