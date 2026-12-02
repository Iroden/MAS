"""Реализация 4 ролей агентов: Координатор, Агент игрока, Агент дайсов, Аналитик квеста."""

from __future__ import annotations
from collections import deque
import random
from typing import Deque, Dict, List, Optional, Tuple
from .models import (
    CheckSpec,
    OutcomeCategory,
    RollResult,
    Specialization,
    Stat,
    STAT_TO_SPEC,
    evaluate_roll,
)


class DirectorAgent:
    """Координатор квеста: Акты, модификаторы, пул жетонов, репутация и центральный диспетчер."""

    def __init__(
        self,
        agent_id: str = "director",
        tokens_per_act: int = 2,
        dispatch_service_time: float = 0.12,
    ) -> None:
        self.agent_id = agent_id
        self.state = "INIT"
        self.current_act: int = 0
        self.tokens_per_act = tokens_per_act
        self.tokens_left: int = tokens_per_act
        self.dispatch_service_time = dispatch_service_time
        self.dispatcher_free_at: float = 0.0

        self.act_modifiers: Dict[Stat, int] = {s: 0 for s in Stat}
        self.temp_modifiers: Dict[str, int] = {}  # player_id -> temp_mod на следующую проверку
        self.reputation: Dict[str, float] = {}    # player_id -> репутация (базово 1.0)

        self._check_seq = 0
        self._rr_cursor: Dict[Specialization, int] = {
            Specialization.PHYSICAL: 0,
            Specialization.INTELLECTUAL: 0,
        }
        self.dispatched_count = 0

    def register_players(self, player_ids: List[str]) -> None:
        for pid in player_ids:
            self.temp_modifiers[pid] = 0
            self.reputation[pid] = 1.0

    def start_act(self, act_id: int, rng: random.Random) -> Dict[Stat, int]:
        self.current_act = act_id
        self.state = "STAGE_ACTIVE"
        self.tokens_left = self.tokens_per_act
        # Актовые модификаторы от -2 до +2
        self.act_modifiers = {s: rng.randint(-2, 2) for s in Stat}
        return dict(self.act_modifiers)

    def create_check(
        self,
        player: "PlayerAgent",
        stat: Stat,
        now: float,
        is_reroll: bool = False,
    ) -> CheckSpec:
        self._check_seq += 1
        temp_mod = self.temp_modifiers.get(player.agent_id, 0)
        # Временный модификатор расходуется на проверку (при перебросе сохраняется тот же)
        if not is_reroll:
            self.temp_modifiers[player.agent_id] = 0
        return CheckSpec(
            check_id=f"chk_{self.current_act}_{self._check_seq:05d}",
            act_id=self.current_act,
            player_id=player.agent_id,
            stat=stat,
            perm_mod=player.perm_modifiers[stat],
            act_mod=self.act_modifiers[stat],
            temp_mod=temp_mod,
            created_at=now,
            is_reroll=is_reroll,
        )

    def apply_outcome_effect(self, result: RollResult) -> None:
        """Провал 2-4 даёт временную помеху (-2), успех 16-19 даёт временный бонус (+2)."""
        if result.outcome == OutcomeCategory.FAIL_BAD:
            self.temp_modifiers[result.player_id] = -2
        elif result.outcome == OutcomeCategory.SUCCESS_BONUS:
            self.temp_modifiers[result.player_id] = +2

    def handle_reroll_bid(self, player_id: str) -> bool:
        if self.tokens_left > 0:
            self.tokens_left -= 1
            return True
        return False

    def dispatch_centralized(
        self,
        spec: Specialization,
        candidates: List["DiceAgent"],
        arrival_time: float,
    ) -> Tuple["DiceAgent", float]:
        """
        Централизованная диспетчеризация:
        Координатор обрабатывает заявку в своей очереди (узкое место при высокой нагрузке)
        и назначает её агенту дайсов с минимальной текущей очередью (без учёта его внутренней скорости).
        """
        start_dispatch = max(arrival_time, self.dispatcher_free_at)
        finish_dispatch = start_dispatch + self.dispatch_service_time
        self.dispatcher_free_at = finish_dispatch
        self.dispatched_count += 1

        # Выбор агента с наименьшим числом задач в очереди (при равенстве — Round-Robin)
        cursor = self._rr_cursor[spec]
        ordered = candidates[cursor:] + candidates[:cursor]
        chosen = min(ordered, key=lambda d: d.current_queue_len(finish_dispatch))
        self._rr_cursor[spec] = (candidates.index(chosen) + 1) % len(candidates)
        return chosen, finish_dispatch


class DiceAgent:
    """Агент дайсов (физический или интеллектуальный) с собственной скоростью обработки и очередью."""

    def __init__(
        self,
        agent_id: str,
        specialization: Specialization,
        service_time: float,
    ) -> None:
        self.agent_id = agent_id
        self.specialization = specialization
        self.service_time = service_time
        self.state = "FREE"
        self.busy_until: float = 0.0
        self.scheduled_finishes: List[float] = []
        self.processed_rolls: int = 0
        self.total_busy_time: float = 0.0
        self._roll_seq = 0

    def current_queue_len(self, now: float) -> int:
        self.scheduled_finishes = [t for t in self.scheduled_finishes if t > now]
        return len(self.scheduled_finishes)

    def make_offer(self, now: float) -> float:
        """Для Contract Net: агент оценивает точное время завершения новой проверки (ETA)."""
        start_at = max(now, self.busy_until)
        return start_at + self.service_time

    def execute_check(self, check: CheckSpec, arrival_time: float, rng: random.Random) -> RollResult:
        start_at = max(arrival_time, self.busy_until)
        finish_at = start_at + self.service_time
        self.busy_until = finish_at
        self.scheduled_finishes.append(finish_at)
        self.processed_rolls += 1
        self.total_busy_time += self.service_time
        self._roll_seq += 1

        base_roll = rng.randint(1, 20)
        total, outcome, is_crit = evaluate_roll(
            base_roll, check.perm_mod, check.act_mod, check.temp_mod
        )
        return RollResult(
            roll_id=f"{self.agent_id}_r{self._roll_seq:05d}",
            check_id=check.check_id,
            act_id=check.act_id,
            player_id=check.player_id,
            dice_agent_id=self.agent_id,
            stat=check.stat,
            base_roll=base_roll,
            perm_mod=check.perm_mod,
            act_mod=check.act_mod,
            temp_mod=check.temp_mod,
            total_value=total,
            outcome=outcome,
            is_critical=is_crit,
            completed_at=finish_at,
        )


class PlayerAgent:
    """Агент игрока: хранит постоянные модификаторы, серию неудач и выбирает исполнителя в CNP."""

    def __init__(self, agent_id: str, rng: random.Random) -> None:
        self.agent_id = agent_id
        self.state = "IDLE"
        self.perm_modifiers: Dict[Stat, int] = {s: rng.randint(-1, 3) for s in Stat}
        self.bad_streak: int = 0
        self.luck_alert_active: bool = False
        self.rerolls_used: int = 0
        self.checks_completed: int = 0

    def register_result(self, result: RollResult) -> bool:
        """
        Обновляет счётчик серии плохих базовых бросков (< 5).
        Возвращает True, если возникло право на переброс (4 раза подряд < 5 или активный LUCK_ALERT при провале).
        """
        if result.base_roll < 5:
            self.bad_streak += 1
        else:
            self.bad_streak = 0

        if self.bad_streak >= 4:
            return True
        if self.luck_alert_active and not result.outcome.is_success:
            return True
        return False

    def reset_after_reroll(self) -> None:
        self.bad_streak = 0
        self.luck_alert_active = False
        self.rerolls_used += 1

    def decide_reroll(self, result: RollResult) -> bool:
        """Игрок использует право на переброс, если исход оказался провальным."""
        return not result.outcome.is_success

    def select_best_offer(self, offers: List[Tuple[DiceAgent, float]]) -> DiceAgent:
        """В Contract Net игрок выбирает агента дайсов с минимальным прогнозируемым временем завершения."""
        best_agent, _ = min(offers, key=lambda item: item[1])
        return best_agent


class AnalystAgent:
    """Аналитик квеста: журнал подтверждённых бросков, Индекс успешности (окно 10) и вердикт."""

    def __init__(
        self,
        agent_id: str = "analyst",
        window_size: int = 10,
        luck_threshold: float = 30.0,
        min_rolls_for_alert: int = 5,
    ) -> None:
        self.agent_id = agent_id
        self.state = "COLLECTING"
        self.window_size = window_size
        self.luck_threshold = luck_threshold
        self.min_rolls_for_alert = min_rolls_for_alert

        self.journal: List[RollResult] = []
        self.player_windows: Dict[str, Deque[RollResult]] = {}
        self.alert_triggered: Dict[str, bool] = {}  # Чтобы LUCK_ALERT срабатывал только при пересечении порога сверху вниз

    def register_players(self, player_ids: List[str]) -> None:
        for pid in player_ids:
            self.player_windows[pid] = deque(maxlen=self.window_size)
            self.alert_triggered[pid] = False

    def record_roll(self, result: RollResult) -> Optional[float]:
        """
        Записывает результат в журнал и возвращает значение I_усп, если сработал LUCK_ALERT
        (первое пересечение порога 30% сверху вниз), иначе None.
        """
        self.journal.append(result)
        win = self.player_windows[result.player_id]
        win.append(result)

        idx = self.get_success_index(result.player_id)
        if len(win) >= self.min_rolls_for_alert:
            if idx < self.luck_threshold and not self.alert_triggered[result.player_id]:
                self.alert_triggered[result.player_id] = True
                return idx
            if idx >= self.luck_threshold:
                self.alert_triggered[result.player_id] = False
        return None

    def void_roll(self, roll_id: str, player_id: str) -> bool:
        """Аннулирует бросок по roll_id (ROLL_VOID) при перебросе."""
        for r in reversed(self.journal):
            if r.roll_id == roll_id and not r.voided:
                r.voided = True
                break
        win = self.player_windows[player_id]
        for r in list(win):
            if r.roll_id == roll_id:
                win.remove(r)
                return True
        return False

    def get_success_index(self, player_id: str) -> float:
        win = self.player_windows[player_id]
        if not win:
            return 100.0
        successes = sum(1 for r in win if r.outcome.is_success)
        return (successes / len(win)) * 100.0

    def evaluate_quest(self) -> Dict[str, float | str | int]:
        confirmed = [r for r in self.journal if not r.voided]
        total = len(confirmed)
        successes = sum(1 for r in confirmed if r.outcome.is_success)
        rate = (successes / total * 100.0) if total else 0.0
        verdict = "КВЕСТ ПРОЙДЕН" if rate >= 50.0 else "КВЕСТ ПРОВАЛЕН"
        return {
            "confirmed_rolls": total,
            "successes": successes,
            "success_rate_pct": round(rate, 2),
            "verdict": verdict,
        }
