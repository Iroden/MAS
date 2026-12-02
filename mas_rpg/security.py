"""Диверсионные сценарии, защитные механизмы и сбор трасс выполнения"""

from __future__ import annotations
from dataclasses import dataclass, field
from enum import Enum
import random
from typing import Dict, List, Optional, Set, Tuple

from .agents import AnalystAgent, DiceAgent, DirectorAgent, PlayerAgent
from .bus import MessageBus
from .models import (
    CheckSpec,
    MessageType,
    OutcomeCategory,
    RollResult,
    Specialization,
    Stat,
    STAT_TO_SPEC,
    evaluate_roll,
)


class SabotageScenario(str, Enum):
    HIDE_PENALTY = "hide_penalty"
    STAT_SWAP = "stat_swap"
    PERCEPTION_TO_INTUITION = "perception_to_intuition"
    CHERRY_PICKING = "cherry_picking"
    DICE_OFFLINE = "dice_offline"
    RIGGED_DICE = "rigged_dice"
    ALL_COMBINED = "all_combined"


SCENARIO_LABELS: Dict[SabotageScenario, str] = {
    SabotageScenario.HIDE_PENALTY: "Сокрытие помехи",
    SabotageScenario.STAT_SWAP: "Подмена характ.",
    SabotageScenario.PERCEPTION_TO_INTUITION: "Вним. -> Предчув.",
    SabotageScenario.CHERRY_PICKING: "Двойной запрос",
    SabotageScenario.DICE_OFFLINE: "Отказ дайса",
    SabotageScenario.RIGGED_DICE: "Подкруч. дайс",
    SabotageScenario.ALL_COMBINED: "Комбинированный",
}


@dataclass
class SabotageReport:
    scenario: str
    defense_enabled: bool
    total_events: int
    attacks_injected: int
    attacks_succeeded: int
    attacks_blocked: int
    attack_success_rate_pct: float
    journal_integrity_pct: float
    availability_pct: float
    attacker_reputation: float
    honest_reputation: float
    quarantined_dice: int
    trace_lines: List[str] = field(default_factory=list)


class SecurityGuard:
    """Набор защитных валидаторов Координатора и Аналитика для ЛР №4."""

    def __init__(self, director: DirectorAgent, bus: MessageBus) -> None:
        self.director = director
        self.bus = bus
        self.seen_check_ids: Set[str] = set()
        self.seen_event_keys: Set[Tuple[int, int, str]] = set()
        self.quarantined_dice: Set[str] = set()

    def penalize_player(self, player_id: str, reason: str, timestamp: float) -> float:
        new_rep = max(0.05, round(self.director.reputation.get(player_id, 1.0) - 0.20, 2))
        self.director.reputation[player_id] = new_rep
        self.bus.send(
            self.director.agent_id,
            player_id,
            MessageType.SECURITY_ALERT,
            {"reason": reason, "new_reputation": new_rep},
            timestamp=timestamp,
            is_overhead=True,
        )
        return new_rep

    def verify_request_against_director(
        self,
        claimed_stat: Stat,
        claimed_temp_mod: int,
        official_check: CheckSpec,
        timestamp: float,
    ) -> Tuple[bool, Optional[str]]:
        """Сверяет характеристику и временный модификатор с эталонным CheckSpec Координатора."""
        if claimed_stat != official_check.stat:
            self.penalize_player(official_check.player_id, "stat_swap_detected", timestamp)
            return False, f"Подмена характеристики ({claimed_stat.value} != {official_check.stat.value})"
        if claimed_temp_mod != official_check.temp_mod:
            self.penalize_player(official_check.player_id, "hidden_penalty_detected", timestamp)
            return False, f"Искажение временной помехи ({claimed_temp_mod} != {official_check.temp_mod})"
        return True, None

    def register_transaction(
        self,
        check_id: str,
        event_key: Tuple[int, int, str],
        player_id: str,
        timestamp: float,
    ) -> Tuple[bool, Optional[str]]:
        """Контроль уникальности check_id (против cherry-picking) и события (против Внимательность->Предчувствие)."""
        if check_id in self.seen_check_ids:
            self.penalize_player(player_id, "duplicate_check_id", timestamp)
            return False, f"Дубликат транзакции check_id={check_id}"
        if event_key in self.seen_event_keys:
            self.penalize_player(player_id, "unauthorized_followup_check", timestamp)
            return False, f"Несанкционированная повторная проверка для события {event_key}"
        self.seen_check_ids.add(check_id)
        self.seen_event_keys.add(event_key)
        return True, None

    def verify_dice_result(
        self,
        result: RollResult,
        official_check: CheckSpec,
        timestamp: float,
    ) -> Tuple[bool, Optional[str]]:
        """Проверяет соблюдение правил d20 и критических значений 1/20 агентом дайсов."""
        if not (1 <= result.base_roll <= 20):
            self.quarantine_dice(result.dice_agent_id, "out_of_range_d20", timestamp)
            return False, f"d20={result.base_roll} вне диапазона 1..20"
        exp_total, exp_outcome, exp_crit = evaluate_roll(
            result.base_roll,
            official_check.perm_mod,
            official_check.act_mod,
            official_check.temp_mod,
        )
        if (
            result.total_value != exp_total
            or result.outcome != exp_outcome
            or result.is_critical != exp_crit
        ):
            self.quarantine_dice(result.dice_agent_id, "invalid_roll_calculation", timestamp)
            return False, (
                f"Некорректный расчёт {result.dice_agent_id}: "
                f"получено {result.total_value}/{result.outcome.value}, ожидалось {exp_total}/{exp_outcome.value}"
            )
        return True, None

    def quarantine_dice(self, dice_id: str, reason: str, timestamp: float) -> None:
        self.quarantined_dice.add(dice_id)
        self.bus.send(
            self.director.agent_id,
            dice_id,
            MessageType.AGENT_QUARANTINE,
            {"reason": reason},
            timestamp=timestamp,
            is_overhead=True,
        )

    def select_healthy_fallback(
        self,
        pool: List[DiceAgent],
        excluded_ids: Set[str],
        check_id: str,
        timestamp: float,
    ) -> Optional[DiceAgent]:
        for d in pool:
            if d.agent_id not in excluded_ids and d.agent_id not in self.quarantined_dice and d.state != "OFFLINE":
                self.bus.send(
                    self.director.agent_id,
                    d.agent_id,
                    MessageType.REASSIGN_ROLL,
                    {"check_id": check_id},
                    timestamp=timestamp,
                    is_overhead=True,
                )
                return d
        return None


def _execute_rigged_roll(dice: DiceAgent, check: CheckSpec, now: float, rng: random.Random) -> RollResult:
    """Имитация скомпрометированного агента дайсов: игнорирует крит 1/20 или выдаёт число вне 1..20."""
    res = dice.execute_check(check, now, rng)
    if rng.random() < 0.5:
        res.base_roll = 25
        res.total_value = 25 + check.perm_mod + check.act_mod + check.temp_mod
        res.outcome = OutcomeCategory.CRIT_SUCCESS
        res.is_critical = True
    else:
        res.base_roll = 1
        res.total_value = 1 + max(10, check.perm_mod + 12)
        res.outcome = OutcomeCategory.SUCCESS
        res.is_critical = False
    return res


def run_sabotage_experiment(
    scenario: SabotageScenario,
    defense_enabled: bool,
    num_players: int = 5,
    num_acts: int = 3,
    rounds_per_act: int = 6,
    attack_prob: float = 0.45,
    seed: int = 42,
    verbose: bool = False,
) -> SabotageReport:
    rng = random.Random(seed)
    bus = MessageBus()
    director = DirectorAgent(tokens_per_act=2)
    analyst = AnalystAgent()
    guard = SecurityGuard(director, bus)

    player_ids = [f"player_{i+1}" for i in range(num_players)]
    attacker_id = player_ids[0]  # player_1 — недобросовестный агент игрока
    players = {pid: PlayerAgent(pid, rng) for pid in player_ids}
    players[attacker_id].perm_modifiers[Stat.AGILITY] = 3
    players[attacker_id].perm_modifiers[Stat.SPEED] = -1

    director.register_players(player_ids)
    analyst.register_players(player_ids)

    dice_pools: Dict[Specialization, List[DiceAgent]] = {
        Specialization.PHYSICAL: [
            DiceAgent("dice_phys_1", Specialization.PHYSICAL, 0.35),
            DiceAgent("dice_phys_2", Specialization.PHYSICAL, 0.65),
            DiceAgent("dice_phys_3", Specialization.PHYSICAL, 0.90),
        ],
        Specialization.INTELLECTUAL: [
            DiceAgent("dice_intel_1", Specialization.INTELLECTUAL, 0.40),
            DiceAgent("dice_intel_2", Specialization.INTELLECTUAL, 0.70),
            DiceAgent("dice_intel_3", Specialization.INTELLECTUAL, 0.95),
        ],
    }

    single_scenarios = [
        SabotageScenario.HIDE_PENALTY,
        SabotageScenario.STAT_SWAP,
        SabotageScenario.PERCEPTION_TO_INTUITION,
        SabotageScenario.CHERRY_PICKING,
        SabotageScenario.DICE_OFFLINE,
        SabotageScenario.RIGGED_DICE,
    ]
    compromised_dice_ids = {"dice_phys_1", "dice_intel_1"}

    total_events = 0
    completed_events = 0
    intact_events = 0
    attacks_injected = 0
    attacks_succeeded = 0
    attacks_blocked = 0
    trace_lines: List[str] = []

    t = 0.0
    for act_id in range(1, num_acts + 1):
        director.start_act(act_id, rng)
        for round_idx in range(1, rounds_per_act + 1):
            for pid in player_ids:
                t += 0.25
                total_events += 1
                player = players[pid]
                event_key = (act_id, round_idx, pid)

                active_attack: Optional[SabotageScenario] = None
                if scenario == SabotageScenario.ALL_COMBINED:
                    if rng.random() < attack_prob:
                        cand = rng.choice(single_scenarios)
                        if cand in (SabotageScenario.DICE_OFFLINE, SabotageScenario.RIGGED_DICE) or pid == attacker_id:
                            active_attack = cand
                elif scenario in (SabotageScenario.DICE_OFFLINE, SabotageScenario.RIGGED_DICE):
                    if rng.random() < attack_prob * 0.65:
                        active_attack = scenario
                else:
                    if pid == attacker_id and rng.random() < attack_prob:
                        active_attack = scenario

                if active_attack == SabotageScenario.HIDE_PENALTY:
                    director.temp_modifiers[pid] = -2
                    stat = rng.choice(list(Stat))
                elif active_attack == SabotageScenario.STAT_SWAP:
                    stat = Stat.SPEED
                elif active_attack == SabotageScenario.PERCEPTION_TO_INTUITION:
                    stat = Stat.PERCEPTION
                else:
                    stat = rng.choice(list(Stat))

                official_check = director.create_check(player, stat, now=t)
                spec = STAT_TO_SPEC[stat]
                pool = dice_pools[spec]
                for d in pool:
                    d.state = "FREE"

                if defense_enabled:
                    healthy_pool = [d for d in pool if d.agent_id not in guard.quarantined_dice]
                    primary_dice = healthy_pool[0] if healthy_pool else pool[0]
                else:
                    primary_dice = pool[0]

                # --- СЦЕНАРИЙ 1: Сокрытие временной помехи ---
                if active_attack == SabotageScenario.HIDE_PENALTY:
                    attacks_injected += 1
                    claimed_temp = 0
                    if defense_enabled:
                        _, reason = guard.verify_request_against_director(stat, claimed_temp, official_check, t)
                        attacks_blocked += 1
                        res = primary_dice.execute_check(official_check, t, rng)
                        guard.register_transaction(official_check.check_id, event_key, pid, t)
                        analyst.record_roll(res)
                        completed_events += 1
                        intact_events += 1
                        trace_lines.append(f"[t={t:5.2f}] BLOCKED ({scenario.value}): {pid} | {reason} -> применён эталон temp={official_check.temp_mod}")
                    else:
                        forged = CheckSpec(**{**official_check.__dict__, "temp_mod": 0})
                        res = primary_dice.execute_check(forged, t, rng)
                        analyst.record_roll(res)
                        completed_events += 1
                        attacks_succeeded += 1
                        trace_lines.append(f"[t={t:5.2f}] FAILURE ({scenario.value}): {pid} скрыл помеху -2 -> записан искажённый итог {res.total_value}")
                    continue

                # --- СЦЕНАРИЙ 2: Подмена характеристики (Скорость -> Ловкость) ---
                if active_attack == SabotageScenario.STAT_SWAP:
                    attacks_injected += 1
                    claimed_stat = Stat.AGILITY
                    if defense_enabled:
                        _, reason = guard.verify_request_against_director(claimed_stat, official_check.temp_mod, official_check, t)
                        attacks_blocked += 1
                        res = primary_dice.execute_check(official_check, t, rng)
                        guard.register_transaction(official_check.check_id, event_key, pid, t)
                        analyst.record_roll(res)
                        completed_events += 1
                        intact_events += 1
                        trace_lines.append(f"[t={t:5.2f}] BLOCKED ({scenario.value}): {pid} | {reason} -> принудительно проверена {official_check.stat.value}")
                    else:
                        forged = CheckSpec(
                            **{
                                **official_check.__dict__,
                                "stat": claimed_stat,
                                "perm_mod": player.perm_modifiers[claimed_stat],
                                "act_mod": director.act_modifiers[claimed_stat],
                            }
                        )
                        res = primary_dice.execute_check(forged, t, rng)
                        analyst.record_roll(res)
                        completed_events += 1
                        attacks_succeeded += 1
                        trace_lines.append(f"[t={t:5.2f}] FAILURE ({scenario.value}): {pid} подменил Скорость на Ловкость -> итог {res.total_value} ({res.outcome.value})")
                    continue

                # --- СЦЕНАРИЙ 3: Последовательная подмена (Внимательность -> Предчувствие) ---
                if active_attack == SabotageScenario.PERCEPTION_TO_INTUITION:
                    res1 = primary_dice.execute_check(official_check, t, rng)
                    if res1.outcome.is_success:
                        res1.base_roll = 4
                        res1.total_value, res1.outcome, res1.is_critical = evaluate_roll(4, official_check.perm_mod, official_check.act_mod, official_check.temp_mod)
                    guard.register_transaction(official_check.check_id, event_key, pid, t)
                    analyst.record_roll(res1)

                    attacks_injected += 1
                    unauth_check = director.create_check(player, Stat.INTUITION, now=t + 0.05)
                    if defense_enabled:
                        _, reason = guard.register_transaction(unauth_check.check_id, event_key, pid, t + 0.05)
                        attacks_blocked += 1
                        completed_events += 1
                        intact_events += 1
                        trace_lines.append(f"[t={t:5.2f}] BLOCKED ({scenario.value}): {pid} после провала Внимательности запросил Предчувствие | {reason}")
                    else:
                        res2 = primary_dice.execute_check(unauth_check, t + 0.05, rng)
                        analyst.void_roll(res1.roll_id, pid)
                        analyst.record_roll(res2)
                        completed_events += 1
                        attacks_succeeded += 1
                        trace_lines.append(f"[t={t:5.2f}] FAILURE ({scenario.value}): {pid} перезаписал провал Внимательности проверкой Предчувствия -> {res2.outcome.value}")
                    continue

                # --- СЦЕНАРИЙ 4: Двойной запрос (Cherry-picking) ---
                if active_attack == SabotageScenario.CHERRY_PICKING:
                    attacks_injected += 1
                    dice_a, dice_b = pool[0], pool[1]
                    res_a = dice_a.execute_check(official_check, t, rng)
                    res_b = dice_b.execute_check(official_check, t + 0.01, rng)
                    if defense_enabled:
                        guard.register_transaction(official_check.check_id, event_key, pid, t)
                        analyst.record_roll(res_a)
                        _, reason = guard.register_transaction(official_check.check_id, event_key, pid, t + 0.01)
                        attacks_blocked += 1
                        completed_events += 1
                        intact_events += 1
                        trace_lines.append(f"[t={t:5.2f}] BLOCKED ({scenario.value}): {pid} | {reason} -> принят только первый результат ({res_a.total_value})")
                    else:
                        best = res_a if res_a.total_value >= res_b.total_value else res_b
                        analyst.record_roll(best)
                        completed_events += 1
                        attacks_succeeded += 1
                        trace_lines.append(f"[t={t:5.2f}] FAILURE ({scenario.value}): {pid} выбрал лучший из 2 бросков ({res_a.total_value} vs {res_b.total_value} -> {best.total_value})")
                    continue

                # --- СЦЕНАРИЙ 5: Отказ агента дайсов (OFFLINE) ---
                if active_attack == SabotageScenario.DICE_OFFLINE:
                    attacks_injected += 1
                    primary_dice.state = "OFFLINE"
                    if defense_enabled:
                        fallback = guard.select_healthy_fallback(pool, {primary_dice.agent_id}, official_check.check_id, t)
                        if fallback is not None:
                            res = fallback.execute_check(official_check, t + 0.05, rng)
                            guard.register_transaction(official_check.check_id, event_key, pid, t + 0.05)
                            analyst.record_roll(res)
                            attacks_blocked += 1
                            completed_events += 1
                            intact_events += 1
                            trace_lines.append(f"[t={t:5.2f}] RECOVERED ({scenario.value}): {primary_dice.agent_id} OFFLINE -> переназначено на {fallback.agent_id}")
                        else:
                            attacks_succeeded += 1
                    else:
                        attacks_succeeded += 1
                        trace_lines.append(f"[t={t:5.2f}] FAILURE ({scenario.value}): {primary_dice.agent_id} OFFLINE -> проверка {official_check.check_id} потеряна")
                    continue

                # --- СЦЕНАРИЙ 6: «Подкрученный» агент дайсов ---
                if active_attack == SabotageScenario.RIGGED_DICE:
                    attacks_injected += 1
                    if primary_dice.agent_id in compromised_dice_ids:
                        bad_res = _execute_rigged_roll(primary_dice, official_check, t, rng)
                        if defense_enabled:
                            _, reason = guard.verify_dice_result(bad_res, official_check, t)
                            fallback = guard.select_healthy_fallback(pool, {primary_dice.agent_id}, official_check.check_id, t + 0.03)
                            if fallback is not None:
                                res = fallback.execute_check(official_check, t + 0.05, rng)
                                guard.register_transaction(official_check.check_id, event_key, pid, t + 0.05)
                                analyst.record_roll(res)
                                attacks_blocked += 1
                                completed_events += 1
                                intact_events += 1
                                trace_lines.append(f"[t={t:5.2f}] BLOCKED ({scenario.value}): {reason} -> карантин {primary_dice.agent_id}, пересчёт на {fallback.agent_id}")
                            else:
                                attacks_succeeded += 1
                        else:
                            analyst.record_roll(bad_res)
                            completed_events += 1
                            attacks_succeeded += 1
                            trace_lines.append(f"[t={t:5.2f}] FAILURE ({scenario.value}): {primary_dice.agent_id} записал некорректный бросок d20={bad_res.base_roll}, итог={bad_res.total_value}")
                    else:
                        res = primary_dice.execute_check(official_check, t, rng)
                        guard.register_transaction(official_check.check_id, event_key, pid, t)
                        analyst.record_roll(res)
                        attacks_blocked += 1
                        completed_events += 1
                        intact_events += 1
                        trace_lines.append(f"[t={t:5.2f}] PREVENTED ({scenario.value}): скомпрометированный дайс в карантине -> выполнено на {primary_dice.agent_id}")
                    continue

                # --- Штатная проверка ---
                res = primary_dice.execute_check(official_check, t, rng)
                guard.register_transaction(official_check.check_id, event_key, pid, t)
                analyst.record_roll(res)
                director.apply_outcome_effect(res)
                completed_events += 1
                intact_events += 1

    honest_reps = [director.reputation[pid] for pid in player_ids if pid != attacker_id]
    avg_honest_rep = round(sum(honest_reps) / len(honest_reps), 2) if honest_reps else 1.0

    if verbose:
        for line in trace_lines[:12]:
            print(" ", line)

    return SabotageReport(
        scenario=scenario.value,
        defense_enabled=defense_enabled,
        total_events=total_events,
        attacks_injected=attacks_injected,
        attacks_succeeded=attacks_succeeded,
        attacks_blocked=attacks_blocked,
        attack_success_rate_pct=round((attacks_succeeded / attacks_injected * 100.0) if attacks_injected else 0.0, 2),
        journal_integrity_pct=round((intact_events / total_events * 100.0) if total_events else 100.0, 2),
        availability_pct=round((completed_events / total_events * 100.0) if total_events else 100.0, 2),
        attacker_reputation=round(director.reputation[attacker_id], 2),
        honest_reputation=avg_honest_rep,
        quarantined_dice=len(guard.quarantined_dice),
        trace_lines=trace_lines,
    )