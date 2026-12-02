"""Движок дискретно-событийной симуляции МАС с режимами centralized и contract_net."""

from __future__ import annotations
from dataclasses import dataclass
import heapq
import random
import statistics
from typing import Dict, List, Literal, Tuple

from .agents import AnalystAgent, DiceAgent, DirectorAgent, PlayerAgent
from .bus import MessageBus
from .models import (
    MessageType,
    RollResult,
    Specialization,
    Stat,
    STAT_TO_SPEC,
)

CoordinationMode = Literal["centralized", "contract_net"]


@dataclass
class SimulationConfig:
    mode: CoordinationMode = "centralized"
    num_players: int = 5
    num_acts: int = 3
    checks_per_player_per_act: int = 6
    tokens_per_act: int = 2
    # Гетерогенные скорости обработки агентов дайсов (быстрый, средний, медленный)
    phys_service_times: Tuple[float, ...] = (0.35, 0.70, 1.20)
    intel_service_times: Tuple[float, ...] = (0.40, 0.75, 1.25)
    dispatch_service_time: float = 0.14
    network_latency: float = 0.02
    arrival_interval: float = 0.30  # Средний интервал между проверками игрока внутри Акта
    seed: int = 42
    verbose: bool = False


@dataclass
class SimulationMetrics:
    mode: str
    num_players: int
    total_checks: int
    rerolls_performed: int
    makespan: float
    avg_response_time: float
    p95_response_time: float
    total_messages: int
    coordination_messages: int
    coord_msgs_per_check: float
    coord_overhead_pct: float
    load_std: float
    load_imbalance_ratio: float
    quest_success_rate: float
    quest_verdict: str


class RPGSimulation:
    def __init__(self, config: SimulationConfig) -> None:
        self.cfg = config
        self.rng = random.Random(config.seed)
        self.bus = MessageBus(network_latency=config.network_latency)

        self.director = DirectorAgent(
            tokens_per_act=config.tokens_per_act,
            dispatch_service_time=config.dispatch_service_time,
        )
        self.analyst = AnalystAgent()
        self.players: Dict[str, PlayerAgent] = {
            f"player_{i+1}": PlayerAgent(f"player_{i+1}", self.rng)
            for i in range(config.num_players)
        }
        self.director.register_players(list(self.players.keys()))
        self.analyst.register_players(list(self.players.keys()))

        self.dice_pools: Dict[Specialization, List[DiceAgent]] = {
            Specialization.PHYSICAL: [
                DiceAgent(f"dice_phys_{i+1}", Specialization.PHYSICAL, st)
                for i, st in enumerate(config.phys_service_times)
            ],
            Specialization.INTELLECTUAL: [
                DiceAgent(f"dice_intel_{i+1}", Specialization.INTELLECTUAL, st)
                for i, st in enumerate(config.intel_service_times)
            ],
        }

        self.response_times: List[float] = []
        self.total_checks_executed: int = 0
        self.rerolls_performed: int = 0
        self.stats_list = list(Stat)

    def _log(self, text: str) -> None:
        if self.cfg.verbose:
            print(text)

    def _execute_single_check(
        self,
        player: PlayerAgent,
        stat: Stat,
        request_time: float,
        is_reroll: bool = False,
    ) -> RollResult:
        """
        Выполняет одну проверку в выбранном режиме координации и возвращает RollResult.
        Все шаги протокола логируются в MessageBus.
        """
        lat = self.cfg.network_latency
        spec = STAT_TO_SPEC[stat]
        pool = self.dice_pools[spec]
        check = self.director.create_check(player, stat, now=request_time, is_reroll=is_reroll)
        self.total_checks_executed += 1

        if self.cfg.mode == "centralized":
            # 1. Игрок -> Координатор (ROLL_REQUEST)
            self.bus.send(
                player.agent_id,
                self.director.agent_id,
                MessageType.ROLL_REQUEST,
                {"check_id": check.check_id, "stat": stat.value},
                timestamp=request_time,
                is_overhead=True,
            )
            arr_dir = request_time + lat
            chosen_dice, dispatch_done = self.director.dispatch_centralized(spec, pool, arr_dir)

            # 2. Координатор -> Выбранный агент дайсов (ROLL_ASSIGN)
            self.bus.send(
                self.director.agent_id,
                chosen_dice.agent_id,
                MessageType.ROLL_ASSIGN,
                {"check_id": check.check_id, "player_id": player.agent_id},
                timestamp=dispatch_done,
                is_overhead=True,
            )
            arr_dice = dispatch_done + lat
        else:
            # Contract Net Protocol (децентрализованный тендер среди профильного пула)
            # 1. Игрок -> Все агенты дайсов нужного профиля (ROLL_REQUEST / CFP)
            for dice in pool:
                self.bus.send(
                    player.agent_id,
                    dice.agent_id,
                    MessageType.ROLL_REQUEST,
                    {"check_id": check.check_id, "stat": stat.value},
                    timestamp=request_time,
                    is_overhead=True,
                )
            arr_pool = request_time + lat

            # 2. Каждый агент дайсов -> Игрок (ROLL_OFFER с оценкой ETA)
            offers: List[Tuple[DiceAgent, float]] = []
            for dice in pool:
                eta = dice.make_offer(arr_pool)
                offers.append((dice, eta))
                self.bus.send(
                    dice.agent_id,
                    player.agent_id,
                    MessageType.ROLL_OFFER,
                    {"check_id": check.check_id, "eta": round(eta, 4)},
                    timestamp=arr_pool,
                    is_overhead=True,
                )
            arr_offers = arr_pool + lat

            # 3. Игрок выбирает лучшее предложение и шлёт победителю ROLL_ASSIGN
            chosen_dice = player.select_best_offer(offers)
            self.bus.send(
                player.agent_id,
                chosen_dice.agent_id,
                MessageType.ROLL_ASSIGN,
                {"check_id": check.check_id},
                timestamp=arr_offers,
                is_overhead=True,
            )
            arr_dice = arr_offers + lat

        # Выполнение броска агентом дайсов
        result = chosen_dice.execute_check(check, arr_dice, self.rng)

        # Отправка ROLL_RESULT игроку и Аналитику
        self.bus.send(
            chosen_dice.agent_id,
            player.agent_id,
            MessageType.ROLL_RESULT,
            {
                "roll_id": result.roll_id,
                "check_id": result.check_id,
                "base_roll": result.base_roll,
                "total": result.total_value,
                "outcome": result.outcome.value,
            },
            timestamp=result.completed_at,
            is_overhead=False,
        )
        self.bus.send(
            chosen_dice.agent_id,
            self.analyst.agent_id,
            MessageType.ROLL_RESULT,
            {"roll_id": result.roll_id, "check_id": result.check_id, "outcome": result.outcome.value},
            timestamp=result.completed_at,
            is_overhead=False,
        )

        response_time = (result.completed_at + lat) - request_time
        self.response_times.append(response_time)
        return result

    def run(self) -> SimulationMetrics:
        current_time = 0.0
        event_seq = 0

        for act_id in range(1, self.cfg.num_acts + 1):
            act_mods = self.director.start_act(act_id, self.rng)
            # Широковещательный старт Акта
            for pid in self.players:
                self.bus.send(
                    self.director.agent_id,
                    pid,
                    MessageType.ACT_START,
                    {"act_id": act_id, "act_modifiers": {k.value: v for k, v in act_mods.items()}},
                    timestamp=current_time,
                    is_overhead=False,
                )
            self._log(f"\n=== АКТ {act_id} (режим: {self.cfg.mode}, жетонов: {self.director.tokens_left}) ===")

            # Генерируем события проверок для всех игроков в рамках Акта (дискретно-событийная очередь)
            event_queue: List[Tuple[float, int, str, Stat]] = []
            for pid in self.players:
                t = current_time
                for _ in range(self.cfg.checks_per_player_per_act):
                    t += self.rng.expovariate(1.0 / self.cfg.arrival_interval)
                    stat = self.rng.choice(self.stats_list)
                    event_seq += 1
                    heapq.heappush(event_queue, (t, event_seq, pid, stat))

            act_end_time = current_time

            while event_queue:
                req_time, _, pid, stat = heapq.heappop(event_queue)
                player = self.players[pid]

                result = self._execute_single_check(player, stat, req_time, is_reroll=False)
                t_after = result.completed_at + self.cfg.network_latency

                # Аналитик фиксирует бросок и проверяет Индекс успешности (10 бросков)
                alert_idx = self.analyst.record_roll(result)
                if alert_idx is not None:
                    player.luck_alert_active = True
                    self.bus.send(
                        self.analyst.agent_id,
                        pid,
                        MessageType.LUCK_ALERT,
                        {"success_index": round(alert_idx, 1)},
                        timestamp=t_after,
                        is_overhead=False,
                    )
                    self.bus.send(
                        self.analyst.agent_id,
                        self.director.agent_id,
                        MessageType.LUCK_ALERT,
                        {"player_id": pid, "success_index": round(alert_idx, 1)},
                        timestamp=t_after,
                        is_overhead=False,
                    )

                # Проверка права на переброс
                has_right = player.register_result(result)
                final_result = result

                if has_right and player.decide_reroll(result):
                    # Запрос жетона у Координатора (REROLL_BID)
                    self.bus.send(
                        pid,
                        self.director.agent_id,
                        MessageType.REROLL_BID,
                        {"check_id": result.check_id, "roll_id": result.roll_id},
                        timestamp=t_after,
                        is_overhead=False,
                    )
                    t_bid = t_after + self.cfg.network_latency
                    granted = self.director.handle_reroll_bid(pid)

                    if granted:
                        self.bus.send(
                            self.director.agent_id,
                            pid,
                            MessageType.REROLL_GRANT,
                            {"check_id": result.check_id},
                            timestamp=t_bid,
                            is_overhead=False,
                        )
                        # Аннулирование старого броска (ROLL_VOID)
                        self.bus.send(
                            pid,
                            self.analyst.agent_id,
                            MessageType.ROLL_VOID,
                            {"roll_id": result.roll_id, "check_id": result.check_id},
                            timestamp=t_bid + self.cfg.network_latency,
                            is_overhead=False,
                        )
                        self.analyst.void_roll(result.roll_id, pid)

                        # Повторная проверка
                        reroll_res = self._execute_single_check(
                            player, stat, t_bid + 2 * self.cfg.network_latency, is_reroll=True
                        )
                        self.analyst.record_roll(reroll_res)
                        player.reset_after_reroll()
                        self.rerolls_performed += 1
                        final_result = reroll_res
                        t_after = reroll_res.completed_at + self.cfg.network_latency
                        self._log(
                            f"  [t={t_after:6.2f}] {pid} ПЕРЕБРОС {stat.value}: "
                            f"{result.base_roll}->{reroll_res.base_roll} (итог {reroll_res.total_value}, {reroll_res.outcome.value})"
                        )
                    else:
                        self.bus.send(
                            self.director.agent_id,
                            pid,
                            MessageType.REROLL_DENY,
                            {"check_id": result.check_id, "reason": "no_tokens"},
                            timestamp=t_bid,
                            is_overhead=False,
                        )

                self.director.apply_outcome_effect(final_result)
                player.checks_completed += 1
                act_end_time = max(act_end_time, t_after)

                if self.cfg.verbose and final_result is result:
                    self._log(
                        f"  [t={t_after:6.2f}] {pid} | {stat.value:14s} | {result.dice_agent_id:12s} | "
                        f"d20={result.base_roll:2d}, итог={result.total_value:2d} -> {result.outcome.value}"
                    )

            # Обновляем время начала следующего Акта
            current_time = act_end_time + 0.5

        # Финальный вердикт Аналитика
        summary = self.analyst.evaluate_quest()
        self.bus.send(
            self.analyst.agent_id,
            self.director.agent_id,
            MessageType.QUEST_STATUS,
            summary,
            timestamp=current_time,
            is_overhead=False,
        )

        all_dice = self.dice_pools[Specialization.PHYSICAL] + self.dice_pools[Specialization.INTELLECTUAL]
        loads = [d.processed_rolls for d in all_dice]
        busy_times = [d.total_busy_time for d in all_dice]

        sorted_rt = sorted(self.response_times)
        p95_idx = min(len(sorted_rt) - 1, int(0.95 * len(sorted_rt)))
        avg_busy = statistics.mean(busy_times) if busy_times else 1.0
        imbalance = (max(busy_times) / avg_busy) if avg_busy > 0 else 1.0

        return SimulationMetrics(
            mode=self.cfg.mode,
            num_players=self.cfg.num_players,
            total_checks=self.total_checks_executed,
            rerolls_performed=self.rerolls_performed,
            makespan=round(current_time, 3),
            avg_response_time=round(statistics.mean(self.response_times), 4),
            p95_response_time=round(sorted_rt[p95_idx], 4),
            total_messages=self.bus.total_messages,
            coordination_messages=self.bus.overhead_count,
            coord_msgs_per_check=round(self.bus.overhead_count / max(1, self.total_checks_executed), 2),
            coord_overhead_pct=round(self.bus.overhead_count / max(1, self.bus.total_messages) * 100.0, 2),
            load_std=round(statistics.stdev(loads), 2) if len(loads) > 1 else 0.0,
            load_imbalance_ratio=round(imbalance, 3),
            quest_success_rate=float(summary["success_rate_pct"]),
            quest_verdict=str(summary["verdict"]),
        )
