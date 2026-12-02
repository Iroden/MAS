"""Экспериментальное сравнение поведения МАС до и после введения переговоров и арбитража (ЛР №3)"""

from __future__ import annotations
import csv
from dataclasses import dataclass
import os
import random
import statistics
from typing import Dict, List, Literal

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from mas_rpg.agents import AnalystAgent, DiceAgent, DirectorAgent, PlayerAgent
from mas_rpg.bus import MessageBus
from mas_rpg.models import MessageType, Specialization, Stat, STAT_TO_SPEC
from mas_rpg.negotiation import (
    RerollBid,
    jains_fairness_index,
    resolve_fcfs,
    resolve_negotiation_and_arbitration,
)

ConflictMode = Literal["naive_fcfs", "negotiation_arbitration"]


@dataclass
class Lab3Metrics:
    mode: str
    tokens_per_act: int
    total_conflicts: int
    critical_checks_failed: int
    critical_saved_pct: float
    jains_fairness: float
    lowest_luck_share_pct: float
    resolved_by_concede_pct: float
    budget_respected: bool
    avg_rep_coop: float
    avg_rep_greedy: float
    quest_success_rate: float


def run_conflict_session(
    mode: ConflictMode,
    tokens_per_act: int = 2,
    num_players: int = 6,
    num_greedy: int = 2,
    num_acts: int = 4,
    rounds_per_act: int = 6,
    seed: int = 42,
    verbose: bool = False,
) -> Lab3Metrics:
    rng = random.Random(seed)
    bus = MessageBus()
    director = DirectorAgent(tokens_per_act=tokens_per_act)
    analyst = AnalystAgent(min_rolls_for_alert=3)

    player_ids = [f"player_{i+1}" for i in range(num_players)]
    greedy_ids = set(player_ids[:num_greedy])  # Первые num_greedy игроков — «жадные»
    players = {pid: PlayerAgent(pid, rng) for pid in player_ids}
    director.register_players(player_ids)
    analyst.register_players(player_ids)

    dice_pools = {
        Specialization.PHYSICAL: [DiceAgent("dice_phys_1", Specialization.PHYSICAL, 0.4)],
        Specialization.INTELLECTUAL: [DiceAgent("dice_intel_1", Specialization.INTELLECTUAL, 0.4)],
    }

    stats_list = list(Stat)
    tokens_received: Dict[str, int] = {pid: 0 for pid in player_ids}
    tokens_needed: Dict[str, int] = {pid: 0 for pid in player_ids}

    total_conflicts = 0
    resolved_by_concede = 0
    critical_failed = 0
    critical_saved = 0
    lowest_luck_wins = 0
    budget_respected = True
    current_time = 0.0

    for act_id in range(1, num_acts + 1):
        director.start_act(act_id, rng)
        tokens_spent_in_act = 0

        for r_idx in range(1, rounds_per_act + 1):
            current_time += 1.0
            critical_players = set(rng.sample(player_ids, k=min(2, num_players)))
            round_results = {}
            bids: List[RerollBid] = []

            order = list(player_ids)
            rng.shuffle(order)

            for pos, pid in enumerate(order):
                player = players[pid]
                stat = rng.choice(stats_list)
                spec = STAT_TO_SPEC[stat]
                dice = dice_pools[spec][0]

                check = director.create_check(player, stat, now=current_time)
                res = dice.execute_check(check, current_time, rng)
                alert = analyst.record_roll(res)
                if alert is not None:
                    player.luck_alert_active = True

                has_right = player.register_result(res)
                is_crit = pid in critical_players
                round_results[pid] = (res, stat, is_crit)

                if is_crit and not res.outcome.is_success:
                    critical_failed += 1

                is_greedy = pid in greedy_ids
                is_justified = (not res.outcome.is_success) and (is_crit or has_right)
                wants_reroll = is_justified or (is_greedy and not res.outcome.is_success)

                if wants_reroll:
                    if is_justified:
                        tokens_needed[pid] += 1
                    bids.append(
                        RerollBid(
                            player_id=pid,
                            check_id=res.check_id,
                            roll_id=res.roll_id,
                            is_critical=is_crit,
                            success_index=analyst.get_success_index(pid),
                            bad_streak=player.bad_streak,
                            reputation=director.reputation[pid],
                            tokens_used=tokens_received[pid],
                            is_greedy=is_greedy,
                            is_justified=is_justified,
                            arrival_order=pos,
                        )
                    )
                    bus.send(pid, director.agent_id, MessageType.REROLL_BID, {"check_id": res.check_id}, current_time)

            if bids and director.tokens_left > 0:
                is_conflict = len(bids) > director.tokens_left
                if is_conflict:
                    total_conflicts += 1

                if mode == "naive_fcfs":
                    outcome = resolve_fcfs(bids, director.tokens_left, bus, director.agent_id, current_time)
                else:
                    outcome = resolve_negotiation_and_arbitration(
                        bids, director.tokens_left, director.reputation, bus, director.agent_id, current_time
                    )

                if is_conflict and outcome.resolved_without_arbitration:
                    resolved_by_concede += 1

                min_luck_bid = min(b.success_index for b in bids)
                if is_conflict and any(b.success_index <= min_luck_bid + 5.0 for b in outcome.winners):
                    lowest_luck_wins += 1

                for w in outcome.winners:
                    director.tokens_left -= 1
                    tokens_spent_in_act += 1
                    tokens_received[w.player_id] += 1

                    old_res, stat, is_crit = round_results[w.player_id]
                    analyst.void_roll(old_res.roll_id, w.player_id)
                    bus.send(w.player_id, analyst.agent_id, MessageType.ROLL_VOID, {"roll_id": old_res.roll_id}, current_time)

                    dice = dice_pools[STAT_TO_SPEC[stat]][0]
                    new_check = director.create_check(players[w.player_id], stat, now=current_time, is_reroll=True)
                    new_res = dice.execute_check(new_check, current_time, rng)
                    analyst.record_roll(new_res)
                    players[w.player_id].reset_after_reroll()
                    director.apply_outcome_effect(new_res)

                    if is_crit and new_res.outcome.is_success:
                        critical_saved += 1

                    if verbose:
                        print(
                            f"  [Акт {act_id}, Р{r_idx}] {w.player_id} получил жетон (крит={is_crit}, "
                            f"I_усп={w.success_index:.0f}%, реп={w.reputation:.2f}): "
                            f"{old_res.base_roll}->{new_res.base_roll} ({new_res.outcome.value})"
                        )

            if tokens_spent_in_act > tokens_per_act:
                budget_respected = False

    satisfaction_ratios = [
        min(1.0, tokens_received[pid] / tokens_needed[pid])
        for pid in player_ids
        if tokens_needed[pid] > 0
    ]
    fairness = jains_fairness_index(satisfaction_ratios)

    coop_reps = [director.reputation[pid] for pid in player_ids if pid not in greedy_ids]
    greedy_reps = [director.reputation[pid] for pid in player_ids if pid in greedy_ids]
    summary = analyst.evaluate_quest()

    return Lab3Metrics(
        mode=mode,
        tokens_per_act=tokens_per_act,
        total_conflicts=total_conflicts,
        critical_checks_failed=critical_failed,
        critical_saved_pct=round((critical_saved / critical_failed * 100.0) if critical_failed else 0.0, 2),
        jains_fairness=round(fairness, 4),
        lowest_luck_share_pct=round((lowest_luck_wins / total_conflicts * 100.0) if total_conflicts else 100.0, 2),
        resolved_by_concede_pct=round((resolved_by_concede / total_conflicts * 100.0) if total_conflicts else 0.0, 2),
        budget_respected=budget_respected,
        avg_rep_coop=round(statistics.mean(coop_reps), 3) if coop_reps else 1.0,
        avg_rep_greedy=round(statistics.mean(greedy_reps), 3) if greedy_reps else 1.0,
        quest_success_rate=float(summary["success_rate_pct"]),
    )


def run_benchmark_lab3(
    token_budgets: List[int] = [1, 2, 3, 4],
    seeds: List[int] = [10, 20, 30, 40, 50, 60, 70, 80],
    out_dir: str = "charts_lab3",
) -> List[Dict]:
    os.makedirs(out_dir, exist_ok=True)
    aggregated: List[Dict] = []

    print("=" * 116)
    print(
        f"{'Жетонов':>7} | {'Режим':<24} | {'Конфл.':>6} | {'Спас.крит%':>10} | "
        f"{'Джейн':>6} | {'Худш.I%':>7} | {'Уступ.%':>7} | {'Реп.кооп':>8} | {'Реп.жадн':>8} | {'Успех%':>6}"
    )
    print("-" * 116)

    for budget in token_budgets:
        for mode in ("naive_fcfs", "negotiation_arbitration"):
            runs = [run_conflict_session(mode=mode, tokens_per_act=budget, seed=s) for s in seeds]
            row = {
                "tokens_per_act": budget,
                "mode": mode,
                "total_conflicts": round(statistics.mean(r.total_conflicts for r in runs), 1),
                "critical_saved_pct": round(statistics.mean(r.critical_saved_pct for r in runs), 2),
                "jains_fairness": round(statistics.mean(r.jains_fairness for r in runs), 3),
                "lowest_luck_share_pct": round(statistics.mean(r.lowest_luck_share_pct for r in runs), 1),
                "resolved_by_concede_pct": round(statistics.mean(r.resolved_by_concede_pct for r in runs), 1),
                "avg_rep_coop": round(statistics.mean(r.avg_rep_coop for r in runs), 2),
                "avg_rep_greedy": round(statistics.mean(r.avg_rep_greedy for r in runs), 2),
                "quest_success_rate": round(statistics.mean(r.quest_success_rate for r in runs), 1),
            }
            aggregated.append(row)
            print(
                f"{row['tokens_per_act']:>7} | {row['mode']:<24} | {row['total_conflicts']:>6.1f} | "
                f"{row['critical_saved_pct']:>10.2f} | {row['jains_fairness']:>6.3f} | "
                f"{row['lowest_luck_share_pct']:>7.1f} | {row['resolved_by_concede_pct']:>7.1f} | "
                f"{row['avg_rep_coop']:>8.2f} | {row['avg_rep_greedy']:>8.2f} | {row['quest_success_rate']:>6.1f}"
            )
    print("=" * 116)

    csv_path = os.path.join(out_dir, "results_lab3.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(aggregated[0].keys()))
        writer.writeheader()
        writer.writerows(aggregated)

    _plot_lab3_charts(aggregated, token_budgets, out_dir)
    print(f"\nРезультаты ЛР №3 сохранены в {csv_path} и графики в папке '{out_dir}/'.")
    return aggregated


def _plot_lab3_charts(data: List[Dict], budgets: List[int], out_dir: str) -> None:
    fcfs = [r for r in data if r["mode"] == "naive_fcfs"]
    neg = [r for r in data if r["mode"] == "negotiation_arbitration"]
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.3})

    # График 1: Спасённые критические проверки и справедливость Джейна
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    axes[0].plot(budgets, [r["critical_saved_pct"] for r in fcfs], "o-", lw=2, color="#1f4e79", label="До (FCFS без переговоров)")
    axes[0].plot(budgets, [r["critical_saved_pct"] for r in neg], "s-", lw=2, color="#2ca02c", label="После (Переговоры + арбитраж)")
    axes[0].set_title("Доля спасённых критических проверок (%)")
    axes[0].set_xlabel("Бюджет жетонов переброса на Акт")
    axes[0].set_ylabel("Спасённые критические проверки (%)")
    axes[0].legend()

    axes[1].plot(budgets, [r["jains_fairness"] for r in fcfs], "o-", lw=2, color="#1f4e79", label="До (FCFS)")
    axes[1].plot(budgets, [r["jains_fairness"] for r in neg], "s-", lw=2, color="#2ca02c", label="После (Переговоры + арбитраж)")
    axes[1].set_title("Индекс справедливости Джейна (Jain's Fairness)")
    axes[1].set_xlabel("Бюджет жетонов переброса на Акт")
    axes[1].set_ylabel("Индекс справедливости (0..1)")
    axes[1].set_ylim(0.35, 1.0)
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "lab3_fig1_efficiency_fairness.png"), dpi=160)
    plt.close()

    # График 2: Помощь игрокам с худшим I_усп и динамика репутации
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    x = range(len(budgets))
    w = 0.36
    axes[0].bar([i - w/2 for i in x], [r["lowest_luck_share_pct"] for r in fcfs], width=w, color="#1f4e79", label="До (FCFS)")
    axes[0].bar([i + w/2 for i in x], [r["lowest_luck_share_pct"] for r in neg], width=w, color="#2ca02c", label="После (Переговоры + арбитраж)")
    axes[0].set_xticks(list(x))
    axes[0].set_xticklabels([str(b) for b in budgets])
    axes[0].set_title("Доля конфликтов, где жетон получил игрок с худшим I_усп")
    axes[0].set_xlabel("Бюджет жетонов на Акт")
    axes[0].set_ylabel("Доля конфликтов (%)")
    axes[0].set_ylim(0, 105)
    axes[0].legend()

    axes[1].bar([i - w/2 for i in x], [r["avg_rep_coop"] for r in neg], width=w, color="#2ca02c", label="Кооперативные агенты")
    axes[1].bar([i + w/2 for i in x], [r["avg_rep_greedy"] for r in neg], width=w, color="#d62728", label="«Жадные» агенты")
    axes[1].axhline(1.0, color="gray", linestyle=":", label="Стартовая репутация (1.0)")
    axes[1].set_xticks(list(x))
    axes[1].set_xticklabels([str(b) for b in budgets])
    axes[1].set_title("Итоговая репутация агентов (режим с переговорами)")
    axes[1].set_xlabel("Бюджет жетонов на Акт")
    axes[1].set_ylabel("Средняя репутация")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "lab3_fig2_luck_reputation.png"), dpi=160)
    plt.close()


if __name__ == "__main__":
    run_benchmark_lab3()