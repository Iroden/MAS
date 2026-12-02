"""Экспериментальное сравнение централизованной диспетчеризации и контрактной сети  (ЛР №2)"""

from __future__ import annotations
import csv
import os
import statistics
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from mas_rpg.simulation import RPGSimulation, SimulationConfig, SimulationMetrics


def run_benchmark(
    player_counts: List[int] = [3, 5, 10, 15, 20],
    seeds: List[int] = [10, 20, 30, 40, 50],
    out_dir: str = "charts",
) -> List[Dict]:
    os.makedirs(out_dir, exist_ok=True)
    aggregated: List[Dict] = []

    print("=" * 108)
    print(f"{'Игроков':>7} | {'Режим':<14} | {'Проверок':>8} | {'Ср.отклик':>9} | {'P95 откл.':>9} | {'Makespan':>8} | {'Сообщений':>9} | {'Коорд/пров':>10} | {'Дисбаланс':>9}")
    print("-" * 108)

    for n_players in player_counts:
        for mode in ("centralized", "contract_net"):
            runs: List[SimulationMetrics] = []
            for seed in seeds:
                cfg = SimulationConfig(
                    mode=mode,
                    num_players=n_players,
                    num_acts=3,
                    checks_per_player_per_act=6,
                    tokens_per_act=max(2, n_players // 2),
                    seed=seed,
                )
                runs.append(RPGSimulation(cfg).run())

            row = {
                "num_players": n_players,
                "mode": mode,
                "total_checks": round(statistics.mean(r.total_checks for r in runs), 1),
                "avg_response_time": round(statistics.mean(r.avg_response_time for r in runs), 3),
                "p95_response_time": round(statistics.mean(r.p95_response_time for r in runs), 3),
                "makespan": round(statistics.mean(r.makespan for r in runs), 2),
                "total_messages": round(statistics.mean(r.total_messages for r in runs), 1),
                "coordination_messages": round(statistics.mean(r.coordination_messages for r in runs), 1),
                "coord_msgs_per_check": round(statistics.mean(r.coord_msgs_per_check for r in runs), 2),
                "coord_overhead_pct": round(statistics.mean(r.coord_overhead_pct for r in runs), 1),
                "load_imbalance_ratio": round(statistics.mean(r.load_imbalance_ratio for r in runs), 3),
            }
            aggregated.append(row)
            print(
                f"{row['num_players']:>7} | {row['mode']:<14} | {row['total_checks']:>8.1f} | "
                f"{row['avg_response_time']:>9.3f} | {row['p95_response_time']:>9.3f} | "
                f"{row['makespan']:>8.2f} | {row['total_messages']:>9.1f} | "
                f"{row['coord_msgs_per_check']:>10.2f} | {row['load_imbalance_ratio']:>9.3f}"
            )
    print("=" * 108)

    # Сохранение CSV
    csv_path = os.path.join(out_dir, "results_lab2.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(aggregated[0].keys()))
        writer.writeheader()
        writer.writerows(aggregated)

    _plot_charts(aggregated, player_counts, out_dir)
    print(f"\nРезультаты сохранены в {csv_path} и графики в папке '{out_dir}/'.")
    return aggregated


def _plot_charts(data: List[Dict], player_counts: List[int], out_dir: str) -> None:
    cent = [r for r in data if r["mode"] == "centralized"]
    cnp = [r for r in data if r["mode"] == "contract_net"]

    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.3})

    # График 1: Среднее время отклика и P95
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    axes[0].plot(player_counts, [r["avg_response_time"] for r in cent], "o-", lw=2, color="#1f4e79", label="Централизованная диспетчеризация")
    axes[0].plot(player_counts, [r["avg_response_time"] for r in cnp], "s-", lw=2, color="#d95f02", label="Контрактная сеть (CNP)")
    axes[0].set_title("Среднее время выполнения проверки")
    axes[0].set_xlabel("Количество игроков (нагрузка)")
    axes[0].set_ylabel("Время отклика (усл. ед.)")
    axes[0].legend()

    axes[1].plot(player_counts, [r["p95_response_time"] for r in cent], "o--", lw=2, color="#1f4e79", label="Централизованная (P95)")
    axes[1].plot(player_counts, [r["p95_response_time"] for r in cnp], "s--", lw=2, color="#d95f02", label="Контрактная сеть (P95)")
    axes[1].set_title("95-й перцентиль времени отклика (P95)")
    axes[1].set_xlabel("Количество игроков (нагрузка)")
    axes[1].set_ylabel("Время отклика P95 (усл. ед.)")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "fig1_response_time.png"), dpi=160)
    plt.close()

    # График 2: Общее число сообщений и стоимость координации
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    x = range(len(player_counts))
    w = 0.36
    axes[0].bar([i - w/2 for i in x], [r["total_messages"] for r in cent], width=w, color="#1f4e79", label="Централизованная")
    axes[0].bar([i + w/2 for i in x], [r["total_messages"] for r in cnp], width=w, color="#d95f02", label="Контрактная сеть (CNP)")
    axes[0].set_xticks(list(x))
    axes[0].set_xticklabels([str(p) for p in player_counts])
    axes[0].set_title("Общее число сообщений за сессию")
    axes[0].set_xlabel("Количество игроков")
    axes[0].set_ylabel("Число сообщений")
    axes[0].legend()

    axes[1].bar([i - w/2 for i in x], [r["coord_overhead_pct"] for r in cent], width=w, color="#1f4e79", label="Централизованная")
    axes[1].bar([i + w/2 for i in x], [r["coord_overhead_pct"] for r in cnp], width=w, color="#d95f02", label="Контрактная сеть (CNP)")
    axes[1].set_xticks(list(x))
    axes[1].set_xticklabels([str(p) for p in player_counts])
    axes[1].set_title("Доля служебных сообщений координации (%)")
    axes[1].set_xlabel("Количество игроков")
    axes[1].set_ylabel("Доля координации (%)")
    axes[1].set_ylim(0, 100)
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "fig2_messages_overhead.png"), dpi=160)
    plt.close()

    # График 3: Makespan и дисбаланс загрузки агентов дайсов
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    axes[0].plot(player_counts, [r["makespan"] for r in cent], "o-", lw=2, color="#1f4e79", label="Централизованная")
    axes[0].plot(player_counts, [r["makespan"] for r in cnp], "s-", lw=2, color="#d95f02", label="Контрактная сеть (CNP)")
    axes[0].set_title("Общее время прохождения квеста (Makespan)")
    axes[0].set_xlabel("Количество игроков")
    axes[0].set_ylabel("Время (усл. ед.)")
    axes[0].legend()

    axes[1].plot(player_counts, [r["load_imbalance_ratio"] for r in cent], "o-", lw=2, color="#1f4e79", label="Централизованная")
    axes[1].plot(player_counts, [r["load_imbalance_ratio"] for r in cnp], "s-", lw=2, color="#d95f02", label="Контрактная сеть (CNP)")
    axes[1].axhline(1.0, color="gray", linestyle=":", label="Идеальный баланс (1.0)")
    axes[1].set_title("Коэффициент дисбаланса загрузки агентов дайсов")
    axes[1].set_xlabel("Количество игроков")
    axes[1].set_ylabel("Max busy / Avg busy")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "fig3_makespan_balance.png"), dpi=160)
    plt.close()


if __name__ == "__main__":
    run_benchmark()
