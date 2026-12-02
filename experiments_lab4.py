"""Диверсионные испытания и оценка надёжности МАС до и после введения защиты (ЛР №4)."""

from __future__ import annotations
import csv
import os
import statistics
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from mas_rpg.security import (
    SCENARIO_LABELS,
    SabotageReport,
    SabotageScenario,
    run_sabotage_experiment,
)


def run_benchmark_lab4(
    seeds: List[int] = [10, 20, 30, 40, 50],
    out_dir: str = "charts_lab4",
) -> List[Dict]:
    os.makedirs(out_dir, exist_ok=True)
    scenarios = list(SabotageScenario)
    aggregated: List[Dict] = []
    sample_traces: List[str] = []

    print("=" * 118)
    print(
        f"{'Сценарий':<24} | {'Защита':<6} | {'Атак':>5} | {'Успешн.':>7} | {'Блок.':>5} | "
        f"{'Усп.атак%':>9} | {'Целостн.%':>9} | {'Доступн.%':>9} | {'Реп.наруш':>9} | {'Реп.честн':>9}"
    )
    print("-" * 118)

    for sc in scenarios:
        for defense in (False, True):
            runs: List[SabotageReport] = [
                run_sabotage_experiment(scenario=sc, defense_enabled=defense, seed=s)
                for s in seeds
            ]
            mode_tag = "ПОСЛЕ ЗАЩИТЫ" if defense else "ДО ЗАЩИТЫ"
            sample_traces.append(f"\n=== СЦЕНАРИЙ: {sc.value} ({mode_tag}) ===")
            sample_traces.extend(runs[0].trace_lines[:6])

            row = {
                "scenario": sc.value,
                "label": SCENARIO_LABELS[sc],
                "defense": "on" if defense else "off",
                "attacks_injected": round(statistics.mean(r.attacks_injected for r in runs), 1),
                "attacks_succeeded": round(statistics.mean(r.attacks_succeeded for r in runs), 1),
                "attacks_blocked": round(statistics.mean(r.attacks_blocked for r in runs), 1),
                "attack_success_rate_pct": round(statistics.mean(r.attack_success_rate_pct for r in runs), 2),
                "journal_integrity_pct": round(statistics.mean(r.journal_integrity_pct for r in runs), 2),
                "availability_pct": round(statistics.mean(r.availability_pct for r in runs), 2),
                "attacker_reputation": round(statistics.mean(r.attacker_reputation for r in runs), 2),
                "honest_reputation": round(statistics.mean(r.honest_reputation for r in runs), 2),
            }
            aggregated.append(row)
            print(
                f"{row['scenario']:<24} | {row['defense']:<6} | {row['attacks_injected']:>5.1f} | "
                f"{row['attacks_succeeded']:>7.1f} | {row['attacks_blocked']:>5.1f} | "
                f"{row['attack_success_rate_pct']:>9.2f} | {row['journal_integrity_pct']:>9.2f} | "
                f"{row['availability_pct']:>9.2f} | {row['attacker_reputation']:>9.2f} | {row['honest_reputation']:>9.2f}"
            )
    print("=" * 118)

    csv_path = os.path.join(out_dir, "results_lab4.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(aggregated[0].keys()))
        writer.writeheader()
        writer.writerows(aggregated)

    trace_path = os.path.join(out_dir, "trace_lab4.txt")
    with open(trace_path, "w", encoding="utf-8") as f:
        f.write("\n".join(sample_traces) + "\n")

    _plot_lab4_charts(aggregated, out_dir)
    print(f"\nРезультаты ЛР №4 сохранены в {csv_path}, трасса в {trace_path}, графики в папке '{out_dir}/'.")
    return aggregated


def _plot_lab4_charts(data: List[Dict], out_dir: str) -> None:
    before = [r for r in data if r["defense"] == "off"]
    after = [r for r in data if r["defense"] == "on"]
    labels = [r["label"] for r in before]
    x = list(range(len(labels)))
    w = 0.36

    plt.rcParams.update({"font.size": 9.5, "axes.grid": True, "grid.alpha": 0.3})

    # График 1: Целостность журнала и доля успешных диверсий
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.0))
    axes[0].bar([i - w/2 for i in x], [r["journal_integrity_pct"] for r in before], width=w, color="#d62728", label="До защиты")
    axes[0].bar([i + w/2 for i in x], [r["journal_integrity_pct"] for r in after], width=w, color="#2ca02c", label="После защиты")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, rotation=22, ha="right")
    axes[0].set_ylim(0, 110)
    axes[0].set_title("Целостность журнала проверок (%)")
    axes[0].set_ylabel("Целостность (%)")
    axes[0].legend()

    axes[1].bar([i - w/2 for i in x], [r["attack_success_rate_pct"] for r in before], width=w, color="#d62728", label="До защиты")
    axes[1].bar([i + w/2 for i in x], [r["attack_success_rate_pct"] for r in after], width=w, color="#2ca02c", label="После защиты")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, rotation=22, ha="right")
    axes[1].set_ylim(0, 110)
    axes[1].set_title("Доля успешных диверсий / отказов (%)")
    axes[1].set_ylabel("Успешные атаки (%)")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "lab4_fig1_integrity_attacks.png"), dpi=160)
    plt.close()

    # График 2: Доступность проверок и репутация агентов после защиты
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.0))
    axes[0].bar([i - w/2 for i in x], [r["availability_pct"] for r in before], width=w, color="#1f4e79", label="До защиты")
    axes[0].bar([i + w/2 for i in x], [r["availability_pct"] for r in after], width=w, color="#2ca02c", label="После защиты")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, rotation=22, ha="right")
    axes[0].set_ylim(50, 105)
    axes[0].set_title("Доступность (завершённость) проверок (%)")
    axes[0].set_ylabel("Доступность (%)")
    axes[0].legend()

    axes[1].bar([i - w/2 for i in x], [r["honest_reputation"] for r in after], width=w, color="#2ca02c", label="Честные агенты")
    axes[1].bar([i + w/2 for i in x], [r["attacker_reputation"] for r in after], width=w, color="#d62728", label="Агент-нарушитель")
    axes[1].axhline(1.0, color="gray", linestyle=":", label="Стартовая репутация (1.0)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, rotation=22, ha="right")
    axes[1].set_ylim(0, 1.2)
    axes[1].set_title("Репутация агентов после включения защиты")
    axes[1].set_ylabel("Средняя репутация")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "lab4_fig2_availability_reputation.png"), dpi=160)
    plt.close()


if __name__ == "__main__":
    run_benchmark_lab4()