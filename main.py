"""Консольная точка входа для демонстрации работы МАС в разных режимах"""

import argparse
from mas_rpg.simulation import RPGSimulation, SimulationConfig
from experiments_lab2 import run_benchmark


def main() -> None:
    parser = argparse.ArgumentParser(
        description="МАС поддержки онлайн Ролевых Проектов — демонстрация и эксперименты ЛР №2"
    )
    parser.add_argument(
        "--mode",
        choices=["centralized", "contract_net", "benchmark"],
        default="benchmark",
        help="Режим работы: centralized (демо), contract_net (демо) или benchmark (полный прогон + графики)",
    )
    parser.add_argument("--players", type=int, default=5, help="Количество игроков (для демо-режима)")
    parser.add_argument("--acts", type=int, default=2, help="Количество Актов (для демо-режима)")
    parser.add_argument("--seed", type=int, default=42, help="Зерно генератора случайных чисел")
    args = parser.parse_args()

    if args.mode == "benchmark":
        run_benchmark()
    else:
        cfg = SimulationConfig(
            mode=args.mode,
            num_players=args.players,
            num_acts=args.acts,
            checks_per_player_per_act=5,
            seed=args.seed,
            verbose=True,
        )
        metrics = RPGSimulation(cfg).run()
        print("\n--- ИТОГОВЫЕ МЕТРИКИ СЕССИИ ---")
        for k, v in metrics.__dict__.items():
            print(f"  {k:<24}: {v}")


if __name__ == "__main__":
    main()
