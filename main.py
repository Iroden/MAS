"""Консольная точка входа для демонстрации работы МАС (ЛР №2 и ЛР №3)."""

import argparse
from mas_rpg.simulation import RPGSimulation, SimulationConfig
from experiments_lab2 import run_benchmark
from experiments_lab3 import run_benchmark_lab3, run_conflict_session


def main() -> None:
    parser = argparse.ArgumentParser(
        description="МАС поддержки онлайн Ролевых Проектов — демонстрация и эксперименты ЛР №2–3"
    )
    parser.add_argument(
        "--mode",
        choices=["centralized", "contract_net", "benchmark", "lab3_benchmark", "lab3_demo"],
        default="benchmark",
        help="Режим запуска",
    )
    parser.add_argument("--players", type=int, default=5, help="Количество игроков")
    parser.add_argument("--acts", type=int, default=2, help="Количество Актов")
    parser.add_argument("--tokens", type=int, default=2, help="Жетонов на Акт (для lab3_demo)")
    parser.add_argument("--seed", type=int, default=42, help="Зерно генератора случайных чисел")
    args = parser.parse_args()

    if args.mode == "benchmark":
        run_benchmark()
    elif args.mode == "lab3_benchmark":
        run_benchmark_lab3()
    elif args.mode == "lab3_demo":
        print("=== ДЕМО ЛР №3: ДО (FCFS) ===")
        m1 = run_conflict_session("naive_fcfs", tokens_per_act=args.tokens, seed=args.seed, verbose=True)
        print("Итог FCFS:", m1)
        print("\n=== ДЕМО ЛР №3: ПОСЛЕ (Переговоры + арбитраж) ===")
        m2 = run_conflict_session("negotiation_arbitration", tokens_per_act=args.tokens, seed=args.seed, verbose=True)
        print("Итог Переговоры:", m2)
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