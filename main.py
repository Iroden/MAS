"""Консольная точка входа для демонстрации работы МАС (ЛР №2, ЛР №3 и ЛР №4)."""

import argparse
from mas_rpg.simulation import RPGSimulation, SimulationConfig
from mas_rpg.security import SabotageScenario, run_sabotage_experiment
from experiments_lab2 import run_benchmark
from experiments_lab3 import run_benchmark_lab3, run_conflict_session
from experiments_lab4 import run_benchmark_lab4


def main() -> None:
    parser = argparse.ArgumentParser(
        description="МАС поддержки онлайн Ролевых Проектов — демонстрация и эксперименты ЛР №2–4"
    )
    parser.add_argument(
        "--mode",
        choices=[
            "centralized",
            "contract_net",
            "benchmark",
            "lab3_benchmark",
            "lab3_demo",
            "lab4_benchmark",
            "lab4_demo",
        ],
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
    elif args.mode == "lab4_benchmark":
        run_benchmark_lab4()
    elif args.mode == "lab4_demo":
        print("=== ДЕМО ЛР №4 (комбинированная диверсия): ДО ЗАЩИТЫ ===")
        r1 = run_sabotage_experiment(SabotageScenario.ALL_COMBINED, defense_enabled=False, seed=args.seed, verbose=True)
        print(f"Итог ДО: атак={r1.attacks_injected}, успешных={r1.attacks_succeeded}, целостность={r1.journal_integrity_pct}%, доступность={r1.availability_pct}%")
        print("\n=== ДЕМО ЛР №4 (комбинированная диверсия): ПОСЛЕ ЗАЩИТЫ ===")
        r2 = run_sabotage_experiment(SabotageScenario.ALL_COMBINED, defense_enabled=True, seed=args.seed, verbose=True)
        print(f"Итог ПОСЛЕ: атак={r2.attacks_injected}, заблокировано={r2.attacks_blocked}, целостность={r2.journal_integrity_pct}%, доступность={r2.availability_pct}%, репутация нарушителя={r2.attacker_reputation}")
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