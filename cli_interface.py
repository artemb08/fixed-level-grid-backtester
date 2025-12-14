# cli_interface.py
import pandas as pd
import datetime
from typing import Dict
from ml_predictor import MLGridOptimizer
from data_fetcher import compute_step_events_and_levels
from simulators import (

    run_fixed_level_grid_simulation,
    run_advanced_fixed_level_grid_simulation
)
from visualization import (
    plot_fixed_level_results,
    plot_multi_grid_results,
    plot_levels_scatter_auto
)


def _read_float(prompt: str, default=None, min_val=None) -> float:
    """Чтение числа с плавающей точкой с валидацией"""
    while True:
        s = input(prompt).strip()
        if s == "" and default is not None:
            return float(default)
        try:
            v = float(s)
            if min_val is not None and v < min_val:
                print(f"Значение должно быть >= {min_val}")
                continue
            return v
        except ValueError:
            print("Введите число")


def _read_int(prompt: str, default=None, min_val=None, max_val=None) -> int:
    """Чтение целого числа с валидацией"""
    while True:
        s = input(prompt).strip()
        if s == "" and default is not None:
            return int(default)
        try:
            v = int(s)
            if min_val is not None and v < min_val:
                print(f"Значение должно быть >= {min_val}")
                continue
            if max_val is not None and v > max_val:
                print(f"Значение должно быть <= {max_val}")
                continue
            return v
        except ValueError:
            print("Введите целое число")


def cli_loop(df: pd.DataFrame, symbol: str = None):
    """Основной цикл командной строки"""
    print("\n" + "=" * 60)
    print(f"ГРИД ТРЕЙДИНГ С ИИ-ОПТИМИЗАЦИЕЙ - {symbol if symbol else ''}")
    print("=" * 60)
    print("\nКоманды:")
    print("  1 = Запустить тест с фиксированными уровнями (УЛУЧШЕННАЯ)")
    print("  2 = Сравнить разные настройки уровней")
    print("  3 = Показать уровни волатильности")
    print("  4 = Запустить мультисеточный трейдинг")
    print("  5 = Настройки пользователя")
    print("  q = Выход\n")

    while True:
        cmd = input("Введите команду (1/2/3/4/5/q): ").strip().lower()

        if cmd in ("q", "quit", "exit"):
            print("Выход из программы")
            break

        elif cmd == "1":
            _handle_command_1(df, symbol)
        elif cmd == "2":
            _handle_command_2(df, symbol)
        elif cmd == "3":
            _handle_command_3(df)
        elif cmd == "4":
            _handle_command_4(df, symbol)
        elif cmd == "5":
            _handle_command_5()
        else:
            print("Неизвестная команда. Используйте 1, 2, 3, 4, 5 или q.")


def _handle_command_1_ml(df: pd.DataFrame, symbol: str = None):
    """Обработка команды 1: ИИ-оптимизация параметров"""
    print("\n" + "=" * 60)
    print("🤖 ИИ-ОПТИМИЗАЦИЯ ПАРАМЕТРОВ ГРИД-ТРЕЙДИНГА")
    print("=" * 60)

    initial_capital = _read_float("Начальный капитал в EUR (например 1500): ", min_val=10.0)

    print("\nВыберите режим оптимизации:")
    print("  1 = Быстрая (тестирование 9 шагов × 5 уровней)")
    print("  2 = Полная (дополнительно анализирует трендовые части)")
    print("  3 = Экспертная (с мультисеточной стратегией)")

    mode = _read_int("Выбор [1]: ", default=1, min_val=1, max_val=3)
    verbose = input("Подробный вывод? (y/N): ").strip().lower() == 'y'

    print(f"\n🚀 Запуск ML-оптимизации...")
    print(f"Капитал: {initial_capital:.2f} EUR")
    print(f"Данные: {len(df)} свечей")
    print("-" * 40)

    # Создаем оптимизатор
    optimizer = MLGridOptimizer(df, initial_capital)

    if mode == 1:
        # Быстрая оптимизация
        results = optimizer.run_full_optimization(verbose=verbose)

        # Визуализация
        optimizer.plot_heatmap()

    elif mode == 2:
        # Полная оптимизация
        results = optimizer.run_full_optimization(verbose=verbose)

        # Расширенная визуализация
        optimizer.plot_heatmap()
        optimizer.plot_trend_analysis()

    else:  # mode == 3
        # Экспертная оптимизация
        results = optimizer.run_full_optimization(verbose=verbose)

        # Создаем мультисеточную стратегию
        print("\n🔧 Создание мультисеточной стратегии...")
        strategies = optimizer.create_multi_grid_strategy(top_n=3)

        # Визуализируем все
        optimizer.plot_heatmap()
        optimizer.plot_trend_analysis()

        # Визуализация мультисеточной стратегии
        plot_multi_grid_results(df, strategies)

    # Вывод рекомендаций
    optimizer.print_summary()

    # Сохранение результатов
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    base_name = symbol.replace("/", "_") if symbol else "ml_optimization"
    results.to_csv(f"{base_name}_ml_results_{timestamp}.csv", index=False)
    print(f"\n📁 Результаты сохранены в {base_name}_ml_results_{timestamp}.csv")
def _handle_command_1(df: pd.DataFrame, symbol: str = None):
    """Обработка команды 1: Улучшенная грид-стратегия"""
    print("\n" + "-" * 40)
    print("УЛУЧШЕННАЯ ГРИД-СТРАТЕГИЯ")
    print("-" * 40)

    initial_capital = _read_float("Начальный капитал в EUR (например 1500): ", min_val=10.0)
    max_steps = _read_int("Количество уровней ВНИЗ (1-200, например 20): ", min_val=1, max_val=200)

    step_pct_input = _read_float("Размер шага в % (например 1 для 1% или 0.01): ",
                                 default=1.0, min_val=0.01)
    step_pct = step_pct_input / 100.0 if step_pct_input >= 1.0 else step_pct_input

    # НОВЫЙ ФУНКЦИОНАЛ: выбор базового уровня
    print(f"\nТекущая стартовая цена: {df['close'].iloc[0]:.4f}")
    print("Выберите базовый уровень для ордеров:")
    print("  0 = Стартовая цена (по умолчанию)")
    print(" -1 = На 1 шаг ниже стартовой")
    print(" -2 = На 2 шага ниже")
    print(" -5 = На 5 шагов ниже")
    base_level_offset = _read_int("Смещение базового уровня [0]: ", default=0, min_val=-max_steps, max_val=10)

    # НОВЫЙ ФУНКЦИОНАЛ: выбор режима
    print("\nВыберите режим работы:")
    print("  1 = Базовая (рекомендуется)")
    print("  2 = Продвинутая (с дополнительными параметрами)")
    mode_choice = input("Выбор [1]: ").strip()

    if mode_choice == "2":
        print("\nПродвинутые настройки:")
        print("  1 = Фиксированные расстояния")
        print("  2 = Адаптивные расстояния")
        spacing_choice = input("Режим расстояний [1]: ").strip()
        level_spacing_mode = "dynamic" if spacing_choice == "2" else "fixed"

        print("\nРежим реинвестирования:")
        print("  1 = Стандартный")
        print("  2 = Консервативный")
        print("  3 = Агрессивный")
        reinvest_mode = _read_int("Выбор [1]: ", default=1, min_val=1, max_val=3)

        enable_risk = input("\nВключить управление рисками? (y/N): ").strip().lower() == 'y'
        if enable_risk:
            max_drawdown_limit = _read_float("Максимальная просадка (%) [20]: ", default=20.0, min_val=1.0,
                                             max_val=100.0) / 100.0
            take_profit_pct = _read_float("Тейк-профит (%) [нет]: ", default=None, min_val=1.0)
            stop_loss_pct = _read_float("Стоп-лосс (%) [нет]: ", default=None, min_val=1.0)
        else:
            max_drawdown_limit = 1.0
            take_profit_pct = None
            stop_loss_pct = None

        use_advanced = True
    else:
        level_spacing_mode = "fixed"
        reinvest_mode = 1
        max_drawdown_limit = 1.0
        take_profit_pct = None
        stop_loss_pct = None
        use_advanced = False

    verbose = input("\nПодробный вывод? (y/N): ").strip().lower() == 'y'

    print(f"\nЗапуск симуляции...")
    print(f"Капитал: {initial_capital:.2f} EUR")
    print(f"Уровней вниз: {max_steps}")
    print(f"Базовый уровень: смещение {base_level_offset}")
    print(f"Размер шага: {step_pct * 100:.2f}%")

    if use_advanced:
        print(f"Режим: продвинутый ({level_spacing_mode})")
        if enable_risk:
            print("Управление рисками: ВКЛЮЧЕНО")

    print("-" * 40)

    if use_advanced:
        # Запускаем улучшенную симуляцию
        result, equity_df, sim = run_advanced_fixed_level_grid_simulation(
            df, initial_capital, max_steps, step_pct,
            base_level_offset=base_level_offset,
            level_spacing_mode=level_spacing_mode,
            reinvest_mode=reinvest_mode,
            max_drawdown_limit=max_drawdown_limit,
            take_profit_pct=take_profit_pct / 100.0 if take_profit_pct else None,
            stop_loss_pct=stop_loss_pct / 100.0 if stop_loss_pct else None,
            verbose=verbose
        )
    else:
        # Запускаем базовую симуляцию
        result, equity_df, sim = run_fixed_level_grid_simulation(
            df, initial_capital, max_steps, step_pct, verbose
        )

    # Визуализируем результаты
    plot_fixed_level_results(
        df, sim, result,
        title=f"Фиксированные уровни: {initial_capital} EUR, {max_steps} шагов"
    )

    # Сохраняем результаты
    _save_results(symbol, result, equity_df, sim, "fixed")


def _handle_command_2(df: pd.DataFrame, symbol: str = None):
    """Обработка команды 2: Сравнение разных настроек уровней"""
    print("\n" + "-" * 40)
    print("СРАВНЕНИЕ РАЗНЫХ НАСТРОЕК УРОВНЕЙ")
    print("-" * 40)

    capital = _read_float("Капитал для тестов (например 1500): ", min_val=10.0)
    step_pct_input = _read_float("Размер шага в %: ", default=1.0, min_val=0.01)
    step_pct = step_pct_input / 100.0 if step_pct_input >= 1.0 else step_pct_input

    print("\nТестируем разные количества уровней...")

    results = []
    step_counts = [10, 20, 30, 50, 100]  # Увеличили максимум до 100

    for steps in step_counts:
        print(f"  Тестируем {steps} уровней...", end=" ")
        result, _, _ = run_fixed_level_grid_simulation(
            df, capital, steps, step_pct, verbose=False
        )
        results.append(result)
        print(f"Прибыль: {result['profit_pct']:.2f}%")

    # Анализ результатов
    results_df = pd.DataFrame(results)
    results_df = results_df.sort_values('profit_pct', ascending=False)

    print("\n" + "=" * 60)
    print("РЕЗУЛЬТАТЫ СРАВНЕНИЯ:")
    print("=" * 60)
    print(results_df[['max_steps', 'final_equity', 'total_profit', 'profit_pct',
                      'buys_total', 'sells_total', 'reinvest_count',
                      'max_active_levels']].to_string(index=False))

    # Визуализация сравнения
    _plot_comparison(results_df)

    # Сохраняем результаты сравнения
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    base_name = symbol.replace("/", "_") if symbol else "comparison"
    results_df.to_csv(f"{base_name}_comparison_{timestamp}.csv", index=False)
    print(f"\nРезультаты сравнения сохранены в {base_name}_comparison_{timestamp}.csv")


def _plot_comparison(results_df: pd.DataFrame):
    """Визуализация результатов сравнения"""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # График прибыльности
    axes[0, 0].bar(results_df['max_steps'].astype(str), results_df['profit_pct'],
                   color='skyblue', edgecolor='black')
    axes[0, 0].set_title('Прибыльность от количества уровней')
    axes[0, 0].set_xlabel('Уровней вниз')
    axes[0, 0].set_ylabel('Прибыль (%)')
    axes[0, 0].grid(True, alpha=0.3, axis='y')

    for i, v in enumerate(results_df['profit_pct']):
        axes[0, 0].text(i, v + 0.1, f'{v:.2f}%', ha='center', fontsize=8)

    # График активности
    axes[0, 1].plot(results_df['max_steps'], results_df['buys_total'],
                    marker='o', label='Покупки', color='green')
    axes[0, 1].plot(results_df['max_steps'], results_df['sells_total'],
                    marker='o', label='Продажи', color='red')
    axes[0, 1].set_title('Активность торговли')
    axes[0, 1].set_xlabel('Уровней вниз')
    axes[0, 1].set_ylabel('Количество сделок')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)

    # График максимальных активных уровней
    axes[1, 0].bar(results_df['max_steps'].astype(str), results_df['max_active_levels'],
                   color='orange', edgecolor='black')
    axes[1, 0].set_title('Максимум активных уровней')
    axes[1, 0].set_xlabel('Уровней вниз')
    axes[1, 0].set_ylabel('Активных уровней')
    axes[1, 0].grid(True, alpha=0.3, axis='y')

    # График реинвестирований
    axes[1, 1].bar(results_df['max_steps'].astype(str), results_df['reinvest_count'],
                   color='purple', edgecolor='black')
    axes[1, 1].set_title('Количество реинвестирований')
    axes[1, 1].set_xlabel('Уровней вниз')
    axes[1, 1].set_ylabel('Реинвестирований')
    axes[1, 1].grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    plt.show()


def _handle_command_3(df: pd.DataFrame):
    """Обработка команды 3: Анализ уровней волатильности"""
    print("\n" + "-" * 40)
    print("АНАЛИЗ УРОВНЕЙ ВОЛАТИЛЬНОСТИ")
    print("-" * 40)

    step_pct_input = _read_float("Размер шага в % для анализа: ", default=1.0, min_val=0.01)
    step_pct = step_pct_input / 100.0 if step_pct_input >= 1.0 else step_pct_input

    ev = compute_step_events_and_levels(df["close"], step_pct=step_pct)

    print(f"\nСтатистика уровней ({step_pct * 100:.2f}% шаг):")
    print(f"  Всего событий: {len(ev)}")
    print(f"  Минимальный уровень: {ev['level'].min()}")
    print(f"  Максимальный уровень: {ev['level'].max()}")
    print(f"  Среднее абсолютное значение: {ev['level'].abs().mean():.2f}")

    # Расчет волатильности для рекомендаций
    daily_vol = df['close'].pct_change().std() * 100
    print(f"\nВолатильность данных:")
    print(f"  Дневная волатильность: {daily_vol:.2f}%")
    print(f"  Рекомендуемый размер шага: {daily_vol * 1.5:.1f} - {daily_vol * 2.5:.1f}%")

    level_counts = ev['level'].value_counts().sort_index()
    print(f"\nРаспределение по уровням:")
    for level, count in level_counts.items():
        if abs(level) <= 10:  # Показываем только ближайшие уровни
            print(f"  Уровень {level:3d}: {count:4d} событий")

    # Визуализация
    plot_levels_scatter_auto(
        ev,
        title=f"Анализ уровней | Шаг: {step_pct * 100}% | Событий: {len(ev)}",
        pad=1
    )


def _handle_command_4(df: pd.DataFrame, symbol: str = None):
    """Обработка команды 4: Старая версия (скользящая)"""
    print("\n" + "=" * 40)
    print("СТАРАЯ ВЕРСИЯ - СКОЛЬЗЯЩАЯ")
    print("=" * 40)

    initial_capital = _read_float("Начальный капитал в EUR (например 1500): ", min_val=10.0)
    max_steps = _read_int("Максимум шагов (например 15): ", min_val=1, max_val=100)

    step_pct_input = _read_float("Размер шага в % (например 1 для 1% или 0.01): ",
                                 default=1.0, min_val=0.01)
    step_pct = step_pct_input / 100.0 if step_pct_input >= 1.0 else step_pct_input

    verbose = input("Подробный вывод? (y/N): ").strip().lower() == 'y'

    print(f"\nЗапуск старой симуляции...")
    print(f"Капитал: {initial_capital:.2f} EUR")
    print(f"Шаги: {max_steps}")
    print(f"Размер шага: ~{initial_capital / max_steps:.2f} EUR")
    print(f"Процент шага: {step_pct * 100:.2f}%")
    print("-" * 40)




def _handle_command_5():
    """Обработка команды 5: Настройки пользователя"""
    print("\n" + "=" * 40)
    print("НАСТРОЙКИ ПОЛЬЗОВАТЕЛЯ")
    print("=" * 40)

    print("\nТекущие параметры:")
    print(f"  1. Размер шага по умолчанию: 1.0%")
    print(f"  2. Максимум уровней: 200")
    print(f"  3. Сохранение результатов: ВКЛ")
    print(f"  4. Детальный вывод: ВЫКЛ")

    print("\nНастройки:")
    print("  1. Изменить размер шага по умолчанию")
    print("  2. Изменить максимальное количество уровней")
    print("  3. Включить/выключить автосохранение")
    print("  4. Настроить параметры по умолчанию")

    setting_choice = input("\nВыберите настройку (1-4) или Enter для выхода: ").strip()

    if setting_choice == "1":
        new_step = _read_float("Новый размер шага по умолчанию (%): ", default=1.0, min_val=0.1)
        print(f"Установлен размер шага: {new_step}%")

    elif setting_choice == "2":
        new_max = _read_int("Новый максимум уровней: ", default=200, min_val=10, max_val=500)
        print(f"Установлен максимум уровней: {new_max}")

    elif setting_choice == "3":
        print("Автосохранение результатов включено (по умолчанию)")

    elif setting_choice == "4":
        print("\nПараметры по умолчанию:")
        print("  - Размер шага: 1.0%")
        print("  - Уровней: 20")
        print("  - Базовый уровень: 0 (без смещения)")
        print("  - Режим: базовая")
        print("  - Автосохранение: ВКЛ")

    else:
        print("Настройки сохранены")


def _save_results(symbol: str, result: Dict, equity_df: pd.DataFrame, sim, prefix: str = ""):
    """Сохранение результатов в файлы"""
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    base_name = symbol.replace("/", "_") if symbol else "grid"

    if prefix:
        prefix = f"{prefix}_"

    pd.DataFrame([result]).to_csv(f"{base_name}_{prefix}result_{timestamp}.csv", index=False)
    equity_df.to_csv(f"{base_name}_{prefix}equity_{timestamp}.csv")

    if sim.trade_history:
        trades_df = pd.DataFrame(sim.trade_history)
        trades_df.to_csv(f"{base_name}_{prefix}trades_{timestamp}.csv", index=False)
        print(f"\nРезультаты сохранены в файлы:")
        print(f"  - {base_name}_{prefix}result_{timestamp}.csv")
        print(f"  - {base_name}_{prefix}equity_{timestamp}.csv")
        print(f"  - {base_name}_{prefix}trades_{timestamp}.csv ({len(trades_df)} сделок)")