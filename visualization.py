# visualization.py
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import pandas as pd
import numpy as np
from typing import Dict, List
from simulators import FixedLevelGrid


def plot_fixed_level_results(
        df: pd.DataFrame,
        sim: FixedLevelGrid,
        result: Dict,
        title: str = "Fixed Level Grid Trading"
):
    """Визуализация результатов для фиксированных уровней"""
    fig = plt.figure(figsize=(16, 14))

    # 1. График цены с точками покупки/продажи и уровнями
    ax1 = plt.subplot(5, 1, 1)
    ax1.plot(df.index, df['close'], label='Цена', color='blue', alpha=0.6, linewidth=1)

    # Показываем уровни сетки
    for level_num, level_price in sim.level_prices:
        color = 'lightgray' if level_num == 0 else ('lightgreen' if level_num > 0 else 'lightcoral')
        alpha = 0.3 if abs(level_num) <= 3 else 0.15
        ax1.axhline(y=level_price, color=color, alpha=alpha, linestyle='--', linewidth=0.5)
        if abs(level_num) <= 5:  # Подписываем только ближайшие уровни
            ax1.text(df.index[0], level_price, f' {level_num}',
                     verticalalignment='center', fontsize=8, color=color)

    # Покупки (зеленые)
    if sim.buy_points:
        buy_times, buy_prices, buy_levels = zip(*sim.buy_points)
        ax1.scatter(buy_times, buy_prices, color='green', s=40, label=f'Покупки ({len(buy_times)})',
                    marker='^', alpha=0.8, zorder=5)
        # Подписываем уровни покупок
        for i, (t, p, l) in enumerate(sim.buy_points):
            if i % 5 == 0:  # Каждую 5-ю покупку
                ax1.text(t, p, f' L{l}', fontsize=7, verticalalignment='bottom')

    # Продажи (красные)
    if sim.sell_points:
        sell_times, sell_prices, sell_levels = zip(*sim.sell_points)
        ax1.scatter(sell_times, sell_prices, color='red', s=40, label=f'Продажи ({len(sell_times)})',
                    marker='v', alpha=0.8, zorder=5)

    ax1.set_title(f'{title}\nПрибыль: {result["total_profit"]:.2f} ({result["profit_pct"]:.2f}%) | '
                  f'Уровни: {result["max_steps"]}↓ {result["max_steps"]}↑')
    ax1.set_ylabel('Цена')
    ax1.grid(True, alpha=0.2)
    ax1.legend(loc='best')
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d\n%H:%M"))

    # 2. График капитала
    ax2 = plt.subplot(5, 1, 2, sharex=ax1)
    equity_times, equity_values = zip(*sim.equity_curve)
    ax2.plot(equity_times, equity_values, label='Общий капитал', color='purple', linewidth=2)
    ax2.axhline(y=sim.initial_capital, color='gray', linestyle='--', alpha=0.5, label='Начальный капитал')
    ax2.set_ylabel('Капитал (EUR)')
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc='best')

    # 3. График распределения капитала
    ax3 = plt.subplot(5, 1, 3, sharex=ax1)
    if sim.capital_history:
        cap_times, cap_cash, cap_invested = zip(*sim.capital_history)
        ax3.stackplot(cap_times, cap_cash, cap_invested,
                      labels=['Свободные средства', 'Инвестировано'],
                      colors=['lightgreen', 'lightblue'], alpha=0.7)
    ax3.set_ylabel('Распределение капитала')
    ax3.grid(True, alpha=0.3)
    ax3.legend(loc='best')

    # 4. График активных уровней
    ax4 = plt.subplot(5, 1, 4, sharex=ax1)

    # Создаем временной ряд активных уровней
    if sim.capital_history:
        # Реконструируем активные уровни из истории сделок
        active_counts = []
        time_points = []

        # Используем капитал как прокси для активных уровней
        for ts, cash, invested in sim.capital_history:
            time_points.append(ts)
            # Примерное количество активных уровней = инвестировано / step_eur
            active_counts.append(invested / sim.step_eur if sim.step_eur > 0 else 0)

        ax4.plot(time_points, active_counts, label='Активные уровни', color='brown', linewidth=1)
        ax4.fill_between(time_points, 0, active_counts, alpha=0.3, color='brown')

    ax4.set_ylabel('Активных уровней')
    ax4.grid(True, alpha=0.3)
    ax4.legend(loc='best')
    ax4.set_ylim(0, 2 * result['max_steps'])

    # 5. График прибыли по сделкам
    ax5 = plt.subplot(5, 1, 5, sharex=ax1)

    if sim.trade_history:
        trade_df = pd.DataFrame(sim.trade_history)
        if not trade_df.empty and 'profit' in trade_df.columns:
            sell_trades = trade_df[trade_df['type'] == 'SELL']
            if not sell_trades.empty:
                # Кумулятивная прибыль
                sell_trades = sell_trades.sort_values('timestamp')
                sell_trades['cumulative_profit'] = sell_trades['profit'].cumsum()

                ax5.plot(pd.to_datetime(sell_trades['timestamp']),
                         sell_trades['cumulative_profit'],
                         label='Кумулятивная прибыль', color='darkgreen', linewidth=2)

                # Отдельные сделки
                ax5.scatter(pd.to_datetime(sell_trades['timestamp']),
                            sell_trades['profit'],
                            s=20, color='orange', alpha=0.6, label='Прибыль сделки')

    ax5.set_xlabel('Время')
    ax5.set_ylabel('Прибыль (EUR)')
    ax5.grid(True, alpha=0.3)
    ax5.legend(loc='best')
    ax5.axhline(y=0, color='black', linestyle='-', alpha=0.3, linewidth=0.5)

    # Форматирование осей X
    for ax in [ax1, ax2, ax3, ax4, ax5]:
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-d\n%H:%M"))

    plt.tight_layout()
    plt.show()

    # Детальная статистика
    print("\n" + "=" * 60)
    print("ДЕТАЛЬНАЯ СТАТИСТИКА ФИКСИРОВАННЫХ УРОВНЕЙ:")
    print("=" * 60)
    print(f"Начальный капитал: {result['initial_capital']:.2f} EUR")
    print(f"Финальный капитал: {result['final_equity']:.2f} EUR")
    print(f"Прибыль: {result['total_profit']:.2f} EUR ({result['profit_pct']:.2f}%)")
    print(f"Диапазон уровней: {result['level_range']}")
    print(f"Всего покупок: {result['buys_total']}")
    print(f"Всего продаж: {result['sells_total']}")
    print(f"Реинвестирований: {result['reinvest_count']}")
    print(f"Максимум активных уровней: {result['max_active_levels']}")
    print(f"Средний размер шага: {result['avg_step_eur']:.2f} EUR")
    print(f"Финальный кэш: {result['final_cash']:.2f} EUR")
    print(f"Финальные активные уровни: {result['active_positions']}")

    if sim.trade_history:
        print("\nПОСЛЕДНИЕ 10 СДЕЛОК:")
        trades_df = pd.DataFrame(sim.trade_history[-10:])
        if 'level' in trades_df.columns:
            print(trades_df[['timestamp', 'type', 'level', 'price', 'profit', 'profit_pct']].to_string(index=False))
        else:
            print(trades_df.to_string(index=False))


# В конец файла добавить:

def plot_multi_grid_results(df: pd.DataFrame, strategies: List[Dict]):
    """Визуализация мультисеточной стратегии"""
    fig, axes = plt.subplots(3, 2, figsize=(16, 12))

    # 1. График цены с уровнями всех стратегий
    ax1 = axes[0, 0]
    ax1.plot(df.index, df['close'], label='Цена', color='blue', alpha=0.6, linewidth=1)

    colors = ['green', 'red', 'purple', 'orange', 'brown']
    for i, strategy in enumerate(strategies[:3]):  # Показываем первые 3
        sim = strategy['sim']
        color = colors[i % len(colors)]

        # Покупки
        if sim.buy_points:
            buy_times, buy_prices, _ = zip(*sim.buy_points)
            ax1.scatter(buy_times, buy_prices, color=color, s=20,
                        marker='^', alpha=0.6, label=f"{strategy['name']} ({len(buy_times)} покупок)")

    ax1.set_title('Мультисеточная стратегия: покупки')
    ax1.set_ylabel('Цена')
    ax1.legend(loc='best')
    ax1.grid(True, alpha=0.3)

    # 2. График капитала всех стратегий
    ax2 = axes[0, 1]
    for i, strategy in enumerate(strategies):
        equity_df = strategy['equity_df']
        color = colors[i % len(colors)]
        ax2.plot(equity_df.index, equity_df['equity'],
                 color=color, linewidth=2, label=f"{strategy['name']}: {strategy['result']['profit_pct']:.1f}%")

    ax2.set_title('Капитал стратегий')
    ax2.set_ylabel('Капитал (EUR)')
    ax2.legend(loc='best')
    ax2.grid(True, alpha=0.3)

    # 3. Сравнение прибыльности
    ax3 = axes[1, 0]
    strategy_names = [s['name'] for s in strategies]
    profits = [s['result']['profit_pct'] for s in strategies]

    bars = ax3.bar(strategy_names, profits, color=colors[:len(strategies)])
    ax3.set_title('Сравнение прибыльности стратегий')
    ax3.set_ylabel('Прибыль (%)')
    ax3.grid(True, alpha=0.3, axis='y')

    # Добавляем значения на столбцы
    for bar, profit in zip(bars, profits):
        height = bar.get_height()
        ax3.text(bar.get_x() + bar.get_width() / 2., height,
                 f'{profit:.1f}%', ha='center', va='bottom')

    # 4. Сравнение метрик риска
    ax4 = axes[1, 1]
    metrics = ['sharpe_ratio', 'max_drawdown']
    x = np.arange(len(strategy_names))
    width = 0.35

    for idx, metric in enumerate(metrics):
        values = [s['result'].get(metric, 0) for s in strategies]
        offset = width * idx - width / 2
        ax4.bar(x + offset, values, width, label=metric)

    ax4.set_title('Метрики риска')
    ax4.set_xticks(x)
    ax4.set_xticklabels(strategy_names)
    ax4.legend()
    ax4.grid(True, alpha=0.3)

    # 5. Тепловая карта активности
    ax5 = axes[2, 0]

    # Создаем матрицу активности (стратегия × время)
    activity_matrix = pd.DataFrame(index=df.index)

    for i, strategy in enumerate(strategies):
        sim = strategy['sim']
        # Создаем временной ряд активности
        activity = pd.Series(0, index=df.index)

        if sim.capital_history:
            for ts, cash, invested in sim.capital_history:
                if ts in activity.index:
                    activity.loc[ts] = invested > 0

        activity_matrix[strategy['name']] = activity

    im = ax5.imshow(activity_matrix.T, aspect='auto', cmap='YlOrRd', alpha=0.7)
    ax5.set_yticks(range(len(strategies)))
    ax5.set_yticklabels([s['name'] for s in strategies])
    ax5.set_title('Активность стратегий во времени')
    ax5.set_xlabel('Время')

    # 6. Распределение сделок по уровням
    ax6 = axes[2, 1]

    for i, strategy in enumerate(strategies[:3]):
        sim = strategy['sim']

        if sim.trade_history:
            trades_df = pd.DataFrame(sim.trade_history)
            if 'level' in trades_df.columns:
                level_counts = trades_df['level'].value_counts().sort_index()
                ax6.plot(level_counts.index, level_counts.values,
                         marker='o', label=strategy['name'], color=colors[i])

    ax6.set_title('Распределение сделок по уровням')
    ax6.set_xlabel('Уровень')
    ax6.set_ylabel('Количество сделок')
    ax6.legend()
    ax6.grid(True, alpha=0.3)

    plt.suptitle('МУЛЬТИСЕТОЧНЫЙ АНАЛИЗ', fontsize=16)
    plt.tight_layout()
    plt.show()


def plot_levels_scatter_auto(ev: pd.DataFrame, title: str, pad=1):
    """Визуализация уровней для анализа + подсветка строк + подписи количества точек на уровне"""
    if len(ev) == 0:
        print("Нет событий для отображения")
        return

    ymin = int(ev["level"].min()) - pad
    ymax = int(ev["level"].max()) + pad

    up = ev[ev["dir"] == 1]
    dn = ev[ev["dir"] == -1]

    fig, ax = plt.subplots(figsize=(16, 6))

    # Сколько событий (точек) на каждом уровне
    counts = ev.groupby("level").size().sort_index()

    # Пороги для раскраски (35/30/35)
    if len(counts) >= 3:
        q_low = counts.quantile(0.35)
        q_high = counts.quantile(0.65)
    else:
        q_low, q_high = 0, 10**9  # чтобы всё было "mid"

    def color_for_level(lvl: int) -> str:
        c = int(counts.get(lvl, 0))
        if c >= q_high:
            return "green"
        elif c >= q_low:
            return "orange"
        else:
            return "red"

    # Рисуем полосы
    for lvl in range(ymin, ymax + 1):
        ax.axhspan(lvl - 0.5, lvl + 0.5, color=color_for_level(lvl), alpha=0.08, lw=0)

    # Точки событий (сохраняем хендлы для legend)
    dn_sc = ax.scatter(dn.index, dn["level"], s=15, alpha=0.9, label="DOWN (-1%)", color="red", zorder=3)
    up_sc = ax.scatter(up.index, up["level"], s=15, alpha=0.9, label="UP (+1%)", color="green", zorder=3)

    # --- NEW: подписи количества точек на каждой полосе ---
    # Пишем справа, у правой границы графика
    x_text = ev.index.max()  # самая правая дата
    top_levels = set(counts.sort_values(ascending=False).head(5).index.tolist()) if len(counts) else set()

    for lvl in range(ymin, ymax + 1):
        c = int(counts.get(lvl, 0))
        if c == 0:
            continue  # чтобы не захламлять нулями (если хочешь показывать нули — убери этот if)

        fw = "bold" if lvl in top_levels else "normal"
        ax.text(
            x_text, lvl, f" {c}",
            va="center", ha="left",
            fontsize=8, fontweight=fw,
            color="black",
            zorder=4
        )

    # Чуть расширяем вправо, чтобы цифры не обрезались
    ax.set_xlim(ev.index.min(), ev.index.max() + pd.Timedelta(minutes=60))
    # --- /NEW ---

    ax.set_title(title)
    ax.set_ylabel("Уровень (шаги по 1%)")
    ax.set_ylim(ymin - 0.5, ymax + 0.5)
    ax.set_yticks(list(range(ymin, ymax + 1, 1)))
    ax.grid(True, alpha=0.3)
    ax.legend(handles=[dn_sc, up_sc], loc="upper left")

    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d\n%H:%M"))
    fig.autofmt_xdate()

    plt.tight_layout()
    plt.show()
