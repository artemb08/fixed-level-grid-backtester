# grid_cli_with_auto_levels_plot_v4.py
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import ccxt
from typing import List, Dict, Tuple, Optional, Set
from dataclasses import dataclass
import datetime

# -----------------------------
# 1) DATA
# -----------------------------
def fetch_ohlcv_between(
        exchange_id="binance",
        symbol="SOL/USDT",
        timeframe="1m",
        start_iso="2025-11-14T00:00:00Z",
        end_iso="2025-12-13T00:00:00Z",
        limit_per_call=1000,
        pause=0.12,
):
    ex_cls = getattr(ccxt, exchange_id)
    ex = ex_cls({"enableRateLimit": True})

    tf_ms = ex.parse_timeframe(timeframe) * 1000
    start_ms = ex.parse8601(start_iso)
    end_ms = ex.parse8601(end_iso)

    all_rows = []
    since = start_ms

    while since < end_ms:
        chunk = ex.fetch_ohlcv(symbol, timeframe=timeframe, since=since, limit=limit_per_call)
        if not chunk:
            break

        for c in chunk:
            if start_ms <= c[0] < end_ms:
                all_rows.append(c)

        last_ts = chunk[-1][0]
        since = last_ts + tf_ms
        time.sleep(pause)

        if len(chunk) < 2:
            break

    df = pd.DataFrame(all_rows, columns=["timestamp", "open", "high", "low", "close", "volume"])
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
    df = df.set_index("timestamp").sort_index()
    df = df[~df.index.duplicated(keep="last")]
    return df


# -----------------------------
# 2) LEVEL EVENTS (no trading)
# -----------------------------
def compute_step_events_and_levels(close: pd.Series, step_pct=0.01):
    ref = float(close.iloc[0])
    level = 0
    rows = []

    for ts, p in close.items():
        p = float(p)
        down_thr = ref * (1.0 - step_pct)
        up_thr = ref * (1.0 + step_pct)

        if p <= down_thr:
            level -= 1
            rows.append((ts, p, -1, level, ref, down_thr, up_thr))
            ref = down_thr
        elif p >= up_thr:
            level += 1
            rows.append((ts, p, +1, level, ref, down_thr, up_thr))
            ref = up_thr

    ev = pd.DataFrame(
        rows,
        columns=["timestamp", "price", "dir", "level", "ref_before", "down_thr", "up_thr"]
    ).set_index("timestamp")
    return ev


# -----------------------------
# 3) СТАРЫЙ ГРИД СИМУЛЯТОР (скользящий) - ДЛЯ КОМАНДЫ 4
# -----------------------------
class ReinvestingGrid:
    """Старая версия - скользящая стратегия"""

    def __init__(self, initial_capital: float, max_steps: int, step_pct: float = 0.01, verbose: bool = False):
        self.initial_capital = float(initial_capital)
        self.total_capital = float(initial_capital)
        self.max_steps = int(max_steps)
        self.step_pct = float(step_pct)
        self.verbose = bool(verbose)

        self.step_eur = self.total_capital / self.max_steps
        self.cash = float(initial_capital)
        self.ref_price = None
        self.positions = []
        self.equity_curve = []
        self.trade_history = []

        self.buys_total = 0
        self.sells_total = 0
        self.reinvest_count = 0

        self.buy_points = []
        self.sell_points = []
        self.capital_history = []
        self.frozen_capital_dates = []

    def _log(self, message: str):
        if self.verbose:
            print(message)

    def _recalculate_step_size(self):
        self.step_eur = self.total_capital / self.max_steps
        self._log(f"  Реинвестирование: total_capital={self.total_capital:.2f}, новый step_eur={self.step_eur:.2f}")

    def on_start(self, timestamp, start_price: float):
        self.ref_price = float(start_price)
        self._log(
            f"START: capital={self.total_capital:.2f}, steps={self.max_steps}, step={self.step_eur:.2f}, ref={self.ref_price:.6f}")
        self.equity_curve.append((timestamp, self.total_capital))
        self.capital_history.append((timestamp, self.cash, self.total_capital - self.cash))

    def process_candle(self, timestamp, open_price: float, high: float, low: float, close: float):
        # Продажи
        positions_to_keep = []
        for pos in self.positions:
            sell_price = pos["entry"] * (1.0 + self.step_pct)

            if high >= sell_price:
                sell_value = pos["quantity"] * sell_price
                self.cash += sell_value
                self.sells_total += 1

                profit = sell_value - pos["step_size"]
                profit_pct = (profit / pos["step_size"]) * 100

                trade_record = {
                    'timestamp': timestamp,
                    'type': 'SELL',
                    'price': sell_price,
                    'entry_price': pos["entry"],
                    'quantity': pos["quantity"],
                    'value': sell_value,
                    'profit': profit,
                    'profit_pct': profit_pct,
                    'cash_after': self.cash,
                    'open_positions': len(self.positions) - 1
                }
                self.trade_history.append(trade_record)

                self._log(
                    f"{timestamp} SELL: price={sell_price:.6f}, entry={pos['entry']:.6f}, profit={profit:.2f} ({profit_pct:.1f}%), cash={self.cash:.2f}, open->{len(self.positions) - 1}")

                self.sell_points.append((timestamp, sell_price))
                self.total_capital = self.cash
                self._recalculate_step_size()
                self.reinvest_count += 1
            else:
                positions_to_keep.append(pos)

        self.positions = positions_to_keep

        # Покупки
        buy_price = self.ref_price * (1.0 - self.step_pct)

        if (low <= buy_price and
                len(self.positions) < self.max_steps and
                self.cash >= self.step_eur):

            quantity = self.step_eur / buy_price
            self.cash -= self.step_eur
            self.positions.append({
                "entry": buy_price,
                "quantity": quantity,
                "step_size": self.step_eur
            })
            self.buys_total += 1

            trade_record = {
                'timestamp': timestamp,
                'type': 'BUY',
                'price': buy_price,
                'quantity': quantity,
                'value': self.step_eur,
                'cash_after': self.cash,
                'open_positions': len(self.positions)
            }
            self.trade_history.append(trade_record)

            old_ref = self.ref_price
            self.ref_price = buy_price

            self._log(
                f"{timestamp} BUY: entry={buy_price:.6f}, qty={quantity:.4f}, cash={self.cash:.2f}, open={len(self.positions)}/{self.max_steps}, ref {old_ref:.6f}->{self.ref_price:.6f}")

            self.buy_points.append((timestamp, buy_price))

            if len(self.positions) == self.max_steps:
                self.frozen_capital_dates.append(timestamp)

        # Обновляем капитал
        open_positions_value = sum(pos["quantity"] * close for pos in self.positions)
        current_equity = self.cash + open_positions_value
        self.equity_curve.append((timestamp, current_equity))
        self.capital_history.append((timestamp, self.cash, open_positions_value))
        self.total_capital = current_equity

    def finalize(self, last_close: float) -> Dict:
        close_value = sum(pos["quantity"] * last_close for pos in self.positions)
        final_cash = self.cash + close_value
        final_equity = final_cash

        total_profit = final_equity - self.initial_capital
        profit_pct = (total_profit / self.initial_capital) * 100 if self.initial_capital > 0 else 0

        result = {
            'initial_capital': self.initial_capital,
            'final_equity': final_equity,
            'total_profit': total_profit,
            'profit_pct': profit_pct,
            'max_steps': self.max_steps,
            'step_pct': self.step_pct * 100,
            'avg_step_eur': self.total_capital / self.max_steps,
            'buys_total': self.buys_total,
            'sells_total': self.sells_total,
            'reinvest_count': self.reinvest_count,
            'final_cash': final_cash,
            'final_positions': len(self.positions),
            'max_concurrent_positions': max([len(self.positions) for _, _, _ in self.capital_history])
            if self.capital_history else 0
        }

        self._log(f"\nFINAL: equity={final_equity:.2f}, profit={total_profit:.2f} ({profit_pct:.2f}%)")
        self._log(f"       buys={self.buys_total}, sells={self.sells_total}, reinvest={self.reinvest_count}")

        return result


def run_reinvesting_grid_simulation(
        df: pd.DataFrame,
        initial_capital: float,
        max_steps: int,
        step_pct: float = 0.01,
        verbose: bool = False
) -> Tuple[Dict, pd.DataFrame, ReinvestingGrid]:
    """Запуск старой симуляции"""
    sim = ReinvestingGrid(initial_capital, max_steps, step_pct, verbose)

    first_row = df.iloc[0]
    sim.on_start(df.index[0], first_row['close'])

    for idx, row in df.iterrows():
        sim.process_candle(idx, row['open'], row['high'], row['low'], row['close'])

    result = sim.finalize(df['close'].iloc[-1])
    equity_df = pd.DataFrame(sim.equity_curve, columns=['timestamp', 'equity']).set_index('timestamp')

    return result, equity_df, sim


# -----------------------------
# 4) ИСПРАВЛЕННЫЙ ГРИД СИМУЛЯТОР С ФИКСИРОВАННЫМИ УРОВНЯМИ
# -----------------------------
class FixedLevelGrid:
    """
    Ключевые исправления:
    1. Создает ТОЛЬКО уровни ВНИЗ от начальной цены (0...-max_steps)
    2. Шаг = initial_capital / max_steps (100 EUR при 1500/15)
    3. Покупает ТОЛЬКО когда цена достигает уровня
    """

    def __init__(self, initial_capital: float, max_steps: int, step_pct: float = 0.01, verbose: bool = False):
        self.initial_capital = float(initial_capital)
        self.max_steps = int(max_steps)  # шагов только ВНИЗ
        self.step_pct = float(step_pct)
        self.verbose = bool(verbose)

        # ПРАВИЛЬНЫЙ расчет: весь капитал делится на количество шагов
        self.step_eur = self.initial_capital / self.max_steps

        self.cash = float(initial_capital)
        self.start_price = None
        self.levels = {}  # уровень (отрицательный) -> данные
        self.equity_curve = []
        self.trade_history = []

        self.buys_total = 0
        self.sells_total = 0
        self.reinvest_count = 0

        # Для визуализации
        self.buy_points = []
        self.sell_points = []
        self.capital_history = []
        self.level_prices = []  # цены всех уровней
        self.active_levels = set()

    def _log(self, message: str):
        if self.verbose:
            print(message)

    def _recalculate_step_size(self):
        """Пересчитываем размер шага после реинвестирования"""
        total_capital = self.cash + sum(level["invested"] for level in self.levels.values() if level["invested"] > 0)
        self.step_eur = total_capital / self.max_steps
        self._log(f"  Реинвестирование: total_capital={total_capital:.2f}, новый step_eur={self.step_eur:.2f}")

    def on_start(self, timestamp, start_price: float):
        """Инициализация - создаем уровни ТОЛЬКО ВНИЗ"""
        self.start_price = float(start_price)

        # Создаем уровни от 0 до -max_steps (включая 0)
        for i in range(0, -self.max_steps - 1, -1):
            # Цена уровня: start_price * (1 - step_pct)^|i|
            # Например для 1%: level 0 = 145, level -1 = 143.55, level -2 = 142.11 и т.д.
            level_price = self.start_price * ((1 - self.step_pct) ** abs(i))

            # Цена покупки = цена уровня (или чуть ниже для уверенности)
            # Цена продажи = цена покупки + 1%
            buy_price = level_price  # * (1 - self.step_pct * 0.1)  # можно сделать чуть ниже уровня
            sell_price = buy_price * (1 + self.step_pct)

            self.levels[i] = {
                "buy_price": buy_price,
                "sell_price": sell_price,
                "quantity": 0.0,
                "invested": 0.0,
                "active": False,
                "level_price": level_price  # для отладки
            }
            self.level_prices.append((i, level_price))

            self._log(f"  Уровень {i}: цена={level_price:.6f}, покупка={buy_price:.6f}, продажа={sell_price:.6f}")

        self._log(f"START: capital={self.initial_capital:.2f}, steps={self.max_steps}")
        self._log(f"       start_price={self.start_price:.6f}, step_eur={self.step_eur:.2f}")
        self._log(
            f"       создано {len(self.levels)} уровней от {max(self.levels.keys())} до {min(self.levels.keys())}")
        self._log(
            f"       диапазон цен: {self.start_price:.2f} -> {self.start_price * ((1 - self.step_pct) ** self.max_steps):.2f}")

        self.equity_curve.append((timestamp, self.initial_capital))
        self.capital_history.append((timestamp, self.cash, 0.0))

    def process_candle(self, timestamp, open_price: float, high: float, low: float, close: float):
        """Обработка одной свечи"""
        current_price = close

        # 1. Проверяем продажи на активных уровнях
        for level_num, level in list(self.levels.items()):
            if level["active"] and level["quantity"] > 0:
                if high >= level["sell_price"]:
                    # Продаем
                    sell_value = level["quantity"] * level["sell_price"]
                    self.cash += sell_value
                    self.sells_total += 1

                    profit = sell_value - level["invested"]
                    profit_pct = (profit / level["invested"]) * 100

                    trade_record = {
                        'timestamp': timestamp,
                        'type': 'SELL',
                        'level': level_num,
                        'price': level["sell_price"],
                        'entry_price': level["buy_price"],
                        'quantity': level["quantity"],
                        'value': sell_value,
                        'profit': profit,
                        'profit_pct': profit_pct,
                        'cash_after': self.cash,
                        'active_levels': sum(1 for l in self.levels.values() if l["active"])
                    }
                    self.trade_history.append(trade_record)

                    self._log(f"{timestamp} SELL level={level_num}: price={level['sell_price']:.6f}, "
                              f"entry={level['buy_price']:.6f}, profit={profit:.2f} ({profit_pct:.1f}%), "
                              f"cash={self.cash:.2f}")

                    self.sell_points.append((timestamp, level["sell_price"], level_num))

                    # Освобождаем уровень
                    level["quantity"] = 0.0
                    level["invested"] = 0.0
                    level["active"] = False
                    if level_num in self.active_levels:
                        self.active_levels.remove(level_num)

                    # Реинвестируем
                    self._recalculate_step_size()
                    self.reinvest_count += 1

        # 2. Проверяем покупки - ищем самый высокий неактивный уровень, которого достигла цена
        # Идем от уровня 0 вниз до -max_steps
        for level_num in range(0, -self.max_steps - 1, -1):
            level = self.levels[level_num]

            if not level["active"] and self.cash >= self.step_eur:
                # Проверяем, коснулась ли цена уровня покупки
                if low <= level["buy_price"]:
                    # Покупаем на ЭТОМ уровне
                    quantity = self.step_eur / level["buy_price"]
                    self.cash -= self.step_eur

                    level["quantity"] = quantity
                    level["invested"] = self.step_eur
                    level["active"] = True
                    self.active_levels.add(level_num)
                    self.buys_total += 1

                    trade_record = {
                        'timestamp': timestamp,
                        'type': 'BUY',
                        'level': level_num,
                        'price': level["buy_price"],
                        'quantity': quantity,
                        'value': self.step_eur,
                        'cash_after': self.cash,
                        'active_levels': len(self.active_levels)
                    }
                    self.trade_history.append(trade_record)

                    self._log(f"{timestamp} BUY level={level_num}: price={level['buy_price']:.6f}, "
                              f"qty={quantity:.4f}, cash={self.cash:.2f}, active={len(self.active_levels)}/{self.max_steps}")

                    self.buy_points.append((timestamp, level["buy_price"], level_num))

                    # Прерываем цикл - купили на одном уровне
                    break

        # 3. Обновляем капитал
        invested_value = sum(level["quantity"] * current_price for level in self.levels.values() if level["active"])
        current_equity = self.cash + invested_value
        self.equity_curve.append((timestamp, current_equity))

        # 4. Записываем историю распределения капитала
        self.capital_history.append((timestamp, self.cash, invested_value))

    def finalize(self, last_close: float) -> Dict:
        """Завершение симуляции - закрываем все позиции"""
        # Закрываем все позиции по последней цене
        total_close_value = 0
        for level in self.levels.values():
            if level["active"]:
                close_value = level["quantity"] * last_close
                total_close_value += close_value

        final_cash = self.cash + total_close_value
        final_equity = final_cash

        # Рассчитываем прибыль
        total_profit = final_equity - self.initial_capital
        profit_pct = (total_profit / self.initial_capital) * 100 if self.initial_capital > 0 else 0

        # Статистика по уровням
        active_levels = [l for l in self.levels.values() if l["active"]]
        avg_level = np.mean([k for k, v in self.levels.items() if v["active"]]) if active_levels else 0

        result = {
            'initial_capital': self.initial_capital,
            'final_equity': final_equity,
            'total_profit': total_profit,
            'profit_pct': profit_pct,
            'max_steps': self.max_steps,
            'step_pct': self.step_pct * 100,
            'avg_step_eur': self.step_eur,
            'buys_total': self.buys_total,
            'sells_total': self.sells_total,
            'reinvest_count': self.reinvest_count,
            'final_cash': final_cash,
            'active_levels': len(active_levels),
            'max_active_levels': max([sum(1 for l in self.levels.values() if l["active"])
                                      for ts, cash, inv in self.capital_history]) if self.capital_history else 0,
            'avg_active_level': avg_level,
            'level_range': f"{min(self.levels.keys())} to {max(self.levels.keys())}"
        }

        self._log(f"\nFINAL: equity={final_equity:.2f}, profit={total_profit:.2f} ({profit_pct:.2f}%)")
        self._log(f"       buys={self.buys_total}, sells={self.sells_total}, reinvest={self.reinvest_count}")
        self._log(f"       активных уровней: {len(active_levels)}")

        return result


def run_fixed_level_grid_simulation(
        df: pd.DataFrame,
        initial_capital: float,
        max_steps: int,
        step_pct: float = 0.01,
        verbose: bool = False
) -> Tuple[Dict, pd.DataFrame, FixedLevelGrid]:
    """Запуск симуляции с фиксированными уровнями"""
    sim = FixedLevelGrid(initial_capital, max_steps, step_pct, verbose)

    # Начинаем с первой свечи
    first_row = df.iloc[0]
    sim.on_start(df.index[0], first_row['close'])

    # Обрабатываем все свечи
    for idx, row in df.iterrows():
        sim.process_candle(idx, row['open'], row['high'], row['low'], row['close'])

    # Завершаем симуляцию
    result = sim.finalize(df['close'].iloc[-1])

    # Создаем DataFrame с историей капитала
    equity_df = pd.DataFrame(sim.equity_curve, columns=['timestamp', 'equity']).set_index('timestamp')

    return result, equity_df, sim


# -----------------------------
# 5) ВИЗУАЛИЗАЦИЯ ДЛЯ ФИКСИРОВАННЫХ УРОВНЕЙ
# -----------------------------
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
    print(f"Финальные активные уровни: {result['active_levels']}")

    if sim.trade_history:
        print("\nПОСЛЕДНИЕ 10 СДЕЛОК:")
        trades_df = pd.DataFrame(sim.trade_history[-10:])
        if 'level' in trades_df.columns:
            print(trades_df[['timestamp', 'type', 'level', 'price', 'profit', 'profit_pct']].to_string(index=False))
        else:
            print(trades_df.to_string(index=False))


# -----------------------------
# 6) ВИЗУАЛИЗАЦИЯ ДЛЯ СТАРОЙ ВЕРСИИ
# -----------------------------
def plot_trading_results(
        df: pd.DataFrame,
        sim: ReinvestingGrid,
        result: Dict,
        title: str = "Grid Trading Results"
):
    """Визуализация результатов для старой версии"""
    fig = plt.figure(figsize=(16, 12))

    # 1. График цены с точками покупки/продажи
    ax1 = plt.subplot(4, 1, 1)
    ax1.plot(df.index, df['close'], label='Цена', color='blue', alpha=0.6, linewidth=1)

    # Покупки (зеленые)
    if sim.buy_points:
        buy_times, buy_prices = zip(*sim.buy_points)
        ax1.scatter(buy_times, buy_prices, color='green', s=30, label=f'Покупки ({len(buy_times)})',
                    marker='^', alpha=0.8, zorder=5)

    # Продажи (красные)
    if sim.sell_points:
        sell_times, sell_prices = zip(*sim.sell_points)
        ax1.scatter(sell_times, sell_prices, color='red', s=30, label=f'Продажи ({len(sell_times)})',
                    marker='v', alpha=0.8, zorder=5)

    ax1.set_title(f'{title}\nПрибыль: {result["total_profit"]:.2f} ({result["profit_pct"]:.2f}%) | '
                  f'Шаги: {result["max_steps"]} | Реинвестов: {result["reinvest_count"]}')
    ax1.set_ylabel('Цена')
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc='best')
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d\n%H:%M"))

    # 2. График капитала
    ax2 = plt.subplot(4, 1, 2, sharex=ax1)
    equity_times, equity_values = zip(*sim.equity_curve)
    ax2.plot(equity_times, equity_values, label='Общий капитал', color='purple', linewidth=2)
    ax2.axhline(y=sim.initial_capital, color='gray', linestyle='--', alpha=0.5, label='Начальный капитал')

    # Области замороженного капитала
    if sim.frozen_capital_dates:
        for freeze_time in sim.frozen_capital_dates:
            ax2.axvline(x=freeze_time, color='orange', alpha=0.3, linestyle=':', linewidth=1)

    ax2.set_ylabel('Капитал (EUR)')
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc='best')

    # 3. График распределения капитала (кэш vs инвестировано)
    ax3 = plt.subplot(4, 1, 3, sharex=ax1)
    if sim.capital_history:
        cap_times, cap_cash, cap_invested = zip(*sim.capital_history)
        ax3.stackplot(cap_times, cap_cash, cap_invested,
                      labels=['Свободные средства', 'Инвестировано'],
                      colors=['lightgreen', 'lightblue'], alpha=0.7)

    ax3.set_ylabel('Распределение капитала')
    ax3.grid(True, alpha=0.3)
    ax3.legend(loc='best')

    # 4. График количества открытых позиций
    ax4 = plt.subplot(4, 1, 4, sharex=ax1)

    if sim.capital_history:
        # Создаем временной ряд для открытых позиций
        pos_counts = []
        time_points = []

        # Используем капитал как прокси
        for ts, cash, invested in sim.capital_history:
            time_points.append(ts)
            # Примерное количество позиций = инвестировано / step_eur
            pos_counts.append(invested / sim.step_eur if sim.step_eur > 0 else 0)

        ax4.plot(time_points, pos_counts, label='Открытые позиции',
                 color='brown', linewidth=1)
        ax4.fill_between(time_points, 0, pos_counts,
                         alpha=0.3, color='brown')

    ax4.set_xlabel('Время')
    ax4.set_ylabel('Открытые позиции')
    ax4.grid(True, alpha=0.3)
    ax4.legend(loc='best')

    max_pos = result.get('max_concurrent_positions', 0)
    ax4.axhline(y=max_pos, color='red', linestyle='--', alpha=0.5,
                label=f'Макс: {max_pos}/{result["max_steps"]}')
    ax4.set_ylim(0, result["max_steps"] + 1)

    # Форматирование осей X
    for ax in [ax1, ax2, ax3, ax4]:
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d\n%H:%M"))

    plt.tight_layout()
    plt.show()


# -----------------------------
# 7) ВИЗУАЛИЗАЦИЯ УРОВНЕЙ ВОЛАТИЛЬНОСТИ
# -----------------------------
def plot_levels_scatter_auto(ev: pd.DataFrame, title: str, pad=1):
    """Визуализация уровней для анализа"""
    if len(ev) == 0:
        print("Нет событий для отображения")
        return

    ymin = int(ev["level"].min()) - pad
    ymax = int(ev["level"].max()) + pad

    up = ev[ev["dir"] == 1]
    dn = ev[ev["dir"] == -1]

    fig, ax = plt.subplots(figsize=(16, 6))
    ax.scatter(dn.index, dn["level"], s=15, alpha=0.9, label="DOWN (-1%)", color='red')
    ax.scatter(up.index, up["level"], s=15, alpha=0.9, label="UP (+1%)", color='green')

    ax.set_title(title)
    ax.set_ylabel("Уровень (шаги по 1%)")
    ax.set_ylim(ymin - 0.5, ymax + 0.5)
    ax.set_yticks(list(range(ymin, ymax + 1, 1)))
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left")

    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d\n%H:%M"))
    fig.autofmt_xdate()

    plt.tight_layout()
    plt.show()


# -----------------------------
# 8) CLI ИНТЕРФЕЙС ДЛЯ ФИКСИРОВАННЫХ УРОВНЕЙ
# -----------------------------
def _read_float(prompt: str, default=None, min_val=None) -> float:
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


def _normalize_step_pct(x: float) -> float:
    if x >= 1.0:
        x = x / 100.0
    return x


def cli_loop(df: pd.DataFrame):
    """Основной цикл командной строки"""
    print("\n" + "=" * 60)
    print("ГРИД ТРЕЙДИНГ С ФИКСИРОВАННЫМИ УРОВНЯМИ")
    print("=" * 60)
    print("\nКоманды:")
    print("  1 = Запустить тест с фиксированными уровнями (НОВАЯ)")
    print("  2 = Сравнить разные настройки уровней")
    print("  3 = Показать уровни волатильности")
    print("  4 = Старая версия (скользящая)")
    print("  q = Выход\n")

    while True:
        cmd = input("Введите команду (1/2/3/4/q): ").strip().lower()

        if cmd in ("q", "quit", "exit"):
            print("Выход из программы")
            break

        elif cmd == "1":
            print("\n" + "-" * 40)
            print("ФИКСИРОВАННЫЕ УРОВНИ ГРИД-СТРАТЕГИИ")
            print("-" * 40)

            initial_capital = _read_float("Начальный капитал в EUR (например 1500): ", min_val=10.0)
            max_steps = _read_int("Количество шагов в каждую сторону (например 15): ", min_val=1, max_val=50)

            step_pct_input = _read_float("Размер шага в % (например 1 для 1% или 0.01): ",
                                         default=1.0, min_val=0.01)
            step_pct = _normalize_step_pct(step_pct_input)

            verbose = input("Подробный вывод? (y/N): ").strip().lower() == 'y'

            print(f"\nЗапуск симуляции...")
            print(f"Капитал: {initial_capital:.2f} EUR")
            print(f"Уровни: {max_steps} вниз и {max_steps} вверх")
            print(f"Всего уровней: {2 * max_steps + 1}")
            print(f"Размер шага: ~{initial_capital / (2 * max_steps):.2f} EUR")
            print(f"Процент шага: {step_pct * 100:.2f}%")
            print("-" * 40)

            # Запускаем симуляцию с фиксированными уровнями
            result, equity_df, sim = run_fixed_level_grid_simulation(
                df, initial_capital, max_steps, step_pct, verbose
            )

            # Визуализируем результаты
            plot_fixed_level_results(
                df, sim, result,
                title=f"Фиксированные уровни: {initial_capital} EUR, ±{max_steps} шагов"
            )

            # Сохраняем результаты
            pd.DataFrame([result]).to_csv("fixed_grid_result.csv", index=False)
            equity_df.to_csv("fixed_grid_equity_curve.csv")

            if sim.trade_history:
                trades_df = pd.DataFrame(sim.trade_history)
                trades_df.to_csv("fixed_grid_trade_history.csv", index=False)
                print(f"\nРезультаты сохранены в файлы:")
                print(f"  - fixed_grid_result.csv")
                print(f"  - fixed_grid_equity_curve.csv")
                print(f"  - fixed_grid_trade_history.csv ({len(trades_df)} сделок)")

        elif cmd == "2":
            print("\n" + "-" * 40)
            print("СРАВНЕНИЕ РАЗНЫХ НАСТРОЕК УРОВНЕЙ")
            print("-" * 40)

            capital = _read_float("Капитал для тестов (например 1500): ", min_val=10.0)
            step_pct_input = _read_float("Размер шага в %: ", default=1.0, min_val=0.01)
            step_pct = _normalize_step_pct(step_pct_input)

            print("\nТестируем разные количества уровней...")

            results = []
            step_counts = [5, 10, 15, 20, 25, 30]

            for steps in step_counts:
                print(f"  Тестируем ±{steps} уровней...", end=" ")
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
            fig, axes = plt.subplots(2, 2, figsize=(14, 10))

            # График прибыльности
            axes[0, 0].bar(results_df['max_steps'].astype(str), results_df['profit_pct'],
                           color='skyblue', edgecolor='black')
            axes[0, 0].set_title('Прибыльность от количества уровней')
            axes[0, 0].set_xlabel('Уровней в каждую сторону')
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
            axes[0, 1].set_xlabel('Уровней в каждую сторону')
            axes[0, 1].set_ylabel('Количество сделок')
            axes[0, 1].legend()
            axes[0, 1].grid(True, alpha=0.3)

            # График максимальных активных уровней
            axes[1, 0].bar(results_df['max_steps'].astype(str), results_df['max_active_levels'],
                           color='orange', edgecolor='black')
            axes[1, 0].set_title('Максимум активных уровней')
            axes[1, 0].set_xlabel('Уровней в каждую сторону')
            axes[1, 0].set_ylabel('Активных уровней')
            axes[1, 0].grid(True, alpha=0.3, axis='y')

            # График реинвестирований
            axes[1, 1].bar(results_df['max_steps'].astype(str), results_df['reinvest_count'],
                           color='purple', edgecolor='black')
            axes[1, 1].set_title('Количество реинвестирований')
            axes[1, 1].set_xlabel('Уровней в каждую сторону')
            axes[1, 1].set_ylabel('Реинвестирований')
            axes[1, 1].grid(True, alpha=0.3, axis='y')

            plt.tight_layout()
            plt.show()

            results_df.to_csv("fixed_grid_comparison.csv", index=False)
            print(f"\nРезультаты сравнения сохранены в fixed_grid_comparison.csv")

        elif cmd == "3":
            print("\n" + "-" * 40)
            print("АНАЛИЗ УРОВНЕЙ ВОЛАТИЛЬНОСТИ")
            print("-" * 40)

            step_pct_input = _read_float("Размер шага в % для анализа: ", default=1.0, min_val=0.01)
            step_pct = _normalize_step_pct(step_pct_input)

            ev = compute_step_events_and_levels(df["close"], step_pct=step_pct)

            print(f"\nСтатистика уровней ({step_pct * 100:.2f}% шаг):")
            print(f"  Всего событий: {len(ev)}")
            print(f"  Минимальный уровень: {ev['level'].min()}")
            print(f"  Максимальный уровень: {ev['level'].max()}")
            print(f"  Среднее абсолютное значение: {ev['level'].abs().mean():.2f}")

            level_counts = ev['level'].value_counts().sort_index()
            print(f"\nРаспределение по уровням:")
            for level, count in level_counts.items():
                print(f"  Уровень {level:3d}: {count:4d} событий")

            # Визуализация
            plot_levels_scatter_auto(
                ev,
                title=f"Анализ уровней | Шаг: {step_pct * 100}% | Событий: {len(ev)}",
                pad=1
            )

        elif cmd == "4":
            # Простая реализация старой версии
            print("\n" + "=" * 40)
            print("УПРОЩЕННАЯ СТАРАЯ ВЕРСИЯ - СКОЛЬЗЯЩАЯ")
            print("=" * 40)

            initial_capital = _read_float("Начальный капитал в EUR (например 1500): ", min_val=10.0)
            max_steps = _read_int("Максимум шагов (например 15): ", min_val=1, max_val=100)

            step_pct_input = _read_float("Размер шага в % (например 1 для 1% или 0.01): ",
                                         default=1.0, min_val=0.01)
            step_pct = _normalize_step_pct(step_pct_input)

            verbose = input("Подробный вывод? (y/N): ").strip().lower() == 'y'

            print(f"\nЗапуск старой симуляции...")
            print(f"Капитал: {initial_capital:.2f} EUR")
            print(f"Шаги: {max_steps}")
            print(f"Размер шага: ~{initial_capital / max_steps:.2f} EUR")
            print(f"Процент шага: {step_pct * 100:.2f}%")
            print("-" * 40)

            # Используем старый класс ReinvestingGrid
            result, equity_df, sim = run_reinvesting_grid_simulation(
                df, initial_capital, max_steps, step_pct, verbose
            )

            # Визуализируем результаты
            plot_trading_results(
                df, sim, result,
                title=f"Скользящая стратегия: {initial_capital} EUR, {max_steps} шагов"
            )

            # Сохраняем результаты
            pd.DataFrame([result]).to_csv("old_grid_result.csv", index=False)
            equity_df.to_csv("old_grid_equity_curve.csv")

            if sim.trade_history:
                trades_df = pd.DataFrame(sim.trade_history)
                trades_df.to_csv("old_grid_trade_history.csv", index=False)
                print(f"\nРезультаты сохранены в файлы:")
                print(f"  - old_grid_result.csv")
                print(f"  - old_grid_equity_curve.csv")
                print(f"  - old_grid_trade_history.csv ({len(trades_df)} сделок)")

        else:
            print("Неизвестная команда. Используйте 1, 2, 3, 4 или q.")


# -----------------------------
# 9) ОСНОВНАЯ ФУНКЦИЯ
# -----------------------------
def main():
    """Основная функция программы"""
    print("=" * 60)
    print("ГРИД ТРЕЙДИНГ АНАЛИЗЕР v4.0 - ФИКСИРОВАННЫЕ УРОВНИ")
    print("=" * 60)

    exchange_id = "binance"
    symbol = "SOL/USDT"
    timeframe = "1m"

    # Запрос даты начала у пользователя
    print("\nУкажите дату начала в формате ГГГГ-ММ-ДД")
    print("Пример: 2025-11-14")
    start_date = input("Дата начала: ").strip()

    # Запрос даты окончания
    print("\nУкажите дату окончания:")
    print("  - Введите конкретную дату (например: 2025-12-13)")
    print("  - Или введите 'live' для продолжения до текущего момента")
    end_input = input("Дата окончания или 'live': ").strip().lower()

    # Формируем строки дат
    start_iso = f"{start_date}T00:00:00Z"

    if end_input == "live":
        # Используем текущее время для LIVE режима
        now_utc = datetime.datetime.now(datetime.timezone.utc)
        end_iso = now_utc.strftime("%Y-%m-%dT%H:%M:%SZ")
        print(f"\nLIVE режим: данные будут загружены до текущего момента")
    else:
        end_iso = f"{end_input}T00:00:00Z"
        print(f"\nИсторический режим: данные за указанный период")

    print(f"\nЗагрузка данных...")
    print(f"  Биржа: {exchange_id}")
    print(f"  Пара: {symbol}")
    print(f"  Таймфрейм: {timeframe}")
    print(f"  Период: {start_iso} - {end_iso}")

    df = fetch_ohlcv_between(
        exchange_id=exchange_id,
        symbol=symbol,
        timeframe=timeframe,
        start_iso=start_iso,
        end_iso=end_iso,
        limit_per_call=1000,
        pause=0.12,
    )

    if len(df) == 0:
        raise RuntimeError("Не удалось загрузить данные")

    print(f"\nЗагружено {len(df)} свечей:")
    print(f"  Начало: {df.index[0]}")
    print(f"  Конец:  {df.index[-1]}")
    print(f"  Диапазон цены: {df['close'].min():.2f} - {df['close'].max():.2f}")
    print(f"  Волатильность (std): {df['close'].pct_change().std() * 100:.2f}%")

    # Сохраняем с разными именами файлов в зависимости от режима
    if end_input == "live":
        filename = f"ohlcv_{start_date}_to_live.csv"
    else:
        filename = f"ohlcv_{start_date}_to_{end_input}.csv"

    df.to_csv(filename)
    print(f"\nДанные сохранены в {filename}")

    cli_loop(df)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\nПрограмма прервана пользователем")
    except Exception as e:
        print(f"\nОшибка: {e}")
        import traceback

        traceback.print_exc()