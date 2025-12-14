# simulators.py
import numpy as np
import pandas as pd
import datetime
from typing import Dict, Tuple




class FixedLevelGrid:
    """
    Улучшенная версия с поддержкой:
    1. До 200 уровней
    2. Выбор базового уровня (смещение)
    3. Разные режимы расстояний между уровнями
    4. Управление рисками
    5. Расширенная статистика
    """

    def __init__(self, initial_capital: float, max_steps: int, step_pct: float = 0.01,
                 base_level_offset: int = 0, level_spacing_mode: str = "fixed",
                 reinvest_mode: int = 1, max_drawdown_limit: float = 0.2,
                 take_profit_pct: float = None, stop_loss_pct: float = None,
                 verbose: bool = False):
        """
        Параметры:
        - initial_capital: начальный капитал
        - max_steps: максимальное количество уровней (до 200)
        - step_pct: размер шага в процентах (0.01 = 1%)
        - base_level_offset: смещение базового уровня от стартовой цены
        - level_spacing_mode: режим расстояния ("fixed", "dynamic", "logarithmic")
        - reinvest_mode: режим реинвестирования (1-3)
        - max_drawdown_limit: максимальная просадка (0.2 = 20%)
        - take_profit_pct: тейк-профит в процентах
        - stop_loss_pct: стоп-лосс в процентах
        - verbose: подробный вывод
        """
        # Базовые параметры
        self.initial_capital = float(initial_capital)
        self.max_steps = min(int(max_steps), 200)  # Ограничение до 200 уровней
        self.step_pct = float(step_pct)
        self.verbose = bool(verbose)

        # Расширенные параметры
        self.base_level_offset = int(base_level_offset)
        self.level_spacing_mode = level_spacing_mode
        self.reinvest_mode = reinvest_mode
        self.max_drawdown_limit = float(max_drawdown_limit)
        self.take_profit_pct = float(take_profit_pct) if take_profit_pct else None
        self.stop_loss_pct = float(stop_loss_pct) if stop_loss_pct else None

        # Расчет размера шага с учетом режима реинвестирования
        if self.reinvest_mode == 1:
            # Стандартный: весь капитал делится на уровни
            self.base_step_eur = self.initial_capital / self.max_steps if self.max_steps > 0 else 0
        elif self.reinvest_mode == 2:
            # Консервативный: 80% капитала для уровней, 20% резерв
            self.base_step_eur = (self.initial_capital * 0.8) / self.max_steps if self.max_steps > 0 else 0
        else:
            # Агрессивный: 100% капитала + увеличивается при реинвестировании
            self.base_step_eur = self.initial_capital / self.max_steps if self.max_steps > 0 else 0

        self.step_eur = self.base_step_eur
        self.cash = float(initial_capital)
        self.start_price = None
        self.base_price = None

        # Структуры данных
        self.levels = {}  # уровень -> данные
        self.equity_curve = []
        self.trade_history = []

        # Статистика
        self.buys_total = 0
        self.sells_total = 0
        self.reinvest_count = 0
        self.total_trade_profit = 0.0
        self.max_capacity_used = 0.0
        self.max_equity = self.initial_capital
        self.min_equity = self.initial_capital

        # Для визуализации
        self.buy_points = []
        self.sell_points = []
        self.capital_history = []
        self.level_prices = []
        self.active_levels = set()

        # Управление рисками
        self.stop_triggered = False
        self.stop_reason = None

    def _log(self, message: str):
        """Логирование с таймстампом"""
        if self.verbose:
            timestamp = datetime.datetime.now().strftime("%H:%M:%S")
            print(f"[{timestamp}] {message}")

    def _calculate_level_prices(self, start_price: float):
        """Расчет цен уровней с учетом всех параметров"""
        # Расчет базовой цены с учетом смещения
        if self.base_level_offset < 0:
            # Базовый уровень ниже начальной цены
            self.base_price = start_price * ((1 - self.step_pct) ** abs(self.base_level_offset))
        elif self.base_level_offset > 0:
            # Базовый уровень выше начальной цены
            self.base_price = start_price * ((1 + self.step_pct) ** self.base_level_offset)
        else:
            # Без смещения
            self.base_price = start_price

        self.level_prices = []

        # 1. Уровни ВНИЗ от базового
        steps_down = np.arange(0, self.max_steps + 1)

        if self.level_spacing_mode == "fixed":
            multipliers_down = (1 - self.step_pct) ** steps_down
        elif self.level_spacing_mode == "dynamic":
            # Динамическое: увеличиваем шаг с расстоянием
            multipliers_down = np.exp(-steps_down * self.step_pct * (1 + steps_down * 0.01))
        else:  # "logarithmic"
            # Логарифмическое: более частые уровни у цены
            multipliers_down = 1 - np.log1p(steps_down * self.step_pct * 10) * 0.1

        prices_down = self.base_price * multipliers_down

        for i, price in enumerate(prices_down):
            level_num = -i
            buy_price = price * (1 - self.step_pct * 0.05)  # Немного ниже для уверенности
            sell_price = buy_price * (1 + self.step_pct)

            self.levels[level_num] = {
                "buy_price": buy_price,
                "sell_price": sell_price,
                "quantity": 0.0,
                "invested": 0.0,
                "active": False,
                "level_price": price,
                "is_upper_level": False
            }
            self.level_prices.append((level_num, price))

        # 2. Уровни ВВЕРХ от базового (опционально, до 10 уровней)
        if self.max_steps >= 10:
            steps_up = np.arange(1, min(self.max_steps // 2, 10) + 1)

            if self.level_spacing_mode == "fixed":
                multipliers_up = (1 + self.step_pct) ** steps_up
            elif self.level_spacing_mode == "dynamic":
                multipliers_up = np.exp(steps_up * self.step_pct * (1 + steps_up * 0.01))
            else:
                multipliers_up = 1 + np.log1p(steps_up * self.step_pct * 10) * 0.1

            prices_up = self.base_price * multipliers_up

            for i, price in enumerate(prices_up):
                level_num = i + 1
                sell_price = price * (1 + self.step_pct * 0.05)  # Немного выше
                buy_price = sell_price / (1 + self.step_pct)

                self.levels[level_num] = {
                    "buy_price": buy_price,
                    "sell_price": sell_price,
                    "quantity": 0.0,
                    "invested": 0.0,
                    "active": False,
                    "level_price": price,
                    "is_upper_level": True
                }
                self.level_prices.append((level_num, price))

    def on_start(self, timestamp, start_price: float):
        """Инициализация симуляции"""
        self.start_price = float(start_price)

        self._calculate_level_prices(self.start_price)

        # Расчет ожидаемого диапазона
        min_price_level = min(self.level_prices, key=lambda x: x[1])
        max_price_level = max(self.level_prices, key=lambda x: x[1])
        price_range_pct = ((max_price_level[1] - min_price_level[1]) / self.start_price) * 100

        self._log(f"\n{'=' * 60}")
        self._log(f"СТАРТ СИМУЛЯЦИИ")
        self._log(f"{'=' * 60}")
        self._log(f"  Капитал: {self.initial_capital:.2f} EUR")
        self._log(f"  Уровней: {self.max_steps} (вниз) + {len([l for l in self.levels if l > 0])} (вверх)")
        self._log(f"  Стартовая цена: {self.start_price:.6f}")
        self._log(f"  Базовая цена (смещение {self.base_level_offset}): {self.base_price:.6f}")
        self._log(f"  Режим расстояния: {self.level_spacing_mode}")
        self._log(f"  Шаг: {self.step_pct * 100:.2f}%")
        self._log(f"  Размер ордера: {self.step_eur:.2f} EUR")
        self._log(
            f"  Диапазон цен: {min_price_level[1]:.4f} - {max_price_level[1]:.4f} ({price_range_pct:.1f}% диапазон)")

        if self.take_profit_pct:
            self._log(f"  Тейк-профит: +{self.take_profit_pct * 100:.1f}%")
        if self.stop_loss_pct:
            self._log(f"  Стоп-лосс: -{self.stop_loss_pct * 100:.1f}%")
        if self.max_drawdown_limit < 1.0:
            self._log(f"  Макс. просадка: {self.max_drawdown_limit * 100:.1f}%")

        if self.verbose and len(self.level_prices) > 15:
            self._log(f"\n  Первые 5 уровней:")
            for level_num, price in sorted(self.level_prices)[:5]:
                level = self.levels[level_num]
                self._log(
                    f"    Уровень {level_num:3d}: цена={price:.6f}, покупка={level['buy_price']:.6f}, продажа={level['sell_price']:.6f}")

            self._log(f"  ...")

            self._log(f"\n  Последние 5 уровней:")
            for level_num, price in sorted(self.level_prices)[-5:]:
                level = self.levels[level_num]
                self._log(
                    f"    Уровень {level_num:3d}: цена={price:.6f}, покупка={level['buy_price']:.6f}, продажа={level['sell_price']:.6f}")

        self.equity_curve.append((timestamp, self.initial_capital))
        self.capital_history.append((timestamp, self.cash, 0.0))

    def _recalculate_step_size(self):
        """Пересчет размера ордера при реинвестировании"""
        total_capital = self.cash + sum(l["invested"] for l in self.levels.values() if l["active"])

        if self.reinvest_mode == 1:
            # Стандартный: общий капитал / уровни
            self.step_eur = total_capital / self.max_steps
        elif self.reinvest_mode == 2:
            # Консервативный: только 80% капитала для ордеров
            self.step_eur = (total_capital * 0.8) / self.max_steps
        else:
            # Агрессивный: увеличиваем размер ордера на 5% после каждого реинвестирования
            growth_factor = 1.05 ** self.reinvest_count
            self.step_eur = min(self.base_step_eur * growth_factor, total_capital / self.max_steps)

        self._log(f"  Реинвестирование #{self.reinvest_count}: новый размер ордера = {self.step_eur:.2f} EUR")

    def _check_risk_limits(self, current_equity: float, timestamp):
        """Проверка ограничений риска"""
        # Обновляем максимум и минимум капитала
        self.max_equity = max(self.max_equity, current_equity)
        self.min_equity = min(self.min_equity, current_equity)

        # Расчет текущей просадки
        if self.max_equity > 0:
            current_drawdown = (self.max_equity - current_equity) / self.max_equity
        else:
            current_drawdown = 0

        # Проверка лимита просадки
        if current_drawdown >= self.max_drawdown_limit:
            self.stop_triggered = True
            self.stop_reason = f"Достигнут лимит просадки: {current_drawdown * 100:.1f}%"
            self._log(f"СТОП: {self.stop_reason}")
            return True

        # Проверка тейк-профита
        if self.take_profit_pct and current_equity >= self.initial_capital * (1 + self.take_profit_pct):
            self.stop_triggered = True
            profit_pct = ((current_equity - self.initial_capital) / self.initial_capital) * 100
            self.stop_reason = f"Достигнут тейк-профит: +{profit_pct:.1f}%"
            self._log(f"СТОП: {self.stop_reason}")
            return True

        # Проверка стоп-лосса
        if self.stop_loss_pct and current_equity <= self.initial_capital * (1 - self.stop_loss_pct):
            self.stop_triggered = True
            loss_pct = ((self.initial_capital - current_equity) / self.initial_capital) * 100
            self.stop_reason = f"Достигнут стоп-лосс: -{loss_pct:.1f}%"
            self._log(f"СТОП: {self.stop_reason}")
            return True

        return False

    def process_candle(self, timestamp, open_price: float, high: float, low: float, close: float):
        """Обработка одной свечи"""
        if self.stop_triggered:
            return

        current_price = close

        # 1. ПРОВЕРКА ПРОДАЖ на активных уровнях
        levels_to_remove = []
        for level_num, level in list(self.levels.items()):
            if level["active"] and level["quantity"] > 0:
                # Для верхних уровней продажа срабатывает когда цена падает до buy_price
                # Для нижних уровней продажа срабатывает когда цена растет до sell_price
                if level.get("is_upper_level", False):
                    # Верхний уровень: продаем если цена упала до уровня покупки
                    if low <= level["buy_price"]:
                        sell_price = level["buy_price"]
                        self._execute_sell(timestamp, level_num, level, sell_price)
                        levels_to_remove.append(level_num)
                else:
                    # Нижний уровень: продаем если цена выросла до уровня продажи
                    if high >= level["sell_price"]:
                        sell_price = level["sell_price"]
                        self._execute_sell(timestamp, level_num, level, sell_price)
                        levels_to_remove.append(level_num)

        # Удаляем обработанные уровни
        for level_num in levels_to_remove:
            if level_num in self.active_levels:
                self.active_levels.remove(level_num)
            self.levels[level_num]["active"] = False
            self.levels[level_num]["quantity"] = 0.0
            self.levels[level_num]["invested"] = 0.0

        # 2. ПРОВЕРКА ПОКУПОК
        # Сортируем уровни: сначала ближайшие к цене
        available_levels = []
        for level_num, level in self.levels.items():
            if not level["active"] and self.cash >= self.step_eur:
                # Определяем, достигнута ли цена уровня
                is_price_reached = False
                price_diff = abs(current_price - level["buy_price"]) / current_price

                if level.get("is_upper_level", False):
                    # Верхний уровень: покупаем если цена упала до него
                    if high >= level["buy_price"] >= low:
                        is_price_reached = True
                else:
                    # Нижний уровень: покупаем если цена упала до него
                    if low <= level["buy_price"]:
                        is_price_reached = True

                if is_price_reached:
                    available_levels.append((level_num, level, price_diff))

        # Сортируем по близости к текущей цене
        available_levels.sort(key=lambda x: x[2])

        # Покупаем на ближайшем доступном уровне
        if available_levels and self.cash >= self.step_eur:
            level_num, level, _ = available_levels[0]
            self._execute_buy(timestamp, level_num, level)

        # 3. ОБНОВЛЕНИЕ КАПИТАЛА
        invested_value = sum(level["quantity"] * current_price for level in self.levels.values() if level["active"])
        current_equity = self.cash + invested_value
        self.equity_curve.append((timestamp, current_equity))

        # 4. ЗАПИСЬ ИСТОРИИ
        self.capital_history.append((timestamp, self.cash, invested_value))

        # 5. ПРОВЕРКА РИСКОВ
        if self._check_risk_limits(current_equity, timestamp):
            self.stop_triggered = True

    def _execute_buy(self, timestamp, level_num, level):
        """Выполнение покупки"""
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
            'active_levels': len(self.active_levels),
            'upper_level': level.get("is_upper_level", False)
        }
        self.trade_history.append(trade_record)

        self._log(f"{timestamp} BUY level={level_num}: price={level['buy_price']:.6f}, "
                  f"qty={quantity:.4f}, cash={self.cash:.2f}, active={len(self.active_levels)}")

        self.buy_points.append((timestamp, level["buy_price"], level_num))

        # Обновляем максимальную загрузку
        current_capacity = sum(l["invested"] for l in self.levels.values() if l["active"]) / self.initial_capital
        self.max_capacity_used = max(self.max_capacity_used, current_capacity)

    def _execute_sell(self, timestamp, level_num, level, sell_price):
        """Выполнение продажи"""
        sell_value = level["quantity"] * sell_price
        self.cash += sell_value
        self.sells_total += 1

        profit = sell_value - level["invested"]
        profit_pct = (profit / level["invested"]) * 100 if level["invested"] > 0 else 0
        self.total_trade_profit += profit

        trade_record = {
            'timestamp': timestamp,
            'type': 'SELL',
            'level': level_num,
            'price': sell_price,
            'entry_price': level["buy_price"],
            'quantity': level["quantity"],
            'value': sell_value,
            'profit': profit,
            'profit_pct': profit_pct,
            'cash_after': self.cash,
            'active_levels': len(self.active_levels) - 1,
            'upper_level': level.get("is_upper_level", False)
        }
        self.trade_history.append(trade_record)

        self._log(f"{timestamp} SELL level={level_num}: price={sell_price:.6f}, "
                  f"entry={level['buy_price']:.6f}, profit={profit:.2f} ({profit_pct:.1f}%), "
                  f"cash={self.cash:.2f}")

        self.sell_points.append((timestamp, sell_price, level_num))

        # Реинвестируем
        self.reinvest_count += 1
        self._recalculate_step_size()

    def finalize(self, last_close: float) -> Dict:
        """Завершение симуляции"""
        # Закрываем все позиции по последней цене
        total_close_value = 0
        active_positions = []

        for level_num, level in self.levels.items():
            if level["active"]:
                close_value = level["quantity"] * last_close
                total_close_value += close_value
                active_positions.append({
                    'level': level_num,
                    'entry_price': level["buy_price"],
                    'current_price': last_close,
                    'quantity': level["quantity"],
                    'pnl': close_value - level["invested"],
                    'pnl_pct': ((close_value / level["invested"]) - 1) * 100 if level["invested"] > 0 else 0
                })

        final_cash = self.cash + total_close_value
        final_equity = final_cash

        # Рассчитываем прибыль
        total_profit = final_equity - self.initial_capital
        profit_pct = (total_profit / self.initial_capital) * 100 if self.initial_capital > 0 else 0

        # Статистика по уровням
        active_levels = [l for l in self.levels.values() if l["active"]]
        level_nums = [k for k, v in self.levels.items() if v["active"]]
        avg_level = np.mean(level_nums) if level_nums else 0

        # Расчет дополнительных метрик
        equity_values = [e[1] for e in self.equity_curve]
        returns = np.diff(equity_values) / equity_values[:-1] if len(equity_values) > 1 else [0]

        sharpe_ratio = 0
        if len(returns) > 0 and np.std(returns) > 0:
            # Годовой коэффициент Шарпа (предполагаем дневные данные)
            sharpe_ratio = (np.mean(returns) * np.sqrt(365)) / np.std(returns)

        max_drawdown = 0
        if self.max_equity > 0:
            max_drawdown = ((self.max_equity - self.min_equity) / self.max_equity) * 100

        avg_profit_per_trade = self.total_trade_profit / self.sells_total if self.sells_total > 0 else 0

        # Формируем результат
        result = {
            # Основные результаты
            'initial_capital': self.initial_capital,
            'final_equity': final_equity,
            'total_profit': total_profit,
            'profit_pct': profit_pct,
            'final_cash': final_cash,

            # Параметры стратегии
            'max_steps': self.max_steps,
            'step_pct': self.step_pct * 100,
            'base_level_offset': self.base_level_offset,
            'level_spacing_mode': self.level_spacing_mode,
            'reinvest_mode': self.reinvest_mode,
            'avg_step_eur': self.step_eur,

            # Статистика торговли
            'buys_total': self.buys_total,
            'sells_total': self.sells_total,
            'reinvest_count': self.reinvest_count,
            'active_positions': len(active_levels),
            'max_active_levels': max([sum(1 for l in self.levels.values() if l["active"])
                                      for ts, cash, inv in self.capital_history]) if self.capital_history else 0,

            # Дополнительные метрики
            'avg_active_level': avg_level,
            'level_range': f"{min(self.levels.keys())} to {max(self.levels.keys())}",
            'total_trade_profit': self.total_trade_profit,
            'avg_profit_per_trade': avg_profit_per_trade,
            'max_capacity_used': self.max_capacity_used * 100,
            'sharpe_ratio': sharpe_ratio,
            'max_drawdown': max_drawdown,
            'stop_triggered': self.stop_triggered,
            'stop_reason': self.stop_reason,

            # Информация о рынке
            'start_price': self.start_price,
            'end_price': last_close,
            'price_change_pct': ((last_close - self.start_price) / self.start_price) * 100
        }

        self._log(f"\n{'=' * 60}")
        self._log(f"РЕЗУЛЬТАТЫ СИМУЛЯЦИИ")
        self._log(f"{'=' * 60}")
        self._log(f"  Начальный капитал: {self.initial_capital:.2f} EUR")
        self._log(f"  Финальный капитал: {final_equity:.2f} EUR")
        self._log(f"  Прибыль: {total_profit:+.2f} EUR ({profit_pct:+.2f}%)")
        self._log(f"  Всего сделок: {self.buys_total} покупок, {self.sells_total} продаж")
        self._log(f"  Реинвестирований: {self.reinvest_count}")
        if self.stop_triggered:
            self._log(f"  Симуляция остановлена: {self.stop_reason}")
        self._log(f"  Средняя прибыль на сделку: {avg_profit_per_trade:.2f} EUR")
        self._log(f"  Максимальная просадка: {max_drawdown:.2f}%")
        self._log(f"  Коэффициент Шарпа: {sharpe_ratio:.3f}")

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


def run_advanced_fixed_level_grid_simulation(
        df: pd.DataFrame,
        initial_capital: float,
        max_steps: int,
        step_pct: float = 0.01,
        base_level_offset: int = 0,
        level_spacing_mode: str = "fixed",
        reinvest_mode: int = 1,
        max_drawdown_limit: float = 0.2,
        take_profit_pct: float = None,
        stop_loss_pct: float = None,
        verbose: bool = False
) -> Tuple[Dict, pd.DataFrame, FixedLevelGrid]:
    """Запуск улучшенной симуляции с фиксированными уровнями"""
    sim = FixedLevelGrid(
        initial_capital=initial_capital,
        max_steps=max_steps,
        step_pct=step_pct,
        base_level_offset=base_level_offset,
        level_spacing_mode=level_spacing_mode,
        reinvest_mode=reinvest_mode,
        max_drawdown_limit=max_drawdown_limit,
        take_profit_pct=take_profit_pct,
        stop_loss_pct=stop_loss_pct,
        verbose=verbose
    )

    # Начинаем с первой свечи
    first_row = df.iloc[0]
    sim.on_start(df.index[0], first_row['close'])

    # Обрабатываем все свечи
    for idx, row in df.iterrows():
        sim.process_candle(idx, row['open'], row['high'], row['low'], row['close'])
        if sim.stop_triggered:
            break

    # Завершаем симуляцию
    last_close = df.loc[sim.equity_curve[-1][0]]['close'] if sim.equity_curve else df['close'].iloc[-1]
    result = sim.finalize(last_close)

    # Создаем DataFrame с историей капитала
    equity_df = pd.DataFrame(sim.equity_curve, columns=['timestamp', 'equity']).set_index('timestamp')

    return result, equity_df, sim