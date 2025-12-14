# ml_predictor.py
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from typing import Dict, List, Tuple, Optional
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import warnings

warnings.filterwarnings('ignore')

from simulators import FixedLevelGrid, run_fixed_level_grid_simulation


class MLGridOptimizer:
    """ML-оптимизатор параметров грид-трейдинга с глубоким анализом"""

    def __init__(self, df: pd.DataFrame, initial_capital: float = 1500):
        self.df = df.copy()
        self.initial_capital = initial_capital
        self.results = []
        self.volatility_clusters = None
        self.trend_zones = None

    # ==================== ОСНОВНЫЕ МЕТОДЫ АНАЛИЗА ====================

    def _detect_volatility_clusters(self) -> Dict:
        """Детектирование кластеров волатильности"""
        # Вычисляем скользящую волатильность
        returns = self.df['close'].pct_change()
        volatility = returns.rolling(window=50).std() * np.sqrt(365 * 24 * 60)  # Годовая волатильность

        # Нормализуем для кластеризации
        features = pd.DataFrame({
            'volatility': volatility,
            'volume': self.df['volume'].rolling(window=50).mean(),
            'price_range': (self.df['high'] - self.df['low']).rolling(window=50).mean() / self.df['close']
        }).dropna()

        # Применяем KMeans для 3 кластеров (низкая, средняя, высокая волатильность)
        scaler = StandardScaler()
        features_scaled = scaler.fit_transform(features)
        kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
        clusters = kmeans.fit_predict(features_scaled)

        # Создаем DataFrame с результатами
        cluster_df = pd.DataFrame({
            'timestamp': features.index,
            'cluster': clusters,
            'volatility_level': volatility.loc[features.index]
        })

        # Определяем тип каждого кластера
        cluster_stats = cluster_df.groupby('cluster')['volatility_level'].mean()
        cluster_types = {}

        for cluster_id, mean_vol in cluster_stats.items():
            if mean_vol < cluster_stats.quantile(0.33):
                cluster_types[cluster_id] = 'low_vol'
            elif mean_vol < cluster_stats.quantile(0.66):
                cluster_types[cluster_id] = 'medium_vol'
            else:
                cluster_types[cluster_id] = 'high_vol'

        return {
            'cluster_df': cluster_df,
            'cluster_types': cluster_types,
            'features': features
        }

    def _identify_trading_zones(self, step_pct: float) -> Dict[str, pd.Series]:
        """Идентификация торговых зон (зеленые, желтые, красные)"""
        from data_fetcher import compute_step_events_and_levels

        # Вычисляем уровни волатильности
        ev = compute_step_events_and_levels(self.df["close"], step_pct=step_pct)

        if len(ev) == 0:
            return {
                'green': pd.Series([False] * len(self.df), index=self.df.index),
                'yellow': pd.Series([False] * len(self.df), index=self.df.index),
                'red': pd.Series([False] * len(self.df), index=self.df.index)
            }

        # Подсчитываем количество событий на каждом уровне
        counts = ev.groupby("level").size()

        # Определяем квантили для классификации
        if len(counts) >= 3:
            q_low = counts.quantile(0.35)  # 35% нижних - красные
            q_high = counts.quantile(0.65)  # 30% верхних - зеленые, между ними - желтые

            # Создаем маски для каждого уровня
            zone_masks = {}

            for level in counts.index:
                count = counts[level]
                if count >= q_high:
                    zone_masks[level] = 'green'
                elif count >= q_low:
                    zone_masks[level] = 'yellow'
                else:
                    zone_masks[level] = 'red'
        else:
            # Если мало данных, все уровни считаем желтыми
            zone_masks = {level: 'yellow' for level in counts.index}

        # Создаем временные ряды для каждой зоны
        green_mask = pd.Series([False] * len(self.df), index=self.df.index)
        yellow_mask = pd.Series([False] * len(self.df), index=self.df.index)
        red_mask = pd.Series([False] * len(self.df), index=self.df.index)

        # Отмечаем зоны на основе уровней
        for idx, level in zip(ev.index, ev['level']):
            zone = zone_masks.get(level, 'yellow')
            if zone == 'green':
                green_mask.loc[idx] = True
            elif zone == 'yellow':
                yellow_mask.loc[idx] = True
            else:
                red_mask.loc[idx] = True

        return {
            'green': green_mask,
            'yellow': yellow_mask,
            'red': red_mask,
            'zone_masks': zone_masks
        }

    def _test_zone(self, zone_mask: pd.Series, step_pct: float, n_levels: int) -> float:
        """Тестирование стратегии в конкретной зоне"""
        # Выбираем данные только для этой зоны
        zone_indices = zone_mask[zone_mask].index

        if len(zone_indices) < 2:
            return 0.0

        # Находим начало и конец зоны
        zone_start = zone_indices[0]
        zone_end = zone_indices[-1]

        # Выбираем данные зоны
        zone_data = self.df.loc[zone_start:zone_end]

        if len(zone_data) < 10:
            return 0.0

        # Запускаем симуляцию для этой зоны
        try:
            result, _, _ = run_fixed_level_grid_simulation(
                zone_data,
                self.initial_capital,
                n_levels,
                step_pct,
                verbose=False
            )
            return result['profit_pct']
        except:
            return 0.0

    def _analyze_trend_parts(self, n_parts: int) -> Dict:
        """Анализ тренда по вертикальным частям графика"""
        # Разбиваем график на n_parts частей
        part_size = len(self.df) // n_parts
        parts = []

        for i in range(n_parts):
            start_idx = i * part_size
            end_idx = (i + 1) * part_size if i < n_parts - 1 else len(self.df)
            part_df = self.df.iloc[start_idx:end_idx]

            if len(part_df) > 0:
                # Анализируем часть
                start_price = part_df['close'].iloc[0]
                end_price = part_df['close'].iloc[-1]
                price_change = ((end_price - start_price) / start_price) * 100

                # Определяем преобладающий тренд
                above_zero = (part_df['close'] > start_price).sum()
                below_zero = (part_df['close'] < start_price).sum()

                parts.append({
                    'index': i,
                    'start': part_df.index[0],
                    'end': part_df.index[-1],
                    'start_price': start_price,
                    'end_price': end_price,
                    'change_pct': price_change,
                    'above_zero': above_zero,
                    'below_zero': below_zero,
                    'trend': 'up' if price_change > 0 else 'down',
                    'dominance': 'above' if above_zero > below_zero else 'below'
                })

        return parts

    # ==================== ПОЛНАЯ ОПТИМИЗАЦИЯ ====================

    def run_full_optimization(self, verbose: bool = True) -> pd.DataFrame:
        """Запуск полной оптимизации по всем параметрам"""
        if verbose:
            print("🔍 НАЧАЛО ПОЛНОЙ ML-ОПТИМИЗАЦИИ")
            print("=" * 60)

        # 1. Анализ волатильности
        if verbose:
            print("📊 Этап 1/4: Анализ волатильности...")
        self.volatility_clusters = self._detect_volatility_clusters()

        # 2. Анализ трендовых частей
        if verbose:
            print("📈 Этап 2/4: Анализ трендовых частей...")
        trend_analyses = {}
        for n_parts in [3, 5, 7, 9, 11, 13, 15]:
            trend_analyses[n_parts] = self._analyze_trend_parts(n_parts)

        # 3. Тестирование разных шагов и уровней
        if verbose:
            print("⚙️ Этап 3/4: Тестирование параметров сетки...")

        steps_to_test = [0.001, 0.002, 0.005, 0.008, 0.01, 0.012, 0.015, 0.02, 0.023]
        levels_to_test = [10, 20, 30, 50, 100]

        all_results = []

        for step_pct in steps_to_test:
            if verbose:
                print(f"  Тестирование шага {step_pct * 100:.1f}%...")

            # Определяем зоны для этого шага
            zones = self._identify_trading_zones(step_pct)

            for n_levels in levels_to_test:
                # Тестируем каждую зону отдельно
                for zone_name in ['green', 'yellow', 'red']:
                    zone_mask = zones[zone_name]
                    zone_coverage = zone_mask.mean()

                    if zone_coverage > 0.01:  # Если зона занимает хотя бы 1% данных
                        profit = self._test_zone(zone_mask, step_pct, n_levels)

                        # Также тестируем всю историю
                        full_profit, _, _ = run_fixed_level_grid_simulation(
                            self.df, self.initial_capital, n_levels, step_pct, verbose=False
                        )

                        all_results.append({
                            'step_pct': step_pct,
                            'step_pct_display': step_pct * 100,
                            'n_levels': n_levels,
                            'zone': zone_name,
                            'zone_profit': profit,
                            'zone_coverage': zone_coverage,
                            'full_profit': full_profit['profit_pct'],
                            'total_trades': full_profit['buys_total'] + full_profit['sells_total'],
                            'sharpe_ratio': full_profit.get('sharpe_ratio', 0),
                            'max_drawdown': full_profit.get('max_drawdown', 0),
                            'profit_score': self._calculate_profit_score(full_profit, profit, zone_coverage)
                        })

        # 4. Анализ результатов
        if verbose:
            print("📋 Этап 4/4: Анализ результатов...")

        self.results_df = pd.DataFrame(all_results)

        if len(self.results_df) > 0:
            # Добавляем рейтинг
            self.results_df['rank'] = self.results_df['profit_score'].rank(ascending=False)
            self.results_df = self.results_df.sort_values('profit_score', ascending=False)

        if verbose:
            print(f"✅ Оптимизация завершена! Протестировано {len(self.results_df)} конфигураций")

        return self.results_df

    def _calculate_profit_score(self, full_result: Dict, zone_profit: float, zone_coverage: float) -> float:
        """Расчет комплексного скора для ранжирования"""
        # Весовые коэффициенты
        weights = {
            'profit': 0.4,
            'sharpe': 0.2,
            'drawdown': 0.2,
            'trades': 0.1,
            'zone': 0.1
        }

        # Нормализуем показатели
        profit_norm = full_result['profit_pct'] / 100 if full_result['profit_pct'] != 0 else 0
        sharpe_norm = min(full_result.get('sharpe_ratio', 0) / 5, 1)  # Делим на 5 для нормализации
        drawdown_norm = 1 - (full_result.get('max_drawdown', 0) / 100)  # Инвертируем просадку
        trades_norm = min((full_result['buys_total'] + full_result['sells_total']) / 100, 1)
        zone_norm = zone_profit * zone_coverage / 100

        # Рассчитываем итоговый скор
        score = (
                weights['profit'] * profit_norm +
                weights['sharpe'] * sharpe_norm +
                weights['drawdown'] * drawdown_norm +
                weights['trades'] * trades_norm +
                weights['zone'] * zone_norm
        )

        return score

    # ==================== МУЛЬТИСЕТОЧНЫЙ ТРЕЙДИНГ ====================

    def create_multi_grid_strategy(self, top_n: int = 3) -> List[Dict]:
        """Создание мультисеточной стратегии из лучших конфигураций"""
        if not hasattr(self, 'results_df') or len(self.results_df) == 0:
            self.run_full_optimization(verbose=False)

        # Выбираем лучшие конфигурации
        best_configs = self.results_df.head(top_n).copy()

        strategies = []

        for i, config in best_configs.iterrows():
            # Создаем стратегию для каждой конфигурации
            strategy = {
                'name': f"Grid_{i + 1}",
                'step_pct': config['step_pct'],
                'n_levels': config['n_levels'],
                'zone': config['zone'],
                'expected_profit': config['full_profit'],
                'color': ['blue', 'green', 'red', 'purple', 'orange'][i % 5]
            }

            # Запускаем симуляцию для визуализации
            result, equity_df, sim = run_fixed_level_grid_simulation(
                self.df,
                self.initial_capital,
                int(config['n_levels']),
                config['step_pct'],
                verbose=False
            )

            strategy['result'] = result
            strategy['equity_df'] = equity_df
            strategy['sim'] = sim

            strategies.append(strategy)

        return strategies

    # ==================== ВИЗУАЛИЗАЦИЯ ====================

    def plot_heatmap(self):
        """Тепловая карта прибыльности"""
        if not hasattr(self, 'results_df') or len(self.results_df) == 0:
            self.run_full_optimization(verbose=False)

        # Создаем сводную таблицу
        pivot = self.results_df.pivot_table(
            index='n_levels',
            columns='step_pct_display',
            values='full_profit',
            aggfunc='mean'
        )

        fig, ax = plt.subplots(figsize=(12, 8))

        # Тепловая карта
        im = ax.imshow(pivot.values, cmap='RdYlGn', aspect='auto')

        # Подписи
        ax.set_xticks(np.arange(len(pivot.columns)))
        ax.set_yticks(np.arange(len(pivot.index)))
        ax.set_xticklabels([f"{x:.2f}%" for x in pivot.columns])
        ax.set_yticklabels(pivot.index)

        # Поворачиваем подписи
        plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

        # Добавляем значения в ячейки
        for i in range(len(pivot.index)):
            for j in range(len(pivot.columns)):
                text = ax.text(j, i, f"{pivot.iloc[i, j]:.1f}%",
                               ha="center", va="center",
                               color="black" if pivot.iloc[i, j] > pivot.values.mean() else "white")

        ax.set_title("Тепловая карта прибыльности сеток\n(чем зеленее - тем лучше)")
        ax.set_xlabel("Размер шага (%)")
        ax.set_ylabel("Количество уровней")

        plt.colorbar(im, ax=ax, label="Прибыль (%)")
        plt.tight_layout()
        plt.show()

    def plot_trend_analysis(self):
        """Визуализация анализа трендовых частей"""
        fig, axes = plt.subplots(3, 3, figsize=(15, 12))
        axes = axes.flatten()

        for idx, n_parts in enumerate([3, 5, 7, 9, 11, 13, 15]):
            if idx >= len(axes):
                break

            ax = axes[idx]
            parts = self._analyze_trend_parts(n_parts)

            # График цены с разбивкой на части
            ax.plot(self.df.index, self.df['close'], alpha=0.6, linewidth=1)

            # Вертикальные линии разделения
            for part in parts:
                ax.axvline(x=part['start'], color='gray', alpha=0.3, linestyle='--')
                # Закрашиваем части в зависимости от тренда
                color = 'green' if part['change_pct'] > 0 else 'red'
                ax.axvspan(part['start'], part['end'], alpha=0.1, color=color)

                # Добавляем подпись с процентом изменения
                mid_x = part['start'] + (part['end'] - part['start']) / 2
                ax.text(mid_x, ax.get_ylim()[0], f"{part['change_pct']:.1f}%",
                        ha='center', fontsize=8, color=color)

            ax.set_title(f"{n_parts} частей | Вероятность продолжения: {self._calculate_trend_probability(parts):.1f}%")
            ax.grid(True, alpha=0.3)

        # Скрываем лишние оси
        for i in range(len(parts), len(axes)):
            axes[i].axis('off')

        plt.suptitle("Анализ трендовых частей графика", fontsize=14)
        plt.tight_layout()
        plt.show()

    def _calculate_trend_probability(self, parts: List[Dict]) -> float:
        """Расчет вероятности продолжения тренда"""
        if len(parts) < 2:
            return 50.0

        # Анализируем последовательности трендов
        trends = [part['trend'] for part in parts]
        continuations = 0

        for i in range(1, len(trends)):
            if trends[i] == trends[i - 1]:
                continuations += 1

        probability = (continuations / (len(trends) - 1)) * 100
        return probability

    # ==================== РЕКОМЕНДАЦИИ ====================

    def get_recommendations(self, n: int = 5) -> pd.DataFrame:
        """Получение лучших рекомендаций"""
        if not hasattr(self, 'results_df') or len(self.results_df) == 0:
            self.run_full_optimization(verbose=False)

        # Выбираем лучшие конфигурации
        recommendations = self.results_df.head(n).copy()

        # Форматируем для вывода
        rec_formatted = recommendations[[
            'step_pct_display', 'n_levels', 'zone',
            'full_profit', 'sharpe_ratio', 'max_drawdown', 'profit_score'
        ]].rename(columns={
            'step_pct_display': 'Шаг (%)',
            'n_levels': 'Уровни',
            'zone': 'Зона',
            'full_profit': 'Прибыль (%)',
            'sharpe_ratio': 'Шарп',
            'max_drawdown': 'Просадка (%)',
            'profit_score': 'Скор'
        })

        return rec_formatted

    def print_summary(self):
        """Вывод сводного отчета"""
        print("\n" + "=" * 60)
        print("📊 ИТОГОВЫЙ ОТЧЕТ ML-ОПТИМИЗАТОРА")
        print("=" * 60)

        # Общая статистика
        print(f"Данные: {len(self.df)} свечей, {self.df.index[0].date()} - {self.df.index[-1].date()}")
        print(f"Начальный капитал: {self.initial_capital:.2f} EUR")
        print(f"Протестировано конфигураций: {len(self.results_df)}")

        # Лучшие результаты
        print("\n🏆 ТОП-3 КОНФИГУРАЦИИ:")
        recs = self.get_recommendations(3)
        print(recs.to_string(index=False))

        # Рекомендации
        print("\n💡 РЕКОМЕНДАЦИИ:")
        best = self.results_df.iloc[0]

        if best['full_profit'] > 0:
            print(f"1. Используйте шаг {best['step_pct_display']:.2f}% с {best['n_levels']} уровнями")
            print(f"2. Фокусируйтесь на '{best['zone']}' зонах ({best['zone_coverage'] * 100:.1f}% данных)")
            print(f"3. Ожидаемая прибыль: {best['full_profit']:.2f}%")

            if best['sharpe_ratio'] > 1:
                print(f"4. Хорошее соотношение риска/доходности (Шарп: {best['sharpe_ratio']:.2f})")
            else:
                print(f"4. Риск высокий, используйте стоп-лосс (Шарп: {best['sharpe_ratio']:.2f})")
        else:
            print("⚠️ Все стратегии убыточны на исторических данных")
            print("Рекомендация: Увеличьте размер шага или уменьшите количество уровней")