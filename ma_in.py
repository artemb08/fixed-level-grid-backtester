# main.py
import traceback
import pandas as pd
import datetime
from data_fetcher import fetch_ohlcv_between
from cli_interface import cli_loop


def main():
    """Основная функция программы"""
    print("=" * 60)
    print("ГРИД ТРЕЙДИНГ АНАЛИЗЕР v5.0 - ИИ-ОПТИМИЗАЦИЯ")
    print("=" * 60)
    print("🤖 Теперь с ML-оптимизатором параметров!")
    print("🔍 Анализ волатильности, тренда и мультисеточные стратегии")
    print("=" * 60)

    # Получаем параметры от пользователя
    print("\n" + "=" * 60)
    print("НАСТРОЙКА ПАРАМЕТРОВ ТОРГОВЛИ")
    print("=" * 60)

    # Выбор биржи
    exchange_id = input("Выберите биржу (binance, bybit, okx, kucoin) [binance]: ").strip().lower()
    if not exchange_id:
        exchange_id = "binance"

    # Ввод пары с автоматическим определением квотируемой валюты
    while True:
        symbol_input = input("Введите торговую пару (например: SOL/USDT, BTC/USDT, ETH/BTC): ").strip().upper()

        if not symbol_input:
            symbol_input = "SOL/USDT"

        # Проверяем формат
        if '/' in symbol_input:
            base, quote = symbol_input.split('/')
            if len(base) >= 2 and len(quote) >= 2:
                symbol = f"{base}/{quote}"
                break
            else:
                print("Некорректный формат. Пример: SOL/USDT или BTC/USDT")
        else:
            # Пытаемся определить автоматически
            if symbol_input.endswith("USDT"):
                base = symbol_input[:-4]
                symbol = f"{base}/USDT"
                print(f"Автоматически определена пара: {symbol}")
                break
            elif symbol_input.endswith("BTC"):
                base = symbol_input[:-3]
                symbol = f"{base}/BTC"
                print(f"Автоматически определена пара: {symbol}")
                break
            else:
                print("Добавьте квотируемую валюту через /. Пример: SOLUSDT -> SOL/USDT")

    # Выбор таймфрейма
    print("\nДоступные таймфреймы:")
    print("1m, 3m, 5m, 15m, 30m, 1h, 2h, 4h, 6h, 8h, 12h, 1d, 3d, 1w")
    timeframe = input("Выберите таймфрейм [1m]: ").strip().lower()
    if not timeframe:
        timeframe = "1m"

    # Запрос периода данных
    print("\n" + "=" * 60)
    print("НАСТРОЙКА ПЕРИОДА ДАННЫХ")
    print("=" * 60)

    print("\nУкажите дату начала в формате ГГГГ-ММ-ДД")
    print("Пример: 2025-11-14")
    start_date = input("Дата начала: ").strip()

    if not start_date:
        # Автоматически: 30 дней назад
        thirty_days_ago = datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(days=30)
        start_date = thirty_days_ago.strftime("%Y-%m-%d")
        print(f"Автоматически установлено: {start_date} (30 дней назад)")

    print("\nУкажите дату окончания:")
    print("  - Введите конкретную дату (например: 2025-12-13)")
    print("  - Или введите 'live' для продолжения до текущего момента")
    print("  - Или введите число дней (например: 7 для 7 дней)")
    end_input = input("Дата окончания, 'live' или дни [live]: ").strip().lower()

    # Обработка ввода даты окончания
    if not end_input:
        end_input = "live"

    if end_input == "live":
        now_utc = datetime.datetime.now(datetime.timezone.utc)
        end_iso = now_utc.strftime("%Y-%m-%dT%H:%M:%SZ")
        print(f"\nLIVE режим: данные будут загружены до {end_iso}")
        is_live = True
    elif end_input.isdigit():
        days = int(end_input)
        end_date = datetime.datetime.strptime(start_date, "%Y-%m-%d") + datetime.timedelta(days=days)
        end_iso = end_date.strftime("%Y-%m-%dT00:00:00Z")
        print(f"\nПериод: {start_date} + {days} дней = {end_date.date()}")
        is_live = False
    else:
        end_iso = f"{end_input}T00:00:00Z"
        print(f"\nИсторический режим: данные за указанный период")
        is_live = False

    # Формируем строку начала
    start_iso = f"{start_date}T00:00:00Z"

    print(f"\nЗагрузка данных...")
    print(f"  Биржа: {exchange_id}")
    print(f"  Пара: {symbol}")
    print(f"  Таймфрейм: {timeframe}")
    print(f"  Период: {start_iso} - {end_iso}")

    try:
        df = fetch_ohlcv_between(
            exchange_id=exchange_id,
            symbol=symbol,
            timeframe=timeframe,
            start_iso=start_iso,
            end_iso=end_iso,
            limit_per_call=1000,
            pause=0.12,
        )
    except Exception as e:
        print(f"Ошибка загрузки данных: {e}")
        print("Проверьте правильность названия пары и доступность биржи")
        return

    if len(df) == 0:
        raise RuntimeError("Не удалось загрузить данные")

    print(f"\nЗагружено {len(df)} свечей:")
    print(f"  Начало: {df.index[0]}")
    print(f"  Конец:  {df.index[-1]}")
    print(f"  Диапазон цены: {df['close'].min():.2f} - {df['close'].max():.2f}")
    print(f"  Волатильность (std): {df['close'].pct_change().std() * 100:.2f}%")
    print(f"  Средний объем: {df['volume'].mean():.2f}")

    # Сохраняем с разными именами файлов
    base_name = symbol.replace("/", "_")
    if is_live:
        filename = f"ohlcv_{base_name}_{start_date}_live.csv"
    else:
        end_date_short = end_iso[:10]
        filename = f"ohlcv_{base_name}_{start_date}_to_{end_date_short}.csv"

    df.to_csv(filename)
    print(f"\nДанные сохранены в {filename}")

    # Расширенный CLI с параметрами
    cli_loop(df, symbol=symbol)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\nПрограмма прервана пользователем")
    except Exception as e:
        print(f"\nОшибка: {e}")
        traceback.print_exc()