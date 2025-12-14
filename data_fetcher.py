# data_fetcher.py
import time
import pandas as pd
import ccxt
import datetime


def fetch_ohlcv_between(
        exchange_id="binance",
        symbol="SOL/USDT",
        timeframe="1m",
        start_iso="2025-11-14T00:00:00Z",
        end_iso="2025-12-13T00:00:00Z",
        limit_per_call=1000,
        pause=0.12,
):
    """
    Загрузка OHLCV данных с биржи за указанный период.

    Параметры:
    - exchange_id: идентификатор биржи (binance, bybit, okx, kucoin)
    - symbol: торговая пара (например, SOL/USDT)
    - timeframe: таймфрейм (1m, 5m, 1h и т.д.)
    - start_iso: начальная дата в формате ISO
    - end_iso: конечная дата в формате ISO
    - limit_per_call: максимальное количество свечей за запрос
    - pause: пауза между запросами (секунды)

    Возвращает:
    - DataFrame с колонками: timestamp, open, high, low, close, volume
    """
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


def compute_step_events_and_levels(close: pd.Series, step_pct=0.01):
    """
    Вычисление событий изменения уровней и уровней волатильности.

    Параметры:
    - close: Series с ценами закрытия
    - step_pct: размер шага в процентах (0.01 = 1%)

    Возвращает:
    - DataFrame с событиями изменения уровней
    """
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