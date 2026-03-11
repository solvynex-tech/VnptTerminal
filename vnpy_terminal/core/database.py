"""
trader_database.py
──────────────────
DuckDB-backed storage layer for VN.PY Pro Trader.

Implements vnpy's BaseDatabase interface so it integrates transparently
with MainEngine.  Additionally exposes Pro-Trader-specific tables:

  bars           – OHLCV history (vnpy BarData)
  ticks          – Tick snapshots (vnpy TickData)
  trades         – Filled trade records (vnpy TradeData)
  orders         – Order records (vnpy OrderData)
  strategy_state – Strategy parameters & running stats (JSON blob)
  grid_state     – ETF grid per-level positions
  warrant_state  – Warrant leg positions & hedge ratios
  scalp_signals  – KDJ/RSI signal log (for review & optimisation)

Usage
─────
    from vnpy_terminal.core.database import DuckDBDatabase, get_database
    db = get_database()             # singleton
    db.save_bar_data(bars)
    rows = db.load_bar_data(symbol, exchange, interval, start, end)

Install
───────
    pip install duckdb
"""

from __future__ import annotations

import json
import os
import threading
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from vnpy.trader.constant import Exchange, Interval
from vnpy.trader.object import BarData, TickData, TradeData, OrderData

try:
    import duckdb
    _DUCK_AVAILABLE = True
except ImportError:
    _DUCK_AVAILABLE = False

try:
    from vnpy.trader.database import BaseDatabase, BarOverview, TickOverview
    _BASE_DB = BaseDatabase
except ImportError:
    # Graceful fallback for older vnpy versions
    class BaseDatabase:   # type: ignore
        pass
    class BarOverview: pass   # type: ignore
    class TickOverview: pass  # type: ignore
    _BASE_DB = BaseDatabase

# Default DB path next to the script
_DEFAULT_PATH = Path(__file__).parent / "protrader.duckdb"


# ═══════════════════════════════════════════════════════════════════════════════
# DUCKDB DATABASE
# ═══════════════════════════════════════════════════════════════════════════════

class DuckDBDatabase(_BASE_DB):
    """
    Thread-safe DuckDB database.  Uses a per-thread connection pool because
    DuckDB connections are not safe to share across threads without serialisation.
    """

    _DDL = """
    -- ── OHLCV bars ──────────────────────────────────────────────────────────
    CREATE TABLE IF NOT EXISTS bars (
        symbol      VARCHAR NOT NULL,
        exchange    VARCHAR NOT NULL,
        interval    VARCHAR NOT NULL,
        datetime    TIMESTAMP NOT NULL,
        open        DOUBLE  NOT NULL DEFAULT 0,
        high        DOUBLE  NOT NULL DEFAULT 0,
        low         DOUBLE  NOT NULL DEFAULT 0,
        close       DOUBLE  NOT NULL DEFAULT 0,
        volume      DOUBLE  NOT NULL DEFAULT 0,
        turnover    DOUBLE  NOT NULL DEFAULT 0,
        PRIMARY KEY (symbol, exchange, interval, datetime)
    );

    -- ── Tick snapshots ───────────────────────────────────────────────────────
    CREATE TABLE IF NOT EXISTS ticks (
        symbol       VARCHAR   NOT NULL,
        exchange     VARCHAR   NOT NULL,
        datetime     TIMESTAMP NOT NULL,
        last_price   DOUBLE    DEFAULT 0,
        volume       DOUBLE    DEFAULT 0,
        turnover     DOUBLE    DEFAULT 0,
        bid_price_1  DOUBLE    DEFAULT 0,
        bid_volume_1 DOUBLE    DEFAULT 0,
        ask_price_1  DOUBLE    DEFAULT 0,
        ask_volume_1 DOUBLE    DEFAULT 0,
        PRIMARY KEY (symbol, exchange, datetime)
    );

    -- ── Filled trade records ─────────────────────────────────────────────────
    CREATE TABLE IF NOT EXISTS trades (
        tradeid      VARCHAR   NOT NULL,
        orderid      VARCHAR   NOT NULL,
        symbol       VARCHAR   NOT NULL,
        exchange     VARCHAR   NOT NULL,
        gateway      VARCHAR   NOT NULL,
        direction    VARCHAR   NOT NULL,
        offset       VARCHAR   NOT NULL,
        price        DOUBLE    NOT NULL,
        volume       DOUBLE    NOT NULL,
        datetime     TIMESTAMP NOT NULL,
        PRIMARY KEY (tradeid, gateway)
    );

    -- ── Order records ────────────────────────────────────────────────────────
    CREATE TABLE IF NOT EXISTS orders (
        orderid      VARCHAR   NOT NULL,
        symbol       VARCHAR   NOT NULL,
        exchange     VARCHAR   NOT NULL,
        gateway      VARCHAR   NOT NULL,
        direction    VARCHAR   NOT NULL,
        offset       VARCHAR   NOT NULL,
        order_type   VARCHAR   NOT NULL,
        price        DOUBLE    NOT NULL,
        volume       DOUBLE    NOT NULL,
        traded       DOUBLE    NOT NULL DEFAULT 0,
        status       VARCHAR   NOT NULL,
        datetime     TIMESTAMP NOT NULL,
        PRIMARY KEY (orderid, gateway)
    );

    -- ── Strategy runtime state ───────────────────────────────────────────────
    CREATE TABLE IF NOT EXISTS strategy_state (
        strategy     VARCHAR   NOT NULL PRIMARY KEY,
        class_name   VARCHAR   NOT NULL,
        status       VARCHAR   NOT NULL DEFAULT 'stopped',
        params       JSON      NOT NULL DEFAULT '{}',
        stats        JSON      NOT NULL DEFAULT '{}',
        updated_at   TIMESTAMP NOT NULL DEFAULT NOW()
    );

    -- ── ETF grid per-level positions ─────────────────────────────────────────
    CREATE TABLE IF NOT EXISTS grid_state (
        strategy      VARCHAR NOT NULL,
        level         INTEGER NOT NULL,
        bull_symbol   VARCHAR NOT NULL,
        bear_symbol   VARCHAR NOT NULL,
        bull_qty      INTEGER NOT NULL DEFAULT 0,
        bear_qty      INTEGER NOT NULL DEFAULT 0,
        bull_cost     DOUBLE  NOT NULL DEFAULT 0,
        bear_cost     DOUBLE  NOT NULL DEFAULT 0,
        grid_low      DOUBLE  NOT NULL,
        grid_high     DOUBLE  NOT NULL,
        status        VARCHAR NOT NULL DEFAULT 'idle',
        last_trade_at TIMESTAMP,
        PRIMARY KEY (strategy, level)
    );

    -- ── Warrant long-short positions ─────────────────────────────────────────
    CREATE TABLE IF NOT EXISTS warrant_state (
        strategy         VARCHAR NOT NULL PRIMARY KEY,
        warrant_code     VARCHAR NOT NULL,
        underlying_code  VARCHAR NOT NULL,
        warrant_qty      INTEGER NOT NULL DEFAULT 0,
        hedge_qty        INTEGER NOT NULL DEFAULT 0,
        warrant_cost     DOUBLE  NOT NULL DEFAULT 0,
        hedge_cost       DOUBLE  NOT NULL DEFAULT 0,
        current_delta    DOUBLE  NOT NULL DEFAULT 0,
        target_delta     DOUBLE  NOT NULL DEFAULT 0,
        last_rebalance   TIMESTAMP,
        status           VARCHAR NOT NULL DEFAULT 'idle'
    );

    -- ── KDJ/RSI scalp signal log ─────────────────────────────────────────────
    CREATE TABLE IF NOT EXISTS scalp_signals (
        id           INTEGER  NOT NULL,
        strategy     VARCHAR  NOT NULL,
        symbol       VARCHAR  NOT NULL,
        signal       VARCHAR  NOT NULL,
        k_val        DOUBLE   NOT NULL,
        d_val        DOUBLE   NOT NULL,
        j_val        DOUBLE   NOT NULL,
        rsi_val      DOUBLE   NOT NULL,
        price        DOUBLE   NOT NULL,
        datetime     TIMESTAMP NOT NULL,
        result       VARCHAR  NOT NULL DEFAULT 'pending'
    );
    CREATE SEQUENCE IF NOT EXISTS scalp_signal_seq START 1;
    """

    def __init__(self, path: str = str(_DEFAULT_PATH)):
        if not _DUCK_AVAILABLE:
            raise RuntimeError(
                "duckdb not installed. Run: pip install duckdb"
            )
        self._path  = path
        self._local = threading.local()
        self._lock  = threading.Lock()
        # Create tables using a bootstrap connection
        with self._conn() as conn:
            conn.execute(self._DDL)

    # ── Connection pool (one per thread) ──────────────────────────────────────

    def _conn(self):
        """Return a per-thread DuckDB connection (context manager)."""
        return _TxContext(self._path)

    # ═══════════════════════════════════════════════════════════════════════════
    # BARS
    # ═══════════════════════════════════════════════════════════════════════════

    def save_bar_data(self, bars: Sequence[BarData], stream: bool = False) -> bool:
        if not bars:
            return True
        rows = [(
            b.symbol,
            b.exchange.value,
            b.interval.value,
            b.datetime,
            b.open_price,
            b.high_price,
            b.low_price,
            b.close_price,
            b.volume,
            b.turnover,
        ) for b in bars]
        sql = """
            INSERT OR REPLACE INTO bars
            (symbol, exchange, interval, datetime, open, high, low, close, volume, turnover)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """
        try:
            with self._conn() as conn:
                conn.executemany(sql, rows)
            return True
        except Exception as e:
            print(f"[DuckDB] save_bar_data error: {e}")
            return False

    def load_bar_data(
        self,
        symbol:   str,
        exchange: Exchange,
        interval: Interval,
        start:    datetime,
        end:      datetime,
    ) -> List[BarData]:
        sql = """
            SELECT datetime, open, high, low, close, volume, turnover
            FROM   bars
            WHERE  symbol=? AND exchange=? AND interval=?
              AND  datetime >= ? AND datetime <= ?
            ORDER  BY datetime ASC
        """
        rows = []
        try:
            with self._conn() as conn:
                rows = conn.execute(
                    sql, [symbol, exchange.value, interval.value, start, end]
                ).fetchall()
        except Exception as e:
            print(f"[DuckDB] load_bar_data error: {e}")
        return [BarData(
            symbol      = symbol,
            exchange    = exchange,
            gateway_name= "DB",
            datetime    = r[0],
            interval    = interval,
            open_price  = r[1],
            high_price  = r[2],
            low_price   = r[3],
            close_price = r[4],
            volume      = r[5],
            turnover    = r[6],
        ) for r in rows]

    def delete_bar_data(self, symbol: str, exchange: Exchange,
                        interval: Interval) -> int:
        with self._conn() as conn:
            r = conn.execute(
                "DELETE FROM bars WHERE symbol=? AND exchange=? AND interval=?",
                [symbol, exchange.value, interval.value]
            )
            return r.rowcount

    def get_bar_overview(self) -> List:
        sql = """
            SELECT symbol, exchange, interval,
                   COUNT(*) AS count,
                   MIN(datetime) AS start,
                   MAX(datetime) AS end
            FROM   bars
            GROUP  BY symbol, exchange, interval
            ORDER  BY symbol, exchange, interval
        """
        try:
            with self._conn() as conn:
                rows = conn.execute(sql).fetchall()
        except Exception:
            return []
        return [dict(symbol=r[0], exchange=r[1], interval=r[2],
                     count=r[3], start=r[4], end=r[5]) for r in rows]

    # ═══════════════════════════════════════════════════════════════════════════
    # TICKS
    # ═══════════════════════════════════════════════════════════════════════════

    def save_tick_data(self, ticks: Sequence[TickData], stream: bool = False) -> bool:
        if not ticks:
            return True
        rows = [(
            t.symbol, t.exchange.value, t.datetime,
            t.last_price, t.volume, t.turnover,
            t.bid_price_1, t.bid_volume_1, t.ask_price_1, t.ask_volume_1,
        ) for t in ticks]
        sql = """
            INSERT OR REPLACE INTO ticks
            (symbol, exchange, datetime, last_price, volume, turnover,
             bid_price_1, bid_volume_1, ask_price_1, ask_volume_1)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """
        try:
            with self._conn() as conn:
                conn.executemany(sql, rows)
            return True
        except Exception as e:
            print(f"[DuckDB] save_tick_data error: {e}")
            return False

    def load_tick_data(self, symbol: str, exchange: Exchange,
                       start: datetime, end: datetime) -> List[TickData]:
        sql = """
            SELECT datetime, last_price, volume, turnover,
                   bid_price_1, bid_volume_1, ask_price_1, ask_volume_1
            FROM   ticks
            WHERE  symbol=? AND exchange=? AND datetime>=? AND datetime<=?
            ORDER  BY datetime ASC
        """
        rows = []
        try:
            with self._conn() as conn:
                rows = conn.execute(sql, [symbol, exchange.value, start, end]).fetchall()
        except Exception as e:
            print(f"[DuckDB] load_tick_data error: {e}")
        return [TickData(
            symbol       = symbol,
            exchange     = exchange,
            gateway_name = "DB",
            datetime     = r[0],
            last_price   = r[1],
            volume       = r[2],
            turnover     = r[3],
            bid_price_1  = r[4],
            bid_volume_1 = r[5],
            ask_price_1  = r[6],
            ask_volume_1 = r[7],
        ) for r in rows]

    def delete_tick_data(self, symbol: str, exchange: Exchange) -> int:
        with self._conn() as conn:
            r = conn.execute(
                "DELETE FROM ticks WHERE symbol=? AND exchange=?",
                [symbol, exchange.value]
            )
            return r.rowcount

    def get_tick_overview(self) -> List:
        sql = """
            SELECT symbol, exchange, COUNT(*) AS count,
                   MIN(datetime) AS start, MAX(datetime) AS end
            FROM   ticks
            GROUP  BY symbol, exchange
        """
        try:
            with self._conn() as conn:
                rows = conn.execute(sql).fetchall()
        except Exception:
            return []
        return [dict(symbol=r[0], exchange=r[1],
                     count=r[2], start=r[3], end=r[4]) for r in rows]

    # ═══════════════════════════════════════════════════════════════════════════
    # TRADES & ORDERS
    # ═══════════════════════════════════════════════════════════════════════════

    def save_trade(self, trade: TradeData) -> None:
        sql = """
            INSERT OR REPLACE INTO trades
            (tradeid, orderid, symbol, exchange, gateway,
             direction, offset, price, volume, datetime)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """
        try:
            with self._conn() as conn:
                conn.execute(sql, [
                    trade.tradeid, trade.orderid,
                    trade.symbol, trade.exchange.value, trade.gateway_name,
                    trade.direction.value, trade.offset.value,
                    trade.price, trade.volume, trade.datetime,
                ])
        except Exception as e:
            print(f"[DuckDB] save_trade error: {e}")

    def load_trades(self, symbol: str = "", gateway: str = "",
                    start: Optional[datetime] = None,
                    end:   Optional[datetime] = None) -> List[dict]:
        conditions = []
        params = []
        if symbol:   conditions.append("symbol=?");  params.append(symbol)
        if gateway:  conditions.append("gateway=?"); params.append(gateway)
        if start:    conditions.append("datetime>=?"); params.append(start)
        if end:      conditions.append("datetime<=?"); params.append(end)
        where = ("WHERE " + " AND ".join(conditions)) if conditions else ""
        sql = f"SELECT * FROM trades {where} ORDER BY datetime DESC LIMIT 1000"
        try:
            with self._conn() as conn:
                rows = conn.execute(sql, params).fetchall()
                cols = [d[0] for d in conn.description]
                return [dict(zip(cols, r)) for r in rows]
        except Exception:
            return []

    def save_order(self, order: OrderData) -> None:
        sql = """
            INSERT OR REPLACE INTO orders
            (orderid, symbol, exchange, gateway, direction, offset,
             order_type, price, volume, traded, status, datetime)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """
        try:
            with self._conn() as conn:
                conn.execute(sql, [
                    order.orderid, order.symbol, order.exchange.value,
                    order.gateway_name, order.direction.value, order.offset.value,
                    order.type.value, order.price, order.volume,
                    order.traded, order.status.value, order.datetime,
                ])
        except Exception as e:
            print(f"[DuckDB] save_order error: {e}")

    # ═══════════════════════════════════════════════════════════════════════════
    # STRATEGY STATE
    # ═══════════════════════════════════════════════════════════════════════════

    def save_strategy_state(self, name: str, class_name: str,
                             status: str, params: dict, stats: dict) -> None:
        sql = """
            INSERT OR REPLACE INTO strategy_state
            (strategy, class_name, status, params, stats, updated_at)
            VALUES (?, ?, ?, ?, ?, NOW())
        """
        with self._conn() as conn:
            conn.execute(sql, [
                name, class_name, status,
                json.dumps(params), json.dumps(stats),
            ])

    def load_strategy_state(self, name: str) -> Optional[dict]:
        sql = "SELECT * FROM strategy_state WHERE strategy=?"
        try:
            with self._conn() as conn:
                rows = conn.execute(sql, [name]).fetchall()
                if not rows:
                    return None
                cols = [d[0] for d in conn.description]
                row  = dict(zip(cols, rows[0]))
                row["params"] = json.loads(row["params"])
                row["stats"]  = json.loads(row["stats"])
                return row
        except Exception:
            return None

    def list_strategy_states(self) -> List[dict]:
        sql = "SELECT * FROM strategy_state ORDER BY updated_at DESC"
        try:
            with self._conn() as conn:
                rows = conn.execute(sql).fetchall()
                cols = [d[0] for d in conn.description]
                result = []
                for r in rows:
                    d = dict(zip(cols, r))
                    d["params"] = json.loads(d["params"])
                    d["stats"]  = json.loads(d["stats"])
                    result.append(d)
                return result
        except Exception:
            return []

    # ═══════════════════════════════════════════════════════════════════════════
    # GRID STATE
    # ═══════════════════════════════════════════════════════════════════════════

    def save_grid_state(self, strategy: str, levels: List[dict]) -> None:
        sql = """
            INSERT OR REPLACE INTO grid_state
            (strategy, level, bull_symbol, bear_symbol, bull_qty, bear_qty,
             bull_cost, bear_cost, grid_low, grid_high, status, last_trade_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """
        rows = [(
            strategy, lv["level"], lv["bull_symbol"], lv["bear_symbol"],
            lv.get("bull_qty", 0), lv.get("bear_qty", 0),
            lv.get("bull_cost", 0), lv.get("bear_cost", 0),
            lv["grid_low"], lv["grid_high"],
            lv.get("status", "idle"),
            lv.get("last_trade_at"),
        ) for lv in levels]
        with self._conn() as conn:
            conn.executemany(sql, rows)

    def load_grid_state(self, strategy: str) -> List[dict]:
        sql = "SELECT * FROM grid_state WHERE strategy=? ORDER BY level ASC"
        try:
            with self._conn() as conn:
                rows = conn.execute(sql, [strategy]).fetchall()
                cols = [d[0] for d in conn.description]
                return [dict(zip(cols, r)) for r in rows]
        except Exception:
            return []

    # ═══════════════════════════════════════════════════════════════════════════
    # WARRANT STATE
    # ═══════════════════════════════════════════════════════════════════════════

    def save_warrant_state(self, strategy: str, state: dict) -> None:
        sql = """
            INSERT OR REPLACE INTO warrant_state
            (strategy, warrant_code, underlying_code, warrant_qty, hedge_qty,
             warrant_cost, hedge_cost, current_delta, target_delta,
             last_rebalance, status)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """
        with self._conn() as conn:
            conn.execute(sql, [
                strategy,
                state.get("warrant_code", ""),
                state.get("underlying_code", ""),
                state.get("warrant_qty", 0),
                state.get("hedge_qty", 0),
                state.get("warrant_cost", 0),
                state.get("hedge_cost", 0),
                state.get("current_delta", 0),
                state.get("target_delta", 0.5),
                state.get("last_rebalance"),
                state.get("status", "idle"),
            ])

    def load_warrant_state(self, strategy: str) -> Optional[dict]:
        sql = "SELECT * FROM warrant_state WHERE strategy=?"
        try:
            with self._conn() as conn:
                rows = conn.execute(sql, [strategy]).fetchall()
                if not rows:
                    return None
                cols = [d[0] for d in conn.description]
                return dict(zip(cols, rows[0]))
        except Exception:
            return None

    # ═══════════════════════════════════════════════════════════════════════════
    # SCALP SIGNAL LOG
    # ═══════════════════════════════════════════════════════════════════════════

    def log_scalp_signal(self, strategy: str, symbol: str, signal: str,
                          k: float, d: float, j: float, rsi: float,
                          price: float) -> None:
        sql = """
            INSERT INTO scalp_signals
            (id, strategy, symbol, signal, k_val, d_val, j_val, rsi_val, price, datetime)
            VALUES (nextval('scalp_signal_seq'), ?, ?, ?, ?, ?, ?, ?, ?, NOW())
        """
        try:
            with self._conn() as conn:
                conn.execute(sql, [strategy, symbol, signal, k, d, j, rsi, price])
        except Exception as e:
            print(f"[DuckDB] log_scalp_signal error: {e}")

    def load_scalp_signals(self, strategy: str = "", limit: int = 200) -> List[dict]:
        where = "WHERE strategy=?" if strategy else ""
        sql   = f"SELECT * FROM scalp_signals {where} ORDER BY datetime DESC LIMIT ?"
        params = [strategy, limit] if strategy else [limit]
        try:
            with self._conn() as conn:
                rows = conn.execute(sql, params).fetchall()
                cols = [d[0] for d in conn.description]
                return [dict(zip(cols, r)) for r in rows]
        except Exception:
            return []

    # ═══════════════════════════════════════════════════════════════════════════
    # ANALYTICS HELPERS  (raw DuckDB SQL for the UI)
    # ═══════════════════════════════════════════════════════════════════════════

    def query(self, sql: str, params: list = None) -> List[dict]:
        """Execute arbitrary read-only SQL and return list-of-dicts."""
        try:
            with self._conn() as conn:
                rows = conn.execute(sql, params or []).fetchall()
                if not rows:
                    return []
                cols = [d[0] for d in conn.description]
                return [dict(zip(cols, r)) for r in rows]
        except Exception as e:
            print(f"[DuckDB] query error: {e}")
            return []

    def pnl_summary(self, gateway: str = "") -> dict:
        """Aggregate P&L from trades table."""
        where = "WHERE gateway=?" if gateway else ""
        sql = f"""
            SELECT
                COUNT(*)         AS total_trades,
                SUM(price*volume * CASE WHEN direction='long' THEN 1 ELSE -1 END)
                                 AS gross_pnl,
                MAX(price)       AS max_price,
                MIN(price)       AS min_price,
                MIN(datetime)    AS first_trade,
                MAX(datetime)    AS last_trade
            FROM trades {where}
        """
        rows = self.query(sql, [gateway] if gateway else [])
        return rows[0] if rows else {}


# ═══════════════════════════════════════════════════════════════════════════════
# CONTEXT MANAGER WRAPPER
# ═══════════════════════════════════════════════════════════════════════════════

class _TxContext:
    """Open a fresh DuckDB connection, execute, commit, close."""
    def __init__(self, path: str):
        self._path = path
        self._conn = None

    def __enter__(self):
        import duckdb
        self._conn = duckdb.connect(self._path)
        return self._conn

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self._conn:
            if exc_type is None:
                self._conn.commit()
            self._conn.close()
        return False   # do not suppress exceptions


# ═══════════════════════════════════════════════════════════════════════════════
# SINGLETON ACCESSOR
# ═══════════════════════════════════════════════════════════════════════════════

_db_instance: Optional[DuckDBDatabase] = None
_db_lock = threading.Lock()

def get_database(path: str = str(_DEFAULT_PATH)) -> DuckDBDatabase:
    """Return the application-wide DuckDB database singleton."""
    global _db_instance
    if _db_instance is None:
        with _db_lock:
            if _db_instance is None:
                if _DUCK_AVAILABLE:
                    _db_instance = DuckDBDatabase(path)
                else:
                    print("[DuckDB] WARNING: duckdb not installed – storage disabled")
                    # Return a no-op stub so callers don't crash
                    _db_instance = _NullDatabase()
    return _db_instance


class _NullDatabase:
    """No-op database stub used when DuckDB is not installed."""
    def save_bar_data(self, *a, **kw):          return False
    def save_tick_data(self, *a, **kw):         return False
    def load_bar_data(self, *a, **kw):          return []
    def load_tick_data(self, *a, **kw):         return []
    def delete_bar_data(self, *a, **kw):        return 0
    def delete_tick_data(self, *a, **kw):       return 0
    def get_bar_overview(self):                 return []
    def get_tick_overview(self):                return []
    def save_trade(self, *a, **kw):             pass
    def load_trades(self, *a, **kw):            return []
    def save_order(self, *a, **kw):             pass
    def save_strategy_state(self, *a, **kw):   pass
    def load_strategy_state(self, *a, **kw):   return None
    def list_strategy_states(self):            return []
    def save_grid_state(self, *a, **kw):       pass
    def load_grid_state(self, *a, **kw):       return []
    def save_warrant_state(self, *a, **kw):    pass
    def load_warrant_state(self, *a, **kw):    return None
    def log_scalp_signal(self, *a, **kw):      pass
    def load_scalp_signals(self, *a, **kw):    return []
    def query(self, *a, **kw):                 return []
    def pnl_summary(self, *a, **kw):           return {}
