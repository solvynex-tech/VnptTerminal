"""
trader_events.py
────────────────
All event-type string constants for VN.PY Pro Trader.

Three layers of events share the same vnpy EventEngine instance:

  1. Standard vnpy events  (EVENT_TICK / EVENT_ORDER / …)
     Gateways → DataProvider

  2. Futu-specific gateway events  (EVENT_FUTU_*)
     FutuGateway → DataProvider
     For data that has no vnpy standard object: L2 depth, options chain,
     warrants, capital flow, intraday bars.

  3. UI ↔ DataProvider events  (EVENT_UI_* / EVENT_DATA_*)
     EVENT_UI_*   – Qt widgets → DataProvider (user actions)
     EVENT_DATA_* – DataProvider → Qt widgets (rendered content)

Import only from this module; never hard-code event-type strings elsewhere.
The EventEngine instance is created in trader_ui.py and injected everywhere.
"""

# Re-export vnpy primitives so callers need only one import
from vnpy.event import EventEngine, Event  # noqa: F401

# ── 1. Standard vnpy events (re-exported from vnpy.trader.event) ──────────────
from vnpy.trader.event import (
    EVENT_TICK,       # "eTick."      payload: TickData
    EVENT_ORDER,      # "eOrder."     payload: OrderData
    EVENT_TRADE,      # "eTrade."     payload: TradeData
    EVENT_POSITION,   # "ePosition."  payload: PositionData
    EVENT_ACCOUNT,    # "eAccount."   payload: AccountData
    EVENT_CONTRACT,   # "eContract."  payload: ContractData
    EVENT_LOG,        # "eLog"        payload: LogData
)

# EVENT_BAR is not in vnpy 4.3.0, define locally
EVENT_BAR = "eBar."  # payload: BarData

# ── 2. Futu-specific gateway events ──────────────────────────────────────────
# Level-2 order book (10 bids × 10 asks + broker queue counts)
# payload: FutuDepthData
EVENT_FUTU_DEPTH        = "eFutuDepth."

# Full options chain for one underlying on one expiry
# payload: FutuOptionChainData
EVENT_FUTU_OPTION_CHAIN = "eFutuOption."

# Single warrant quote update
# payload: FutuWarrantData
EVENT_FUTU_WARRANT      = "eFutuWarrant."

# Capital-flow bars (large/medium/small, north/south-bound)
# payload: FutuCapitalFlowData
EVENT_FUTU_CAPITAL_FLOW = "eFutuCapFlow."

# Tick-by-tick intraday 分时 data
# payload: FutuRtData
EVENT_FUTU_RT_DATA      = "eFutuRt."

# K-line pushed by OpenD subscription
# payload: FutuKlineData
EVENT_FUTU_KLINE        = "eFutuKline."

# Gateway connectivity change (connect / disconnect / error)
# payload: dict {gateway:str, connected:bool, msg:str}
EVENT_FUTU_STATUS       = "eFutuStatus"

# ── 3a. UI → DataProvider events ─────────────────────────────────────────────
# User selected a different symbol in the watchlist or search bar
EVENT_UI_STOCK_SELECT   = "eUiStockSelect"    # payload: str  display code

# User switched watchlist tab
EVENT_UI_WL_TAB         = "eUiWlTab"          # payload: str  "fav"|"strat"|"sector"

# User clicked refresh on watchlist
EVENT_UI_WL_REFRESH     = "eUiWlRefresh"      # payload: None

# User switched news tab
EVENT_UI_NEWS_TAB       = "eUiNewsTab"        # payload: str  "rel"|"ann"|"rep"

# User confirmed an order in the dialog
EVENT_UI_ORDER_SUBMIT   = "eUiOrderSubmit"    # payload: dict {code,side,px,qty,order_type,sym}

# User clicked Cancel on an open order
EVENT_UI_ORDER_CANCEL   = "eUiOrderCancel"    # payload: str  vt_orderid

# User wants live feed for a symbol (triggers gateway subscription)
EVENT_UI_SUBSCRIBE      = "eUiSubscribe"      # payload: str  vt_symbol

# User changed chart timeframe
EVENT_UI_TF_CHANGE      = "eUiTfChange"       # payload: str  "1m"|"5m"|"15m"|"1h"|"4h"|"1d"|"1w"

# User toggled an indicator button
EVENT_UI_IND_TOGGLE     = "eUiIndToggle"      # payload: dict {name:str, active:bool}

# User switched data-source / account / news-source in source bar
EVENT_UI_SOURCE_SWITCH  = "eUiSourceSwitch"   # payload: dict {grp:str, val:str}

# User clicked Connect / Disconnect for a gateway in Settings
EVENT_UI_CONNECT_GW     = "eUiConnectGw"      # payload: dict {gateway:str, setting:dict}
EVENT_UI_DISCONNECT_GW  = "eUiDisconnectGw"   # payload: str  gateway_name

# ── 3b. DataProvider → UI events ─────────────────────────────────────────────
# Full market snapshot for the currently selected symbol
# payload: dict {code, name, px, chg, pct, sym, o, h, l, pc,
#               vol, amt, mc, pe, h52, live:bool}
EVENT_DATA_SNAPSHOT     = "eDataSnapshot"

# Rebuilt watchlist rows (any time tab / selection / prices change)
# payload: list[dict]  each is {type:"group"|"stock", …}
EVENT_DATA_WL_ROWS      = "eDataWlRows"

# Chart redraw payload (seeds random bars or carries real OHLCV)
# payload: dict {code, is_up, seed, sym, px,
#               bars:[{t,o,h,l,c,v}] or [] for demo mode}
EVENT_DATA_CHART        = "eDataChart"

# Level-2 depth table rows, ready to paint
# payload: dict {rows:[(bvol,bid,ask,avol,bpct,apct)…], mid:str, is_up:bool}
EVENT_DATA_DEPTH        = "eDataDepth"

# News panel items for the active tab
# payload: dict {tab:str, items:[{t:str, m:str}]}
EVENT_DATA_NEWS         = "eDataNews"

# Positions table (all P&L pre-computed)
# payload: list[dict] {code, name, qty, cost, px, sym, pnl, pct}
EVENT_DATA_POSITIONS    = "eDataPositions"

# Order blotter (all orders, newest-first)
# payload: list[dict] {t, code, name, dir, px, qty, st, vt_orderid}
EVENT_DATA_ORDERS       = "eDataOrders"

# Account / cash summary rows
# payload: list[dict] {currency, balance, available, frozen, pnl}
EVENT_DATA_ACCOUNT      = "eDataAccount"

# Order accepted: drives tab-switch + toast notification
# payload: dict {order:dict, message:str, ms:int}
EVENT_DATA_ORDER_DONE   = "eDataOrderDone"

# Toast notification (bottom-center overlay)
# payload: dict {msg:str, ms:int}
EVENT_DATA_TOAST        = "eDataToast"

# Lightweight live-price tick (sub-second, for price-flash animation only)
# payload: dict {code, px, chg, pct, sym}
EVENT_DATA_TICK         = "eDataTick"

# Options chain panel — keyed by underlying + expiry
# payload: dict {underlying:str, expiries:[str], active_expiry:str,
#               chain:[{strike,call_px,call_vol,call_oi,put_px,put_vol,put_oi}]}
EVENT_DATA_OPTION_CHAIN = "eDataOptionChain"

# Warrant list for the current underlying
# payload: list[dict] {code, name, px, leverage, expiry, type, is_up}
EVENT_DATA_WARRANT      = "eDataWarrant"

# Gateway connectivity state (source-bar indicator dot + Settings page)
# payload: dict {gateway:str, connected:bool, msg:str}
EVENT_DATA_GW_STATUS    = "eDataGwStatus"

# ── 4. OKX-specific gateway events ───────────────────────────────────────────
# Perpetual funding rate snapshot (every 8 h or on-demand)
# payload: OkxFundingData {instId, fundingRate, nextFundingRate, fundingTime}
EVENT_OKX_FUNDING       = "eOkxFunding."

# Mark price (separate from last price for margin/liquidation calc)
# payload: OkxMarkData {instId, markPx, indexPx, datetime}
EVENT_OKX_MARK_PRICE    = "eOkxMark."

# Liquidation warning: account margin ratio near threshold
# payload: dict {account, marginRatio, risk_level:"warn"|"critical"}
EVENT_OKX_LIQUIDATION   = "eOkxLiquidation"

# Gateway connect / disconnect / error
# payload: dict {gateway:str, connected:bool, msg:str}
EVENT_OKX_STATUS        = "eOkxStatus"

# ── 5. TQSDK-specific gateway events ─────────────────────────────────────────
# Dominant contract mapping update (主力合约切换)
# payload: dict {underlying:str, dominant:str, pre_dominant:str}
EVENT_TQSDK_DOMINANT    = "eTqDominant."

# Full native TianQin quote (richer than TickData: settlement, oi, etc.)
# payload: TqQuoteData dataclass
EVENT_TQSDK_QUOTE       = "eTqQuote."

# Gateway connect / disconnect / error
# payload: dict {gateway:str, connected:bool, msg:str}
EVENT_TQSDK_STATUS      = "eTqStatus"

# ── 6. Strategy-layer events ──────────────────────────────────────────────────
# Strategy status changed (start / stop / error / param update)
# payload: dict {strategy:str, status:str, params:dict, stats:dict}
EVENT_STRATEGY_STATUS   = "eStratStatus"

# Grid level hit (ETF grid strategy)
# payload: dict {strategy:str, level:int, direction:str, price:float, symbol:str}
EVENT_STRATEGY_GRID_HIT = "eStratGridHit"

# Warrant hedge ratio update
# payload: dict {strategy:str, delta:float, hedge_qty:int, warrant_code:str}
EVENT_STRATEGY_DELTA    = "eStratDelta"

# Signal triggered (scalping KDJ/RSI)
# payload: dict {strategy:str, signal:str, code:str, k:float, d:float, j:float, rsi:float}
EVENT_STRATEGY_SIGNAL   = "eStratSignal"

# UI requests strategy action (start / stop / set_param)
# payload: dict {strategy:str, action:str, params:dict}
EVENT_UI_STRATEGY_CMD   = "eUiStratCmd"

# UI requests DuckDB query result
# payload: dict {query_id:str, symbol:str, interval:str, limit:int}
EVENT_UI_DB_QUERY       = "eUiDbQuery"

# DuckDB query result → UI
# payload: dict {query_id:str, bars:[{t,o,h,l,c,v}]}
EVENT_DATA_DB_BARS      = "eDataDbBars"

# ── 7. PPO-specific events ─────────────────────────────────────────────────────
# PPO inference server status change
# payload: dict {server:str, status:str, addr:str, model:str}
EVENT_PPO_SERVER_STATUS   = "ePpoServerStatus"

# PPO action taken (direction + qty_bin)
# payload: dict {strategy:str, action:[int,int], value:float, reward:float,
#               r1:float, r2:float, r3:float}
EVENT_PPO_ACTION          = "ePpoAction"

# PPO training iteration result
# payload: dict {iteration:int, mean_reward:float, w1:float, w2:float,
#               sharpe:float, drawdown:float}
EVENT_PPO_TRAIN_RESULT    = "ePpoTrainResult"

# UI requests PPO inference server start/stop
# payload: dict {action:str, checkpoint:str, addr:str}
EVENT_UI_PPO_SERVER_CMD   = "eUiPpoServerCmd"

# UI requests PPO training start
# payload: dict {action:str, n_iters:int, workers:int, symbol:str}
EVENT_UI_PPO_TRAIN_CMD    = "eUiPpoTrainCmd"
