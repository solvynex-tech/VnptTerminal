#!/usr/bin/env python3
"""
trader_ui.py
────────────
VN.PY Pro Trader – Qt presentation layer.

Every widget subscribes to the EventEngine with its own typed Signal as
the handler.  PySide6 automatically delivers cross-thread signals via its
internal queued-connection mechanism, so every widget handler runs safely
on the Qt main thread even though the EventEngine fires callbacks from its
own worker thread.

    event_engine.register(EVENT_DATA_SNAPSHOT,
                          lambda e: self._snap_sig.emit(e.data))
    self._snap_sig.connect(self._on_snapshot)   # runs on Qt main thread ✓

User actions put EVENT_UI_* events onto the EventEngine:
    event_engine.put(Event(EVENT_UI_STOCK_SELECT, code))

The DataProvider (trader_data.py) listens for those and responds with
EVENT_DATA_* events that circle back to widgets here.

Entry point:  python trader_ui.py
"""

from __future__ import annotations

import math
import random
import sys
from datetime import datetime
from functools import partial
from typing import Dict, List

from PySide6.QtCore  import Qt, QTimer, Signal, Slot, QSize, QRectF, QRect
from PySide6.QtGui   import (
    QColor, QFont, QFontDatabase, QLinearGradient, QPainter,
    QPainterPath, QPen, QBrush,
)
from PySide6.QtWidgets import (
    QAbstractItemView, QApplication, QComboBox, QDialog, QDialogButtonBox,
    QFrame, QGridLayout, QHBoxLayout, QHeaderView, QLabel, QLineEdit,
    QMainWindow, QMenu, QPushButton, QScrollArea, QSizePolicy,
    QSplitter, QStackedWidget, QTableWidget, QTableWidgetItem,
    QVBoxLayout, QWidget,
)

from vnpy.event import Event, EventEngine
from vnpy.trader.engine import MainEngine

from vnpy_terminal.core.events import (
    # UI → Data
    EVENT_UI_STOCK_SELECT, EVENT_UI_WL_TAB, EVENT_UI_WL_REFRESH,
    EVENT_UI_NEWS_TAB, EVENT_UI_ORDER_SUBMIT, EVENT_UI_ORDER_CANCEL,
    EVENT_UI_SOURCE_SWITCH, EVENT_UI_CONNECT_GW, EVENT_UI_DISCONNECT_GW,
    EVENT_UI_STRATEGY_CMD,
    # Data → UI
    EVENT_DATA_SNAPSHOT, EVENT_DATA_WL_ROWS, EVENT_DATA_CHART,
    EVENT_DATA_DEPTH, EVENT_DATA_NEWS, EVENT_DATA_POSITIONS,
    EVENT_DATA_ORDERS, EVENT_DATA_ACCOUNT, EVENT_DATA_ORDER_DONE,
    EVENT_DATA_TOAST, EVENT_DATA_TICK, EVENT_DATA_GW_STATUS,
    # Strategy events
    EVENT_STRATEGY_STATUS, EVENT_STRATEGY_SIGNAL,
    EVENT_STRATEGY_DELTA, EVENT_STRATEGY_GRID_HIT,
)
from vnpy_terminal.core.data import (
    DataProvider, SETTINGS, SOURCES,
    FUTU_DEFAULT_SETTING, OKX_DEFAULT_SETTING, TQSDK_DEFAULT_SETTING,
)
from vnpy_terminal.gateways.futu import FutuGateway
from vnpy_terminal.gateways.okx import OkxGateway
from vnpy_terminal.gateways.tqsdk import TqsdkGateway

# ═══════════════════════════════════════════════════════════════════════════════
# PALETTE & GLOBAL QSS
# ═══════════════════════════════════════════════════════════════════════════════
BG   = "#0e1017"; BG1 = "#13161e"; BG2 = "#191d28"
BG3  = "#1e2333"; BDR = "#232840"; BDR2 = "#2a3050"
T1   = "#dde4f0"; T2  = "#7a89a8"; T3  = "#4a5570"
UP   = "#1db87a"; DN  = "#e84b4b"; BLUE = "#3d7eff"

def c(h: str) -> QColor: return QColor(h)

GLOBAL_QSS = f"""
QWidget      {{ background:{BG};   color:{T1};  font-size:12px; border:none; outline:none; }}
QSplitter::handle {{ background:{BDR}; width:1px; height:1px; }}
QScrollBar:vertical   {{ background:{BG};  width:4px; margin:0; }}
QScrollBar::handle:vertical {{ background:{BDR2}; border-radius:2px; min-height:20px; }}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height:0; }}
QScrollBar:horizontal {{ background:{BG};  height:4px; }}
QScrollBar::handle:horizontal {{ background:{BDR2}; border-radius:2px; }}
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{ width:0; }}
QLineEdit  {{ background:{BG2}; color:{T1}; border:1px solid {BDR2};
              border-radius:5px; padding:5px 10px; font-size:12px; }}
QLineEdit:focus {{ border-color:{BLUE}; }}
QComboBox  {{ background:{BG2}; color:{T1}; border:1px solid {BDR2};
              border-radius:5px; padding:4px 8px; font-size:12px; }}
QComboBox:hover {{ border-color:{BLUE}; }}
QComboBox::drop-down {{ border:none; width:20px; }}
QComboBox::down-arrow {{ image:none; border-left:4px solid transparent;
    border-right:4px solid transparent; border-top:5px solid {T3}; margin-right:6px; }}
QComboBox QAbstractItemView {{ background:{BG1}; color:{T1};
    border:1px solid {BDR2}; selection-background-color:{BG3}; outline:none; padding:4px; }}
QTableWidget {{ background:{BG1}; gridline-color:{BDR}; border:none; font-size:11px; }}
QTableWidget::item {{ padding:4px 8px; border:none; color:{T1}; }}
QTableWidget::item:selected {{ background:{BG3}; color:{T1}; }}
QHeaderView {{ background:{BG1}; }}
QHeaderView::section {{ background:{BG1}; color:{T3}; font-size:10px;
    padding:5px 8px; border:none; border-bottom:1px solid {BDR}; }}
QMenu {{ background:{BG1}; color:{T1}; border:1px solid {BDR2};
         border-radius:8px; padding:5px; }}
QMenu::item {{ padding:7px 18px; border-radius:4px; font-size:12px; }}
QMenu::item:selected {{ background:{BG3}; }}
QMenu::separator {{ height:1px; background:{BDR}; margin:3px 6px; }}
QDialog {{ background:{BG1}; }}
QToolTip {{ background:{BG2}; color:{T1}; border:1px solid {BDR2};
            padding:4px 8px; border-radius:4px; }}
"""

# ── Widget helpers ─────────────────────────────────────────────────────────────
def lbl(text: str, color=T1, size=12, bold=False, mono=False) -> QLabel:
    w = QLabel(text); f = w.font()
    f.setPointSize(size)
    if bold: f.setBold(True)
    if mono: f.setFamily("Consolas,'Courier New',monospace")
    w.setFont(f); w.setStyleSheet(f"color:{color}; background:transparent;")
    return w

def hsep() -> QFrame:
    f = QFrame(); f.setFrameShape(QFrame.HLine)
    f.setStyleSheet(f"background:{BDR}; max-height:1px;"); return f

def sbtn(text, bg=BG2, fg=T2, hfg=T1, bdr=BDR2, r=6, px=14, py=5, sz=12, bold=False):
    b = QPushButton(text); f = b.font(); f.setPointSize(sz)
    if bold: f.setBold(True)
    b.setFont(f); b.setCursor(Qt.PointingHandCursor)
    b.setStyleSheet(f"""QPushButton{{background:{bg};color:{fg};border:1px solid {bdr};
        border-radius:{r}px;padding:{py}px {px}px;}}
        QPushButton:hover{{color:{hfg};border-color:{BLUE};}}""")
    return b

def nav_btn(text: str, active=False) -> QPushButton:
    b = QPushButton(text); b.setCheckable(True); b.setChecked(active)
    b.setCursor(Qt.PointingHandCursor)
    f = b.font(); f.setPointSize(12); b.setFont(f)
    b.setStyleSheet(f"""QPushButton{{background:transparent;color:{T2};border:none;
        border-radius:6px;padding:6px 18px;}}
        QPushButton:hover{{background:{BG2};color:{T1};}}
        QPushButton:checked{{background:{BG3};color:{T1};}}""")
    return b

def _put(ee: EventEngine, event_type: str, data=None) -> None:
    """Convenience: post a UI event onto the EventEngine."""
    ee.put(Event(event_type, data))


# ═══════════════════════════════════════════════════════════════════════════════
# TOAST
# ═══════════════════════════════════════════════════════════════════════════════
class Toast(QLabel):
    _sig = Signal(object)   # dict {msg, ms}

    def __init__(self, event_engine: EventEngine, parent: QWidget):
        super().__init__(parent)
        self.setAlignment(Qt.AlignCenter)
        self.setStyleSheet(f"background:{BG2}; color:{T1}; border:1px solid {BDR2};"
                           " border-radius:8px; padding:8px 20px; font-size:12px;")
        self._timer = QTimer(self); self._timer.setSingleShot(True)
        self._timer.timeout.connect(self.hide)
        self.hide()
        # Subscribe
        event_engine.register(EVENT_DATA_TOAST, lambda e: self._sig.emit(e.data))
        self._sig.connect(self._show)

    @Slot(object)
    def _show(self, payload: dict) -> None:
        self.setText(payload["msg"]); self.adjustSize()
        p = self.parent()
        self.move((p.width()-self.width())//2, p.height()-self.height()-24)
        self.show(); self.raise_()
        self._timer.start(payload.get("ms", 1800))

    def resizeEvent(self, e):
        p = self.parent()
        if p: self.move((p.width()-self.width())//2, p.height()-self.height()-24)


# ═══════════════════════════════════════════════════════════════════════════════
# CHART WIDGETS
# ═══════════════════════════════════════════════════════════════════════════════
class ChartWidget(QWidget):
    """Smooth Catmull-Rom area chart.  Redraws on DATA_CHART events."""
    _sig = Signal(object)

    def __init__(self, event_engine: EventEngine):
        super().__init__()
        self.setMinimumHeight(240)
        self._pts: List[float] = []; self._is_up = True
        self._tag = ""; self._clr = BLUE
        event_engine.register(EVENT_DATA_CHART, lambda e: self._sig.emit(e.data))
        self._sig.connect(self._on_chart)

    @Slot(object)
    def _on_chart(self, payload: dict) -> None:
        self._is_up = payload["is_up"]; self._clr = BLUE if self._is_up else DN
        self._tag   = f"{payload['sym']}{payload['px']}"
        seed        = payload["seed"]
        random.seed(seed); N = 80; y = 0.75
        trend       = -0.004 if self._is_up else 0.003
        self._pts   = []
        for i in range(N):
            y += trend + math.sin(i*0.4+seed)*0.003 + (random.random()-0.5)*0.010
            y  = max(0.05, min(0.95, y)); self._pts.append(y)
        self.update()

    def paintEvent(self, _):
        p = QPainter(self); p.setRenderHint(QPainter.Antialiasing)
        W, H = self.width(), self.height()
        p.fillRect(0, 0, W, H, c(BG))
        p.setPen(QPen(c(BG3), 0.8))
        for fr in [0.25, 0.5, 0.75]: p.drawLine(0, int(H*fr), W, int(H*fr))
        if not self._pts: p.end(); return
        N  = len(self._pts)
        xs = [i/(N-1)*W for i in range(N)]; ys = [H*v for v in self._pts]
        clr = self._clr
        path = QPainterPath(); path.moveTo(xs[0], ys[0])
        for i in range(N-1):
            p0x,p0y = xs[max(0,i-1)],  ys[max(0,i-1)]
            p1x,p1y = xs[i],            ys[i]
            p2x,p2y = xs[i+1],          ys[i+1]
            p3x,p3y = xs[min(N-1,i+2)], ys[min(N-1,i+2)]
            cp1x = p1x+(p2x-p0x)/6; cp1y = p1y+(p2y-p0y)/6
            cp2x = p2x-(p3x-p1x)/6; cp2y = p2y-(p3y-p1y)/6
            path.cubicTo(cp1x,cp1y, cp2x,cp2y, p2x,p2y)
        fill = QPainterPath(path)
        fill.lineTo(xs[-1],H); fill.lineTo(xs[0],H); fill.closeSubpath()
        grad = QLinearGradient(0,0,0,H)
        fc = QColor(clr); fc.setAlpha(56); gc = QColor(clr); gc.setAlpha(0)
        grad.setColorAt(0.0,fc); grad.setColorAt(1.0,gc)
        p.fillPath(fill, QBrush(grad))
        p.setPen(QPen(c(clr),2,Qt.SolidLine,Qt.RoundCap,Qt.RoundJoin)); p.drawPath(path)
        ly = ys[-1]
        dp = QPen(c(clr),0.7,Qt.DashLine); dp.setDashPattern([5,4]); p.setPen(dp)
        p.drawLine(0,int(ly),W,int(ly))
        if self._tag:
            p.setPen(Qt.NoPen); p.setBrush(c(clr))
            tr = QRectF(W-60, ly-9, 58, 18); p.drawRoundedRect(tr,3,3)
            p.setPen(QPen(QColor("white"),1)); p.setFont(QFont("Consolas",9))
            p.drawText(tr, Qt.AlignCenter, self._tag)
        p.end()


class VolumeWidget(QWidget):
    _sig = Signal(object)

    def __init__(self, event_engine: EventEngine):
        super().__init__()
        self.setFixedHeight(60); self._seed = 0; self._is_up = True
        event_engine.register(EVENT_DATA_CHART, lambda e: self._sig.emit(e.data))
        self._sig.connect(self._on_chart)

    @Slot(object)
    def _on_chart(self, p: dict) -> None:
        self._seed = p["seed"]; self._is_up = p["is_up"]; self.update()

    def paintEvent(self, _):
        p = QPainter(self); p.setRenderHint(QPainter.Antialiasing)
        W,H = self.width(), self.height()
        p.fillRect(0,0,W,H,c(BG))
        p.setPen(QPen(c(BDR),0.8)); p.drawLine(0,0,W,0)
        N=60; random.seed(self._seed); bw = W/N
        for i in range(N):
            h = max(2, abs(math.sin(i*0.5+self._seed))*(H-8)*random.uniform(0.3,1.0))
            h = min(H-2,h); up = math.sin(i*0.4+self._seed+1)>0
            col = QColor(UP if up else DN); col.setAlpha(180)
            p.fillRect(QRectF(i*bw+bw*0.1, H-h, bw*0.8, h), col)
        p.end()


# ═══════════════════════════════════════════════════════════════════════════════
# DEPTH WIDGET  (real L2 from FutuGateway or demo synthetic)
# ═══════════════════════════════════════════════════════════════════════════════
class DepthWidget(QWidget):
    _sig = Signal(object)

    def __init__(self, event_engine: EventEngine):
        super().__init__()
        self._rows: list = []; self._mid = "--"; self._is_up = True
        event_engine.register(EVENT_DATA_DEPTH, lambda e: self._sig.emit(e.data))
        self._sig.connect(self._on_depth)

    @Slot(object)
    def _on_depth(self, payload: dict) -> None:
        self._rows  = payload["rows"]
        self._mid   = payload["mid"]
        self._is_up = payload["is_up"]
        self.update()

    def paintEvent(self, _):
        p = QPainter(self); p.setRenderHint(QPainter.Antialiasing)
        W,H = self.width(), self.height()
        p.fillRect(0,0,W,H,c(BG1))
        if not self._rows: p.end(); return
        row_h = 22
        hf = QFont("Consolas",9); p.setFont(hf)
        p.setPen(c(UP)); p.drawText(QRect(0,0,W//2-10,18), Qt.AlignLeft|Qt.AlignVCenter,  " Bid Vol  Bid")
        p.setPen(c(DN)); p.drawText(QRect(W//2+10,0,W//2-10,18), Qt.AlignRight|Qt.AlignVCenter, "Ask  Ask Vol ")
        y = 20
        for bv, bid_px, ask_px, av, bpct, apct in self._rows:
            bbw=int((W//2)*bpct*0.8); abw=int((W//2)*apct*0.8)
            bc=QColor(UP);bc.setAlpha(40); p.fillRect(QRect(W//2-bbw,y,bbw,row_h-2),bc)
            ac=QColor(DN);ac.setAlpha(40); p.fillRect(QRect(W//2,y,abw,row_h-2),ac)
            rf=QFont("Consolas",11); p.setFont(rf)
            p.setPen(c(T3)); p.drawText(QRect(2,y,36,row_h), Qt.AlignRight|Qt.AlignVCenter, str(bv))
            p.setPen(c(UP)); p.drawText(QRect(40,y,W//2-44,row_h), Qt.AlignRight|Qt.AlignVCenter, bid_px)
            p.setPen(c(DN)); p.drawText(QRect(W//2+4,y,W//2-44,row_h), Qt.AlignLeft|Qt.AlignVCenter, ask_px)
            p.setPen(c(T3)); p.drawText(QRect(W-38,y,36,row_h), Qt.AlignLeft|Qt.AlignVCenter, str(av))
            y += row_h
        p.setPen(QPen(c(BDR),1)); p.drawLine(0,y,W,y)
        mf=QFont("Consolas",14); mf.setBold(True); p.setFont(mf)
        p.setPen(c(UP) if self._is_up else c(DN))
        p.drawText(QRect(0,y+1,W,26), Qt.AlignCenter,
                   f"{self._mid} {'▲' if self._is_up else '▼'}")
        p.end()

    def sizeHint(self): return QSize(220,160)


# ═══════════════════════════════════════════════════════════════════════════════
# WATCHLIST PANEL
# ═══════════════════════════════════════════════════════════════════════════════
class WatchlistRow(QWidget):
    """Single stock row; emits EVENT_UI_STOCK_SELECT on click."""
    def __init__(self, row: dict, ee: EventEngine):
        super().__init__()
        self._code = row["code"]; self._sel = row["selected"]; self._ee = ee
        self.setCursor(Qt.PointingHandCursor); self.setFixedHeight(48)
        clr = UP if row["pct"] >= 0 else DN
        lo  = QHBoxLayout(self); lo.setContentsMargins(14,6,14,6); lo.setSpacing(0)
        lft = QVBoxLayout(); lft.setSpacing(1)
        cl  = lbl(row["code"], T1, 12, bold=True, mono=True)
        nl  = lbl(row["name"], T3, 10); nl.setMaximumWidth(110)
        lft.addWidget(cl); lft.addWidget(nl)
        rgt = QVBoxLayout(); rgt.setSpacing(1); rgt.setAlignment(Qt.AlignRight)
        px_s  = f"{row['px']:,}" if isinstance(row["px"],(int,float)) else str(row["px"])
        pct_s = f"+{row['pct']}%" if row["pct"]>=0 else f"{row['pct']}%"
        rgt.addWidget(lbl(px_s,  clr,12,mono=True), 0, Qt.AlignRight)
        rgt.addWidget(lbl(pct_s, clr,10,mono=True), 0, Qt.AlignRight)
        lo.addLayout(lft); lo.addStretch(); lo.addLayout(rgt)
        self._refresh_bg()

    def _refresh_bg(self):
        self.setStyleSheet(f"background:{BG3};" if self._sel else "background:transparent;")

    def mousePressEvent(self, _):
        _put(self._ee, EVENT_UI_STOCK_SELECT, self._code)

    def enterEvent(self, _):
        if not self._sel: self.setStyleSheet(f"background:{BG2};")
    def leaveEvent(self, _):
        if not self._sel: self.setStyleSheet("background:transparent;")


class WatchlistPanel(QWidget):
    _wl_sig  = Signal(object)   # list[dict]
    _news_sig = Signal(object)  # dict {tab, items}

    def __init__(self, ee: EventEngine):
        super().__init__()
        self._ee = ee; self._tab = "fav"
        self.setStyleSheet(f"background:{BG1};")
        root = QVBoxLayout(self); root.setContentsMargins(0,0,0,0); root.setSpacing(0)

        # Header
        hdr = QWidget(); hdr.setStyleSheet(f"background:{BG1};")
        hl  = QHBoxLayout(hdr); hl.setContentsMargins(14,10,14,8)
        hl.addWidget(lbl("自选",T1,12,bold=True)); hl.addStretch()
        ref = QPushButton("↻"); ref.setFixedSize(22,22)
        ref.setStyleSheet(f"background:transparent;color:{T3};font-size:14px;border:none;")
        ref.setCursor(Qt.PointingHandCursor)
        ref.clicked.connect(lambda: _put(ee, EVENT_UI_WL_REFRESH))
        add = QPushButton("+"); add.setFixedSize(22,22)
        add.setStyleSheet(f"background:transparent;color:{T3};font-size:16px;border:none;")
        add.setCursor(Qt.PointingHandCursor)
        hl.addWidget(ref); hl.addWidget(add)
        root.addWidget(hdr)

        # Tab pills
        tr = QWidget(); tr.setStyleSheet(f"background:{BG1};")
        tl = QHBoxLayout(tr); tl.setContentsMargins(10,0,10,8); tl.setSpacing(2)
        self._tab_btns: Dict[str,QPushButton] = {}
        for key, txt in [("fav","自选"),("strat","策略"),("sector","行业")]:
            b = QPushButton(txt); b.setCheckable(True); b.setCursor(Qt.PointingHandCursor)
            b.setChecked(key=="fav"); b.setStyleSheet(self._ts(key=="fav"))
            b.clicked.connect(partial(self._switch_tab, key, b))
            self._tab_btns[key] = b; tl.addWidget(b)
        tl.addStretch(); root.addWidget(tr)

        # Scroll list
        self._scroll = QScrollArea(); self._scroll.setWidgetResizable(True)
        self._scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self._scroll.setStyleSheet(f"background:{BG1}; border:none;")
        self._list_w = QWidget(); self._list_w.setStyleSheet(f"background:{BG1};")
        self._list_l = QVBoxLayout(self._list_w)
        self._list_l.setContentsMargins(0,0,0,0); self._list_l.setSpacing(0)
        self._list_l.addStretch()
        self._scroll.setWidget(self._list_w)
        root.addWidget(self._scroll, 1)
        root.addWidget(hsep())
        root.addWidget(self._build_news())

        # Subscribe
        ee.register(EVENT_DATA_WL_ROWS, lambda e: self._wl_sig.emit(e.data))
        self._wl_sig.connect(self._on_wl_rows)

    def _ts(self, a):
        bg=BG3 if a else "transparent"; fg=T1 if a else T2
        return f"QPushButton{{background:{bg};color:{fg};border:none;border-radius:5px;padding:4px 14px;font-size:11px;}} QPushButton:hover{{color:{T1};}}"

    def _switch_tab(self, key: str, btn: QPushButton) -> None:
        self._tab = key
        for k, b in self._tab_btns.items(): b.setStyleSheet(self._ts(k==key)); b.setChecked(k==key)
        _put(self._ee, EVENT_UI_WL_TAB, key)

    @Slot(object)
    def _on_wl_rows(self, rows: list) -> None:
        while self._list_l.count() > 1:
            item = self._list_l.takeAt(0)
            if item.widget(): item.widget().deleteLater()
        for row in rows:
            if row["type"] == "group":
                g = QWidget(); g.setStyleSheet("background:transparent;")
                gl = QHBoxLayout(g); gl.setContentsMargins(14,6,0,2)
                dot = QLabel("●"); dot.setStyleSheet(f"color:{UP};font-size:8px;background:transparent;")
                gl.addWidget(dot); gl.addWidget(lbl(row["label"],T3,10,mono=True)); gl.addStretch()
                self._list_l.insertWidget(self._list_l.count()-1, g)
            else:
                wr = WatchlistRow(row, self._ee)
                self._list_l.insertWidget(self._list_l.count()-1, wr)

    def _build_news(self) -> QWidget:
        w = QWidget(); w.setStyleSheet(f"background:{BG1};")
        vl = QVBoxLayout(w); vl.setContentsMargins(0,0,0,0); vl.setSpacing(0)
        tw = QWidget(); tw.setStyleSheet(f"background:{BG1};")
        tl = QHBoxLayout(tw); tl.setContentsMargins(10,6,10,4); tl.setSpacing(2)
        self._news_tabs: Dict[str,QPushButton] = {}
        for key, txt in [("rel","相关"),("ann","公告"),("rep","研报")]:
            b = QPushButton(txt); b.setCheckable(True); b.setChecked(key=="rel")
            b.setCursor(Qt.PointingHandCursor); b.setStyleSheet(self._nts(key=="rel"))
            b.clicked.connect(partial(self._switch_news, key, b))
            self._news_tabs[key] = b; tl.addWidget(b)
        tl.addStretch(); vl.addWidget(tw)
        self._news_list_w = QWidget(); self._news_list_w.setStyleSheet(f"background:{BG1};")
        self._news_list_l = QVBoxLayout(self._news_list_w)
        self._news_list_l.setContentsMargins(0,0,0,0); self._news_list_l.setSpacing(0)
        vl.addWidget(self._news_list_w)
        # Subscribe
        self._ee.register(EVENT_DATA_NEWS, lambda e: self._news_sig.emit(e.data))
        self._news_sig.connect(self._on_news)
        return w

    def _nts(self, a):
        bg=BG3 if a else "transparent"; fg=T1 if a else T2
        return f"QPushButton{{background:{bg};color:{fg};border:none;border-radius:4px;padding:3px 10px;font-size:11px;}} QPushButton:hover{{color:{T1};}}"

    def _switch_news(self, key: str, btn: QPushButton) -> None:
        for k, b in self._news_tabs.items(): b.setStyleSheet(self._nts(k==key)); b.setChecked(k==key)
        _put(self._ee, EVENT_UI_NEWS_TAB, key)

    @Slot(object)
    def _on_news(self, payload: dict) -> None:
        while self._news_list_l.count():
            item = self._news_list_l.takeAt(0)
            if item.widget(): item.widget().deleteLater()
        for item in payload["items"]:
            nw = QWidget(); nw.setStyleSheet("background:transparent;"); nw.setCursor(Qt.PointingHandCursor)
            nl = QVBoxLayout(nw); nl.setContentsMargins(14,8,14,8); nl.setSpacing(2)
            tl2 = QLabel(item["t"]); tl2.setWordWrap(True)
            tl2.setStyleSheet(f"color:{T1}; font-size:11px; background:transparent;")
            nl.addWidget(tl2); nl.addWidget(lbl(item["m"],T3,10,mono=True))
            nw.enterEvent = lambda e, x=nw: x.setStyleSheet(f"background:{BG2};")
            nw.leaveEvent = lambda e, x=nw: x.setStyleSheet("background:transparent;")
            self._news_list_l.addWidget(nw); self._news_list_l.addWidget(hsep())


# ═══════════════════════════════════════════════════════════════════════════════
# SNAPSHOT BAR  (DATA_SNAPSHOT + DATA_TICK)
# ═══════════════════════════════════════════════════════════════════════════════
class SnapshotBar(QWidget):
    _snap_sig = Signal(object)   # dict full snapshot
    _tick_sig = Signal(object)   # dict lightweight tick

    def __init__(self, ee: EventEngine):
        super().__init__()
        self.setStyleSheet(f"background:{BG};")
        lo = QHBoxLayout(self); lo.setContentsMargins(16,12,16,10); lo.setSpacing(0)
        left = QVBoxLayout(); left.setSpacing(2)
        hdr_row = QHBoxLayout(); hdr_row.setSpacing(10)
        self._code_l  = lbl("--", T1,16,bold=True,mono=True)
        self._name_l  = lbl("--", T2,13)
        self._live_dot = QLabel("●"); self._live_dot.setStyleSheet(f"color:{T3};font-size:8px;background:transparent;")
        src_btn = sbtn("源: FUTU",BG2,T2,T1,BDR2,5,10,3,11); src_btn.setFixedHeight(24)
        hdr_row.addWidget(self._code_l); hdr_row.addWidget(self._name_l)
        hdr_row.addWidget(self._live_dot); hdr_row.addStretch(); hdr_row.addWidget(src_btn)
        left.addLayout(hdr_row)
        price_row = QHBoxLayout(); price_row.setSpacing(10)
        self._price_l = lbl("--",UP,28,bold=True,mono=True)
        chg_col = QVBoxLayout(); chg_col.setSpacing(2); chg_col.setAlignment(Qt.AlignBottom)
        self._chg_l = lbl("--",UP,14,mono=True); self._pct_l = lbl("--",UP,13,mono=True)
        chg_col.addWidget(self._chg_l); chg_col.addWidget(self._pct_l)
        price_row.addWidget(self._price_l); price_row.addLayout(chg_col); price_row.addStretch()
        left.addLayout(price_row)
        lo.addLayout(left, 0); lo.addSpacing(20)
        self._stat_labels: Dict[str, QLabel] = {}
        grid = QGridLayout(); grid.setSpacing(4); grid.setHorizontalSpacing(20)
        for idx,(cap,key) in enumerate([("今开","o"),("最高","h"),("成交量","vol"),
                                        ("昨收","pc"),("最低","l"),("成交额","amt"),
                                        ("市值","mc"),("市盈率","pe"),("52周高","h52")]):
            grp = QVBoxLayout(); grp.setSpacing(1)
            grp.addWidget(lbl(cap,T3,10))
            val = lbl("--",T1,12,mono=True); self._stat_labels[key] = val; grp.addWidget(val)
            gw = QWidget(); gw.setLayout(grp); gw.setStyleSheet("background:transparent;")
            grid.addWidget(gw, idx//3, idx%3)
        lo.addLayout(grid); lo.addStretch()
        # Subscribe
        ee.register(EVENT_DATA_SNAPSHOT, lambda e: self._snap_sig.emit(e.data))
        ee.register(EVENT_DATA_TICK,     lambda e: self._tick_sig.emit(e.data))
        self._snap_sig.connect(self._on_snapshot)
        self._tick_sig.connect(self._on_tick)

    @Slot(object)
    def _on_snapshot(self, s: dict) -> None:
        up  = s["pct"] >= 0; clr = UP if up else DN; sgn = "+" if up else ""
        self._code_l.setText(s["code"]); self._name_l.setText(s["name"])
        live_color = UP if s.get("live") else T3
        self._live_dot.setStyleSheet(f"color:{live_color};font-size:8px;background:transparent;")
        self._price_l.setText(f"{s['sym']}{s['px']:,}")
        self._price_l.setStyleSheet(f"color:{clr}; background:transparent;")
        self._chg_l.setText(f"{sgn}{s['sym']}{abs(s['chg']):.2f}")
        self._chg_l.setStyleSheet(f"color:{clr}; background:transparent;")
        self._pct_l.setText(f"{sgn}{s['pct']}%")
        self._pct_l.setStyleSheet(f"color:{clr}; background:transparent;")
        for key, fmt in [("o",f"{s['sym']}{s['o']}"),("h",f"{s['sym']}{s['h']}"),
                          ("vol",s["vol"]),("pc",f"{s['sym']}{s['pc']}"),
                          ("l",f"{s['sym']}{s['l']}"),("amt",s["amt"]),
                          ("mc",s["mc"]),("pe",str(s["pe"])),("h52",f"{s['sym']}{s['h52']}")]:
            if key in self._stat_labels: self._stat_labels[key].setText(fmt)
        flash = "#1db87a44" if clr == UP else "#e84b4b44"
        self._price_l.setStyleSheet(f"color:{clr}; background:{flash}; border-radius:4px;")
        QTimer.singleShot(400, lambda: self._price_l.setStyleSheet(f"color:{clr}; background:transparent;"))

    @Slot(object)
    def _on_tick(self, t: dict) -> None:
        up  = t["pct"] >= 0; clr = UP if up else DN; sgn = "+" if up else ""
        self._price_l.setText(f"{t['sym']}{t['px']:,}")
        self._price_l.setStyleSheet(f"color:{clr}; background:transparent;")
        self._chg_l.setText(f"{sgn}{t['sym']}{abs(t['chg']):.2f}")
        self._chg_l.setStyleSheet(f"color:{clr}; background:transparent;")
        self._pct_l.setText(f"{sgn}{t['pct']}%")
        self._pct_l.setStyleSheet(f"color:{clr}; background:transparent;")


# ═══════════════════════════════════════════════════════════════════════════════
# CHART AREA  (toolbar + ChartWidget + VolumeWidget)
# ═══════════════════════════════════════════════════════════════════════════════
class ChartArea(QWidget):
    def __init__(self, ee: EventEngine):
        super().__init__()
        self._ee = ee; self.setStyleSheet(f"background:{BG};")
        vl = QVBoxLayout(self); vl.setContentsMargins(0,0,0,0); vl.setSpacing(0)
        tb = QWidget(); tb.setStyleSheet(f"background:{BG};")
        tbl = QHBoxLayout(tb); tbl.setContentsMargins(14,8,14,6); tbl.setSpacing(3)
        self._tf_btns: Dict[str,QPushButton] = {}
        for tf in ["1m","5m","15m","1h","4h","1d","1w"]:
            b = QPushButton(tf); b.setCheckable(True); b.setCursor(Qt.PointingHandCursor)
            b.setStyleSheet(self._tfs(tf=="15m")); b.setChecked(tf=="15m")
            b.clicked.connect(partial(self._set_tf, tf, b))
            self._tf_btns[tf] = b; tbl.addWidget(b)
        tbl.addStretch()
        for ind in ["MA","MACD","RSI","BOLL"]:
            b = QPushButton(ind); b.setCheckable(True); b.setChecked(ind=="MACD")
            b.setCursor(Qt.PointingHandCursor); b.setStyleSheet(self._inds(ind=="MACD"))
            b.clicked.connect(partial(self._tog_ind, b)); tbl.addWidget(b)
        vl.addWidget(tb)
        vl.addWidget(ChartWidget(ee), 1)
        vl.addWidget(VolumeWidget(ee))

    def _tfs(self, a):
        if a: return f"QPushButton{{background:{BLUE};color:white;border:none;border-radius:5px;padding:4px 10px;font-size:11px;font-family:Consolas;}}"
        return f"QPushButton{{background:transparent;color:{T2};border:1px solid transparent;border-radius:5px;padding:4px 10px;font-size:11px;font-family:Consolas;}} QPushButton:hover{{color:{T1};}}"
    def _inds(self, a):
        if a: return f"QPushButton{{background:{BLUE};color:white;border:1px solid {BLUE};border-radius:5px;padding:4px 10px;font-size:11px;font-family:Consolas;}}"
        return f"QPushButton{{background:transparent;color:{T2};border:1px solid {BDR2};border-radius:5px;padding:4px 10px;font-size:11px;font-family:Consolas;}} QPushButton:hover{{color:{T1};}}"
    def _set_tf(self, tf: str, btn: QPushButton) -> None:
        for k, b in self._tf_btns.items(): b.setStyleSheet(self._tfs(k==tf)); b.setChecked(k==tf)
        _put(self._ee, EVENT_DATA_TOAST, dict(msg=f"切换至 {tf}", ms=1200))
    def _tog_ind(self, btn: QPushButton) -> None:
        btn.setChecked(not btn.isChecked()); btn.setStyleSheet(self._inds(btn.isChecked()))


# ═══════════════════════════════════════════════════════════════════════════════
# BOTTOM TABS  (positions / orders / history / cash / account)
# ═══════════════════════════════════════════════════════════════════════════════
class BottomTabs(QWidget):
    _pos_sig  = Signal(object)
    _ord_sig  = Signal(object)
    _acc_sig  = Signal(object)
    _done_sig = Signal(object)

    def __init__(self, ee: EventEngine):
        super().__init__()
        self._ee = ee
        self.setFixedHeight(130); self.setStyleSheet(f"background:{BG1};")
        vl = QVBoxLayout(self); vl.setContentsMargins(0,0,0,0); vl.setSpacing(0)
        tbar = QWidget(); tbar.setStyleSheet(f"background:{BG1};")
        tbl  = QHBoxLayout(tbar); tbl.setContentsMargins(14,0,0,0); tbl.setSpacing(0)
        self._tabs: Dict[str,QPushButton] = {}; self._cur = "pos"
        for key,txt in [("pos","持仓"),("ord","订单"),("his","历史"),("cash","资金"),("acc","账号")]:
            b = QPushButton(txt); b.setCheckable(True); b.setChecked(key=="pos")
            b.setCursor(Qt.PointingHandCursor); b.setStyleSheet(self._ts(key=="pos"))
            b.clicked.connect(partial(self._switch, key, b))
            self._tabs[key] = b; tbl.addWidget(b)
        tbl.addStretch(); vl.addWidget(tbar); vl.addWidget(hsep())
        self._stack = QStackedWidget(); self._stack.setStyleSheet(f"background:{BG1};")
        vl.addWidget(self._stack, 1)
        self._pages: Dict[str,QTableWidget] = {}
        for key in ["pos","ord","his","cash","acc"]:
            t = QTableWidget(); t.setEditTriggers(QAbstractItemView.NoEditTriggers)
            t.setSelectionBehavior(QAbstractItemView.SelectRows)
            t.verticalHeader().setVisible(False); t.setShowGrid(False)
            self._pages[key] = t; self._stack.addWidget(t)
        self._fill_history(); self._fill_account_static()
        # Subscribe
        ee.register(EVENT_DATA_POSITIONS, lambda e: self._pos_sig.emit(e.data))
        ee.register(EVENT_DATA_ORDERS,    lambda e: self._ord_sig.emit(e.data))
        ee.register(EVENT_DATA_ACCOUNT,   lambda e: self._acc_sig.emit(e.data))
        ee.register(EVENT_DATA_ORDER_DONE,lambda e: self._done_sig.emit(e.data))
        self._pos_sig.connect(self._on_positions)
        self._ord_sig.connect(self._on_orders)
        self._acc_sig.connect(self._on_account)
        self._done_sig.connect(lambda _: self._switch("ord", self._tabs["ord"]))

    def _ts(self, a):
        fg=T1 if a else T2; brd=BLUE if a else "transparent"
        return f"QPushButton{{background:transparent;color:{fg};border:none;border-bottom:2px solid {brd};padding:6px 14px;font-size:12px;}} QPushButton:hover{{color:{T1};}}"
    def _switch(self, key: str, btn: QPushButton) -> None:
        for k, b in self._tabs.items(): b.setStyleSheet(self._ts(k==key)); b.setChecked(k==key)
        self._stack.setCurrentWidget(self._pages[key]); self._cur = key
    def _mi(self, text: str, color=T1, mono=False) -> QTableWidgetItem:
        it = QTableWidgetItem(text); it.setForeground(c(color))
        if mono: it.setFont(QFont("Consolas",11))
        it.setFlags(Qt.ItemIsEnabled|Qt.ItemIsSelectable); return it

    @Slot(object)
    def _on_positions(self, rows: list) -> None:
        t = self._pages["pos"]
        hdrs = ["代码","名称","持仓量","成本价","现价","市值","浮动盈亏","盈亏率"]
        t.setColumnCount(len(hdrs)); t.setHorizontalHeaderLabels(hdrs); t.setRowCount(0)
        t.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        for p in rows:
            up = p["pnl"]>=0; clr=UP if up else DN; sgn="+" if up else ""
            r  = t.rowCount(); t.insertRow(r)
            t.setItem(r,0,self._mi(p["code"],BLUE,True)); t.setItem(r,1,self._mi(p["name"]))
            t.setItem(r,2,self._mi(f"{p['qty']:,}",mono=True))
            t.setItem(r,3,self._mi(f"{p['sym']}{p['cost']}",mono=True))
            t.setItem(r,4,self._mi(f"{p['sym']}{p['px']}",clr,True))
            t.setItem(r,5,self._mi(f"{p['sym']}{p['px']*p['qty']:,.0f}",mono=True))
            t.setItem(r,6,self._mi(f"{sgn}{p['sym']}{abs(p['pnl']):,.0f}",clr,True))
            t.setItem(r,7,self._mi(f"{sgn}{p['pct']:.2f}%",clr,True))
            t.setRowHeight(r,26)

    @Slot(object)
    def _on_orders(self, orders: list) -> None:
        t = self._pages["ord"]
        hdrs = ["时间","代码","名称","方向","价格","数量","状态","操作"]
        t.setColumnCount(len(hdrs)); t.setHorizontalHeaderLabels(hdrs); t.setRowCount(0)
        t.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        for o in orders:
            sc = UP if o["st"]=="已成交" else "#f0a429" if "部分" in o["st"] else T2
            dc = UP if o["dir"]=="买入" else DN
            r  = t.rowCount(); t.insertRow(r)
            t.setItem(r,0,self._mi(o["t"],T3,True)); t.setItem(r,1,self._mi(o["code"],BLUE,True))
            t.setItem(r,2,self._mi(o["name"]));       t.setItem(r,3,self._mi(o["dir"],dc))
            t.setItem(r,4,self._mi(f"{o['px']:,}",mono=True))
            t.setItem(r,5,self._mi(str(o["qty"]),mono=True))
            t.setItem(r,6,self._mi(o["st"],sc))
            # Cancel button in last column for pending orders
            if o["st"] in ("已报","未成交"):
                cancel_btn = QPushButton("撤单")
                cancel_btn.setStyleSheet(f"QPushButton{{background:transparent;color:{DN};border:1px solid {DN};border-radius:3px;padding:2px 6px;font-size:10px;}}")
                cancel_btn.setCursor(Qt.PointingHandCursor)
                cancel_btn.clicked.connect(partial(lambda vid: _put(self._ee, EVENT_UI_ORDER_CANCEL, vid), o.get("vt_orderid","")))
                t.setCellWidget(r,7,cancel_btn)
            else:
                t.setItem(r,7,self._mi("--",T3))
            t.setRowHeight(r,26)

    @Slot(object)
    def _on_account(self, rows: list) -> None:
        t = self._pages["cash"]
        hdrs = ["币种","总资产","可用资金","冻结","当日盈亏"]
        t.setColumnCount(len(hdrs)); t.setHorizontalHeaderLabels(hdrs); t.setRowCount(0)
        t.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        for a in rows:
            r = t.rowCount(); t.insertRow(r)
            t.setItem(r,0,self._mi(a["currency"]))
            t.setItem(r,1,self._mi(f"{a['balance']:,.2f}",mono=True))
            t.setItem(r,2,self._mi(f"{a['available']:,.2f}",UP,True))
            t.setItem(r,3,self._mi(f"{a['frozen']:,.2f}",mono=True))
            pnl_clr = UP if a["pnl"]>=0 else DN
            t.setItem(r,4,self._mi(f"{'+' if a['pnl']>=0 else ''}{a['pnl']:,.2f}",pnl_clr,True))
            t.setRowHeight(r,26)

    def _fill_history(self) -> None:
        t = self._pages["his"]
        hdrs=["日期","代码","方向","成交价","数量","手续费","实现盈亏"]
        t.setColumnCount(len(hdrs)); t.setHorizontalHeaderLabels(hdrs)
        t.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        for d in [("03-07","00700.HK","买入","295.50","1000","12.50","--"),
                  ("03-06","NVDA","买入","430.00","200","15.60","--"),
                  ("03-05","03690.HK","卖出","138.50","1000","8.30","+3,200")]:
            r = t.rowCount(); t.insertRow(r)
            t.setItem(r,0,self._mi(d[0],T3)); t.setItem(r,1,self._mi(d[1],BLUE,True))
            t.setItem(r,2,self._mi(d[2],UP if d[2]=="买入" else DN))
            for ci,v in enumerate(d[3:],3): t.setItem(r,ci,self._mi(v,mono=True))
            t.setRowHeight(r,26)

    def _fill_account_static(self) -> None:
        """Static placeholder until real account data arrives from gateway."""
        t = self._pages["acc"]
        hdrs=["账号","类型","状态","净资产","保证金","风险度"]
        t.setColumnCount(len(hdrs)); t.setHorizontalHeaderLabels(hdrs); t.insertRow(0)
        t.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        for ci,v,clr in [(0,"富途模拟账号",BLUE),(1,"股票",T1),(2,"未连接",T3),
                          (3,"--",T2),(4,"--",T2),(5,"--",T2)]:
            t.setItem(0,ci,self._mi(v,clr,ci in [0,3]))
        t.setRowHeight(0,26)


# ═══════════════════════════════════════════════════════════════════════════════
# ORDER CONFIRM DIALOG
# ═══════════════════════════════════════════════════════════════════════════════
class OrderConfirmDialog(QDialog):
    def __init__(self, payload: dict, parent=None):
        super().__init__(parent); self.setModal(True); self.setFixedSize(320,270)
        self.setStyleSheet(f"background:{BG1}; border-radius:10px;")
        vl = QVBoxLayout(self); vl.setContentsMargins(22,22,22,22); vl.setSpacing(0)
        side=payload["side"]; code=payload["code"]; px=payload["px"]; qty=payload["qty"]
        sym=payload.get("sym","$"); name=payload.get("name","")
        side_cn="买入" if side=="buy" else "卖出"
        vl.addWidget(lbl(f"确认{side_cn}",T1,15,bold=True)); vl.addSpacing(14)
        def row(l,v):
            rw=QWidget(); rw.setStyleSheet("background:transparent;")
            rl=QHBoxLayout(rw); rl.addWidget(lbl(l,T2,12)); rl.addStretch(); rl.addWidget(lbl(v,T1,12,mono=True)); return rw
        for l,v in [("代码",f"{code}  {name}"),("方向",side_cn),
                    ("价格",f"{sym}{px}"),("数量",f"{qty:g}"),
                    ("金额",f"{sym}{float(px)*float(qty):,.2f}")]:
            vl.addWidget(row(l,v)); vl.addSpacing(4)
        vl.addStretch()
        btn_row=QHBoxLayout(); btn_row.setSpacing(8)
        cc=QPushButton("取消"); cc.setCursor(Qt.PointingHandCursor)
        cc.setStyleSheet(f"QPushButton{{background:{BG3};color:{T1};border:none;border-radius:7px;padding:9px;font-size:12px;font-weight:bold;}}")
        cc.clicked.connect(self.reject)
        clr=UP if side=="buy" else DN
        cf=QPushButton(f"确认{side_cn}"); cf.setCursor(Qt.PointingHandCursor)
        cf.setStyleSheet(f"QPushButton{{background:{clr};color:white;border:none;border-radius:7px;padding:9px;font-size:12px;font-weight:bold;}}")
        cf.clicked.connect(self.accept)
        btn_row.addWidget(cc,1); btn_row.addWidget(cf,1); vl.addLayout(btn_row)


# ═══════════════════════════════════════════════════════════════════════════════
# ORDER PANEL  (right column)
# ═══════════════════════════════════════════════════════════════════════════════
class OrderPanel(QWidget):
    _snap_sig = Signal(object)

    def __init__(self, ee: EventEngine):
        super().__init__()
        self._ee  = ee; self._cur = "TSLA"; self._side = "buy"; self._sym = "$"
        self.setStyleSheet(f"background:{BG1};")
        vl = QVBoxLayout(self); vl.setContentsMargins(0,0,0,0); vl.setSpacing(0)
        self._depth = DepthWidget(ee); self._depth.setMinimumHeight(135)
        vl.addWidget(self._depth); vl.addWidget(hsep())
        sc = QScrollArea(); sc.setWidgetResizable(True)
        sc.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        sc.setStyleSheet(f"background:{BG1}; border:none;")
        fw = QWidget(); fw.setStyleSheet(f"background:{BG1};")
        fl = QVBoxLayout(fw); fl.setContentsMargins(12,10,12,10); fl.setSpacing(8)
        fl.addWidget(lbl("下单",T2,11,bold=True))
        bs = QHBoxLayout(); bs.setSpacing(6)
        self._buy_btn  = QPushButton("买入"); self._buy_btn.setCheckable(True);  self._buy_btn.setChecked(True)
        self._sell_btn = QPushButton("卖出"); self._sell_btn.setCheckable(True)
        for b, s in [(self._buy_btn,"buy"),(self._sell_btn,"sell")]:
            b.setFixedHeight(34); b.setCursor(Qt.PointingHandCursor)
            b.clicked.connect(partial(self._set_side, s))
        bs.addWidget(self._buy_btn); bs.addWidget(self._sell_btn); fl.addLayout(bs)
        fl.addWidget(lbl("代码",T2,10))
        self._code_inp = QLineEdit("TSLA"); self._code_inp.setReadOnly(True)
        self._code_inp.setStyleSheet(f"background:{BG2};color:{T1};border:1px solid {BDR2};border-radius:6px;padding:6px 10px;font-family:Consolas;font-size:12px;")
        fl.addWidget(self._code_inp)
        fl.addWidget(lbl("价格类型",T2,10))
        self._type_cb = QComboBox(); self._type_cb.addItems(["限价","市价","条件单"]); fl.addWidget(self._type_cb)
        fl.addWidget(lbl("价格",T2,10))
        pr = QHBoxLayout(); pr.setSpacing(6)
        self._price_inp = QLineEdit("180.50"); self._price_inp.textChanged.connect(self._calc_est)
        self._price_inp.setStyleSheet(f"background:{BG2};color:{T1};border:1px solid {BDR2};border-radius:6px;padding:6px 10px;font-family:Consolas;font-size:12px;")
        self._price_unit = lbl("USD",T3,10)
        pr.addWidget(self._price_inp,1); pr.addWidget(self._price_unit); fl.addLayout(pr)
        fl.addWidget(lbl("数量",T2,10))
        self._qty_inp = QLineEdit("100"); self._qty_inp.textChanged.connect(self._calc_est)
        self._qty_inp.setStyleSheet(f"background:{BG2};color:{T1};border:1px solid {BDR2};border-radius:6px;padding:6px 10px;font-family:Consolas;font-size:12px;")
        fl.addWidget(self._qty_inp)
        er = QHBoxLayout(); er.addWidget(lbl("预估金额",T3,10)); er.addStretch()
        self._est_l = lbl("--",T1,11,mono=True); er.addWidget(self._est_l); fl.addLayout(er)
        cr = QHBoxLayout(); cr.addWidget(lbl("可用资金",T3,10)); cr.addStretch()
        self._cash_l = lbl("--",UP,11,mono=True); cr.addWidget(self._cash_l); fl.addLayout(cr)
        self._sub_btn = QPushButton("买入"); self._sub_btn.setFixedHeight(36); self._sub_btn.setCursor(Qt.PointingHandCursor)
        self._sub_btn.clicked.connect(self._submit); fl.addWidget(self._sub_btn); fl.addStretch()
        sc.setWidget(fw); vl.addWidget(sc,1)
        self._apply_side()
        # Subscribe snapshot to auto-fill price
        ee.register(EVENT_DATA_SNAPSHOT, lambda e: self._snap_sig.emit(e.data))
        self._snap_sig.connect(self._on_snapshot)

    @Slot(object)
    def _on_snapshot(self, s: dict) -> None:
        self._cur = s["code"]; self._sym = s["sym"]
        self._code_inp.setText(s["code"])
        self._price_inp.setText(str(s["px"]))
        self._price_unit.setText(s["sym"]); self._calc_est()

    def _set_side(self, side: str) -> None:
        self._side = side
        self._buy_btn.setChecked(side=="buy"); self._sell_btn.setChecked(side=="sell")
        self._apply_side()

    def _apply_side(self) -> None:
        if self._side == "buy":
            self._buy_btn.setStyleSheet(f"QPushButton{{background:{UP};color:white;border:none;border-radius:6px;font-size:13px;font-weight:bold;}}")
            self._sell_btn.setStyleSheet(f"QPushButton{{background:{BG3};color:{DN};border:1px solid {DN};border-radius:6px;font-size:13px;font-weight:bold;}}")
        else:
            self._sell_btn.setStyleSheet(f"QPushButton{{background:{DN};color:white;border:none;border-radius:6px;font-size:13px;font-weight:bold;}}")
            self._buy_btn.setStyleSheet(f"QPushButton{{background:{BG3};color:{UP};border:1px solid {UP};border-radius:6px;font-size:13px;font-weight:bold;}}")
        clr=UP if self._side=="buy" else DN; txt="买入" if self._side=="buy" else "卖出"
        self._sub_btn.setText(txt)
        self._sub_btn.setStyleSheet(f"QPushButton{{background:{clr};color:white;border:none;border-radius:7px;font-size:13px;font-weight:bold;}}")

    def _calc_est(self) -> None:
        try:
            p=float(self._price_inp.text()); q=float(self._qty_inp.text())
            self._est_l.setText(f"{self._sym}{p*q:,.2f}")
        except: pass

    def _submit(self) -> None:
        try:
            px=float(self._price_inp.text()); qty=float(self._qty_inp.text())
        except: return
        payload = dict(code=self._cur, side=self._side, px=px, qty=qty,
                       sym=self._sym, name=self._code_inp.text(),
                       order_type=self._type_cb.currentText())
        dlg = OrderConfirmDialog(payload, self.window())
        if dlg.exec() == QDialog.Accepted:
            _put(self._ee, EVENT_UI_ORDER_SUBMIT, payload)


# ═══════════════════════════════════════════════════════════════════════════════
# CENTER PANEL
# ═══════════════════════════════════════════════════════════════════════════════
class CenterPanel(QWidget):
    def __init__(self, ee: EventEngine):
        super().__init__()
        self.setStyleSheet(f"background:{BG};")
        vl = QVBoxLayout(self); vl.setContentsMargins(0,0,0,0); vl.setSpacing(0)
        rb = QWidget(); rb.setStyleSheet(f"background:{BG};")
        rl = QHBoxLayout(rb); rl.setContentsMargins(16,8,16,8); rl.setSpacing(6)
        for txt, act in [("正股",True),("期权 ▾",False),("权证 ▾",False),("ETF",False),("指数",False)]:
            b = sbtn(txt,"transparent",T2,T1,BDR2,6,14,5,12)
            if act: b.setStyleSheet(f"QPushButton{{background:{BLUE};color:white;border:1px solid {BLUE};border-radius:6px;padding:5px 14px;font-size:12px;}}")
            rl.addWidget(b)
        rl.addStretch()
        vl.addWidget(rb); vl.addWidget(hsep())
        vl.addWidget(SnapshotBar(ee)); vl.addWidget(hsep())
        vl.addWidget(ChartArea(ee), 1); vl.addWidget(hsep())
        vl.addWidget(BottomTabs(ee))


# ═══════════════════════════════════════════════════════════════════════════════
# SOURCE BAR  (data source / account / news selector)
# ═══════════════════════════════════════════════════════════════════════════════
class SourceBar(QWidget):
    _gw_sig = Signal(object)

    def __init__(self, ee: EventEngine):
        super().__init__()
        self._ee = ee
        self.setFixedHeight(40)
        self.setStyleSheet(f"background:{BG}; border-bottom:1px solid {BDR};")
        hl = QHBoxLayout(self); hl.setContentsMargins(16,0,16,0); hl.setSpacing(8)
        self._pills: Dict[str, QPushButton] = {}
        for grp, lbl_txt, items, default in [
            ("datasrc","数据源", ["FUTU OpenD","IBKR","Alpaca"],       "FUTU OpenD"),
            ("account","账号",   ["富途模拟账号","富途实盘账号"],          "富途模拟账号"),
            ("news",   "新闻源", ["东方财富","新浪财经","Bloomberg"],    "东方财富"),
        ]:
            pill = self._make_pill(grp, lbl_txt, items, default)
            self._pills[grp] = pill; hl.addWidget(pill)
            if grp != "news":
                sep = QFrame(); sep.setFrameShape(QFrame.VLine)
                sep.setStyleSheet(f"color:{BDR}; max-width:1px; background:{BDR};")
                hl.addWidget(sep)
        hl.addStretch()
        # Connect-status dot
        self._conn_dot = QLabel("● 演示模式")
        self._conn_dot.setStyleSheet(f"color:{T3}; font-size:11px; background:transparent;")
        hl.addWidget(self._conn_dot)
        # Search bar
        sw = QWidget(); sw.setStyleSheet(f"background:{BG2}; border:1px solid {BDR}; border-radius:6px;")
        sl = QHBoxLayout(sw); sl.setContentsMargins(10,4,10,4); sl.setSpacing(8)
        si = QLabel("⌕"); si.setStyleSheet(f"color:{T3}; background:transparent; font-size:13px;")
        inp = QLineEdit(); inp.setPlaceholderText("搜索代码/名称")
        inp.setStyleSheet(f"background:transparent; color:{T1}; border:none; font-size:12px;")
        sl.addWidget(si); sl.addWidget(inp); sw.setFixedWidth(200); hl.addWidget(sw)
        # Subscribe for gateway status indicator
        ee.register(EVENT_DATA_GW_STATUS, lambda e: self._gw_sig.emit(e.data))
        self._gw_sig.connect(self._on_gw_status)

    def _make_pill(self, grp: str, lbl_text: str, items: list, default: str) -> QPushButton:
        btn = QPushButton(f"● {lbl_text}: {default}  ▾")
        btn.setCursor(Qt.PointingHandCursor)
        btn.setStyleSheet(f"QPushButton{{background:{BG2};color:{T1};border:1px solid {BDR2};border-radius:6px;padding:5px 10px;font-size:12px;text-align:left;}} QPushButton:hover{{border-color:{BLUE};}}")
        menu = QMenu(btn)
        for item in items:
            act = menu.addAction(item)
            act.triggered.connect(partial(self._switch, btn, grp, lbl_text, item))
        btn.setMenu(menu); btn.setFlat(True); return btn

    def _switch(self, btn: QPushButton, grp: str, lbl_text: str, val: str) -> None:
        btn.setText(f"● {lbl_text}: {val}  ▾")
        _put(self._ee, EVENT_UI_SOURCE_SWITCH, dict(grp=grp, val=val))

    @Slot(object)
    def _on_gw_status(self, status: dict) -> None:
        connected = status.get("connected", False)
        gw        = status.get("gateway", "")
        self._conn_dot.setText(f"● {'已连接: ' + gw if connected else '演示模式'}")
        self._conn_dot.setStyleSheet(f"color:{UP if connected else T3}; font-size:11px; background:transparent;")


# ═══════════════════════════════════════════════════════════════════════════════
# STRATEGY CARD WIDGET  (live stats for one running strategy)
# ═══════════════════════════════════════════════════════════════════════════════

class _KdjGauge(QWidget):
    """Mini 3-bar gauge showing K / D / J values with color coding."""
    def __init__(self):
        super().__init__(); self.setFixedHeight(38)
        self._k = self._d = self._j = 50.0
    def set_vals(self, k, d, j):
        self._k = k; self._d = d; self._j = j; self.update()
    def paintEvent(self, _):
        p = QPainter(self); p.setRenderHint(QPainter.Antialiasing)
        W, H = self.width(), self.height()
        p.fillRect(0, 0, W, H, c(BG2))
        bw = W // 4
        for i, (val, label, clr) in enumerate([
            (self._k, "K", BLUE),
            (self._d, "D", "#a855f7"),
            (self._j, "J", UP if self._j < 50 else DN),
        ]):
            h = max(2, int(min(abs(val), 100) / 100 * (H - 14)))
            col = QColor(clr); col.setAlpha(200)
            p.fillRect(QRectF(i * bw + 4, H - 12 - h, bw - 6, h), col)
            p.setPen(c(T3)); p.setFont(QFont("Consolas", 8))
            p.drawText(QRect(i * bw, H - 12, bw, 12), Qt.AlignCenter, label)
        p.end()


class StrategyCard(QWidget):
    """
    Single strategy panel card — shows live stats, indicator gauges,
    and start / stop / config buttons.
    """
    _sig_signal = Signal(object)
    _sig_delta  = Signal(object)
    _sig_grid   = Signal(object)

    def __init__(self, info: dict, ee: EventEngine):
        super().__init__()
        self._ee   = ee
        self._name = info["name"]
        self._kind = info["kind"]   # "grid" | "warrant" | "scalp"
        self._running = False
        self.setStyleSheet(f"background:{BG1}; border:1px solid {BDR}; border-radius:8px;")
        self.setMinimumHeight(180)

        root = QVBoxLayout(self); root.setContentsMargins(16, 14, 16, 14); root.setSpacing(8)

        # ── Header row ────────────────────────────────────────────────────────
        hr = QHBoxLayout(); hr.setSpacing(8)
        self._dot = QLabel("●"); self._dot.setStyleSheet(f"color:{T3}; font-size:10px; background:transparent;")
        self._title_l = lbl(info["name"], T1, 13, bold=True)
        self._sub_l   = lbl(info["desc"], T3, 10)
        hr.addWidget(self._dot); hr.addWidget(self._title_l)
        hr.addWidget(self._sub_l); hr.addStretch()
        self._start_btn = sbtn("▶ 启动", BG2, UP,  T1, UP,  5, 12, 4, 11)
        self._stop_btn  = sbtn("■ 停止", BG2, DN,  T1, DN,  5, 12, 4, 11)
        self._cfg_btn   = sbtn("⚙",      BG2, T2,  T1, BDR2,5, 10, 4, 11)
        self._stop_btn.setEnabled(False)
        self._start_btn.clicked.connect(self._do_start)
        self._stop_btn.clicked.connect(self._do_stop)
        hr.addWidget(self._cfg_btn); hr.addWidget(self._start_btn); hr.addWidget(self._stop_btn)
        root.addLayout(hr)
        root.addWidget(hsep())

        # ── Stats grid ────────────────────────────────────────────────────────
        sg = QHBoxLayout(); sg.setSpacing(0)
        self._stats: dict[str, QLabel] = {}
        for cap, key, dflt in info["stats"]:
            col = QVBoxLayout(); col.setSpacing(2); col.setContentsMargins(0, 0, 14, 0)
            col.addWidget(lbl(cap, T3, 10))
            vl2 = lbl(dflt, T1, 12, mono=True); self._stats[key] = vl2
            col.addWidget(vl2); sg.addLayout(col)
        sg.addStretch(); root.addLayout(sg)

        # ── Instrument-specific panel ─────────────────────────────────────────
        if self._kind == "scalp":
            root.addWidget(lbl("KDJ / RSI 指标", T3, 10))
            self._gauge = _KdjGauge(); root.addWidget(self._gauge)
            ig = QHBoxLayout(); ig.setSpacing(12)
            self._ind_labels: dict[str, QLabel] = {}
            for key2, cap2 in [("K","K"),("D","D"),("J","J"),("RSI","RSI")]:
                c2 = QVBoxLayout(); c2.setSpacing(1)
                c2.addWidget(lbl(cap2, T3, 9))
                vl3 = lbl("50.0", T1, 11, mono=True); self._ind_labels[key2] = vl3
                c2.addWidget(vl3); ig.addLayout(c2)
            ig.addStretch(); root.addLayout(ig)
        elif self._kind == "grid":
            root.addWidget(lbl("网格分布", T3, 10))
            self._grid_bar = _GridBar(); root.addWidget(self._grid_bar)
        elif self._kind == "warrant":
            root.addWidget(lbl("权证希腊值", T3, 10))
            gg = QHBoxLayout(); gg.setSpacing(12)
            self._greek_labels: dict[str, QLabel] = {}
            for key3, cap3 in [("delta","Δ Delta"),("gamma","Γ Gamma"),
                                ("theta","Θ Theta"),("iv","IV")]:
                c3 = QVBoxLayout(); c3.setSpacing(1)
                c3.addWidget(lbl(cap3, T3, 9))
                vl4 = lbl("--", T1, 11, mono=True); self._greek_labels[key3] = vl4
                c3.addWidget(vl4); gg.addLayout(c3)
            gg.addStretch(); root.addLayout(gg)

        # ── Log tail ──────────────────────────────────────────────────────────
        self._log = QLabel("等待启动..."); self._log.setWordWrap(True)
        self._log.setStyleSheet(f"color:{T3}; font-size:10px; background:transparent; font-family:Consolas;")
        root.addWidget(self._log)

        # Subscribe to events
        ee.register(EVENT_STRATEGY_SIGNAL,   lambda e: self._sig_signal.emit(e.data))
        ee.register(EVENT_STRATEGY_DELTA,    lambda e: self._sig_delta.emit(e.data))
        ee.register(EVENT_STRATEGY_GRID_HIT, lambda e: self._sig_grid.emit(e.data))
        self._sig_signal.connect(self._on_signal)
        self._sig_delta.connect(self._on_delta)
        self._sig_grid.connect(self._on_grid)

    def _do_start(self):
        self._running = True
        self._dot.setStyleSheet(f"color:{UP}; font-size:10px; background:transparent;")
        self._start_btn.setEnabled(False); self._stop_btn.setEnabled(True)
        _put(self._ee, EVENT_UI_STRATEGY_CMD,
             dict(strategy=self._name, action="start", params={}))
        self._log.setText("▶ 策略已启动...")

    def _do_stop(self):
        self._running = False
        self._dot.setStyleSheet(f"color:{T3}; font-size:10px; background:transparent;")
        self._start_btn.setEnabled(True); self._stop_btn.setEnabled(False)
        _put(self._ee, EVENT_UI_STRATEGY_CMD,
             dict(strategy=self._name, action="stop", params={}))
        self._log.setText("■ 策略已停止")

    def update_stats(self, stats: dict):
        for key, lbl_w in self._stats.items():
            if key in stats:
                lbl_w.setText(str(stats[key]))

    @Slot(object)
    def _on_signal(self, p: dict):
        if p.get("strategy") != self._name:
            return
        k, d, j, rsi = p.get("k", 50), p.get("d", 50), p.get("j", 50), p.get("rsi", 50)
        if hasattr(self, "_gauge"):
            self._gauge.set_vals(k, d, j)
        if hasattr(self, "_ind_labels"):
            self._ind_labels["K"].setText(f"{k:.1f}")
            self._ind_labels["D"].setText(f"{d:.1f}")
            self._ind_labels["J"].setText(f"{j:.1f}")
            self._ind_labels["RSI"].setText(f"{rsi:.1f}")
            for key4, val4 in [("J", j), ("RSI", rsi)]:
                col4 = UP if val4 < 50 else DN
                self._ind_labels[key4].setStyleSheet(f"color:{col4}; background:transparent; font-family:Consolas;")
        sig   = p.get("signal", "")
        price = p.get("price", 0)
        icon  = "🟢" if "LONG" in sig else "🔴"
        self._log.setText(f"{icon} {sig} @ {price}")

    @Slot(object)
    def _on_delta(self, p: dict):
        if p.get("strategy") != self._name:
            return
        if hasattr(self, "_greek_labels"):
            for key5, fmt5 in [("delta", f"{p.get('delta',0):.3f}"),
                                ("gamma", f"{p.get('gamma',0):.4f}"),
                                ("theta", f"{p.get('theta',0):.2f}"),
                                ("iv",    f"{p.get('iv',0):.1%}")]:
                if key5 in self._greek_labels:
                    self._greek_labels[key5].setText(fmt5)
        pnl = p.get("pnl", 0)
        self._log.setText(f"⚖️ Δ={p.get('delta',0):.3f}  对冲={p.get('hedge_qty',0)}股  "
                          f"浮盈={'+'if pnl>=0 else ''}{pnl:.0f}")

    @Slot(object)
    def _on_grid(self, p: dict):
        if p.get("strategy") != self._name:
            return
        if hasattr(self, "_grid_bar"):
            self._grid_bar.set_active(p.get("level", 0))
        icon = "📈" if p.get("direction") == "open" else "📉"
        self._log.setText(f"{icon} 网格L{p.get('level',0)} {p.get('direction','')} @ {p.get('price',0)}")


class _GridBar(QWidget):
    """Compact horizontal bar visualising 10 grid levels with active highlight."""
    def __init__(self):
        super().__init__(); self.setFixedHeight(22); self._active = -1
    def set_active(self, level: int): self._active = level; self.update()
    def paintEvent(self, _):
        p = QPainter(self); p.setRenderHint(QPainter.Antialiasing)
        W, H = self.width(), self.height(); N = 10; bw = W / N
        p.fillRect(0, 0, W, H, c(BG2))
        for i in range(N):
            clr = QColor(BLUE) if i == self._active else QColor(BG3)
            clr.setAlpha(200 if i == self._active else 120)
            p.fillRect(QRectF(i * bw + 1, 2, bw - 2, H - 4), clr)
        p.setPen(c(T3)); p.setFont(QFont("Consolas", 8))
        if self._active >= 0:
            p.drawText(QRect(0, 0, W, H), Qt.AlignCenter, f"L{self._active}")
        p.end()


# ═══════════════════════════════════════════════════════════════════════════════
# STRATEGY PAGE
# ═══════════════════════════════════════════════════════════════════════════════

class StrategyPage(QWidget):
    _sig_status = Signal(object)

    def __init__(self, ee: EventEngine):
        super().__init__()
        self._ee = ee
        self.setStyleSheet(f"background:{BG};")
        vl = QVBoxLayout(self); vl.setContentsMargins(0, 0, 0, 0); vl.setSpacing(0)

        # ── Tab bar ───────────────────────────────────────────────────────────
        tbar = QWidget(); tbar.setStyleSheet(f"background:{BG1}; border-bottom:1px solid {BDR};")
        tbl  = QHBoxLayout(tbar); tbl.setContentsMargins(16, 10, 0, 0)
        self._stabs: Dict[str, QPushButton] = {}
        for key, txt in [("live","实盘运行"),("grid","ETF网格"),
                          ("warrant","权证多空"),("scalp","KDJ剥头皮"),
                          ("backtest","回测中心"),("manage","策略管理")]:
            b = QPushButton(txt); b.setCheckable(True); b.setChecked(key=="live")
            b.setCursor(Qt.PointingHandCursor); b.setStyleSheet(self._ts(key=="live"))
            b.clicked.connect(partial(self._sw, key, b))
            self._stabs[key] = b; tbl.addWidget(b)
        tbl.addStretch(); vl.addWidget(tbar)

        # ── Page stack ────────────────────────────────────────────────────────
        self._stack = QStackedWidget(); self._stack.setStyleSheet(f"background:{BG};")
        self._stack.addWidget(self._build_live_page(ee))
        self._stack.addWidget(self._build_grid_page(ee))
        self._stack.addWidget(self._build_warrant_page(ee))
        self._stack.addWidget(self._build_scalp_page(ee))
        self._stack.addWidget(self._build_backtest_page())
        self._stack.addWidget(self._build_manage_page())
        vl.addWidget(self._stack, 1)

        # Subscribe to strategy status events
        ee.register(EVENT_STRATEGY_STATUS, lambda e: self._sig_status.emit(e.data))
        self._sig_status.connect(self._on_strategy_status)

    def _ts(self, a):
        bg = BG if a else "transparent"; fg = T1 if a else T2
        brd = BDR if a else "transparent"
        return (f"QPushButton{{background:{bg};color:{fg};border:1px solid {brd};"
                f"border-bottom:none;border-radius:6px 6px 0 0;"
                f"padding:6px 14px;margin-bottom:-1px;font-size:12px;}}"
                f" QPushButton:hover{{color:{T1};}}")

    def _sw(self, key, btn):
        for k, b in self._stabs.items():
            b.setStyleSheet(self._ts(k == key)); b.setChecked(k == key)
        idx = ["live","grid","warrant","scalp","backtest","manage"].index(key)
        self._stack.setCurrentIndex(idx)

    @Slot(object)
    def _on_strategy_status(self, p: dict):
        name   = p.get("strategy", "")
        status = p.get("status",   "")
        card   = getattr(self, f"_card_{name}", None)
        if card:
            card.update_stats(p.get("stats", {}))

    # ── Sub-pages ─────────────────────────────────────────────────────────────

    def _build_live_page(self, ee: EventEngine) -> QWidget:
        """Overview: all three strategies side-by-side."""
        w = QWidget(); w.setStyleSheet(f"background:{BG};")
        sc = QScrollArea(); sc.setWidgetResizable(True); sc.setStyleSheet(f"background:{BG}; border:none;")
        cw = QWidget(); cw.setStyleSheet(f"background:{BG};")
        vl = QVBoxLayout(cw); vl.setContentsMargins(20, 16, 20, 16); vl.setSpacing(12)

        # Summary KPI bar
        kbar = QHBoxLayout(); kbar.setSpacing(10)
        for v2, lt2, clr2 in [
            ("3", "运行策略数", BLUE),
            ("+¥14,240", "今日总盈亏", UP),
            ("87.5%",  "综合胜率", UP),
            ("68", "今日信号数", T1),
            ("0", "未处理警报", T3),
        ]:
            card = QFrame(); card.setStyleSheet(f"background:{BG2}; border:1px solid {BDR}; border-radius:6px;")
            cc   = QVBoxLayout(card); cc.setContentsMargins(14, 10, 14, 10); cc.setSpacing(4)
            cc.addWidget(lbl(v2, clr2, 16, bold=True, mono=True))
            cc.addWidget(lbl(lt2, T3, 10))
            kbar.addWidget(card, 1)
        vl.addLayout(kbar)

        # Three strategy cards in a row
        row = QHBoxLayout(); row.setSpacing(12)
        strategies = [
            dict(
                name  = "ETFGrid_510300",
                kind  = "grid",
                desc  = "沪深300 ETF 多空网格  |  TQSDK",
                stats = [("总盈亏","total_pnl","+¥0"),
                         ("今日盈亏","today_pnl","+¥0"),
                         ("网格层","current_level","0"),
                         ("交易次数","trade_count","0")],
            ),
            dict(
                name  = "WarrantLS_00700",
                kind  = "warrant",
                desc  = "腾讯权证多空对冲  |  FUTU",
                stats = [("总盈亏","total_pnl","HK$0"),
                         ("持仓Delta","current_delta","0.500"),
                         ("权证数","warrant_pos","0"),
                         ("交易次数","trade_count","0")],
            ),
            dict(
                name  = "ScalpBTC_OKX",
                kind  = "scalp",
                desc  = "BTC永续 KDJ剥头皮  |  OKX",
                stats = [("总盈亏","total_pnl","$0"),
                         ("胜率","win_rate","--"),
                         ("持仓","pos","0"),
                         ("交易次数","trade_count","0")],
            ),
        ]
        for info in strategies:
            card = StrategyCard(info, ee)
            setattr(self, f"_card_{info['name']}", card)
            row.addWidget(card, 1)
        vl.addLayout(row)

        # Recent signals table
        vl.addWidget(lbl("最近信号记录", T2, 11, bold=True))
        self._sig_table = self._make_signal_table()
        vl.addWidget(self._sig_table)
        vl.addStretch()
        sc.setWidget(cw); ww = QWidget(); ww.setStyleSheet(f"background:{BG};")
        wl2 = QVBoxLayout(ww); wl2.setContentsMargins(0,0,0,0)
        wl2.addWidget(sc); return ww

    def _make_signal_table(self) -> QTableWidget:
        t = QTableWidget(); t.setMaximumHeight(160)
        t.setEditTriggers(QAbstractItemView.NoEditTriggers)
        t.setSelectionBehavior(QAbstractItemView.SelectRows)
        t.verticalHeader().setVisible(False); t.setShowGrid(False)
        t.setStyleSheet(f"background:{BG1}; border:1px solid {BDR}; border-radius:6px;")
        hdrs = ["时间","策略","代码","信号","K","D","J","RSI","价格"]
        t.setColumnCount(len(hdrs)); t.setHorizontalHeaderLabels(hdrs)
        t.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        demo = [
            ("10:32:15","ScalpBTC_OKX","BTCUSDT_SWAP","LONG_ENTRY","18.2","22.1","8.5","32.1","42318.5"),
            ("10:28:50","ScalpBTC_OKX","BTCUSDT_SWAP","LONG_EXIT","55.3","49.8","65.8","61.2","42480.2"),
            ("09:45:00","ScalpRb_TQSDK","rb2405","SHORT_ENTRY","84.1","79.2","93.6","68.5","3842.0"),
        ]
        for row in demo:
            r = t.rowCount(); t.insertRow(r)
            for ci, val in enumerate(row):
                it = QTableWidgetItem(val)
                if ci == 3:
                    it.setForeground(c(UP if "LONG" in val else DN))
                else:
                    it.setForeground(c(T1 if ci in (1,2) else T2))
                t.setItem(r, ci, it)
            t.setRowHeight(r, 24)
        return t

    def _build_grid_page(self, ee: EventEngine) -> QWidget:
        """ETF grid strategy detail page."""
        w = QScrollArea(); w.setWidgetResizable(True); w.setStyleSheet(f"background:{BG}; border:none;")
        cw = QWidget(); cw.setStyleSheet(f"background:{BG};")
        vl = QVBoxLayout(cw); vl.setContentsMargins(20, 16, 20, 16); vl.setSpacing(14)
        vl.addWidget(lbl("ETF多空网格策略 — CoreWave 沪深300", T1, 14, bold=True))

        # Config card
        cfg = QFrame(); cfg.setStyleSheet(f"background:{BG1}; border:1px solid {BDR}; border-radius:8px;")
        cfl = QGridLayout(cfg); cfl.setContentsMargins(18, 14, 18, 14); cfl.setSpacing(10)
        for idx, (cap, val) in enumerate([
            ("牛ETF","510300.SSE"), ("熊ETF","159655.SZSE"),
            ("网格层数","10"), ("每格步长","2.0%"),
            ("每格资金","¥10,000"), ("网格总资金","¥100,000"),
            ("最小间距","0.5%"), ("重建偏移","50%"),
        ]):
            cfl.addWidget(lbl(cap, T3, 10), idx//4, (idx%4)*2)
            inp = QLineEdit(val); inp.setStyleSheet(
                f"background:{BG2};color:{T1};border:1px solid {BDR2};border-radius:5px;padding:4px 8px;font-size:11px;")
            cfl.addWidget(inp, idx//4, (idx%4)*2+1)
        vl.addWidget(cfg)

        # Grid visual — horizontal price ladder
        vl.addWidget(lbl("网格分布示意", T2, 11, bold=True))
        gv = _GridVisual(); vl.addWidget(gv)

        # Stats
        st = QFrame(); st.setStyleSheet(f"background:{BG1}; border:1px solid {BDR}; border-radius:8px;")
        sl = QHBoxLayout(st); sl.setContentsMargins(18, 12, 18, 12); sl.setSpacing(20)
        for cap2, val2, clr3 in [
            ("多头仓位","1200股",UP),("空头仓位","800份",DN),
            ("浮动盈亏","+¥2,480",UP),("已实现盈亏","+¥11,760",UP),
            ("今日成交","14次",T1),("当前层","L5",BLUE),
        ]:
            col = QVBoxLayout(); col.setSpacing(2)
            col.addWidget(lbl(cap2, T3, 10))
            col.addWidget(lbl(val2, clr3, 13, mono=True))
            sl.addLayout(col)
        vl.addWidget(st)

        btn_row = QHBoxLayout(); btn_row.setSpacing(8)
        for txt, clr4 in [("▶ 启动策略", UP), ("■ 停止策略", DN), ("↺ 重建网格", BLUE)]:
            b = sbtn(txt, clr4+"22", clr4, T1, clr4, 6, 16, 6, 12, bold=True)
            b.clicked.connect(partial(lambda t=txt: _put(ee, EVENT_DATA_TOAST,
                                                         dict(msg=f"ETF网格: {t}", ms=1500))))
            btn_row.addWidget(b)
        btn_row.addStretch(); vl.addLayout(btn_row)
        vl.addStretch(); w.setWidget(cw); return w

    def _build_warrant_page(self, ee: EventEngine) -> QWidget:
        """Warrant long-short detail page."""
        w = QScrollArea(); w.setWidgetResizable(True); w.setStyleSheet(f"background:{BG}; border:none;")
        cw = QWidget(); cw.setStyleSheet(f"background:{BG};")
        vl = QVBoxLayout(cw); vl.setContentsMargins(20, 16, 20, 16); vl.setSpacing(14)
        vl.addWidget(lbl("权证多空策略 — Delta对冲演示", T1, 14, bold=True))

        # Warrant info card
        wc = QFrame(); wc.setStyleSheet(f"background:{BG1}; border:1px solid {BDR}; border-radius:8px;")
        wl3 = QGridLayout(wc); wl3.setContentsMargins(18, 14, 18, 14); wl3.setSpacing(10)
        for idx2, (cap3, val3) in enumerate([
            ("权证代码","13680.HKEX"), ("底层标的","00700.HKEX"),
            ("权证类型","CALL"), ("行权价","HK$300"),
            ("到期日","2024-12-30"), ("行权比例","10:1"),
            ("目标Delta","0.50"), ("再平衡阈值","5%"),
            ("持仓权证","10,000份"), ("空头对冲","500股"),
        ]):
            wl3.addWidget(lbl(cap3, T3, 10), idx2//4, (idx2%4)*2)
            vl3w = lbl(val3, T1, 11, mono=True)
            wl3.addWidget(vl3w, idx2//4, (idx2%4)*2+1)
        vl.addWidget(wc)

        # Greeks panel
        vl.addWidget(lbl("希腊值 (Black-Scholes)", T2, 11, bold=True))
        gc = QFrame(); gc.setStyleSheet(f"background:{BG1}; border:1px solid {BDR}; border-radius:8px;")
        gl2 = QHBoxLayout(gc); gl2.setContentsMargins(18, 14, 18, 14); gl2.setSpacing(24)
        for greek, val4, clr5 in [
            ("Δ Delta",  "0.523",  BLUE),
            ("Γ Gamma",  "0.0041", "#a855f7"),
            ("Θ Theta",  "-0.18",  DN),
            ("Vega",     "0.38",   UP),
            ("IV",       "28.5%",  T1),
            ("BS公允价", "HK$2.84",T1),
        ]:
            col2 = QVBoxLayout(); col2.setSpacing(4)
            col2.addWidget(lbl(greek, T3, 10))
            col2.addWidget(lbl(val4, clr5, 16, bold=True, mono=True))
            gl2.addLayout(col2)
        gl2.addStretch(); vl.addWidget(gc)

        # P&L breakdown
        vl.addWidget(lbl("P&L分解", T2, 11, bold=True))
        pc = QFrame(); pc.setStyleSheet(f"background:{BG1}; border:1px solid {BDR}; border-radius:8px;")
        pl2 = QHBoxLayout(pc); pl2.setContentsMargins(18, 12, 18, 12); pl2.setSpacing(20)
        for cap4, val5, clr6 in [
            ("权证浮盈","+HK$2,840",UP),("对冲浮盈","-HK$1,250",DN),
            ("净浮盈","+HK$1,590",UP),("权利金成本","HK$24,000",T1),
            ("回报率","+6.6%",UP),
        ]:
            col3 = QVBoxLayout(); col3.setSpacing(2)
            col3.addWidget(lbl(cap4, T3, 10)); col3.addWidget(lbl(val5, clr6, 13, mono=True))
            pl2.addLayout(col3)
        vl.addWidget(pc)

        btn_row2 = QHBoxLayout(); btn_row2.setSpacing(8)
        for txt2, clr7 in [("▶ 启动策略",UP),("■ 停止策略",DN),("⚖ 立即再平衡",BLUE),("🔴 全部平仓","#f97316")]:
            b2 = sbtn(txt2, clr7+"22", clr7, T1, clr7, 6, 14, 6, 12, bold=True)
            b2.clicked.connect(partial(lambda t2=txt2: _put(ee, EVENT_DATA_TOAST,
                                                            dict(msg=f"权证多空: {t2}", ms=1500))))
            btn_row2.addWidget(b2)
        btn_row2.addStretch(); vl.addLayout(btn_row2)
        vl.addStretch(); w.setWidget(cw); return w

    def _build_scalp_page(self, ee: EventEngine) -> QWidget:
        """KDJ/RSI scalping strategy detail page."""
        w = QScrollArea(); w.setWidgetResizable(True); w.setStyleSheet(f"background:{BG}; border:none;")
        cw = QWidget(); cw.setStyleSheet(f"background:{BG};")
        vl = QVBoxLayout(cw); vl.setContentsMargins(20, 16, 20, 16); vl.setSpacing(14)
        vl.addWidget(lbl("KDJ + RSI 剥头皮策略", T1, 14, bold=True))

        # Gateway selector
        gw_row = QHBoxLayout(); gw_row.setSpacing(8)
        gw_row.addWidget(lbl("目标网关:", T3, 11))
        self._scalp_gw_cb = QComboBox()
        self._scalp_gw_cb.addItems(["OKX — BTCUSDT_SWAP", "OKX — ETHUSDT_SWAP",
                                     "TQSDK — rb2405.SHFE", "TQSDK — m2401.DCE"])
        gw_row.addWidget(self._scalp_gw_cb); gw_row.addStretch()
        vl.addLayout(gw_row)

        # Param cards for both OKX and TQSDK
        vl.addWidget(lbl("策略参数 (OKX 加密货币)", T2, 11, bold=True))
        vl.addWidget(self._make_scalp_params(
            [("KDJ周期","9"),("RSI周期","14"),("K平滑","3"),("D平滑","3"),
             ("多头J阈值","20"),("空头J阈值","80"),("RSI超卖","35"),("RSI超买","65"),
             ("止损比例","0.5%"),("每次手数","0.01 BTC"),("最大持仓","0.03"),("冷却Bar数","2")]
        ))
        vl.addWidget(lbl("策略参数 (TQSDK 期货)", T2, 11, bold=True))
        vl.addWidget(self._make_scalp_params(
            [("KDJ周期","9"),("RSI周期","14"),("K平滑","3"),("D平滑","3"),
             ("多头J阈值","25"),("空头J阈值","75"),("RSI超卖","38"),("RSI超买","62"),
             ("止损比例","0.8%"),("每次手数","1 手"),("最大持仓","3"),("冷却Bar数","3")]
        ))

        # Live indicator panel
        vl.addWidget(lbl("实时指标", T2, 11, bold=True))
        ic = QFrame(); ic.setStyleSheet(f"background:{BG1}; border:1px solid {BDR}; border-radius:8px;")
        il2 = QHBoxLayout(ic); il2.setContentsMargins(18, 14, 18, 14); il2.setSpacing(24)
        for cap5, val6, clr8 in [
            ("K值","18.2",UP),("D值","22.1",T1),("J值","8.5",UP),("RSI","32.1",UP),
            ("当前仓位","多 0.01",UP),("开仓价","42318.5",T1),("浮盈","+$16.2",UP),
        ]:
            col4 = QVBoxLayout(); col4.setSpacing(3)
            col4.addWidget(lbl(cap5, T3, 10)); col4.addWidget(lbl(val6, clr8, 14, bold=True, mono=True))
            il2.addLayout(col4)
        il2.addStretch(); vl.addWidget(ic)

        # Signal history table
        vl.addWidget(lbl("最近信号", T2, 11, bold=True))
        vl.addWidget(self._make_signal_table())

        btn_row3 = QHBoxLayout(); btn_row3.setSpacing(8)
        for txt3, clr9 in [("▶ 启动",UP),("■ 停止",DN),("↺ 清除历史",T2)]:
            b3 = sbtn(txt3, clr9+"22", clr9, T1, clr9, 6, 14, 6, 12, bold=True)
            b3.clicked.connect(partial(lambda t3=txt3: _put(ee, EVENT_DATA_TOAST,
                                                            dict(msg=f"KDJ剥头皮: {t3}", ms=1500))))
            btn_row3.addWidget(b3)
        btn_row3.addStretch(); vl.addLayout(btn_row3)
        vl.addStretch(); w.setWidget(cw); return w

    def _make_scalp_params(self, params: list) -> QFrame:
        f = QFrame(); f.setStyleSheet(f"background:{BG1}; border:1px solid {BDR}; border-radius:8px;")
        gl = QGridLayout(f); gl.setContentsMargins(18, 12, 18, 12); gl.setSpacing(8)
        for idx, (cap, val) in enumerate(params):
            gl.addWidget(lbl(cap, T3, 10), idx // 4, (idx % 4) * 2)
            inp = QLineEdit(val); inp.setStyleSheet(
                f"background:{BG2};color:{T1};border:1px solid {BDR2};"
                f"border-radius:5px;padding:3px 8px;font-size:11px;")
            inp.setMaximumWidth(80)
            gl.addWidget(inp, idx // 4, (idx % 4) * 2 + 1)
        return f

    def _build_backtest_page(self) -> QWidget:
        w = QWidget(); w.setStyleSheet(f"background:{BG};")
        vl = QVBoxLayout(w); vl.setContentsMargins(20, 20, 20, 20); vl.setSpacing(14)
        vl.addWidget(lbl("回测中心", T1, 14, bold=True))
        note = QFrame(); note.setStyleSheet(
            f"background:{BLUE}11; border:1px solid {BLUE}; border-radius:6px;")
        nl = QHBoxLayout(note); nl.setContentsMargins(16, 12, 16, 12)
        nl.addWidget(lbl("📊  选择策略 → 配置参数 → 选择历史数据（来自DuckDB）→ 运行回测 → 查看报告",
                         T1, 11))
        vl.addWidget(note)
        for strat in ["ETFGrid_510300","WarrantLS_00700","ScalpBTC_OKX","ScalpRb_TQSDK"]:
            row = QWidget(); row.setStyleSheet(f"background:{BG1}; border:1px solid {BDR}; border-radius:7px;")
            rl = QHBoxLayout(row); rl.setContentsMargins(16, 12, 16, 12); rl.setSpacing(10)
            rl.addWidget(lbl(strat, T1, 12, bold=True, mono=True)); rl.addStretch()
            for btxt, bclr in [("回测","#f97316"),("参数优化",BLUE),("查看报告",T2)]:
                rl.addWidget(sbtn(btxt, bclr+"22", bclr, T1, bclr, 5, 12, 4, 11))
            vl.addWidget(row)
        vl.addStretch(); return w

    def _build_manage_page(self) -> QWidget:
        w = QWidget(); w.setStyleSheet(f"background:{BG};")
        vl = QVBoxLayout(w); vl.setContentsMargins(20, 20, 20, 20); vl.setSpacing(14)
        hr2 = QHBoxLayout(); hr2.addWidget(lbl("策略管理", T1, 14, bold=True)); hr2.addStretch()
        hr2.addWidget(sbtn("+ 加载新策略", BLUE+"22", BLUE, T1, BLUE, 5, 14, 5, 11))
        vl.addLayout(hr2)
        t = QTableWidget(); t.setEditTriggers(QAbstractItemView.NoEditTriggers)
        t.setSelectionBehavior(QAbstractItemView.SelectRows)
        t.verticalHeader().setVisible(False); t.setShowGrid(False)
        t.setStyleSheet(f"background:{BG1}; border:1px solid {BDR}; border-radius:6px;")
        hdrs2 = ["策略名称","类型","标的","网关","状态","今日盈亏","总盈亏","操作"]
        t.setColumnCount(len(hdrs2)); t.setHorizontalHeaderLabels(hdrs2)
        t.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        demo2 = [
            ("ETFGrid_510300","ETF网格","510300.SSE","TQSDK","运行中","+¥1,240","+¥14,240"),
            ("WarrantLS_00700","权证多空","00700.HKEX","FUTU", "运行中","+HK$840","+HK$3,200"),
            ("ScalpBTC_OKX",   "KDJ剥头皮","BTCUSDT_SWAP","OKX","运行中","+$280","+$1,680"),
            ("ScalpRb_TQSDK",  "KDJ剥头皮","rb2405.SHFE","TQSDK","已停止","--","-¥320"),
        ]
        for row2 in demo2:
            r = t.rowCount(); t.insertRow(r)
            for ci, val in enumerate(row2):
                it = QTableWidgetItem(val)
                if ci == 4:
                    it.setForeground(c(UP if val=="运行中" else T3))
                elif ci in (5, 6):
                    it.setForeground(c(UP if "+" in val else DN if "-" in val else T2))
                else:
                    it.setForeground(c(T1))
                t.setItem(r, ci, it)
            # Action buttons
            ab = QWidget(); al = QHBoxLayout(ab); al.setContentsMargins(4, 2, 4, 2); al.setSpacing(4)
            for atxt, aclr in [("配置",T2),("停止" if row2[4]=="运行中" else "启动",
                                             DN if row2[4]=="运行中" else UP)]:
                ab2 = sbtn(atxt, BG2, aclr, T1, BDR2, 4, 8, 3, 10); al.addWidget(ab2)
            t.setCellWidget(r, 7, ab); t.setRowHeight(r, 34)
        vl.addWidget(t, 1); return w


class _GridVisual(QWidget):
    """Horizontal price-ladder showing grid levels with open/flat state."""
    def __init__(self):
        super().__init__(); self.setFixedHeight(60)
    def paintEvent(self, _):
        p = QPainter(self); p.setRenderHint(QPainter.Antialiasing)
        W, H = self.width(), self.height(); N = 10; bw = W / N
        p.fillRect(0, 0, W, H, c(BG2))
        active_levels = {3, 4, 5}   # demo: these levels have open positions
        for i in range(N):
            if i in active_levels:
                bc = QColor(BLUE); bc.setAlpha(80)
            elif i < 3:
                bc = QColor(UP); bc.setAlpha(40)
            else:
                bc = QColor(BG3)
            p.fillRect(QRectF(i * bw + 1, 4, bw - 2, H - 8), bc)
            p.setPen(c(T3)); p.setFont(QFont("Consolas", 8))
            p.drawText(QRect(int(i * bw), 0, int(bw), H), Qt.AlignCenter, f"L{i}")
        # Current price indicator
        cx = int(4.5 * bw)
        p.setPen(QPen(c(BLUE), 2, Qt.DashLine)); p.drawLine(cx, 0, cx, H)
        p.end()


# ═══════════════════════════════════════════════════════════════════════════════
# AI PAGE
# ═══════════════════════════════════════════════════════════════════════════════
class AIPage(QWidget):
    def __init__(self, ee: EventEngine):
        super().__init__()
        self.setStyleSheet(f"background:{BG};")
        vl = QVBoxLayout(self); vl.setContentsMargins(0,0,0,0); vl.setSpacing(0)
        tbar = QWidget(); tbar.setStyleSheet(f"background:{BG1}; border-bottom:1px solid {BDR};")
        tbl  = QHBoxLayout(tbar); tbl.setContentsMargins(16,10,0,0)
        self._stabs: Dict[str,QPushButton] = {}
        for key,txt in [("kline","K线AI分析"),("news","新闻AI分析"),("select","AI选股"),("chat","AI助手")]:
            b = QPushButton(txt); b.setCheckable(True); b.setChecked(key=="kline"); b.setCursor(Qt.PointingHandCursor)
            b.setStyleSheet(self._ts(key=="kline")); b.clicked.connect(partial(self._sw, key, b))
            self._stabs[key] = b; tbl.addWidget(b)
        tbl.addStretch(); vl.addWidget(tbar)
        sc = QScrollArea(); sc.setWidgetResizable(True); sc.setStyleSheet(f"background:{BG}; border:none;")
        cw = QWidget(); cw.setStyleSheet(f"background:{BG};")
        cl = QVBoxLayout(cw); cl.setContentsMargins(20,20,20,20); cl.setSpacing(14)
        verdict=QFrame(); verdict.setStyleSheet(f"background:{UP}22; border:1px solid {UP}; border-radius:6px;")
        vl2=QHBoxLayout(verdict); vl2.setContentsMargins(14,12,14,12); vl2.setSpacing(10)
        vl2.addWidget(lbl("📈",T1,20))
        tc=QVBoxLayout(); tc.addWidget(lbl("看多",UP,14,bold=True)); tc.addWidget(lbl("置信度: 78.5%  ·  技术形态 + 情绪分析",T3,11))
        vl2.addLayout(tc); vl2.addStretch(); cl.addWidget(verdict)
        sig=QFrame(); sig.setStyleSheet(f"background:{BG1}; border:1px solid {BDR}; border-radius:8px;")
        sg=QVBoxLayout(sig); sg.setContentsMargins(18,14,18,14); sg.setSpacing(8)
        sg.addWidget(lbl("AI信号",T3,11))
        for txt2,clr in [("形态: 上升通道突破",BLUE),("MACD金叉 (1h周期)",UP),("RSI超卖反弹信号",UP),("成交量异常放大",BLUE)]:
            tag=QLabel(txt2); tag.setStyleSheet(f"background:{BG3};color:{clr};border:1px solid {BDR2};border-radius:4px;padding:3px 10px;font-size:11px;"); sg.addWidget(tag)
        cl.addWidget(sig)
        tgt=QFrame(); tgt.setStyleSheet(f"background:{BG1}; border:1px solid {BDR}; border-radius:8px;")
        tg=QVBoxLayout(tgt); tg.setContentsMargins(18,14,18,14); tg.setSpacing(6)
        tg.addWidget(lbl("价格目标",T3,11))
        for lt,val,clr in [("目标价1","$192.50",UP),("目标价2","$205.00",UP),("止损价","$168.00",DN),("当前价","$180.50",T1)]:
            r2=QHBoxLayout(); r2.addWidget(lbl(lt,T3,12)); r2.addStretch(); r2.addWidget(lbl(val,clr,12,mono=True)); tg.addLayout(r2)
        cl.addWidget(tgt); cl.addStretch()
        sc.setWidget(cw); vl.addWidget(sc,1)

    def _ts(self,a):
        bg=BG if a else "transparent"; fg=T1 if a else T2; brd=BDR if a else "transparent"
        return f"QPushButton{{background:{bg};color:{fg};border:1px solid {brd};border-bottom:none;border-radius:6px 6px 0 0;padding:6px 16px;margin-bottom:-1px;font-size:12px;}} QPushButton:hover{{color:{T1};}}"
    def _sw(self,key,btn):
        for k,b in self._stabs.items(): b.setStyleSheet(self._ts(k==key)); b.setChecked(k==key)


# ═══════════════════════════════════════════════════════════════════════════════
# SETTINGS PAGE  (gateway connect + toggles + risk + notify)
# ═══════════════════════════════════════════════════════════════════════════════
class SettingsPage(QWidget):
    _gw_sig = Signal(object)

    def __init__(self, ee: EventEngine):
        super().__init__()
        self._ee = ee
        self.setStyleSheet(f"background:{BG};")
        hl = QHBoxLayout(self); hl.setContentsMargins(0,0,0,0); hl.setSpacing(0)
        sb2 = QWidget(); sb2.setFixedWidth(180); sb2.setStyleSheet(f"background:{BG1}; border-right:1px solid {BDR};")
        sl  = QVBoxLayout(sb2); sl.setContentsMargins(0,14,0,14); sl.setSpacing(0)
        self._nav_btns: Dict[str,QPushButton] = {}; self._cur_nav = "datasrc"
        for grp,items in [("数据管理",[("datasrc","数据源"),("account","账号源"),("news","新闻源")]),
                           ("系统",    [("general","通用设置"),("risk","风控设置"),("notify","通知设置")])]:
            g=lbl(grp,T3,10,mono=True); g.setContentsMargins(14,6,0,4); g.setStyleSheet(f"color:{T3}; background:{BG1};")
            sl.addWidget(g)
            for key,txt in items:
                b=QPushButton(txt); b.setCheckable(True); b.setChecked(key=="datasrc"); b.setCursor(Qt.PointingHandCursor)
                b.setStyleSheet(self._ns(key=="datasrc")); b.clicked.connect(partial(self._sw_nav, key, b))
                self._nav_btns[key]=b; sl.addWidget(b)
        sl.addStretch(); hl.addWidget(sb2)
        self._sc = QScrollArea(); self._sc.setWidgetResizable(True); self._sc.setStyleSheet(f"background:{BG}; border:none;")
        hl.addWidget(self._sc,1)
        # Subscribe for live status dots
        ee.register(EVENT_DATA_GW_STATUS, lambda e: self._gw_sig.emit(e.data))
        self._gw_sig.connect(lambda _: self._render(self._cur_nav))
        self._sw_nav("datasrc", self._nav_btns["datasrc"])

    def _ns(self,a):
        bg=BG3 if a else "transparent"; fg=T1 if a else T2; brd=BLUE if a else "transparent"
        return f"QPushButton{{background:{bg};color:{fg};border:none;border-left:2px solid {brd};padding:9px 16px;font-size:12px;text-align:left;}} QPushButton:hover{{background:{BG2};color:{T1};}}"
    def _sw_nav(self,key,btn):
        for k,b in self._nav_btns.items(): b.setStyleSheet(self._ns(k==key)); b.setChecked(k==key)
        self._cur_nav=key; self._render(key)

    def _render(self,key):
        w=QWidget(); w.setStyleSheet(f"background:{BG};")
        vl=QVBoxLayout(w); vl.setContentsMargins(20,20,20,20); vl.setSpacing(14)
        if key in ("datasrc","account","news"):
            titles={"datasrc":"数据源配置","account":"账号源配置","news":"新闻源配置"}
            hr=QHBoxLayout(); hr.addWidget(lbl(titles[key],T1,14,bold=True)); hr.addStretch()
            add=sbtn("+ 添加",BLUE+"22",BLUE,T1,BLUE,5,14,5,11)
            add.clicked.connect(lambda: _put(self._ee, EVENT_DATA_TOAST, dict(msg="添加新源...",ms=1400)))
            hr.addWidget(add); vl.addLayout(hr)
            for src in SOURCES.get(key,[]):
                card=QFrame(); card.setStyleSheet(f"background:{BG1}; border:1px solid {BDR}; border-radius:7px;")
                cl2=QHBoxLayout(card); cl2.setContentsMargins(16,14,16,14); cl2.setSpacing(12)
                iw=QLabel(src["icon"]); iw.setFixedSize(36,36)
                iw.setStyleSheet(f"background:{BG3}; border-radius:6px; font-size:16px;"); iw.setAlignment(Qt.AlignCenter)
                body=QVBoxLayout(); body.setSpacing(2)
                body.addWidget(lbl(src["name"],T1,13,bold=True))
                body.addWidget(lbl(src["meta"],UP if src["enabled"] else T3,11))
                dot=QLabel("●"); dot.setStyleSheet(f"color:{UP if src['enabled'] else T3}; font-size:10px; background:transparent;")
                cfg=sbtn("设置",BG2,T2,T1,BDR2,5,12,4,11)
                tog=sbtn("连接" if not src["enabled"] else "断开",BG2,T2,T1,BDR2,5,12,4,11)
                gw_name=src.get("gw","")
                if gw_name:
                    cfg.clicked.connect(partial(lambda g: _put(self._ee, EVENT_DATA_TOAST, dict(msg=f"配置: {g}",ms=1300)), gw_name))
                    tog.clicked.connect(partial(lambda g,s: _put(self._ee, EVENT_UI_CONNECT_GW if not s else EVENT_UI_DISCONNECT_GW,
                                                                  dict(gateway=g, setting=FUTU_DEFAULT_SETTING) if not s else g),
                                                gw_name, src["enabled"]))
                cl2.addWidget(iw); cl2.addLayout(body,1); cl2.addWidget(dot); cl2.addWidget(cfg); cl2.addWidget(tog)
                vl.addWidget(card)
        elif key=="general":
            vl.addWidget(lbl("通用设置",T1,14,bold=True))
            card=QFrame(); card.setStyleSheet(f"background:{BG1}; border:1px solid {BDR}; border-radius:8px;")
            cl2=QVBoxLayout(card); cl2.setContentsMargins(18,14,18,14); cl2.setSpacing(0)
            for txt3,sub,sk in [("启动时自动连接数据源","程序启动后自动连接已配置的数据源","auto_connect_data"),
                                  ("订单确认弹窗","下单前显示确认弹窗，防止误操作","order_confirm"),
                                  ("声音提醒","订单成交、信号触发时播放提示音","sound_alert"),
                                  ("深色模式","使用深色主题界面","dark_mode"),
                                  ("行情跳动动画","价格变动时显示闪烁动画","price_flash")]:
                row=QWidget(); row.setStyleSheet("background:transparent;")
                rl=QHBoxLayout(row); rl.setContentsMargins(0,10,0,10)
                tc=QVBoxLayout(); tc.setSpacing(2); tc.addWidget(lbl(txt3,T1,12)); tc.addWidget(lbl(sub,T3,11))
                sw2=self._toggle(SETTINGS.get(sk,False))
                rl.addLayout(tc,1); rl.addWidget(sw2); cl2.addWidget(row); cl2.addWidget(hsep())
            vl.addWidget(card)
        elif key=="risk":
            vl.addWidget(lbl("风控设置",T1,14,bold=True))
            card=QFrame(); card.setStyleSheet(f"background:{BG1}; border:1px solid {BDR}; border-radius:8px;")
            cl2=QVBoxLayout(card); cl2.setContentsMargins(18,14,18,14); cl2.setSpacing(10)
            cl2.addWidget(lbl("账号风控限制",T1,13,bold=True))
            grid=QGridLayout(); grid.setSpacing(10)
            for idx,(lt,sk) in enumerate([("最大持仓比例 (%)","max_position_pct"),("单笔最大金额 (元)","max_order_amount"),
                                           ("日内最大亏损 (元)","max_daily_loss"),("单个标的最大持仓 (%)","max_single_pct")]):
                f2=QVBoxLayout(); f2.setSpacing(4); f2.addWidget(lbl(lt,T3,11))
                inp=QLineEdit(str(SETTINGS.get(sk,""))); f2.addWidget(inp)
                gw=QWidget(); gw.setLayout(f2); gw.setStyleSheet("background:transparent;")
                grid.addWidget(gw, idx//2, idx%2)
            cl2.addLayout(grid); vl.addWidget(card)
            br=QHBoxLayout()
            sv=sbtn("保存",BLUE+"22",BLUE,T1,BLUE,5,14,5,11)
            sv.clicked.connect(lambda: _put(self._ee, EVENT_DATA_TOAST, dict(msg="风控设置已保存",ms=1400)))
            br.addWidget(sv); br.addWidget(sbtn("恢复默认",BG2,T2,T1,BDR2,5,14,5,11)); br.addStretch()
            vl.addLayout(br)
        elif key=="notify":
            vl.addWidget(lbl("通知设置",T1,14,bold=True))
            card=QFrame(); card.setStyleSheet(f"background:{BG1}; border:1px solid {BDR}; border-radius:8px;")
            cl2=QVBoxLayout(card); cl2.setContentsMargins(18,14,18,14); cl2.setSpacing(10)
            cl2.addWidget(lbl("通知渠道",T1,13,bold=True))
            for lt,ph,sk in [("企业微信 Webhook","填入 Webhook URL","notify_wechat"),
                               ("Telegram Bot Token","填入 Bot Token","notify_tg_token"),
                               ("邮件地址","填入邮箱","notify_email")]:
                f2=QVBoxLayout(); f2.setSpacing(4); f2.addWidget(lbl(lt,T3,11))
                inp=QLineEdit(SETTINGS.get(sk,"")); inp.setPlaceholderText(ph); f2.addWidget(inp)
                iw=QWidget(); iw.setLayout(f2); iw.setStyleSheet("background:transparent;"); cl2.addWidget(iw)
            vl.addWidget(card)
            tb2=sbtn("发送测试通知",BLUE+"22",BLUE,T1,BLUE,5,14,5,11)
            tb2.clicked.connect(lambda: _put(self._ee, EVENT_DATA_TOAST, dict(msg="发送测试通知...",ms=1400)))
            vl.addWidget(tb2)
        vl.addStretch(); self._sc.setWidget(w)

    def _toggle(self, on: bool) -> QWidget:
        w=QWidget(); w.setFixedSize(36,20); w._on=on
        def paint(e,w=w):
            p=QPainter(w); p.setRenderHint(QPainter.Antialiasing)
            p.setBrush(c(BLUE) if w._on else c(BG3)); p.setPen(Qt.NoPen)
            p.drawRoundedRect(0,0,36,20,10,10)
            p.setBrush(QColor("white")); p.drawEllipse(18 if w._on else 2,2,16,16); p.end()
        def click(e,w=w): w._on=not w._on; w.update()
        w.paintEvent=paint; w.mousePressEvent=click; w.setCursor(Qt.PointingHandCursor)
        return w


# ═══════════════════════════════════════════════════════════════════════════════
# TRADING PAGE  (3-column layout)
# ═══════════════════════════════════════════════════════════════════════════════
class TradingPage(QWidget):
    def __init__(self, ee: EventEngine):
        super().__init__()
        hl    = QHBoxLayout(self); hl.setContentsMargins(0,0,0,0); hl.setSpacing(0)
        split = QSplitter(Qt.Horizontal)
        split.setHandleWidth(1); split.setChildrenCollapsible(False)
        split.setStyleSheet(f"QSplitter::handle {{ background:{BDR}; }}")
        wl = WatchlistPanel(ee); wl.setMinimumWidth(200); wl.setMaximumWidth(280)
        op = OrderPanel(ee);     op.setMinimumWidth(200); op.setMaximumWidth(260)
        split.addWidget(wl); split.addWidget(CenterPanel(ee)); split.addWidget(op)
        split.setSizes([230,940,230]); hl.addWidget(split)


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN WINDOW
# ═══════════════════════════════════════════════════════════════════════════════
class MainWindow(QMainWindow):
    def __init__(self, ee: EventEngine):
        super().__init__()
        self._ee = ee
        self.setWindowTitle("VN.PY Pro Trader")
        self.resize(1400,860); self.setMinimumSize(1000,680)
        central = QWidget(); self.setCentralWidget(central)
        root = QVBoxLayout(central); root.setContentsMargins(0,0,0,0); root.setSpacing(0)

        # ── Nav bar ───────────────────────────────────────────────────────────
        navbar = QWidget(); navbar.setFixedHeight(44)
        navbar.setStyleSheet(f"background:{BG1}; border-bottom:1px solid {BDR};")
        nl = QHBoxLayout(navbar); nl.setContentsMargins(16,0,16,0); nl.setSpacing(0)
        dots = QWidget(); dots.setStyleSheet("background:transparent;")
        dl   = QHBoxLayout(dots); dl.setContentsMargins(0,0,0,0); dl.setSpacing(6)
        for clr in ["#ff5f57","#febc2e","#28c840"]:
            d=QLabel(); d.setFixedSize(11,11); d.setStyleSheet(f"background:{clr}; border-radius:5px;"); dl.addWidget(d)
        nl.addWidget(dots); nl.addSpacing(16)
        self._nav_btns: Dict[str,QPushButton] = {}
        for key,txt in [("trade","交易"),("strategy","策略中心"),("ai","AI分析"),("settings","设置")]:
            b = nav_btn(txt, key=="trade"); b.clicked.connect(partial(self._sw_page, key, b))
            self._nav_btns[key]=b; nl.addWidget(b)
        nl.addStretch()
        ub = QPushButton("👤  Pro账户")
        ub.setStyleSheet(f"QPushButton{{background:{BG2};color:{T2};border:1px solid {BDR2};border-radius:6px;padding:5px 12px;font-size:12px;}} QPushButton:hover{{border-color:{BLUE};color:{T1};}}")
        ub.setCursor(Qt.PointingHandCursor); nl.addWidget(ub)
        root.addWidget(navbar)

        # ── Source bar ────────────────────────────────────────────────────────
        self._src_bar = SourceBar(ee); root.addWidget(self._src_bar)

        # ── Page stack ────────────────────────────────────────────────────────
        self._stack = QStackedWidget()
        for p in [TradingPage(ee), StrategyPage(ee), AIPage(ee), SettingsPage(ee)]:
            self._stack.addWidget(p)
        root.addWidget(self._stack,1)

        # Toast (must overlay centralWidget for correct positioning)
        QTimer.singleShot(0, lambda: setattr(self,"_toast",Toast(ee,central)))

    def _sw_page(self,key,btn):
        for k,b in self._nav_btns.items(): b.setChecked(k==key)
        self._stack.setCurrentIndex({"trade":0,"strategy":1,"ai":2,"settings":3}[key])
        self._src_bar.setVisible(key=="trade")

    def resizeEvent(self,e):
        super().resizeEvent(e)
        t=getattr(self,"_toast",None)
        if t:
            cw=self.centralWidget()
            t.move((cw.width()-t.width())//2, cw.height()-t.height()-24)


# ═══════════════════════════════════════════════════════════════════════════════
# ENTRY POINT
# ═══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setStyleSheet(GLOBAL_QSS)
    for family in ["Noto Sans SC","PingFang SC","Microsoft YaHei",
                   "Source Han Sans CN","WenQuanYi Zen Hei"]:
        if QFontDatabase.hasFamily(family):
            app.setFont(QFont(family,12)); break

    # ── 1. Create vnpy engine layer ───────────────────────────────────────────
    event_engine = EventEngine()
    main_engine  = MainEngine(event_engine)

    # ── 2. Register the Futu gateway with MainEngine ──────────────────────────
    main_engine.add_gateway(FutuGateway)

    # ── 3. Create DataProvider (subscribes to all EventEngine events) ─────────
    provider = DataProvider(main_engine, event_engine)

    # ── 4. Create UI (every widget registers its own signal on EventEngine) ───
    win = MainWindow(event_engine)
    win.show()

    # ── 5. Bootstrap: push initial demo state to all widgets ──────────────────
    QTimer.singleShot(50, provider.bootstrap)

    # ── 6. Auto-connect if settings say so ───────────────────────────────────
    if SETTINGS.get("auto_connect_data"):
        QTimer.singleShot(200, lambda: main_engine.connect(FUTU_DEFAULT_SETTING, "FUTU"))

    ret = app.exec()

    # ── 8. Graceful shutdown ──────────────────────────────────────────────────
    main_engine.close()
    event_engine.stop()
    sys.exit(ret)
