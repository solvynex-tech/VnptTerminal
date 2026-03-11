class Strategy(StrategyBase):
    """
    全资金对冲策略（多空各 50%）：
    1) 读取账户总资金，按 50/50 分配到做多 ETF 与做空 ETF。
    2) 记录本轮净利润（总利润 - 已发生手续费）。
    3) 净利润从峰值回撤到 70% 保护线以下时退出。
    4) 空仓且无挂单时自动重新建仓。
    """

    # ========================= Lifecycle =========================
    def initialize(self):
        declare_strategy_type(strategy_type=AlgoStrategyType.SECURITY)
        self.trigger_symbols()
        self.global_variables()
    def custom_indicator(self):
        pass

    def trigger_symbols(self):
        # 约定：第一个是做多 ETF，第二个是做空 ETF（可卖空标的）
        self.long_etf = declare_trig_symbol()
        self.short_etf = declare_trig_symbol()

    def global_variables(self):
        # ---- 参数 ----
        self.fee_per_order = 6000.0
        self.profit_keep_ratio = 0.70  # 保护最大利润的 70%
        self.price_type = THType.FTH
        self.currency = Currency.USD
        self.max_reentry_per_tick = 1
        self.leg_allocation_ratio = 0.49  # 每条腿使用现金购买力比例，留少量缓冲避免第二腿下单失败

        # ---- 运行态 ----
        self.max_profit = None
        self.order_count = 0
        self.fill_count = 0
        self.order_execids = {}  # orderid -> seen execids

        self.round_realized_baseline = {}
        self.round_order_baseline = 0

    # ========================= Safe Helpers =========================
    def _safe_float(self, supplier, default=0.0):
        try:
            value = supplier()
            if value is None:
                return default
            return float(value)
        except Exception:
            return default

    def _safe_price(self, symbol, price_type):
        try:
            px = current_price(symbol, price_type=price_type)
        except Exception:
            return None
        if px is None:
            return None
        try:
            if px <= 0:
                return None
        except Exception:
            return None
        return float(px)

    def _safe_bid(self, symbol):
        return self._safe_price(symbol, THType.RTH)

    def _safe_ask(self, symbol):
        return self._safe_price(symbol, THType.RTH)

    def _qty(self, symbol):
        return self._safe_float(lambda s=symbol: position_holding_qty(symbol=s), default=0.0)

    def _abs_qty(self, symbol):
        return abs(self._qty(symbol))

    # ========================= Session =========================
    def is_trading_session(self):
        is_weekday = is_the_week(week=[1, 2, 3, 4, 5], time_zone=TimeZone.ET)
        if not is_weekday:
            return False
        try:
            et_now = device_time(TimeZone.ET)
            h, m, s = et_now.hour, et_now.minute, et_now.second
        except Exception:
            # 与旧策略一致：取时失败时不阻塞策略
            return True

        t = h * 3600 + m * 60 + s
        pre_open = 4 * 3600
        pre_close = 9 * 3600 + 29 * 60 + 50
        reg_open = 9 * 3600 + 30 * 60
        reg_close = 15 * 3600 + 59 * 60 + 50
        post_open = 16 * 3600
        post_close = 19 * 3600 + 59 * 60 + 50
        return (pre_open <= t < pre_close) or (reg_open <= t < reg_close) or (post_open <= t < post_close)

    # ========================= Account / PnL =========================
    def _get_cash_buying_power(self):
        """
        获取当前币种现金购买力（不使用融资情况下最多可买入价值）。
        使用 cash_buying_power(currency=...) 作为建仓资金口径。
        """
        try:
            bp = cash_buying_power(currency=self.currency)
            if bp is not None and float(bp) > 0:
                return float(bp)
        except Exception:
            pass
        return 0.0

    def _snapshot_round_baseline(self):
        for symbol in (self.long_etf, self.short_etf):
            self.round_realized_baseline[symbol] = self._safe_float(
                lambda s=symbol: position_realized_pl(symbol=s),
                default=0.0,
            )
        self.round_order_baseline = self.order_count
        self.max_profit = None
        print(
            "[BASELINE] realized=",
            self.round_realized_baseline,
            "order_baseline=",
            self.round_order_baseline,
        )

    def net_profit(self):
        """
        本轮净利润 = 本轮已实现 + 当前未实现 - 已发生手续费
        """
        total_pl = 0.0
        for symbol in (self.long_etf, self.short_etf):
            realized = self._safe_float(lambda s=symbol: position_realized_pl(symbol=s), default=0.0)
            baseline = self.round_realized_baseline.get(symbol, 0.0) if self.round_realized_baseline else 0.0
            round_realized = realized - baseline

            unrealized = self._safe_float(lambda s=symbol: position_unrealized_pl(symbol=s), default=0.0)
            total_pl += round_realized + unrealized

        round_orders = self.order_count - self.round_order_baseline
        fee = self.fee_per_order * round_orders
        net = total_pl - fee
        print("[PNL] total=", total_pl, "fee=", fee, "net=", net, "round_orders=", round_orders)
        return net

    # ========================= Orders / Fills =========================
    def _track_order(self, orderid):
        if not orderid:
            return
        self.order_execids[str(orderid)] = set()
        self.order_count += 1

    def _refresh_fills(self):
        if not self.order_execids:
            return
        finished = []
        for oid, seen_execids in list(self.order_execids.items()):
            try:
                execids = order_executionid(orderid=oid)
            except Exception:
                execids = None

            if execids:
                for exid in execids:
                    k = str(exid)
                    if k not in seen_execids:
                        seen_execids.add(k)
                        self.fill_count += 1

            try:
                status = order_status(orderid=oid)
            except Exception:
                status = None
            status_str = str(status).upper() if status is not None else ""
            if ("FILLED" in status_str) or ("CANCELLED" in status_str) or ("REJECTED" in status_str):
                finished.append(oid)

        for oid in finished:
            self.order_execids.pop(oid, None)

    def _place_market(self, symbol, qty, side):
        if qty <= 0:
            return False
        try:
            oid = place_market(symbol=symbol, qty=qty, side=side, time_in_force=TimeInForce.DAY)
        except Exception:
            print("[ORDER] place failed:", symbol, "side=", side, "qty=", qty)
            return False

        print("[ORDER] placed:", symbol, "side=", side, "qty=", qty, "oid=", oid)
        self._track_order(oid)
        return True

    def _submit_pair_orders(self, order_specs, tag):
        """
        配对下单：先一次性校验两腿，再连续提交，尽量实现“同时开/平”。
        order_specs: [(symbol, qty, side), ...]
        """
        prepared = []
        for symbol, qty, side in order_specs:
            if qty <= 0:
                print("[PAIR]", tag, "invalid qty:", symbol, qty, side)
                return False
            prepared.append((symbol, qty, side))

        success_oids = []
        for symbol, qty, side in prepared:
            try:
                oid = place_market(symbol=symbol, qty=qty, side=side, time_in_force=TimeInForce.DAY)
            except Exception:
                oid = None
            if not oid:
                print("[PAIR]", tag, "place failed:", symbol, side, qty)
                # 若有单边成功，立刻兜底清仓，避免方向暴露
                if success_oids:
                    print("[PAIR]", tag, "partial success detected, emergency liquidate")
                    try:
                        cancel_and_liquidate()
                    except Exception:
                        pass
                return False

            self._track_order(oid)
            success_oids.append(oid)
            print("[PAIR]", tag, "placed:", symbol, "side=", side, "qty=", qty, "oid=", oid)

        return True

    # ========================= Position Management =========================
    def _has_any_position(self):
        return (self._abs_qty(self.long_etf) > 0) or (self._abs_qty(self.short_etf) > 0)

    def _is_flat(self):
        return (self._abs_qty(self.long_etf) == 0) and (self._abs_qty(self.short_etf) == 0)

    def _calc_qty_by_capital(self, symbol, capital_alloc):
        px = self._safe_price(symbol, self.price_type)
        if px is None or px <= 0:
            return 0
        qty = int(capital_alloc / px)
        return qty if qty > 0 else 0

    def _enter_half_long_half_short(self):
        buying_power = self._get_cash_buying_power()
        if buying_power <= 0:
            print("[ENTRY] skip: invalid cash buying power=", buying_power, "currency=", self.currency)
            return False

        leg_capital = buying_power * self.leg_allocation_ratio
        long_qty = self._calc_qty_by_capital(self.long_etf, leg_capital)
        short_qty = self._calc_qty_by_capital(self.short_etf, leg_capital)
        if long_qty <= 0 or short_qty <= 0:
            print(
                "[ENTRY] skip: qty invalid, long_qty=",
                long_qty,
                "short_qty=",
                short_qty,
                "buying_power=",
                buying_power,
            )
            return False

        print(
            "[ENTRY] cash_buying_power=",
            buying_power,
            "leg_capital=",
            leg_capital,
            "long_qty=",
            long_qty,
            "short_qty=",
            short_qty,
            "currency=",
            self.currency,
        )
        ok_pair = self._submit_pair_orders(
            [
                (self.long_etf, long_qty, OrderSide.BUY),
                # short_etf 为反向ETF，使用买入表达“空头方向敞口”
                (self.short_etf, short_qty, OrderSide.BUY),
            ],
            tag="OPEN",
        )
        if ok_pair:
            self._snapshot_round_baseline()
            return True

        print("[ENTRY] pair open failed")
        return False

    def _trigger_exit(self, reason):
        print("[EXIT]", reason, "trigger_count_orders=", self.order_count, "max_profit=", self.max_profit)
        long_qty = self._qty(self.long_etf)
        short_qty = self._qty(self.short_etf)

        close_specs = []
        if long_qty > 0:
            close_specs.append((self.long_etf, int(abs(long_qty)), OrderSide.SELL))
        elif long_qty < 0:
            close_specs.append((self.long_etf, int(abs(long_qty)), OrderSide.BUY))

        if short_qty > 0:
            close_specs.append((self.short_etf, int(abs(short_qty)), OrderSide.SELL))
        elif short_qty < 0:
            close_specs.append((self.short_etf, int(abs(short_qty)), OrderSide.BUY))

        # 优先配对同时平仓；若异常则回退平台一键清仓
        if close_specs:
            ok_pair = self._submit_pair_orders(close_specs, tag="CLOSE")
            if ok_pair:
                return

        try:
            cancel_and_liquidate()
        except Exception:
            pass

    # ========================= Profit Protection =========================
    def _check_profit_protect(self):
        if not self._has_any_position():
            return

        profit = self.net_profit()  # 已扣已发生手续费
        if self.max_profit is None or profit > self.max_profit:
            self.max_profit = profit

        # 有正利润后才激活保护
        if self.max_profit is None or self.max_profit <= 0:
            print("[PROTECT] not armed, max_profit=", self.max_profit, "profit=", profit)
            return

        threshold = self.max_profit * self.profit_keep_ratio
        print("[PROTECT] profit=", profit, "max_profit=", self.max_profit, "threshold=", threshold)
        if profit <= threshold:
            self._trigger_exit("profit drawdown hit")

    # ========================= Main Loop =========================
    def handle_data(self):
        self._refresh_fills()

        if not self.is_trading_session():
            # 非交易时段不新开仓；若有仓位则平掉
            if self._has_any_position():
                self._trigger_exit("outside trading session")
            return

        # 有挂单先等成交状态更新，避免重复下单
        if self.order_execids:
            return

        # 空仓则重新建仓（全资金 50/50 多空）
        if self._is_flat():
            for _ in range(self.max_reentry_per_tick):
                placed = self._enter_half_long_half_short()
                if not placed:
                    break
            return

        # 持仓中执行利润保护
        self._check_profit_protect()
