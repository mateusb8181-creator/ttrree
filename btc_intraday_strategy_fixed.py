"""
BTC Intraday Regime + VWAP Anchors v2.1 (Fixed)
- Correções de timing, 1h real, taxas, leverage e performance.
Autor original: Manus AI (v2.0)
Revisão/Correções: ChatGPT (2025-12-14)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, date
from enum import Enum
from collections import deque
from typing import Optional, List, Dict, Deque

import numpy as np

logger = logging.getLogger(__name__)

# ==================== ENUMS ====================
class Regime(Enum):
    TREND = "TREND"
    RANGE = "RANGE"
    UNDEFINED = "UNDEFINED"

class TradeDirection(Enum):
    LONG = "LONG"
    SHORT = "SHORT"

class TradeStatus(Enum):
    PENDING = "PENDING"
    OPEN = "OPEN"
    CLOSED = "CLOSED"
    CANCELLED = "CANCELLED"

# ==================== DATACLASSES ====================
@dataclass(frozen=True)
class Candle:
    timestamp: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float

    @property
    def range(self) -> float:
        return self.high - self.low

    @property
    def body(self) -> float:
        return abs(self.close - self.open)

    @property
    def upper_wick(self) -> float:
        return self.high - max(self.open, self.close)

    @property
    def lower_wick(self) -> float:
        return min(self.open, self.close) - self.low

@dataclass(frozen=True)
class VWAPData:
    vwap: float
    band_1_upper: float
    band_1_lower: float
    band_2_upper: float
    band_2_lower: float
    std_dev: float

@dataclass(frozen=True)
class IndicatorValues:
    atr_5m: float
    adx_5m: float
    rvol: float
    atr_ema_20: float
    ema_50_1h: float
    ema_200_1h: float
    ema_50_slope_1h: float
    vwap_data: VWAPData

@dataclass
class TradeSetup:
    direction: TradeDirection
    regime: Regime
    entry_price: float
    stop_loss: float
    target_1: float
    target_2: Optional[float] = None
    size: float = 0.0
    # IMPORTANT: timestamp deve ser do candle (histórico/live), nunca datetime.now()
    timestamp: Optional[datetime] = None

    @property
    def risk(self) -> float:
        return abs(self.entry_price - self.stop_loss)

    @property
    def reward_1(self) -> float:
        return abs(self.target_1 - self.entry_price)

    @property
    def rr_ratio_1(self) -> float:
        return (self.reward_1 / self.risk) if self.risk else 0.0

@dataclass
class Trade:
    setup: TradeSetup
    status: TradeStatus = TradeStatus.PENDING
    open_price: Optional[float] = None
    open_time: Optional[datetime] = None
    close_price: Optional[float] = None
    close_time: Optional[datetime] = None

    # controle de posição
    original_size: float = 0.0
    remaining_size: float = 0.0

    # resultados
    realized_pnl: float = 0.0
    commission: float = 0.0
    pnl: float = 0.0
    pnl_percent: float = 0.0

    partial_close_1: bool = False
    partial_close_1_price: Optional[float] = None
    trailing_stop: Optional[float] = None

    @property
    def is_open(self) -> bool:
        return self.status == TradeStatus.OPEN

@dataclass
class StrategyState:
    current_regime: Regime = Regime.UNDEFINED
    trend_score: int = 0
    equity: float = 10000.0
    daily_pnl: float = 0.0
    consecutive_losses: int = 0
    last_stop_time: Optional[datetime] = None
    kill_switch_active: bool = False
    daily_loss_limit_hit: bool = False
    open_trades: List[Trade] = field(default_factory=list)
    closed_trades: List[Trade] = field(default_factory=list)
    last_processed_date: Optional[date] = None

    @property
    def drawdown_percent(self) -> float:
        # drawdown diário aproximado (pnl do dia vs equity atual)
        return (self.daily_pnl / self.equity) if self.equity else 0.0

# ==================== CALCULADORES ====================
class IndicatorCalculator:
    @staticmethod
    def calculate_atr(candles: List[Candle], period: int = 14) -> float:
        if len(candles) < period + 1:
            return 0.0
        trs = []
        for i in range(1, len(candles)):
            c = candles[i]
            p = candles[i - 1]
            tr = max(c.high - c.low, abs(c.high - p.close), abs(c.low - p.close))
            trs.append(tr)
        return float(np.mean(trs[-period:]))

    @staticmethod
    def calculate_ema(values: List[float], period: int) -> float:
        if not values:
            return 0.0
        if len(values) < period:
            return float(np.mean(values))
        alpha = 2.0 / (period + 1.0)
        ema = float(np.mean(values[:period]))
        for v in values[period:]:
            ema = (v * alpha) + (ema * (1.0 - alpha))
        return float(ema)

    @staticmethod
    def calculate_ema_series(values: List[float], period: int) -> List[float]:
        """EMA para toda a série (O(n)), usado para slope."""
        if not values:
            return []
        if len(values) < period:
            # devolve uma série "flat" para manter consistência
            m = float(np.mean(values))
            return [m] * len(values)
        alpha = 2.0 / (period + 1.0)
        ema = float(np.mean(values[:period]))
        out = [np.nan] * (period - 1) + [ema]
        for v in values[period:]:
            ema = (v * alpha) + (ema * (1.0 - alpha))
            out.append(float(ema))
        return out

    @staticmethod
    def calculate_ema_slope(candles: List[Candle], period: int = 50, lookback: int = 5) -> float:
        if len(candles) < period + lookback:
            return 0.0
        closes = [c.close for c in candles]
        ema_series = IndicatorCalculator.calculate_ema_series(closes, period)
        # pega últimos lookback valores válidos (ignorando nan)
        tail = [x for x in ema_series if not (isinstance(x, float) and np.isnan(x))][-lookback:]
        if len(tail) < lookback:
            return 0.0
        x = np.arange(lookback, dtype=float)
        y = np.array(tail, dtype=float)
        slope = float(np.polyfit(x, y, 1)[0])
        return slope

    @staticmethod
    def calculate_adx(candles: List[Candle], period: int = 14) -> float:
        # Implementação simples; suficiente para backtest.
        if len(candles) < (period * 2) + 1:
            return 0.0

        plus_dm, minus_dm, tr = [], [], []
        for i in range(1, len(candles)):
            c = candles[i]
            p = candles[i - 1]
            up = c.high - p.high
            dn = p.low - c.low
            plus_dm.append(up if (up > dn and up > 0) else 0.0)
            minus_dm.append(dn if (dn > up and dn > 0) else 0.0)
            tr.append(max(c.high - c.low, abs(c.high - p.close), abs(c.low - p.close)))

        dx = []
        for i in range(period, len(tr) + 1):
            s = i - period
            atr_i = float(np.mean(tr[s:i]))
            if atr_i <= 0:
                continue
            plus_di = (float(np.mean(plus_dm[s:i])) / atr_i) * 100.0
            minus_di = (float(np.mean(minus_dm[s:i])) / atr_i) * 100.0
            den = plus_di + minus_di
            if den <= 0:
                continue
            dx.append(abs(plus_di - minus_di) / den * 100.0)

        if not dx:
            return 0.0
        return IndicatorCalculator.calculate_ema(dx, period)

    @staticmethod
    def calculate_vwap(candles: List[Candle], anchor_time: datetime) -> VWAPData:
        if not candles:
            return VWAPData(0, 0, 0, 0, 0, 0)

        anchored = [c for c in candles if c.timestamp >= anchor_time]
        if not anchored:
            anchored = candles

        vol = float(sum(c.volume for c in anchored))
        if vol <= 0:
            vwap = anchored[-1].close
        else:
            vwap = float(sum(c.close * c.volume for c in anchored) / vol)

        # desvio padrão aproximado em preço (baseado em retornos)
        std_dev = 0.0
        if len(anchored) > 1:
            rets = []
            for i in range(1, len(anchored)):
                prev = anchored[i - 1].close
                if prev > 0:
                    rets.append((anchored[i].close - prev) / prev)
            if rets:
                std_dev = float(np.std(rets) * vwap)

        return VWAPData(
            vwap=vwap,
            band_1_upper=vwap + std_dev,
            band_1_lower=vwap - std_dev,
            band_2_upper=vwap + 2.0 * std_dev,
            band_2_lower=vwap - 2.0 * std_dev,
            std_dev=std_dev
        )

    @staticmethod
    def calculate_rvol(current: Candle, history: List[Candle], lookback: int = 20) -> float:
        if len(history) < lookback:
            return 1.0
        avg_vol = float(np.mean([c.volume for c in history[-lookback:]]))
        return (current.volume / avg_vol) if avg_vol > 0 else 1.0

# ==================== DETECTORS ====================
class RegimeDetector:
    @staticmethod
    def calculate_trend_score(candles_5m: List[Candle], ind: IndicatorValues) -> int:
        score = 0

        if ind.ema_50_1h > ind.ema_200_1h:
            score += 1
        elif ind.ema_50_1h < ind.ema_200_1h:
            score -= 1

        if len(candles_5m) >= 6:
            avg_recent = float(np.mean([c.close for c in candles_5m[-6:]]))
            if avg_recent > ind.vwap_data.vwap:
                score += 1
            elif avg_recent < ind.vwap_data.vwap:
                score -= 1

        if ind.adx_5m > 25:
            if ind.ema_50_slope_1h > 0:
                score += 1
            elif ind.ema_50_slope_1h < 0:
                score -= 1

        return max(-3, min(3, score))

    @staticmethod
    def get_regime(score: int) -> Regime:
        if score >= 3:
            return Regime.TREND
        if score <= 0:
            return Regime.RANGE
        return Regime.UNDEFINED

class SetupDetector:
    @staticmethod
    def detect_trend_mode_setup(candles: List[Candle], ind: IndicatorValues, direction: TradeDirection) -> Optional[TradeSetup]:
        if len(candles) < 7:
            return None
        curr, prev = candles[-1], candles[-2]
        vwap, std, atr = ind.vwap_data.vwap, ind.vwap_data.std_dev, ind.atr_5m

        if ind.rvol < 1.5 or ind.adx_5m < 25:
            return None

        if direction == TradeDirection.LONG:
            if curr.close <= vwap:
                return None
            pullback = any(
                candles[i].low >= vwap and candles[i].low <= vwap + 0.5 * std
                for i in range(len(candles) - 2, max(0, len(candles) - 7), -1)
            )
            if not pullback or curr.body < 0.2 * curr.range:
                return None

            if (curr.close > prev.high) and (curr.range < 1.8 * atr):
                sl = min(curr.close - 1.5 * atr, vwap - 0.5 * std)
                risk = curr.close - sl
                return TradeSetup(
                    direction=TradeDirection.LONG,
                    regime=Regime.TREND,
                    entry_price=curr.close + 0.01,
                    stop_loss=sl,
                    target_1=curr.close + risk,
                    target_2=curr.close + 2.0 * risk,
                    timestamp=curr.timestamp
                )

        else:  # SHORT
            if curr.close >= vwap:
                return None
            pullback = any(
                candles[i].high <= vwap and candles[i].high >= vwap - 0.5 * std
                for i in range(len(candles) - 2, max(0, len(candles) - 7), -1)
            )
            if not pullback or curr.body < 0.2 * curr.range:
                return None

            if (curr.close < prev.low) and (curr.range < 1.8 * atr):
                sl = max(curr.close + 1.5 * atr, vwap + 0.5 * std)
                risk = sl - curr.close
                return TradeSetup(
                    direction=TradeDirection.SHORT,
                    regime=Regime.TREND,
                    entry_price=curr.close - 0.01,
                    stop_loss=sl,
                    target_1=curr.close - risk,
                    target_2=curr.close - 2.0 * risk,
                    timestamp=curr.timestamp
                )

        return None

    @staticmethod
    def detect_range_mode_setup(candles: List[Candle], ind: IndicatorValues, direction: TradeDirection) -> Optional[TradeSetup]:
        if len(candles) < 2:
            return None
        curr = candles[-1]
        vwap, std, atr = ind.vwap_data.vwap, ind.vwap_data.std_dev, ind.atr_5m

        # evita range trades em vol alta
        if atr > 1.5 * ind.atr_ema_20:
            return None

        if direction == TradeDirection.LONG:
            if curr.low > vwap - 2.0 * std or curr.lower_wick <= 0.5 * curr.range:
                return None
            sl = curr.low - 0.01
            t1 = vwap - 1.0 * std
            t2 = vwap
            entry = curr.high + 0.01
            rr = (t1 - entry) / (entry - sl) if (entry - sl) else 0.0
            if rr < 1.5:
                return None
            return TradeSetup(TradeDirection.LONG, Regime.RANGE, entry, sl, t1, t2, timestamp=curr.timestamp)

        else:  # SHORT
            if curr.high < vwap + 2.0 * std or curr.upper_wick <= 0.5 * curr.range:
                return None
            sl = curr.high + 0.01
            t1 = vwap + 1.0 * std
            t2 = vwap
            entry = curr.low - 0.01
            rr = (entry - t1) / (sl - entry) if (sl - entry) else 0.0
            if rr < 1.5:
                return None
            return TradeSetup(TradeDirection.SHORT, Regime.RANGE, entry, sl, t1, t2, timestamp=curr.timestamp)

class RiskManager:
    BASE_RISK = 0.005
    VOL_THRESH = 1.5
    VOL_RED = 0.30
    DD_START = -0.005
    DD_FULL = -0.02
    DD_MAX_RED = 0.50

    MAX_LEVERAGE = 3.0
    MAX_POSITION_SIZE = 1.0  # em BTC (cap duro)

    @staticmethod
    def calculate_position_size(setup: TradeSetup, equity: float, atr: float, atr_ema: float, dd: float) -> float:
        if setup.risk <= 0:
            return 0.0
        base_btc = (equity * RiskManager.BASE_RISK) / setup.risk

        if atr_ema > 0 and atr > RiskManager.VOL_THRESH * atr_ema:
            base_btc *= (1.0 - RiskManager.VOL_RED)

        if dd < RiskManager.DD_START:
            dd_range = RiskManager.DD_FULL - RiskManager.DD_START
            factor = (dd - RiskManager.DD_START) / dd_range if dd_range else 1.0
            factor = min(1.0, max(0.0, factor))
            base_btc *= (1.0 - (RiskManager.DD_MAX_RED * factor))

        base_btc = max(0.0, base_btc)
        return float(min(base_btc, RiskManager.MAX_POSITION_SIZE))

    @staticmethod
    def check_leverage_limit(open_trades: List[Trade], new_size_btc: float, equity: float, ref_price: float) -> bool:
        """
        Leverage correto = notional / equity.
        notional = sum(|size_btc| * preço_ref)
        """
        if equity <= 0 or ref_price <= 0:
            return False
        open_notional = 0.0
        for t in open_trades:
            if t.is_open:
                # usa remaining_size * preço_ref (aprox)
                open_notional += abs(t.remaining_size) * ref_price
        new_notional = abs(new_size_btc) * ref_price
        lev = (open_notional + new_notional) / equity
        return lev <= RiskManager.MAX_LEVERAGE

class OperationalFilters:
    @staticmethod
    def check_event(time: datetime) -> bool:
        return True

    @staticmethod
    def check_extreme_vol(c: Candle, atr: float) -> bool:
        return (c.range <= 2.5 * atr) if atr > 0 else True

    @staticmethod
    def check_dead_zone(p: float, vwap: float, std: float, regime: Regime) -> bool:
        # no RANGE, evita operar "em cima" do VWAP
        if regime != Regime.RANGE or std <= 0:
            return True
        return not (vwap - 0.5 * std <= p <= vwap + 0.5 * std)

    @staticmethod
    def check_circuit_breaker(curr_time: datetime, last_stop: Optional[datetime], losses: int) -> bool:
        return True if losses < 2 or last_stop is None else (curr_time - last_stop).total_seconds() >= 3600

    @staticmethod
    def check_kill_switch(dd: float) -> bool:
        return dd > -0.02

# ==================== ESTRATÉGIA ====================
class BTCIntradayStrategy:
    """
    Regras:
    - process_bar deve ser chamado para CADA candle 5m FECHADO.
    - candles_1h deve conter OHLCV 1h verdadeiro (agregado).
    """
    FEE_RATE = 0.0006  # 0.06%

    def __init__(self, initial_equity: float = 10000.0):
        self.state = StrategyState(equity=float(initial_equity))
        self.ind_calc = IndicatorCalculator()
        self.regime_detector = RegimeDetector()
        self.setup_detector = SetupDetector()
        self.risk_manager = RiskManager()
        self.filters = OperationalFilters()
        self.atr_history: Deque[float] = deque(maxlen=20)

        logger.info(f"Estratégia inicializada: equity=${self.state.equity:.2f} | fee={self.FEE_RATE*100:.3f}%")

    def update_indicators(self, candles_5m: List[Candle], candles_1h: List[Candle]) -> IndicatorValues:
        ts = candles_5m[-1].timestamp
        anchor = datetime(ts.year, ts.month, ts.day)

        atr = self.ind_calc.calculate_atr(candles_5m, 14)
        self.atr_history.append(atr)
        atr_ema = float(np.mean(self.atr_history)) if self.atr_history else 0.0

        ema50 = self.ind_calc.calculate_ema([c.close for c in candles_1h], 50) if candles_1h else 0.0
        ema200 = self.ind_calc.calculate_ema([c.close for c in candles_1h], 200) if candles_1h else 0.0
        slope = self.ind_calc.calculate_ema_slope(candles_1h, 50, 5) if candles_1h else 0.0

        return IndicatorValues(
            atr_5m=atr,
            adx_5m=self.ind_calc.calculate_adx(candles_5m, 14),
            rvol=self.ind_calc.calculate_rvol(candles_5m[-1], candles_5m, 20),
            atr_ema_20=atr_ema,
            ema_50_1h=ema50,
            ema_200_1h=ema200,
            ema_50_slope_1h=slope,
            vwap_data=self.ind_calc.calculate_vwap(candles_5m, anchor),
        )

    def _check_new_day(self, current_time: datetime) -> None:
        d = current_time.date()
        if self.state.last_processed_date is None:
            self.state.last_processed_date = d
            return
        if d > self.state.last_processed_date:
            logger.info(f"Virada do dia: {d} | reset diário")
            self.state.daily_pnl = 0.0
            self.state.kill_switch_active = False
            self.state.daily_loss_limit_hit = False
            self.state.consecutive_losses = 0
            self.state.last_processed_date = d

    def process_bar(self, candles_5m: List[Candle], candles_1h: List[Candle]) -> None:
        if not candles_5m:
            return
        curr_candle = candles_5m[-1]
        curr_time = curr_candle.timestamp

        self._check_new_day(curr_time)

        ind = self.update_indicators(candles_5m, candles_1h)
        self.state.trend_score = self.regime_detector.calculate_trend_score(candles_5m, ind)
        self.state.current_regime = self.regime_detector.get_regime(self.state.trend_score)

        # saídas primeiro
        self._manage_open_trades(curr_candle, ind, curr_time)

        # filtros
        if not self.filters.check_event(curr_time):
            return
        if not self.filters.check_extreme_vol(curr_candle, ind.atr_5m):
            return
        if not self.filters.check_circuit_breaker(curr_time, self.state.last_stop_time, self.state.consecutive_losses):
            return
        if not self.filters.check_kill_switch(self.state.drawdown_percent):
            if not self.state.kill_switch_active:
                logger.warning(f"Kill switch ON | pnl_dia={self.state.daily_pnl:.2f}")
                self.state.kill_switch_active = True
            return

        if self.state.current_regime == Regime.UNDEFINED:
            return

        # entradas
        if self.state.current_regime == Regime.TREND:
            s_long = self.setup_detector.detect_trend_mode_setup(candles_5m, ind, TradeDirection.LONG)
            if s_long:
                self._create_trade(s_long, ind, curr_time, ref_price=curr_candle.close)
            s_short = self.setup_detector.detect_trend_mode_setup(candles_5m, ind, TradeDirection.SHORT)
            if s_short:
                self._create_trade(s_short, ind, curr_time, ref_price=curr_candle.close)

        elif self.state.current_regime == Regime.RANGE:
            if not self.filters.check_dead_zone(curr_candle.close, ind.vwap_data.vwap, ind.vwap_data.std_dev, Regime.RANGE):
                return
            s_long = self.setup_detector.detect_range_mode_setup(candles_5m, ind, TradeDirection.LONG)
            if s_long:
                self._create_trade(s_long, ind, curr_time, ref_price=curr_candle.close)
            s_short = self.setup_detector.detect_range_mode_setup(candles_5m, ind, TradeDirection.SHORT)
            if s_short:
                self._create_trade(s_short, ind, curr_time, ref_price=curr_candle.close)

    def _create_trade(self, setup: TradeSetup, ind: IndicatorValues, curr_time: datetime, ref_price: float) -> None:
        # garante timestamp correto
        setup.timestamp = curr_time

        size_btc = self.risk_manager.calculate_position_size(setup, self.state.equity, ind.atr_5m, ind.atr_ema_20, self.state.drawdown_percent)
        if size_btc <= 0:
            return
        if not self.risk_manager.check_leverage_limit(self.state.open_trades, size_btc, self.state.equity, ref_price=ref_price):
            return

        setup.size = size_btc
        t = Trade(
            setup=setup,
            status=TradeStatus.OPEN,
            open_price=setup.entry_price,
            open_time=curr_time,
            original_size=size_btc,
            remaining_size=size_btc,
        )
        self.state.open_trades.append(t)
        logger.info(f"OPEN {setup.direction.value} | size={size_btc:.4f} BTC | entry={setup.entry_price:.2f} | sl={setup.stop_loss:.2f} | t1={setup.target_1:.2f}")

    def _apply_fill(self, t: Trade, size_btc: float, exit_price: float) -> float:
        """
        Aplica uma execução (parcial ou final) na posição:
        - calcula pnl líquido do lote
        - debita taxas entrada+saída do lote
        - atualiza equity/daily_pnl e tracking do trade
        """
        size_btc = float(max(0.0, min(size_btc, t.remaining_size)))
        if size_btc <= 0:
            return 0.0

        entry = float(t.setup.entry_price)
        exitp = float(exit_price)

        # pnl bruto
        if t.setup.direction == TradeDirection.LONG:
            pnl_gross = (exitp - entry) * size_btc
        else:
            pnl_gross = (entry - exitp) * size_btc

        # taxas (entrada + saída) do lote
        fee = (entry * size_btc + exitp * size_btc) * self.FEE_RATE

        pnl_net = pnl_gross - fee

        # aplica
        t.realized_pnl += pnl_net
        t.commission += fee
        t.remaining_size -= size_btc

        self.state.daily_pnl += pnl_net
        self.state.equity += pnl_net

        return pnl_net

    def _manage_open_trades(self, candle: Candle, ind: IndicatorValues, curr_time: datetime) -> None:
        ATR_MULT = 2.0
        TIME_EXIT_CANDLES = 12  # 12 * 5m = 60m

        for t in self.state.open_trades[:]:
            if not t.is_open:
                continue

            # candles abertos desde o open_time (timeframe 5m)
            c_open = 0
            if t.open_time is not None:
                c_open = int((curr_time - t.open_time).total_seconds() // 300)

            high, low, close = candle.high, candle.low, candle.close

            # stop atual
            stop_p = t.trailing_stop if (t.partial_close_1 and t.trailing_stop is not None) else t.setup.stop_loss
            hit_sl = (low <= stop_p) if t.setup.direction == TradeDirection.LONG else (high >= stop_p)

            if hit_sl:
                close_at = stop_p  # simplificação: execução no stop
                self._close_trade(t, close_at, "Trailing" if t.partial_close_1 else "Stop Loss", curr_time)

                is_loss = (close_at < t.setup.entry_price) if t.setup.direction == TradeDirection.LONG else (close_at > t.setup.entry_price)
                if is_loss:
                    self.state.consecutive_losses += 1
                    self.state.last_stop_time = curr_time
                else:
                    self.state.consecutive_losses = 0
                continue

            # time exit só antes do parcial
            if (not t.partial_close_1) and (c_open >= TIME_EXIT_CANDLES):
                self._close_trade(t, close, "Time Exit", curr_time)
                continue

            # TP1 (50%)
            if (not t.partial_close_1) and (t.setup.target_1 is not None):
                hit_tp = (high >= t.setup.target_1) if t.setup.direction == TradeDirection.LONG else (low <= t.setup.target_1)
                if hit_tp:
                    qty = t.original_size * 0.5
                    pnl_net = self._apply_fill(t, qty, t.setup.target_1)

                    t.partial_close_1 = True
                    t.partial_close_1_price = t.setup.target_1

                    # breakeven + trailing
                    t.setup.stop_loss = t.setup.entry_price
                    if t.setup.direction == TradeDirection.LONG:
                        t.trailing_stop = max(t.setup.entry_price, close - ind.atr_5m * ATR_MULT)
                    else:
                        t.trailing_stop = min(t.setup.entry_price, close + ind.atr_5m * ATR_MULT)

                    logger.info(f"TP1 hit | pnl_net={pnl_net:.2f} | rem={t.remaining_size:.4f}")

            # trailing update
            if t.partial_close_1 and t.trailing_stop is not None:
                if t.setup.direction == TradeDirection.LONG:
                    t.trailing_stop = max(t.trailing_stop, close - ind.atr_5m * ATR_MULT)
                else:
                    t.trailing_stop = min(t.trailing_stop, close + ind.atr_5m * ATR_MULT)

            # range invalidation
            if t.setup.regime == Regime.RANGE:
                invalid = (t.setup.direction == TradeDirection.LONG and close > ind.vwap_data.vwap) or \
                          (t.setup.direction == TradeDirection.SHORT and close < ind.vwap_data.vwap)
                if invalid:
                    self._close_trade(t, close, "Range Invalid", curr_time)

    def _close_trade(self, t: Trade, price: float, reason: str, time: datetime) -> None:
        # fecha o restante
        if t.remaining_size > 0:
            self._apply_fill(t, t.remaining_size, price)

        t.close_price = float(price)
        t.close_time = time
        t.status = TradeStatus.CLOSED
        # para relatório
        setattr(t, "close_reason", reason)

        t.pnl = t.realized_pnl
        notional = (t.setup.entry_price * t.original_size) if (t.setup.entry_price and t.original_size) else 0.0
        t.pnl_percent = (t.pnl / notional * 100.0) if notional else 0.0

        self.state.closed_trades.append(t)
        if t in self.state.open_trades:
            self.state.open_trades.remove(t)

        logger.info(
            f"CLOSE [{reason}] pnl={t.pnl:.2f} ({t.pnl_percent:.2f}%) | fees={t.commission:.2f} | equity={self.state.equity:.2f}"
        )

    def get_summary(self) -> Dict[str, float]:
        closed = self.state.closed_trades
        total = len(closed)
        wins = sum(1 for t in closed if t.pnl > 0)
        gross_profit = sum(t.pnl for t in closed if t.pnl > 0)
        gross_loss = abs(sum(t.pnl for t in closed if t.pnl < 0))
        return {
            "total_trades": total,
            "win_rate": (wins / total * 100.0) if total else 0.0,
            "total_pnl": sum(t.pnl for t in closed),
            "profit_factor": (gross_profit / gross_loss) if gross_loss else 0.0,
            "current_equity": self.state.equity,
            "daily_pnl": self.state.daily_pnl,
        }
