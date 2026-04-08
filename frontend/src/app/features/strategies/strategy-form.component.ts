import { Component, OnInit, OnChanges, SimpleChanges, inject, Input, signal, computed } from '@angular/core';
import { CommonModule } from '@angular/common';
import { ReactiveFormsModule, FormBuilder, Validators, FormArray } from '@angular/forms';
import { Router, RouterLink } from '@angular/router';
import { Store } from '@ngrx/store';
import { createStrategy, updateStrategy } from '../../store/strategy/strategy.actions';
import {
  selectStrategyLoading,
  selectStrategyError,
} from '../../store/strategy/strategy.selectors';
import {
  Strategy,
  StrategyConfig,
  StrategyType,
  createDefaultStrategyConfig,
  isShelvedStrategyType,
} from '../../shared/models/strategy.model';
import { Actions, ofType } from '@ngrx/effects';
import { createStrategySuccess, updateStrategySuccess } from '../../store/strategy/strategy.actions';
import { takeUntilDestroyed } from '@angular/core/rxjs-interop';

interface TypeDefaults {
  entryRules: { primarySignal: { type: string; period: number; threshold: number }; minEntryScore: number };
  smaCrossover: { fastPeriod: number; slowPeriod: number; positionSizePct: number };
  risk: { riskPerTradePercent: number; maxPositionPercentOfAccount: number; maxOpenPositions: number; sizingMethod: string };
  universe: { maxConcurrentSymbols: number };
  momentum?: {
    lookbackMonths: number;
    skipRecentMonths: number;
    topQuantile: number;
    minUniverseSize: number;
  };
  pairsTrading?: {
    pairsInput: string;
    lookbackBars: number;
    entryZscore: number;
    exitZscore: number;
    stopZscore: number;
    minCorrelation: number;
    minReturnCorrelation: number;
    maxHalfLifeBars: number;
    minZeroCrossings: number;
    maxHoldBars: number;
    positionSizePct: number;
    minHedgeRatio: number;
    maxHedgeRatio: number;
    maxPairPositions: number;
    allowLongSpread: boolean;
    allowShortSpread: boolean;
  };
  mlSignal?: {
    confidenceThreshold: number; targetReturnPct: number;
    takeProfitPct: number; stopLossPct: number; positionSizePct: number;
    allowShort: boolean;
    useKelly: boolean; kellyFraction: number;
    regimeFilter: boolean; regimeSmaFast: number; regimeSmaSlow: number; regimeRangeThreshold: number;
    minEdgePct: number;
    sessionStartTime?: string; sessionEndTime?: string;
    allowedEntryWindows?: string;
    sessionCloseBufferBars?: number; openingRangeBars?: number;
    secondaryInterval?: string; dataGranularity?: string;
    confirmationObiThreshold?: number; confirmationMaxSpreadBps?: number; confirmationTrendPeriod?: number;
  };
}

interface StrategyTypeOption {
  value: StrategyType;
  label: string;
  supported: boolean;
  status: 'active' | 'shelved' | 'coming_soon';
}

type AssetClass = StrategyConfig['universe']['assetClass'];
type PairTemplate = readonly [string, string];

const IMPLEMENTED_STRATEGY_TYPES = new Set<StrategyType>([
  'mean_reversion',
  'sma_crossover',
  'pairs_trading',
  'ml_signal',
  'ml_signal_swing',
  'ml_signal_intraday',
  'momentum',
  'breakout',
  'hybrid',
]);

const DEFAULT_SYMBOLS_BY_ASSET_CLASS: Record<AssetClass, readonly string[]> = {
  equity: ['AAPL', 'MSFT', 'NVDA', 'SPY', 'QQQ'],
  crypto: ['BTC/USD', 'ETH/USD', 'SOL/USD'],
};

const DEFAULT_PAIRS_BY_ASSET_CLASS: Record<AssetClass, readonly PairTemplate[]> = {
  equity: [['AAPL', 'MSFT']],
  crypto: [['BTC/USD', 'ETH/USD']],
};

const DEFAULT_MOMENTUM_SYMBOLS: readonly string[] = [
  'SPY',
  'QQQ',
  'IWM',
  'DIA',
  'XLK',
  'XLF',
  'XLE',
  'XLV',
  'SMH',
  'TLT',
  'GLD',
  'XLU',
];

const ML_SIGNAL_DEFAULTS = {
  confidenceThreshold: 0.45, targetReturnPct: 1.5,
  takeProfitPct: 2.0, stopLossPct: 1.0, positionSizePct: 5.0,
  allowShort: false,
  useKelly: false, kellyFraction: 0.25,
  regimeFilter: false, regimeSmaFast: 20, regimeSmaSlow: 50, regimeRangeThreshold: 0.01,
  minEdgePct: 0.0,
};

const INTRADAY_DEFAULTS = {
  confidenceThreshold: 0.45, targetReturnPct: 1.2,
  takeProfitPct: 1.0, stopLossPct: 0.5, positionSizePct: 5.0,
  allowShort: false,
  useKelly: false, kellyFraction: 0.25,
  regimeFilter: false, regimeSmaFast: 20, regimeSmaSlow: 50, regimeRangeThreshold: 0.01,
  minEdgePct: 0.0,
  sessionStartTime: '09:30', sessionEndTime: '16:00',
  allowedEntryWindows: '09:45-15:45',
  sessionCloseBufferBars: 2, openingRangeBars: 3,
  secondaryInterval: '5m', dataGranularity: '30m',
  confirmationObiThreshold: 0.0, confirmationMaxSpreadBps: 0.0, confirmationTrendPeriod: 10,
};

const PAIRS_TRADING_DEFAULTS = {
  pairsInput: 'AAPL, MSFT',
  lookbackBars: 60,
  entryZscore: 2.0,
  exitZscore: 0.5,
  stopZscore: 4.0,
  minCorrelation: 0.75,
  minReturnCorrelation: 0.25,
  maxHalfLifeBars: 12,
  minZeroCrossings: 3,
  maxHoldBars: 20,
  positionSizePct: 8.0,
  minHedgeRatio: 0.25,
  maxHedgeRatio: 4.0,
  maxPairPositions: 1,
  allowLongSpread: true,
  allowShortSpread: true,
};

const MOMENTUM_DEFAULTS = {
  lookbackMonths: 6,
  skipRecentMonths: 1,
  topQuantile: 0.35,
  minUniverseSize: 6,
};

const STRATEGY_TYPE_DEFAULTS: Record<StrategyType, TypeDefaults> = {
  ml_signal: {
    entryRules: { primarySignal: { type: 'ml_signal', period: 14, threshold: 0.45 }, minEntryScore: 0.45 },
    smaCrossover: { fastPeriod: 10, slowPeriod: 30, positionSizePct: 5 },
    risk: { riskPerTradePercent: 1.0, maxPositionPercentOfAccount: 10, maxOpenPositions: 3, sizingMethod: 'fixed_fractional' },
    universe: { maxConcurrentSymbols: 3 },
    mlSignal: ML_SIGNAL_DEFAULTS,
  },
  ml_signal_swing: {
    entryRules: { primarySignal: { type: 'ml_signal', period: 14, threshold: 0.45 }, minEntryScore: 0.45 },
    smaCrossover: { fastPeriod: 10, slowPeriod: 30, positionSizePct: 5 },
    risk: { riskPerTradePercent: 1.0, maxPositionPercentOfAccount: 10, maxOpenPositions: 3, sizingMethod: 'fixed_fractional' },
    universe: { maxConcurrentSymbols: 3 },
    mlSignal: ML_SIGNAL_DEFAULTS,
  },
  ml_signal_intraday: {
    entryRules: { primarySignal: { type: 'ml_signal', period: 14, threshold: 0.45 }, minEntryScore: 0.45 },
    smaCrossover: { fastPeriod: 10, slowPeriod: 30, positionSizePct: 5 },
    risk: { riskPerTradePercent: 0.5, maxPositionPercentOfAccount: 8, maxOpenPositions: 3, sizingMethod: 'fixed_fractional' },
    universe: { maxConcurrentSymbols: 2 },
    mlSignal: INTRADAY_DEFAULTS,
  },
  mean_reversion: {
    entryRules: { primarySignal: { type: 'rsi_oversold', period: 14, threshold: 30 }, minEntryScore: 0.65 },
    smaCrossover: { fastPeriod: 10, slowPeriod: 30, positionSizePct: 5 },
    risk: { riskPerTradePercent: 0.75, maxPositionPercentOfAccount: 10, maxOpenPositions: 3, sizingMethod: 'volatility_adjusted' },
    universe: { maxConcurrentSymbols: 3 },
  },
  pairs_trading: {
    entryRules: { primarySignal: { type: 'pairs_spread', period: 60, threshold: 2.0 }, minEntryScore: 0.0 },
    smaCrossover: { fastPeriod: 10, slowPeriod: 30, positionSizePct: 5 },
    risk: { riskPerTradePercent: 0.5, maxPositionPercentOfAccount: 10, maxOpenPositions: 2, sizingMethod: 'equal_weight' },
    universe: { maxConcurrentSymbols: 2 },
    pairsTrading: PAIRS_TRADING_DEFAULTS,
  },
  sma_crossover: {
    entryRules: { primarySignal: { type: 'momentum', period: 10, threshold: 0 }, minEntryScore: 0.5 },
    smaCrossover: { fastPeriod: 10, slowPeriod: 30, positionSizePct: 5 },
    risk: { riskPerTradePercent: 1.0, maxPositionPercentOfAccount: 15, maxOpenPositions: 5, sizingMethod: 'fixed_fractional' },
    universe: { maxConcurrentSymbols: 5 },
  },
  momentum: {
    entryRules: { primarySignal: { type: 'momentum', period: 20, threshold: 0.5 }, minEntryScore: 0.60 },
    smaCrossover: { fastPeriod: 10, slowPeriod: 30, positionSizePct: 5 },
    risk: { riskPerTradePercent: 1.0, maxPositionPercentOfAccount: 12, maxOpenPositions: 4, sizingMethod: 'equal_weight' },
    universe: { maxConcurrentSymbols: 4 },
    momentum: MOMENTUM_DEFAULTS,
  },
  breakout: {
    entryRules: { primarySignal: { type: 'bb_squeeze', period: 20, threshold: 2.0 }, minEntryScore: 0.70 },
    smaCrossover: { fastPeriod: 10, slowPeriod: 30, positionSizePct: 5 },
    risk: { riskPerTradePercent: 0.5, maxPositionPercentOfAccount: 8, maxOpenPositions: 4, sizingMethod: 'volatility_adjusted' },
    universe: { maxConcurrentSymbols: 4 },
  },
  order_book_imbalance: {
    entryRules: { primarySignal: { type: 'vwap_deviation', period: 5, threshold: 0.1 }, minEntryScore: 0.70 },
    smaCrossover: { fastPeriod: 10, slowPeriod: 30, positionSizePct: 5 },
    risk: { riskPerTradePercent: 0.25, maxPositionPercentOfAccount: 5, maxOpenPositions: 10, sizingMethod: 'fixed_fractional' },
    universe: { maxConcurrentSymbols: 10 },
  },
  sentiment: {
    entryRules: { primarySignal: { type: 'momentum', period: 10, threshold: 0.5 }, minEntryScore: 0.60 },
    smaCrossover: { fastPeriod: 10, slowPeriod: 30, positionSizePct: 5 },
    risk: { riskPerTradePercent: 0.5, maxPositionPercentOfAccount: 8, maxOpenPositions: 5, sizingMethod: 'equal_weight' },
    universe: { maxConcurrentSymbols: 5 },
  },
  market_making: {
    entryRules: { primarySignal: { type: 'vwap_deviation', period: 3, threshold: 0.05 }, minEntryScore: 0.50 },
    smaCrossover: { fastPeriod: 10, slowPeriod: 30, positionSizePct: 5 },
    risk: { riskPerTradePercent: 0.1, maxPositionPercentOfAccount: 3, maxOpenPositions: 20, sizingMethod: 'equal_weight' },
    universe: { maxConcurrentSymbols: 15 },
  },
  hybrid: {
    entryRules: { primarySignal: { type: 'macd_cross', period: 12, threshold: 0 }, minEntryScore: 0.65 },
    smaCrossover: { fastPeriod: 10, slowPeriod: 30, positionSizePct: 5 },
    risk: { riskPerTradePercent: 0.75, maxPositionPercentOfAccount: 10, maxOpenPositions: 4, sizingMethod: 'volatility_adjusted' },
    universe: { maxConcurrentSymbols: 4 },
    mlSignal: ML_SIGNAL_DEFAULTS,
  },
};

const STRATEGY_TYPES: StrategyTypeOption[] = [
  { value: 'mean_reversion', label: 'Mean Reversion', supported: true, status: 'active' },
  { value: 'sma_crossover', label: 'SMA Crossover', supported: true, status: 'active' },
  { value: 'pairs_trading', label: 'Pairs Trading', supported: true, status: 'active' },
  { value: 'ml_signal', label: 'ML Signal (Gradient Boosting)', supported: false, status: 'shelved' },
  { value: 'ml_signal_swing', label: 'ML Signal — Swing (daily / multi-day)', supported: false, status: 'shelved' },
  { value: 'ml_signal_intraday', label: 'ML Signal — Intraday (15M / 30M / 1H)', supported: false, status: 'shelved' },
  { value: 'momentum', label: 'Momentum', supported: true, status: 'active' },
  { value: 'breakout', label: 'Breakout', supported: true, status: 'active' },
  { value: 'order_book_imbalance', label: 'Order Book Imbalance', supported: false, status: 'coming_soon' },
  { value: 'sentiment', label: 'Sentiment', supported: false, status: 'coming_soon' },
  { value: 'market_making', label: 'Market Making', supported: false, status: 'coming_soon' },
  { value: 'hybrid', label: 'Hybrid', supported: true, status: 'active' },
];

@Component({
  selector: 'app-strategy-form',
  standalone: true,
  imports: [CommonModule, ReactiveFormsModule, RouterLink],
  template: `
    <div class="page" [class.embedded]="isEdit">
      @if (!isEdit) {
        <div class="page-header">
          <a routerLink="/strategies" class="back-link">← Strategies</a>
          <h2 class="page-title">New Strategy</h2>
        </div>
      }

      @if (error$ | async; as error) {
        <div class="alert alert-error">{{ error }}</div>
      }

      @if (selectedTypeShelved()) {
        <div class="alert alert-warning">
          ML Signal is shelved for now. Existing strategies are preserved for reference, but we are not creating new ML Signal builds until the research path is rebuilt.
        </div>
      }

      <form [formGroup]="form" (ngSubmit)="submit()" class="strategy-form">

        <!-- Basic info -->
        <section class="form-section">
          <h3 class="section-title">Basic Info</h3>
          <div class="form-row two-col">
            <div class="form-field">
              <label>Strategy Name</label>
              <input type="text" formControlName="name" placeholder="e.g. RSI Mean Reversion" />
              @if (form.get('name')?.invalid && form.get('name')?.touched) {
                <span class="field-error">Name required</span>
              }
            </div>
            <div class="form-field">
              <label>Type</label>
              <select formControlName="type">
                @for (t of strategyTypes; track t.value) {
                  <option [value]="t.value" [disabled]="!t.supported">
                    {{ t.label }}{{ typeStatusSuffix(t) }}
                  </option>
                }
              </select>
              @if (selectedTypeShelved()) {
                <span class="field-error">This strategy family is intentionally shelved while the ML research path is being rebuilt.</span>
              } @else if (!selectedTypeSupported()) {
                <span class="field-error">This strategy type is not implemented in the backend yet.</span>
              }
            </div>
          </div>
          <div class="form-field">
            <label>Description <span class="optional">(optional)</span></label>
            <textarea formControlName="description" rows="2" placeholder="Brief description…"></textarea>
          </div>
        </section>

        <!-- Universe -->
        <section class="form-section" formGroupName="universe">
          <h3 class="section-title">Universe</h3>
          <div class="form-row two-col">
            <div class="form-field">
              <label>Asset Class</label>
              <select formControlName="assetClass">
                <option value="equity">Equity</option>
                <option value="crypto">Crypto</option>
              </select>
            </div>
            <div class="form-field">
              <label>Max Concurrent Symbols</label>
              <input type="number" formControlName="maxConcurrentSymbols" min="1" max="20" />
            </div>
          </div>
          <div class="form-field">
            <label>Symbols <span class="hint">(comma-separated, e.g. AAPL, MSFT)</span></label>
            <input type="text" formControlName="symbolsInput" [placeholder]="symbolsPlaceholder()" />
            @if (selectedType() === 'pairs_trading') {
              <span class="hint">For pairs strategies, the saved universe is derived from the pair definitions below.</span>
            }
          </div>
        </section>

        @if (selectedType() === 'pairs_trading') {
          <section class="form-section" formGroupName="pairsTrading">
            <h3 class="section-title">Pairs Trading Parameters</h3>
            <div class="form-field">
              <label>Pair Definitions <span class="hint">(one pair per line: LEFT, RIGHT)</span></label>
              <textarea
                formControlName="pairsInput"
                rows="4"
                placeholder="AAPL, MSFT&#10;BTC/USD, ETH/USD"
              ></textarea>
            </div>
            <div class="form-row three-col">
              <div class="form-field">
                <label>Lookback Bars <span class="hint">(OLS + spread window)</span></label>
                <input type="number" formControlName="lookbackBars" min="20" max="500" />
              </div>
              <div class="form-field">
                <label>Entry Z-Score <span class="hint">(spread stretch)</span></label>
                <input type="number" formControlName="entryZscore" min="0.5" max="6" step="0.1" />
              </div>
              <div class="form-field">
                <label>Exit Z-Score <span class="hint">(mean reversion)</span></label>
                <input type="number" formControlName="exitZscore" min="0" max="3" step="0.1" />
              </div>
            </div>
            <div class="form-row three-col">
              <div class="form-field">
                <label>Stop Z-Score <span class="hint">(relationship break)</span></label>
                <input type="number" formControlName="stopZscore" min="1" max="8" step="0.1" />
              </div>
              <div class="form-field">
                <label>Min Correlation <span class="hint">(relationship sanity check)</span></label>
                <input type="number" formControlName="minCorrelation" min="0" max="0.99" step="0.01" />
              </div>
              <div class="form-field">
                <label>Min Return Correlation <span class="hint">(co-movement sanity check)</span></label>
                <input type="number" formControlName="minReturnCorrelation" min="0" max="0.99" step="0.01" />
              </div>
            </div>
            <div class="form-row three-col">
              <div class="form-field">
                <label>Max Half-Life Bars <span class="hint">(mean reversion speed)</span></label>
                <input type="number" formControlName="maxHalfLifeBars" min="1" max="250" />
              </div>
              <div class="form-field">
                <label>Min Zero Crossings <span class="hint">(spread regime stability)</span></label>
                <input type="number" formControlName="minZeroCrossings" min="0" max="50" />
              </div>
              <div class="form-field">
                <label>Max Hold Bars <span class="hint">(pair time stop)</span></label>
                <input type="number" formControlName="maxHoldBars" min="1" max="250" />
              </div>
            </div>
            <div class="form-row three-col">
              <div class="form-field">
                <label>Gross Position Size % <span class="hint">(% of equity per pair)</span></label>
                <input type="number" formControlName="positionSizePct" min="1" max="50" step="0.5" />
              </div>
              <div class="form-field">
                <label>Min Hedge Ratio</label>
                <input type="number" formControlName="minHedgeRatio" min="0.05" max="5" step="0.05" />
              </div>
              <div class="form-field">
                <label>Max Hedge Ratio</label>
                <input type="number" formControlName="maxHedgeRatio" min="0.1" max="10" step="0.1" />
              </div>
            </div>
            <div class="form-row two-col">
              <div class="form-field">
                <label>Max Pair Positions <span class="hint">(simultaneous spreads)</span></label>
                <input type="number" formControlName="maxPairPositions" min="1" max="10" />
              </div>
            </div>
            <div class="form-row two-col" style="margin-top:0.75rem">
              <div class="form-field">
                <label style="display:flex;align-items:center;gap:0.5rem">
                  <input type="checkbox" formControlName="allowLongSpread" style="width:auto" />
                  Allow Long Spread Entries
                </label>
              </div>
              <div class="form-field">
                <label style="display:flex;align-items:center;gap:0.5rem">
                  <input type="checkbox" formControlName="allowShortSpread" style="width:auto" />
                  Allow Short Spread Entries
                </label>
              </div>
            </div>
            <p class="hint" style="margin-top:0.75rem">
              A pair uses two legs, so the form will automatically keep max open positions and concurrent symbols at or above 2 × max pair positions when saving.
            </p>
          </section>
        }

        <!-- SMA Crossover Parameters (shown only for sma_crossover type) -->
        @if (selectedType() === 'sma_crossover') {
          <section class="form-section" formGroupName="smaCrossover">
            <h3 class="section-title">SMA Crossover Parameters</h3>
            <div class="form-row three-col">
              <div class="form-field">
                <label>Fast Period <span class="hint">(bars)</span></label>
                <input type="number" formControlName="fastPeriod" min="2" max="200" />
              </div>
              <div class="form-field">
                <label>Slow Period <span class="hint">(bars)</span></label>
                <input type="number" formControlName="slowPeriod" min="2" max="500" />
              </div>
              <div class="form-field">
                <label>Position Size <span class="hint">(% of capital)</span></label>
                <input type="number" formControlName="positionSizePct" min="0.5" max="100" step="0.5" />
              </div>
            </div>
          </section>
        }

        <!-- Breakout Parameters -->
        @if (selectedType() === 'breakout') {
          <section class="form-section" formGroupName="breakout">
            <h3 class="section-title">Breakout Parameters</h3>
            <div class="form-row three-col">
              <div class="form-field">
                <label>Breakout Period <span class="hint">(channel bars)</span></label>
                <input type="number" formControlName="breakoutPeriod" min="5" max="200" />
              </div>
              <div class="form-field">
                <label>ATR Period <span class="hint">(bars)</span></label>
                <input type="number" formControlName="atrPeriod" min="5" max="50" />
              </div>
              <div class="form-field">
                <label>Position Size % <span class="hint">(% of equity)</span></label>
                <input type="number" formControlName="positionSizePct" min="1" max="50" step="0.5" />
              </div>
            </div>
            <div class="form-row three-col">
              <div class="form-field">
                <label>ATR Stop Multiplier <span class="hint">(SL distance)</span></label>
                <input type="number" formControlName="atrStopMult" min="0.25" max="5" step="0.25" />
              </div>
              <div class="form-field">
                <label>ATR TP Multiplier <span class="hint">(TP distance)</span></label>
                <input type="number" formControlName="atrTpMult" min="0.5" max="10" step="0.25" />
              </div>
              <div class="form-field">
                <label>Max Hold Bars <span class="hint">(time exit)</span></label>
                <input type="number" formControlName="maxHoldBars" min="1" max="500" />
              </div>
            </div>
            <div class="form-row two-col">
              <div class="form-field">
                <label>Min ATR % <span class="hint">(0 = no filter)</span></label>
                <input type="number" formControlName="minAtrPct" min="0" max="5" step="0.1" />
              </div>
            </div>
            <div class="form-row two-col" style="margin-top:0.75rem">
              <div class="form-field">
                <label style="display:flex;align-items:center;gap:0.5rem">
                  <input type="checkbox" formControlName="allowShort" style="width:auto" />
                  Allow Short Selling
                </label>
              </div>
              <div class="form-field">
                <label style="display:flex;align-items:center;gap:0.5rem">
                  <input type="checkbox" formControlName="requireCloseAbove" style="width:auto" />
                  Require Close Above Channel (vs. intrabar touch)
                </label>
              </div>
            </div>
          </section>
        }

        @if (selectedType() === 'momentum') {
          <section class="form-section" formGroupName="momentum">
            <h3 class="section-title">Momentum Research Setup</h3>
            <div class="strategy-note">
              <div class="strategy-note__title">How this strategy trades</div>
              <p class="strategy-note__copy">
                This is a cross-sectional monthly momentum book. It ranks the configured universe on trailing
                monthly returns, skips the most recent month by default, then rotates into the top-ranked names
                at rebalance. Profit capture comes from holding leaders through the rebalance cycle, not from a
                fixed take-profit trigger.
              </p>
            </div>

            <div class="form-row two-col">
              <div class="form-field">
                <label>Lookback Months <span class="hint">(ranking window)</span></label>
                <input type="number" formControlName="lookbackMonths" min="1" max="24" />
              </div>
              <div class="form-field">
                <label>Skip Recent Months <span class="hint">(reversal buffer)</span></label>
                <input type="number" formControlName="skipRecentMonths" min="0" max="6" />
              </div>
            </div>

            <div class="form-row two-col">
              <div class="form-field">
                <label>Top Quantile <span class="hint">(0-1 of ranked universe)</span></label>
                <input type="number" formControlName="topQuantile" min="0.05" max="1" step="0.01" />
              </div>
              <div class="form-field">
                <label>Minimum Ranked Symbols <span class="hint">(skip rebalance below this)</span></label>
                <input type="number" formControlName="minUniverseSize" min="2" max="50" />
              </div>
            </div>

            <div class="strategy-note strategy-note--subtle">
              <div class="strategy-note__meta">
                <span class="strategy-chip">{{ configuredMomentumSymbolCount() }} configured symbols</span>
                <span class="strategy-chip">Approx. {{ approximateMomentumSelectionCount() }} holdings per rebalance</span>
              </div>
              <p class="strategy-note__copy">
                Portfolio sizing still comes from the Risk section below. For this strategy, the active exit is the
                monthly rebalance and rotation logic rather than a per-position take-profit or time-exit rule.
              </p>
              @if (configuredMomentumSymbolCount() < momentumMinUniverseSize()) {
                <p class="strategy-note__warning">
                  The configured symbol list is smaller than the minimum ranked universe, so rebalances can be skipped
                  until you add more symbols or lower the threshold.
                </p>
              }
            </div>
          </section>
        }

        <!-- ML Signal Parameters -->
        @if (isMLSignalType()) {
          <section class="form-section" formGroupName="mlSignal">
            <h3 class="section-title">ML Signal Parameters</h3>

            <div class="form-row three-col">
              <div class="form-field">
                <label>Confidence Threshold <span class="hint">(min P(up))</span></label>
                <input type="number" formControlName="confidenceThreshold" min="0.33" max="0.99" step="0.01" />
              </div>
              <div class="form-field">
                <label>Target Return % <span class="hint">(label threshold)</span></label>
                <input type="number" formControlName="targetReturnPct" min="0.25" max="10" step="0.25" />
              </div>
              <div class="form-field">
                <label>Position Size % <span class="hint">(% of capital)</span></label>
                <input type="number" formControlName="positionSizePct" min="1" max="50" step="0.5" />
              </div>
            </div>

            <div class="form-row three-col">
              <div class="form-field">
                <label>Take Profit % <span class="hint">(exit target)</span></label>
                <input type="number" formControlName="takeProfitPct" min="0.25" max="20" step="0.25" />
              </div>
              <div class="form-field">
                <label>Stop Loss % <span class="hint">(max loss)</span></label>
                <input type="number" formControlName="stopLossPct" min="0.1" max="10" step="0.1" />
              </div>
              <div class="form-field">
                <label>Min Edge % <span class="hint">(commission filter)</span></label>
                <input type="number" formControlName="minEdgePct" min="0" max="5" step="0.05" />
              </div>
            </div>

            <div class="form-row two-col" style="margin-top:0.75rem">
              <div class="form-field">
                <label style="display:flex;align-items:center;gap:0.5rem">
                  <input type="checkbox" formControlName="allowShort" style="width:auto" />
                  Allow Short Selling
                </label>
              </div>
              <div class="form-field">
                <label style="display:flex;align-items:center;gap:0.5rem">
                  <input type="checkbox" formControlName="useKelly" style="width:auto" />
                  Fractional Kelly Sizing
                </label>
              </div>
            </div>
            @if (form.get('mlSignal.useKelly')?.value) {
              <div class="form-row" style="max-width:200px">
                <div class="form-field">
                  <label>Kelly Fraction <span class="hint">(0–1)</span></label>
                  <input type="number" formControlName="kellyFraction" min="0.05" max="1" step="0.05" />
                </div>
              </div>
            }

            <div style="margin-top:1rem;padding-top:0.75rem;border-top:1px solid #21262d">
              <div class="form-field" style="margin-bottom:0.75rem">
                <label style="display:flex;align-items:center;gap:0.5rem">
                  <input type="checkbox" formControlName="regimeFilter" style="width:auto" />
                  Market Regime Filter <span class="hint">(suppress longs in bear, shorts in bull)</span>
                </label>
              </div>
              @if (form.get('mlSignal.regimeFilter')?.value) {
                <div class="form-row three-col">
                  <div class="form-field">
                    <label>Fast SMA Period</label>
                    <input type="number" formControlName="regimeSmaFast" min="5" max="100" />
                  </div>
                  <div class="form-field">
                    <label>Slow SMA Period</label>
                    <input type="number" formControlName="regimeSmaSlow" min="20" max="500" />
                  </div>
                  <div class="form-field">
                    <label>Range Threshold <span class="hint">(SMA gap %)</span></label>
                    <input type="number" formControlName="regimeRangeThreshold" min="0.001" max="0.1" step="0.001" />
                  </div>
                </div>
              }
            </div>

            @if (selectedType() === 'ml_signal_intraday') {
              <div style="margin-top:1rem;padding-top:0.75rem;border-top:1px solid #21262d">
                <p style="color:#8b949e;font-size:0.8125rem;margin-bottom:0.75rem">
                  Intraday Session — session inputs use ET by default, entries are blocked in the first and last 15 minutes unless you override the allowed entry windows, and open positions are force-closed before market close.
                </p>
                <div class="form-row three-col">
                  <div class="form-field">
                    <label>Session Start <span class="hint">(ET HH:MM)</span></label>
                    <input type="text" formControlName="sessionStartTime" placeholder="09:30" />
                  </div>
                  <div class="form-field">
                    <label>Session End <span class="hint">(ET HH:MM)</span></label>
                    <input type="text" formControlName="sessionEndTime" placeholder="16:00" />
                  </div>
                  <div class="form-field">
                    <label>Bar Granularity</label>
                    <select formControlName="dataGranularity">
                      <option value="5m">5 min</option>
                      <option value="15m">15 min</option>
                      <option value="30m">30 min</option>
                      <option value="1h">1 hour</option>
                    </select>
                  </div>
                </div>
                <div class="form-row three-col" style="margin-top:0.75rem">
                  <div class="form-field">
                    <label>Allowed Entry Windows <span class="hint">(ET, comma-separated)</span></label>
                    <input type="text" formControlName="allowedEntryWindows" placeholder="09:45-15:45" />
                  </div>
                  <div class="form-field">
                    <label>Close Buffer Bars <span class="hint">(force-flat N bars before end)</span></label>
                    <input type="number" formControlName="sessionCloseBufferBars" min="1" max="10" />
                  </div>
                  <div class="form-field">
                    <label>Opening Range Bars <span class="hint">(first N bars = ORB)</span></label>
                    <input type="number" formControlName="openingRangeBars" min="1" max="10" />
                  </div>
                  <div class="form-field">
                    <label>Secondary Interval <span class="hint">(confirmation timeframe)</span></label>
                    <select formControlName="secondaryInterval">
                      <option value="1m">1 min</option>
                      <option value="5m">5 min</option>
                      <option value="15m">15 min</option>
                    </select>
                  </div>
                </div>
                <div class="form-row three-col" style="margin-top:0.75rem">
                  <div class="form-field">
                    <label>OBI Threshold <span class="hint">(0 = disabled)</span></label>
                    <input type="number" formControlName="confirmationObiThreshold" min="0" max="1" step="0.05" />
                  </div>
                  <div class="form-field">
                    <label>Max Spread bps <span class="hint">(0 = disabled)</span></label>
                    <input type="number" formControlName="confirmationMaxSpreadBps" min="0" max="50" step="0.5" />
                  </div>
                  <div class="form-field">
                    <label>Trend Period <span class="hint">(secondary SMA bars)</span></label>
                    <input type="number" formControlName="confirmationTrendPeriod" min="2" max="50" />
                  </div>
                </div>
              </div>
            }
          </section>
        }

        <!-- Entry Rules (hidden for strategy families that use dedicated logic) -->
        @if (selectedType() !== 'sma_crossover' && selectedType() !== 'pairs_trading' && selectedType() !== 'momentum' && !isMLSignalType()) {
          <section class="form-section" formGroupName="entryRules">
            <h3 class="section-title">Entry Rules</h3>
            <div formGroupName="primarySignal" class="form-row three-col">
              <div class="form-field">
                <label>Signal Type</label>
                <select formControlName="type">
                  <option value="rsi_oversold">RSI Oversold</option>
                  <option value="rsi_overbought">RSI Overbought</option>
                  <option value="macd_cross">MACD Crossover</option>
                  <option value="bb_squeeze">Bollinger Band Squeeze</option>
                  <option value="vwap_deviation">VWAP Deviation</option>
                  <option value="momentum">Momentum</option>
                </select>
              </div>
              <div class="form-field">
                <label>Period</label>
                <input type="number" formControlName="period" min="2" max="200" />
              </div>
              <div class="form-field">
                <label>Threshold</label>
                <input type="number" formControlName="threshold" step="0.5" />
              </div>
            </div>
            <div class="form-field">
              <label>Min Entry Score <span class="hint">(0–1)</span></label>
              <input type="number" formControlName="minEntryScore" min="0" max="1" step="0.05" />
            </div>
          </section>
        }

        <!-- Risk -->
        <section class="form-section" formGroupName="risk">
          <h3 class="section-title">Risk</h3>
          @if (selectedType() === 'momentum') {
            <div class="strategy-note strategy-note--subtle" style="margin-bottom:1rem">
              <div class="strategy-note__title">Portfolio controls</div>
              <p class="strategy-note__copy">
                These settings control how much capital the momentum book can deploy and how many leaders it can hold at once.
                They do not add a separate take-profit workflow.
              </p>
            </div>
          }
          <div class="form-row three-col">
            <div class="form-field">
              <label>Risk Per Trade %</label>
              <input type="number" formControlName="riskPerTradePercent" min="0.1" max="5" step="0.05" />
            </div>
            <div class="form-field">
              <label>Max Position % of Account</label>
              <input type="number" formControlName="maxPositionPercentOfAccount" min="1" max="100" step="1" />
            </div>
            <div class="form-field">
              <label>Max Open Positions</label>
              <input type="number" formControlName="maxOpenPositions" min="1" max="40" />
            </div>
          </div>
          <div class="form-field">
            <label>Sizing Method</label>
            <select formControlName="sizingMethod">
              <option value="volatility_adjusted">Volatility Adjusted</option>
              <option value="fixed_fractional">Fixed Fractional</option>
              <option value="kelly">Kelly Criterion</option>
              <option value="equal_weight">Equal Weight</option>
            </select>
          </div>
        </section>

        <!-- Change summary (edit mode only) -->
        @if (isEdit) {
          <div class="form-field">
            <label>Change Summary <span class="optional">(optional)</span></label>
            <input type="text" formControlName="changeSummary" placeholder="What changed in this version?" />
          </div>
        }

        <div class="form-actions">
          <a routerLink="/strategies" class="btn btn-ghost">Cancel</a>
          <button type="submit" class="btn btn-primary" [disabled]="form.invalid || (loading$ | async)">
            @if (loading$ | async) {
              <span class="spinner"></span>
            }
            {{ isEdit ? 'Save Version' : 'Create Strategy' }}
          </button>
        </div>
      </form>
    </div>
  `,
  styles: [`
    .page { max-width: 880px; }
    .page.embedded { max-width: 100%; }
    .page-header { margin-bottom: 1.5rem; }
    .back-link { color: var(--accent-300); font-size: 0.875rem; display: block; margin-bottom: 0.5rem; }
    .page-title { font-size: 1.375rem; font-weight: 650; color: var(--text-strong); }
    .strategy-form { display: flex; flex-direction: column; gap: 1.5rem; }
    .form-section {
      background: linear-gradient(180deg, color-mix(in srgb, var(--surface-2) 92%, transparent), color-mix(in srgb, var(--surface-3) 88%, transparent));
      border: 1px solid var(--border-subtle);
      border-radius: var(--radius-xl);
      box-shadow: var(--shadow-soft);
      padding: 1.25rem;
    }
    .section-title {
      color: var(--text-strong);
      font-size: 0.9375rem;
      font-weight: 650;
      margin-bottom: 1rem;
      padding-bottom: 0.5rem;
      border-bottom: 1px solid var(--border-subtle);
    }
    .form-row { display: grid; gap: 1rem; }
    .two-col { grid-template-columns: 1fr 1fr; }
    .three-col { grid-template-columns: 1fr 1fr 1fr; }
    .form-field { display: flex; flex-direction: column; gap: 0.375rem; }
    label { color: var(--text-main); font-size: 0.875rem; font-weight: 500; }
    .hint, .optional { color: var(--text-soft); font-size: 0.8125rem; font-weight: 400; }
    input, select, textarea {
      background: color-mix(in srgb, var(--surface-4) 78%, transparent);
      border: 1px solid var(--border-subtle);
      border-radius: 1rem;
      color: var(--text-strong);
      font-size: 0.9375rem;
      padding: 0.75rem 0.9rem;
      width: 100%;
      &:focus { outline: none; border-color: color-mix(in srgb, var(--accent-400) 42%, transparent); }
    }
    textarea { resize: vertical; }
    .field-error { color: var(--negative-300); font-size: 0.75rem; }
    .form-actions {
      display: flex;
      gap: 0.75rem;
      justify-content: flex-end;
      padding-top: 0.5rem;
    }
    .btn {
      border-radius: 999px; cursor: pointer;
      font-size: 0.9375rem; font-weight: 600; padding: 0.7rem 1.15rem;
      text-decoration: none; transition: opacity 0.15s;
      &:disabled { opacity: 0.5; cursor: not-allowed; }
    }
    .btn-primary { background: linear-gradient(135deg, var(--accent-500), var(--accent-400)); border: 1px solid color-mix(in srgb, var(--accent-300) 32%, transparent); color: var(--accent-contrast); }
    .btn-ghost {
      background: color-mix(in srgb, var(--surface-4) 78%, transparent); border: 1px solid var(--border-subtle); color: var(--text-main);
      &:hover { border-color: color-mix(in srgb, var(--accent-400) 32%, var(--border-subtle)); }
    }
    .alert-error {
      background: rgba(217, 78, 99, 0.12); border: 1px solid rgba(255, 127, 143, 0.24);
      border-radius: var(--radius-md); color: var(--negative-300); font-size: 0.875rem;
      margin-bottom: 1rem; padding: 0.75rem 1rem;
    }
    .alert-warning {
      background: rgba(210, 153, 34, 0.12); border: 1px solid rgba(210, 153, 34, 0.28);
      border-radius: var(--radius-md); color: #f3d49d; font-size: 0.875rem;
      margin-bottom: 1rem; padding: 0.75rem 1rem;
    }
    .strategy-note {
      background: color-mix(in srgb, var(--surface-4) 68%, transparent);
      border: 1px solid color-mix(in srgb, var(--accent-400) 18%, var(--border-subtle));
      border-radius: 1rem;
      margin-bottom: 1rem;
      padding: 0.9rem 1rem;
    }
    .strategy-note--subtle {
      background: color-mix(in srgb, var(--surface-4) 52%, transparent);
      border-color: var(--border-subtle);
      margin-bottom: 0;
    }
    .strategy-note__title {
      color: var(--text-strong);
      font-size: 0.875rem;
      font-weight: 650;
      margin-bottom: 0.35rem;
    }
    .strategy-note__copy,
    .strategy-note__warning {
      color: var(--text-soft);
      font-size: 0.82rem;
      line-height: 1.5;
      margin: 0;
    }
    .strategy-note__warning {
      color: #f3d49d;
      margin-top: 0.6rem;
    }
    .strategy-note__meta {
      display: flex;
      flex-wrap: wrap;
      gap: 0.5rem;
      margin-bottom: 0.6rem;
    }
    .strategy-chip {
      align-items: center;
      background: color-mix(in srgb, var(--surface-3) 74%, transparent);
      border: 1px solid var(--border-subtle);
      border-radius: 999px;
      color: var(--text-main);
      display: inline-flex;
      font-size: 0.75rem;
      font-weight: 650;
      padding: 0.3rem 0.65rem;
    }
    .spinner {
      display: inline-block; width: 0.875rem; height: 0.875rem;
      border: 2px solid rgba(255,255,255,0.3); border-top-color: #fff;
      border-radius: 50%; animation: spin 0.6s linear infinite;
      vertical-align: middle; margin-right: 0.375rem;
    }
    @media (max-width: 780px) {
      .two-col,
      .three-col { grid-template-columns: 1fr; }
    }
    @keyframes spin { to { transform: rotate(360deg); } }
  `],
})
export class StrategyFormComponent implements OnInit, OnChanges {
  @Input() strategy: Strategy | null = null;

  private readonly store = inject(Store);
  private readonly fb = inject(FormBuilder);
  private readonly router = inject(Router);
  private readonly actions$ = inject(Actions);

  readonly loading$ = this.store.select(selectStrategyLoading);
  readonly error$ = this.store.select(selectStrategyError);
  readonly strategyTypes = STRATEGY_TYPES;

  get isEdit(): boolean { return !!this.strategy; }

  readonly selectedType = signal<string>('mean_reversion');
  readonly selectedAssetClass = signal<AssetClass>('equity');
  readonly isMLSignalType = computed(() =>
    ['ml_signal', 'ml_signal_swing', 'ml_signal_intraday', 'hybrid'].includes(this.selectedType())
  );
  readonly isPairsTradingType = computed(() => this.selectedType() === 'pairs_trading');
  readonly selectedTypeShelved = computed(() =>
    isShelvedStrategyType(this.selectedType() as StrategyType)
  );
  readonly selectedTypeSupported = computed(() =>
    IMPLEMENTED_STRATEGY_TYPES.has(this.selectedType() as StrategyType)
  );
  readonly symbolsPlaceholder = computed(() => this._defaultSymbolsForAssetClass(this.selectedAssetClass()));
  private lastAutoSymbolsInput = '';
  private lastAutoPairsInput = '';

  readonly form = this.fb.group({
    name: ['', Validators.required],
    type: ['mean_reversion', Validators.required],
    description: [''],
    changeSummary: [''],
    universe: this.fb.group({
      assetClass: ['equity'],
      maxConcurrentSymbols: [3],
      symbolsInput: [''],
    }),
    entryRules: this.fb.group({
      primarySignal: this.fb.group({
        type: ['rsi_oversold'],
        period: [14],
        threshold: [30],
      }),
      minEntryScore: [0.65],
    }),
    smaCrossover: this.fb.group({
      fastPeriod: [10],
      slowPeriod: [30],
      positionSizePct: [5],
    }),
    breakout: this.fb.group({
      breakoutPeriod:  [20],
      atrPeriod:       [14],
      atrStopMult:     [1.5],
      atrTpMult:       [3.0],
      maxHoldBars:     [40],
      positionSizePct: [5.0],
      minAtrPct:       [0.0],
      allowShort:      [false],
      requireCloseAbove: [true],
    }),
    momentum: this.fb.group({
      lookbackMonths: [MOMENTUM_DEFAULTS.lookbackMonths],
      skipRecentMonths: [MOMENTUM_DEFAULTS.skipRecentMonths],
      topQuantile: [MOMENTUM_DEFAULTS.topQuantile],
      minUniverseSize: [MOMENTUM_DEFAULTS.minUniverseSize],
    }),
    pairsTrading: this.fb.group({
      pairsInput: [PAIRS_TRADING_DEFAULTS.pairsInput],
      lookbackBars: [PAIRS_TRADING_DEFAULTS.lookbackBars],
      entryZscore: [PAIRS_TRADING_DEFAULTS.entryZscore],
      exitZscore: [PAIRS_TRADING_DEFAULTS.exitZscore],
      stopZscore: [PAIRS_TRADING_DEFAULTS.stopZscore],
      minCorrelation: [PAIRS_TRADING_DEFAULTS.minCorrelation],
      minReturnCorrelation: [PAIRS_TRADING_DEFAULTS.minReturnCorrelation],
      maxHalfLifeBars: [PAIRS_TRADING_DEFAULTS.maxHalfLifeBars],
      minZeroCrossings: [PAIRS_TRADING_DEFAULTS.minZeroCrossings],
      maxHoldBars: [PAIRS_TRADING_DEFAULTS.maxHoldBars],
      positionSizePct: [PAIRS_TRADING_DEFAULTS.positionSizePct],
      minHedgeRatio: [PAIRS_TRADING_DEFAULTS.minHedgeRatio],
      maxHedgeRatio: [PAIRS_TRADING_DEFAULTS.maxHedgeRatio],
      maxPairPositions: [PAIRS_TRADING_DEFAULTS.maxPairPositions],
      allowLongSpread: [PAIRS_TRADING_DEFAULTS.allowLongSpread],
      allowShortSpread: [PAIRS_TRADING_DEFAULTS.allowShortSpread],
    }),
    mlSignal: this.fb.group({
      confidenceThreshold: [0.45],
      targetReturnPct: [1.5],
      takeProfitPct: [2.0],
      stopLossPct: [1.0],
      positionSizePct: [5.0],
      allowShort: [false],
      useKelly: [false],
      kellyFraction: [0.25],
      regimeFilter: [false],
      regimeSmaFast: [20],
      regimeSmaSlow: [50],
      regimeRangeThreshold: [0.01],
      minEdgePct: [0.0],
      // Intraday-only fields (ignored for swing / legacy ml_signal)
      sessionStartTime: ['09:30'],
      sessionEndTime: ['16:00'],
      allowedEntryWindows: ['09:45-15:45'],
      sessionCloseBufferBars: [2],
      openingRangeBars: [3],
      secondaryInterval: ['5m'],
      dataGranularity: ['30m'],
      confirmationObiThreshold: [0.0],
      confirmationMaxSpreadBps: [0.0],
      confirmationTrendPeriod: [10],
    }),
    risk: this.fb.group({
      riskPerTradePercent: [0.75],
      maxPositionPercentOfAccount: [10],
      maxOpenPositions: [3],
      sizingMethod: ['volatility_adjusted'],
    }),
  });

  constructor() {
    // Navigate away after successful create/update
    this.actions$.pipe(
      ofType(createStrategySuccess, updateStrategySuccess),
      takeUntilDestroyed(),
    ).subscribe(() => this.router.navigate(['/strategies']));

    // When type changes: update signal and patch form with type-specific defaults
    this.form.get('type')!.valueChanges
      .pipe(takeUntilDestroyed())
      .subscribe((t) => {
        const type = (t ?? 'mean_reversion') as StrategyType;
        this.selectedType.set(type);
        const defaults = STRATEGY_TYPE_DEFAULTS[type];
        if (defaults) {
          const patch: Parameters<typeof this.form.patchValue>[0] = {
            entryRules: defaults.entryRules,
            smaCrossover: defaults.smaCrossover,
            risk: defaults.risk,
            universe: defaults.universe,
          };
          if (defaults.pairsTrading) {
            patch['pairsTrading'] = defaults.pairsTrading;
          }
          if (defaults.momentum) {
            patch['momentum'] = defaults.momentum;
          }
          if (defaults.mlSignal) {
            patch['mlSignal'] = defaults.mlSignal;
          }
          this.form.patchValue(patch, { emitEvent: false });
        }
        if (!this.isEdit) {
          const assetClass = this._normalizeAssetClass(this.form.get('universe.assetClass')?.value);
          if (type === 'pairs_trading') {
            this._applyDefaultPairDefinitions(assetClass);
          }
          this._applyDefaultSymbols(assetClass);
        }
      });

    this.form.get('universe.assetClass')!.valueChanges
      .pipe(takeUntilDestroyed())
      .subscribe((assetClass) => {
        const normalized = this._normalizeAssetClass(assetClass);
        this.selectedAssetClass.set(normalized);
        if (!this.isEdit) {
          if (this.isPairsTradingType()) {
            this._applyDefaultPairDefinitions(normalized);
          }
          this._applyDefaultSymbols(normalized);
        }
      });
  }

  ngOnInit(): void {
    this._patchFromStrategy(this.strategy);
    if (!this.strategy) {
      const assetClass = this._normalizeAssetClass(this.form.get('universe.assetClass')?.value);
      this.selectedAssetClass.set(assetClass);
      this._applyDefaultSymbols(assetClass, true);
    }
  }

  ngOnChanges(changes: SimpleChanges): void {
    if (!changes['strategy']) return;
    const prev = changes['strategy'].previousValue;
    const curr = changes['strategy'].currentValue;
    if (!curr) return;
    // Re-patch when: first time, strategy ID changed, or config just arrived
    const idChanged = !prev || prev.id !== curr.id;
    const configArrived = !prev?.config && curr.config;
    if (idChanged || configArrived) {
      this._patchFromStrategy(curr);
    }
  }

  typeStatusSuffix(option: StrategyTypeOption): string {
    if (option.status === 'shelved') {
      return ' (Shelved)';
    }
    if (option.status === 'coming_soon') {
      return ' (Coming soon)';
    }
    return '';
  }

  configuredMomentumSymbolCount(): number {
    const raw = String(this.form.get('universe.symbolsInput')?.value ?? '');
    return raw
      .split(',')
      .map((symbol) => symbol.trim())
      .filter(Boolean)
      .length;
  }

  momentumMinUniverseSize(): number {
    return Math.max(1, Number(this.form.get('momentum.minUniverseSize')?.value ?? MOMENTUM_DEFAULTS.minUniverseSize));
  }

  approximateMomentumSelectionCount(): number {
    const universeSize = Math.max(this.configuredMomentumSymbolCount(), 1);
    const topQuantile = Math.min(Math.max(Number(this.form.get('momentum.topQuantile')?.value ?? MOMENTUM_DEFAULTS.topQuantile), 0.01), 1);
    const maxOpenPositions = Math.max(1, Number(this.form.get('risk.maxOpenPositions')?.value ?? 1));
    return Math.min(maxOpenPositions, Math.max(1, Math.ceil(universeSize * topQuantile)));
  }

  private _patchFromStrategy(strategy: typeof this.strategy): void {
    if (!strategy) return;
    const defaultConfig = createDefaultStrategyConfig();
    const config = (strategy.config ?? {}) as Partial<StrategyConfig> & Record<string, unknown>;
    const universe = (config.universe ?? {}) as Partial<StrategyConfig['universe']>;
    const entryRules = (config.entryRules ?? {}) as Partial<StrategyConfig['entryRules']>;
    const primarySignal = (entryRules.primarySignal ?? {}) as Partial<StrategyConfig['entryRules']['primarySignal']>;
    const risk = (config.risk ?? {}) as Partial<StrategyConfig['risk']>;
    const assetClass = this._normalizeAssetClass(universe.assetClass);
    const universeSymbols = Array.isArray(universe.symbols) ? universe.symbols.filter((symbol): symbol is string => typeof symbol === 'string') : [];
    const symbolsInput = universeSymbols.join(', ');
    const isMomentum = strategy.type === 'momentum';
    const resolvedMaxPositionPercent = Number(
      isMomentum
        ? (config['position_size_pct'] ?? risk.maxPositionPercentOfAccount ?? defaultConfig.risk.maxPositionPercentOfAccount)
        : (risk.maxPositionPercentOfAccount ?? defaultConfig.risk.maxPositionPercentOfAccount)
    );

    this.form.patchValue({
      name: strategy.name,
      type: strategy.type,
      description: strategy.description,
      universe: {
        assetClass,
        maxConcurrentSymbols: Number(universe.maxConcurrentSymbols ?? defaultConfig.universe.maxConcurrentSymbols),
        symbolsInput,
      },
      entryRules: {
        primarySignal: {
          type: String(primarySignal.type ?? defaultConfig.entryRules.primarySignal.type),
          period: Number(primarySignal.period ?? defaultConfig.entryRules.primarySignal.period),
          threshold: Number(primarySignal.threshold ?? defaultConfig.entryRules.primarySignal.threshold),
        },
        minEntryScore: Number(entryRules.minEntryScore ?? defaultConfig.entryRules.minEntryScore),
      },
      smaCrossover: {
        fastPeriod: Number(config['fast_period'] ?? 10),
        slowPeriod: Number(config['slow_period'] ?? 30),
        positionSizePct: Number(config['position_size_pct'] ?? 5),
      },
      risk: {
        riskPerTradePercent: Number(risk.riskPerTradePercent ?? defaultConfig.risk.riskPerTradePercent),
        maxPositionPercentOfAccount: resolvedMaxPositionPercent,
        maxOpenPositions: Number(risk.maxOpenPositions ?? defaultConfig.risk.maxOpenPositions),
        sizingMethod: String(risk.sizingMethod ?? defaultConfig.risk.sizingMethod),
      },
    }, { emitEvent: false });
    this.selectedType.set(strategy.type);
    this.selectedAssetClass.set(assetClass);
    if (strategy.type === 'breakout') {
      const c = (strategy.config ?? {}) as Record<string, unknown>;
      this.form.patchValue({ breakout: {
        breakoutPeriod:    Number(c['breakout_period']     ?? 20),
        atrPeriod:         Number(c['atr_period']          ?? 14),
        atrStopMult:       Number(c['atr_stop_mult']       ?? 1.5),
        atrTpMult:         Number(c['atr_tp_mult']         ?? 3.0),
        maxHoldBars:       Number(c['max_hold_bars']       ?? 40),
        positionSizePct:   Number(c['position_size_pct']   ?? 5.0),
        minAtrPct:         Number(c['min_atr_pct']         ?? 0.0),
        allowShort:        Boolean(c['allow_short']        ?? false),
        requireCloseAbove: Boolean(c['require_close_above'] ?? true),
      }}, { emitEvent: false });
    }
    if (strategy.type === 'pairs_trading') {
      const c = (strategy.config ?? {}) as Record<string, unknown>;
      this.form.patchValue({ pairsTrading: {
        pairsInput: this._formatPairDefinitions(c['pair_definitions'], universeSymbols),
        lookbackBars: Number(c['lookback_bars'] ?? PAIRS_TRADING_DEFAULTS.lookbackBars),
        entryZscore: Number(c['entry_zscore'] ?? PAIRS_TRADING_DEFAULTS.entryZscore),
        exitZscore: Number(c['exit_zscore'] ?? PAIRS_TRADING_DEFAULTS.exitZscore),
        stopZscore: Number(c['stop_zscore'] ?? PAIRS_TRADING_DEFAULTS.stopZscore),
        minCorrelation: Number(c['min_correlation'] ?? PAIRS_TRADING_DEFAULTS.minCorrelation),
        minReturnCorrelation: Number(c['min_return_correlation'] ?? PAIRS_TRADING_DEFAULTS.minReturnCorrelation),
        maxHalfLifeBars: Number(c['max_half_life_bars'] ?? PAIRS_TRADING_DEFAULTS.maxHalfLifeBars),
        minZeroCrossings: Number(c['min_zero_crossings'] ?? PAIRS_TRADING_DEFAULTS.minZeroCrossings),
        maxHoldBars: Number(c['max_hold_bars'] ?? PAIRS_TRADING_DEFAULTS.maxHoldBars),
        positionSizePct: Number(c['position_size_pct'] ?? PAIRS_TRADING_DEFAULTS.positionSizePct),
        minHedgeRatio: Number(c['min_hedge_ratio'] ?? PAIRS_TRADING_DEFAULTS.minHedgeRatio),
        maxHedgeRatio: Number(c['max_hedge_ratio'] ?? PAIRS_TRADING_DEFAULTS.maxHedgeRatio),
        maxPairPositions: Number(c['max_pair_positions'] ?? 1),
        allowLongSpread: Boolean(c['allow_long_spread'] ?? true),
        allowShortSpread: Boolean(c['allow_short_spread'] ?? true),
      }}, { emitEvent: false });
    }
    if (strategy.type === 'momentum') {
      const c = (strategy.config ?? {}) as Record<string, unknown>;
      this.form.patchValue({ momentum: {
        lookbackMonths: Number(c['lookback_months'] ?? c['momentum_lookback_months'] ?? MOMENTUM_DEFAULTS.lookbackMonths),
        skipRecentMonths: Number(c['skip_recent_months'] ?? c['momentum_skip_recent_months'] ?? MOMENTUM_DEFAULTS.skipRecentMonths),
        topQuantile: Number(c['top_quantile'] ?? c['momentum_top_quantile'] ?? MOMENTUM_DEFAULTS.topQuantile),
        minUniverseSize: Number(c['min_universe_size'] ?? c['momentum_min_universe_size'] ?? MOMENTUM_DEFAULTS.minUniverseSize),
      }}, { emitEvent: false });
    }
    if (['ml_signal', 'ml_signal_swing', 'ml_signal_intraday', 'hybrid'].includes(strategy.type)) {
      const c = (strategy.config ?? {}) as Record<string, unknown>;
      this.form.patchValue({ mlSignal: {
        confidenceThreshold:        Number(c['confidence_threshold']        ?? 0.45),
        targetReturnPct:            Number(c['target_return_pct']           ?? 1.5),
        takeProfitPct:              Number(c['take_profit_pct']             ?? 2.0),
        stopLossPct:                Number(c['stop_loss_pct']               ?? 1.0),
        positionSizePct:            Number(c['position_size_pct']           ?? 5.0),
        allowShort:                 Boolean(c['allow_short']                ?? false),
        useKelly:                   Boolean(c['use_kelly']                  ?? false),
        kellyFraction:              Number(c['kelly_fraction']              ?? 0.25),
        regimeFilter:               Boolean(c['regime_filter']              ?? false),
        regimeSmaFast:              Number(c['regime_sma_fast']             ?? 20),
        regimeSmaSlow:              Number(c['regime_sma_slow']             ?? 50),
        regimeRangeThreshold:       Number(c['regime_range_threshold']      ?? 0.01),
        minEdgePct:                 Number(c['min_edge_pct']                ?? 0.0),
        sessionStartTime:           String(c['session_start_time']          ?? '09:30'),
        sessionEndTime:             String(c['session_end_time']            ?? '16:00'),
        allowedEntryWindows:        Array.isArray(c['allowed_entry_windows'])
          ? c['allowed_entry_windows'].join(', ')
          : String(c['allowed_entry_windows'] ?? '09:45-15:45'),
        sessionCloseBufferBars:     Number(c['session_close_buffer_bars']   ?? 2),
        openingRangeBars:           Number(c['opening_range_bars']          ?? 3),
        secondaryInterval:          String(c['secondary_interval']          ?? '5m'),
        dataGranularity:            String(c['data_granularity']            ?? '30m'),
        confirmationObiThreshold:   Number(c['confirmation_obi_threshold']  ?? 0.0),
        confirmationMaxSpreadBps:   Number(c['confirmation_max_spread_bps'] ?? 0.0),
        confirmationTrendPeriod:    Number(c['confirmation_trend_period']   ?? 10),
      }}, { emitEvent: false });
    }
  }

  private _normalizeAssetClass(value: unknown): AssetClass {
    return value === 'crypto' ? 'crypto' : 'equity';
  }

  private _defaultPairsForAssetClass(assetClass: AssetClass): readonly PairTemplate[] {
    return DEFAULT_PAIRS_BY_ASSET_CLASS[assetClass];
  }

  private _defaultPairsInputForAssetClass(assetClass: AssetClass): string {
    return this._defaultPairsForAssetClass(assetClass)
      .map(([left, right]) => `${left}, ${right}`)
      .join('\n');
  }

  private _defaultPairSymbolsForAssetClass(assetClass: AssetClass): string[] {
    const symbols = this._defaultPairsForAssetClass(assetClass).flatMap(([left, right]) => [left, right]);
    return Array.from(new Set(symbols));
  }

  private _defaultSymbolsForAssetClass(assetClass: AssetClass): string {
    if (this.isPairsTradingType()) {
      return this._defaultPairSymbolsForAssetClass(assetClass).join(', ');
    }
    if (assetClass === 'equity' && this.selectedType() === 'momentum') {
      return DEFAULT_MOMENTUM_SYMBOLS.join(', ');
    }
    return DEFAULT_SYMBOLS_BY_ASSET_CLASS[assetClass].join(', ');
  }

  private _applyDefaultPairDefinitions(assetClass: AssetClass, force = false): void {
    const control = this.form.get('pairsTrading.pairsInput');
    if (!control) {
      return;
    }

    const currentValue = String(control.value ?? '').trim();
    const nextValue = this._defaultPairsInputForAssetClass(assetClass);

    if (force || currentValue === '' || currentValue === this.lastAutoPairsInput) {
      control.patchValue(nextValue, { emitEvent: false });
    }

    this.lastAutoPairsInput = nextValue;
  }

  private _applyDefaultSymbols(assetClass: AssetClass, force = false): void {
    const control = this.form.get('universe.symbolsInput');
    if (!control) {
      return;
    }

    const currentValue = String(control.value ?? '').trim();
    const nextValue = this._defaultSymbolsForAssetClass(assetClass);

    if (force || currentValue === '' || currentValue === this.lastAutoSymbolsInput) {
      control.patchValue(nextValue, { emitEvent: false });
    }

    this.lastAutoSymbolsInput = nextValue;
  }

  private _parsePairDefinitions(input: string): Array<{ left: string; right: string }> {
    const seen = new Set<string>();
    return input
      .split(/\r?\n/)
      .map((line) => line.trim())
      .filter(Boolean)
      .map((line) => {
        const parts = (line.includes('|') ? line.split('|') : line.split(','))
          .map((part) => part.trim())
          .filter(Boolean);
        if (parts.length < 2) {
          return null;
        }
        const left = parts[0]!;
        const right = parts[1]!;
        if (!left || !right || left === right) {
          return null;
        }
        const key = `${left}__${right}`;
        if (seen.has(key)) {
          return null;
        }
        seen.add(key);
        return { left, right };
      })
      .filter((pair): pair is { left: string; right: string } => pair !== null);
  }

  private _formatPairDefinitions(
    rawPairs: unknown,
    fallbackSymbols: string[],
  ): string {
    if (Array.isArray(rawPairs)) {
      const formatted = rawPairs
        .map((raw) => {
          if (!raw || typeof raw !== 'object') {
            return null;
          }
          const candidate = raw as Record<string, unknown>;
          const left = candidate['left'] ?? candidate['leg_a'] ?? candidate['symbol_a'] ?? candidate['base'];
          const right = candidate['right'] ?? candidate['leg_b'] ?? candidate['symbol_b'] ?? candidate['quote'];
          if (typeof left !== 'string' || typeof right !== 'string') {
            return null;
          }
          const trimmedLeft = left.trim();
          const trimmedRight = right.trim();
          if (!trimmedLeft || !trimmedRight || trimmedLeft === trimmedRight) {
            return null;
          }
          return `${trimmedLeft}, ${trimmedRight}`;
        })
        .filter((pair): pair is string => pair !== null);
      if (formatted.length > 0) {
        return formatted.join('\n');
      }
    }

    if (fallbackSymbols.length === 2) {
      return `${fallbackSymbols[0]}, ${fallbackSymbols[1]}`;
    }

    return '';
  }

  submit(): void {
    if (this.form.invalid) return;
    const v = this.form.getRawValue();
    const type = v.type as StrategyType;

    if (!this.isEdit && isShelvedStrategyType(type)) {
      return;
    }

    if (!IMPLEMENTED_STRATEGY_TYPES.has(type)) {
      return;
    }

    const manualSymbols = (v.universe.symbolsInput as string)
      .split(',').map((s) => s.trim()).filter(Boolean);

    const isSma = type === 'sma_crossover';
    const isMomentum = type === 'momentum';
    const isPairs = type === 'pairs_trading';
    const parsedPairDefinitions = isPairs
      ? this._parsePairDefinitions(String(v.pairsTrading?.pairsInput ?? ''))
      : [];
    const pairDefinitions = isPairs && parsedPairDefinitions.length === 0 && manualSymbols.length === 2
      ? [{ left: manualSymbols[0]!, right: manualSymbols[1]! }]
      : parsedPairDefinitions;
    const pairSymbols = Array.from(new Set(pairDefinitions.flatMap((pair) => [pair.left, pair.right])));
    const symbols = pairSymbols.length > 0 ? pairSymbols : manualSymbols;

    const config: StrategyConfig = {
      ...createDefaultStrategyConfig(),
      name: v.name!,
      type,
      description: v.description ?? '',
      universe: {
        ...createDefaultStrategyConfig().universe,
        assetClass: v.universe.assetClass as 'equity' | 'crypto',
        symbols,
        maxConcurrentSymbols: Number(v.universe.maxConcurrentSymbols),
      },
      entryRules: {
        ...createDefaultStrategyConfig().entryRules,
        primarySignal: {
          type: v.entryRules.primarySignal.type!,
          period: Number(v.entryRules.primarySignal.period),
          threshold: Number(v.entryRules.primarySignal.threshold),
        },
        minEntryScore: Number(v.entryRules.minEntryScore),
      },
      risk: {
        ...createDefaultStrategyConfig().risk,
        riskPerTradePercent: Number(v.risk.riskPerTradePercent),
        maxPositionPercentOfAccount: Number(v.risk.maxPositionPercentOfAccount),
        maxOpenPositions: Number(v.risk.maxOpenPositions),
        sizingMethod: v.risk.sizingMethod as StrategyConfig['risk']['sizingMethod'],
      },
    } as StrategyConfig;

    if (isPairs) {
      const pairs = v.pairsTrading;
      const requiredLegSlots = Math.max(2, Number(pairs.maxPairPositions) * 2);
      config.universe = {
        ...config.universe,
        symbols,
        maxConcurrentSymbols: Math.max(Number(v.universe.maxConcurrentSymbols), requiredLegSlots),
      };
      config.risk = {
        ...config.risk,
        maxOpenPositions: Math.max(Number(v.risk.maxOpenPositions), requiredLegSlots),
      };
      config.entryRules = {
        ...config.entryRules,
        primarySignal: { type: 'pairs_spread', period: Number(pairs.lookbackBars), threshold: Number(pairs.entryZscore) },
        filters: [],
        newsFilter: {
          enabled: false,
          weight: 0,
          mode: 'disabled',
          blockOnNegativeSentimentBelow: -1,
          lookbackMinutes: 30,
        },
        minEntryScore: 0,
      };
      config.exitRules = {
        takeProfit: { type: 'percent', value: 0 },
        stopLoss: { type: 'fixed', value: 0 },
        trailingStop: { enabled: false, activationPercent: 0, trailPercent: 0 },
        timeExit: { enabled: false, maxHoldMinutes: 0 },
      };
      config.dataSources = {
        ...config.dataSources,
        useLevel2: false,
        useNews: false,
        useCandles: true,
        candleInterval: '1d',
        useTickData: false,
      };
    }

    // SMA Crossover-specific params stored as top-level keys (strategy reads them directly)
    if (isSma) {
      const extra = config as unknown as Record<string, unknown>;
      extra['fast_period'] = Number(v.smaCrossover.fastPeriod);
      extra['slow_period'] = Number(v.smaCrossover.slowPeriod);
      extra['position_size_pct'] = Number(v.smaCrossover.positionSizePct);
    }

    // Breakout params — stored as top-level keys the strategy reads directly,
    // plus a parameters list for the Bayesian optimizer.
    if (type === 'breakout') {
      const bo = v.breakout;
      const extra = config as unknown as Record<string, unknown>;
      extra['breakout_period']      = Number(bo.breakoutPeriod);
      extra['atr_period']           = Number(bo.atrPeriod);
      extra['atr_stop_mult']        = Number(bo.atrStopMult);
      extra['atr_tp_mult']          = Number(bo.atrTpMult);
      extra['max_hold_bars']        = Number(bo.maxHoldBars);
      extra['position_size_pct']    = Number(bo.positionSizePct);
      extra['min_atr_pct']          = Number(bo.minAtrPct);
      extra['allow_short']          = Boolean(bo.allowShort);
      extra['require_close_above']  = Boolean(bo.requireCloseAbove);
      extra['parameters'] = [
        { name: 'breakout_period',   type: 'int',   value: Number(bo.breakoutPeriod),  min_value: 10,  max_value: 60,   ai_adjustable: true },
        { name: 'atr_period',        type: 'int',   value: Number(bo.atrPeriod),        min_value: 7,   max_value: 30,   ai_adjustable: true },
        { name: 'atr_stop_mult',     type: 'float', value: Number(bo.atrStopMult),      min_value: 0.5, max_value: 3.0,  ai_adjustable: true },
        { name: 'atr_tp_mult',       type: 'float', value: Number(bo.atrTpMult),        min_value: 1.0, max_value: 6.0,  ai_adjustable: true },
        { name: 'max_hold_bars',     type: 'int',   value: Number(bo.maxHoldBars),      min_value: 10,  max_value: 100,  ai_adjustable: true },
        { name: 'position_size_pct', type: 'float', value: Number(bo.positionSizePct),  min_value: 2.0, max_value: 15.0, ai_adjustable: true },
        { name: 'min_atr_pct',       type: 'float', value: Number(bo.minAtrPct),        min_value: 0.0, max_value: 2.0,  ai_adjustable: true },
      ];
    }

    if (isPairs) {
      const pairs = v.pairsTrading;
      const extra = config as unknown as Record<string, unknown>;
      extra['pair_definitions'] = pairDefinitions;
      extra['lookback_bars'] = Number(pairs.lookbackBars);
      extra['entry_zscore'] = Number(pairs.entryZscore);
      extra['exit_zscore'] = Number(pairs.exitZscore);
      extra['stop_zscore'] = Number(pairs.stopZscore);
      extra['min_correlation'] = Number(pairs.minCorrelation);
      extra['min_return_correlation'] = Number(pairs.minReturnCorrelation);
      extra['max_half_life_bars'] = Number(pairs.maxHalfLifeBars);
      extra['min_zero_crossings'] = Number(pairs.minZeroCrossings);
      extra['max_hold_bars'] = Number(pairs.maxHoldBars);
      extra['position_size_pct'] = Number(pairs.positionSizePct);
      extra['min_hedge_ratio'] = Number(pairs.minHedgeRatio);
      extra['max_hedge_ratio'] = Number(pairs.maxHedgeRatio);
      extra['max_pair_positions'] = Number(pairs.maxPairPositions);
      extra['allow_long_spread'] = Boolean(pairs.allowLongSpread);
      extra['allow_short_spread'] = Boolean(pairs.allowShortSpread);
      extra['parameters'] = [
        { name: 'lookback_bars', type: 'int', value: Number(pairs.lookbackBars), min_value: 20, max_value: 180, ai_adjustable: true },
        { name: 'entry_zscore', type: 'float', value: Number(pairs.entryZscore), min_value: 1.0, max_value: 4.0, ai_adjustable: true },
        { name: 'exit_zscore', type: 'float', value: Number(pairs.exitZscore), min_value: 0.1, max_value: Math.max(1.5, Number(pairs.entryZscore)), ai_adjustable: true },
        { name: 'stop_zscore', type: 'float', value: Number(pairs.stopZscore), min_value: Number(pairs.entryZscore) + 0.25, max_value: 6.0, ai_adjustable: true },
        { name: 'min_correlation', type: 'float', value: Number(pairs.minCorrelation), min_value: 0.1, max_value: 0.99, ai_adjustable: true },
        { name: 'min_return_correlation', type: 'float', value: Number(pairs.minReturnCorrelation), min_value: 0.0, max_value: 0.95, ai_adjustable: true },
        { name: 'max_half_life_bars', type: 'int', value: Number(pairs.maxHalfLifeBars), min_value: 2, max_value: 120, ai_adjustable: true },
        { name: 'min_zero_crossings', type: 'int', value: Number(pairs.minZeroCrossings), min_value: 0, max_value: 12, ai_adjustable: true },
        { name: 'max_hold_bars', type: 'int', value: Number(pairs.maxHoldBars), min_value: 2, max_value: 90, ai_adjustable: true },
        { name: 'position_size_pct', type: 'float', value: Number(pairs.positionSizePct), min_value: 2.0, max_value: 20.0, ai_adjustable: true },
        { name: 'min_hedge_ratio', type: 'float', value: Number(pairs.minHedgeRatio), min_value: 0.05, max_value: 2.0, ai_adjustable: true },
        { name: 'max_hedge_ratio', type: 'float', value: Number(pairs.maxHedgeRatio), min_value: Math.max(0.5, Number(pairs.minHedgeRatio)), max_value: 8.0, ai_adjustable: true },
      ];
    }

    // ML Signal params — stored as top-level keys the strategy reads directly,
    // plus an explicit `parameters` list so the Bayesian optimizer knows the
    // search bounds for each one.
    const isML = ['ml_signal', 'ml_signal_swing', 'ml_signal_intraday', 'hybrid'].includes(type);
    if (isML) {
      const ml = v.mlSignal;
      const extra = config as unknown as Record<string, unknown>;
      const isIntraday = type === 'ml_signal_intraday';

      extra['training_window']          = isIntraday ? 300 : 200;
      extra['lookahead_bars']           = isIntraday ? 6 : 5;
      extra['vol_target_k']             = Number(ml.targetReturnPct);
      extra['use_vol_adjusted_label']   = true;
      extra['use_multiclass']           = true;
      extra['confidence_threshold']     = Number(ml.confidenceThreshold);
      extra['retrain_every']            = 50;
      extra['n_estimators']             = 100;
      extra['max_depth']                = 3;
      extra['learning_rate']            = 0.1;
      extra['take_profit_pct']          = Number(ml.takeProfitPct);
      extra['stop_loss_pct']            = Number(ml.stopLossPct);
      extra['position_size_pct']        = Number(ml.positionSizePct);
      extra['model_type']               = 'gradient_boosting';
      extra['allow_short']              = Boolean(ml.allowShort);
      extra['use_kelly']                = Boolean(ml.useKelly);
      extra['kelly_fraction']           = Number(ml.kellyFraction);
      extra['regime_filter']            = Boolean(ml.regimeFilter);
      extra['regime_sma_fast']          = Number(ml.regimeSmaFast);
      extra['regime_sma_slow']          = Number(ml.regimeSmaSlow);
      extra['regime_range_threshold']   = Number(ml.regimeRangeThreshold);
      extra['min_edge_pct']             = Number(ml.minEdgePct);

      if (isIntraday) {
        extra['session_start_time']          = ml.sessionStartTime;
        extra['session_end_time']            = ml.sessionEndTime;
        if (String(ml.allowedEntryWindows ?? '').trim()) {
          extra['allowed_entry_windows']     = String(ml.allowedEntryWindows).trim();
        }
        extra['session_close_buffer_bars']   = Number(ml.sessionCloseBufferBars);
        extra['opening_range_bars']          = Number(ml.openingRangeBars);
        extra['secondary_interval']          = ml.secondaryInterval;
        extra['data_granularity']            = ml.dataGranularity;
        extra['confirmation_obi_threshold']  = Number(ml.confirmationObiThreshold);
        extra['confirmation_max_spread_bps'] = Number(ml.confirmationMaxSpreadBps);
        extra['confirmation_trend_period']   = Number(ml.confirmationTrendPeriod);
      }

      const ct = Number(ml.confidenceThreshold);
      const vk = Number(ml.targetReturnPct);
      if (isIntraday) {
        extra['parameters'] = [
          { name: 'training_window',      type: 'int',         value: 300,  min_value: 150,  max_value: 1000, ai_adjustable: true },
          { name: 'lookahead_bars',       type: 'int',         value: 6,    min_value: 2,    max_value: 12,   ai_adjustable: true },
          { name: 'vol_target_k',         type: 'float',       value: vk,   min_value: 0.5,  max_value: 2.0,  ai_adjustable: true },
          { name: 'confidence_threshold', type: 'float',       value: ct,   min_value: 0.33, max_value: 0.70, ai_adjustable: true },
          { name: 'n_estimators',         type: 'int',         value: 100,  min_value: 50,   max_value: 300,  ai_adjustable: true },
          { name: 'max_depth',            type: 'int',         value: 3,    min_value: 2,    max_value: 8,    ai_adjustable: true },
          { name: 'learning_rate',        type: 'float',       value: 0.1,  min_value: 0.01, max_value: 0.3,  ai_adjustable: true },
          { name: 'take_profit_pct',      type: 'float',       value: Number(ml.takeProfitPct), min_value: 0.3,  max_value: 3.0,  ai_adjustable: true },
          { name: 'stop_loss_pct',        type: 'float',       value: Number(ml.stopLossPct),   min_value: 0.15, max_value: 1.5,  ai_adjustable: true },
          { name: 'position_size_pct',    type: 'float',       value: Number(ml.positionSizePct), min_value: 2.0, max_value: 15.0, ai_adjustable: true },
          { name: 'model_type',           type: 'categorical', value: 'gradient_boosting', choices: ['gradient_boosting', 'xgboost', 'lightgbm'], ai_adjustable: true },
        ];
      } else {
        extra['parameters'] = [
          { name: 'training_window',      type: 'int',         value: 200,  min_value: 100,  max_value: 500,  ai_adjustable: true },
          { name: 'lookahead_bars',       type: 'int',         value: 5,    min_value: 2,    max_value: 10,   ai_adjustable: true },
          { name: 'vol_target_k',         type: 'float',       value: vk,   min_value: 0.5,  max_value: 2.0,  ai_adjustable: true },
          { name: 'confidence_threshold', type: 'float',       value: ct,   min_value: 0.33, max_value: 0.70, ai_adjustable: true },
          { name: 'n_estimators',         type: 'int',         value: 100,  min_value: 50,   max_value: 300,  ai_adjustable: true },
          { name: 'max_depth',            type: 'int',         value: 3,    min_value: 2,    max_value: 12,   ai_adjustable: true },
          { name: 'learning_rate',        type: 'float',       value: 0.1,  min_value: 0.01, max_value: 0.3,  ai_adjustable: true },
          { name: 'take_profit_pct',      type: 'float',       value: Number(ml.takeProfitPct), min_value: 0.75, max_value: 5.0,  ai_adjustable: true },
          { name: 'stop_loss_pct',        type: 'float',       value: Number(ml.stopLossPct),   min_value: 0.25, max_value: 2.0,  ai_adjustable: true },
          { name: 'position_size_pct',    type: 'float',       value: Number(ml.positionSizePct), min_value: 2.0, max_value: 20.0, ai_adjustable: true },
          { name: 'model_type',           type: 'categorical', value: 'gradient_boosting', choices: ['gradient_boosting', 'xgboost', 'lightgbm'], ai_adjustable: true },
        ];
      }
    }

    if (isMomentum) {
      const momentum = v.momentum;
      const extra = config as unknown as Record<string, unknown>;
      const configuredUniverseSize = Math.max(symbols.length, 1);
      const normalizedMinUniverseSize = Math.max(2, Number(momentum.minUniverseSize));
      const topQuantile = Math.min(Math.max(Number(momentum.topQuantile), 0.01), 1);
      const maxOpenPositions = Math.max(1, Number(v.risk.maxOpenPositions));
      const topQuantileMax = Math.min(1, Math.max(topQuantile, maxOpenPositions / configuredUniverseSize));

      extra['lookback_months'] = Number(momentum.lookbackMonths);
      extra['skip_recent_months'] = Number(momentum.skipRecentMonths);
      extra['top_quantile'] = topQuantile;
      extra['min_universe_size'] = normalizedMinUniverseSize;
      extra['position_size_pct'] = Number(v.risk.maxPositionPercentOfAccount);
      extra['parameters'] = [
        { name: 'lookback_months',       type: 'int',   value: Number(momentum.lookbackMonths), min_value: 3,   max_value: 12, ai_adjustable: true },
        { name: 'skip_recent_months',    type: 'int',   value: Number(momentum.skipRecentMonths), min_value: 0,   max_value: 2,  ai_adjustable: true },
        { name: 'top_quantile',          type: 'float', value: topQuantile, min_value: Math.min(0.2, topQuantileMax), max_value: topQuantileMax, ai_adjustable: true },
        { name: 'min_universe_size',     type: 'int',   value: normalizedMinUniverseSize, min_value: 2, max_value: Math.max(5, configuredUniverseSize, normalizedMinUniverseSize), ai_adjustable: true },
        { name: 'risk.maxOpenPositions', type: 'int',   value: maxOpenPositions, min_value: 1, max_value: Math.max(5, configuredUniverseSize, maxOpenPositions), ai_adjustable: true },
        { name: 'position_size_pct',     type: 'float', value: Number(v.risk.maxPositionPercentOfAccount), min_value: 5.0, max_value: 25.0, ai_adjustable: true },
      ];

      config.entryRules = {
        ...config.entryRules,
        primarySignal: { type: 'momentum', period: Number(momentum.lookbackMonths), threshold: 0 },
        filters: [],
        newsFilter: {
          enabled: false,
          weight: 0,
          mode: 'disabled',
          blockOnNegativeSentimentBelow: -1,
          lookbackMinutes: 30,
        },
        minEntryScore: 0,
      };

      config.exitRules = {
        takeProfit: { type: 'percent', value: 0 },
        stopLoss: { type: 'fixed', value: 0 },
        trailingStop: { enabled: false, activationPercent: 0, trailPercent: 0 },
        timeExit: { enabled: false, maxHoldMinutes: 0 },
      };

      config.dataSources = {
        ...config.dataSources,
        useLevel2: false,
        useNews: false,
        useCandles: true,
        candleInterval: '1d',
        useTickData: false,
      };
    }

    if (this.isEdit && this.strategy) {
      this.store.dispatch(updateStrategy({
        id: this.strategy.id,
        config,
        changeSummary: v.changeSummary ?? '',
      }));
    } else {
      this.store.dispatch(createStrategy({ config }));
    }
  }
}
