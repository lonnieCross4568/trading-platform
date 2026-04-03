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
import { Strategy, StrategyConfig, StrategyType, createDefaultStrategyConfig } from '../../shared/models/strategy.model';
import { Actions, ofType } from '@ngrx/effects';
import { createStrategySuccess, updateStrategySuccess } from '../../store/strategy/strategy.actions';
import { takeUntilDestroyed } from '@angular/core/rxjs-interop';

interface TypeDefaults {
  entryRules: { primarySignal: { type: string; period: number; threshold: number }; minEntryScore: number };
  smaCrossover: { fastPeriod: number; slowPeriod: number; positionSizePct: number };
  risk: { riskPerTradePercent: number; maxPositionPercentOfAccount: number; maxOpenPositions: number; sizingMethod: string };
  universe: { maxConcurrentSymbols: number };
  mlSignal?: {
    confidenceThreshold: number; targetReturnPct: number;
    takeProfitPct: number; stopLossPct: number; positionSizePct: number;
    allowShort: boolean;
    useKelly: boolean; kellyFraction: number;
    regimeFilter: boolean; regimeSmaFast: number; regimeSmaSlow: number; regimeRangeThreshold: number;
    minEdgePct: number;
    sessionStartTime?: string; sessionEndTime?: string;
    sessionCloseBufferBars?: number; openingRangeBars?: number;
    secondaryInterval?: string; dataGranularity?: string;
    confirmationObiThreshold?: number; confirmationMaxSpreadBps?: number; confirmationTrendPeriod?: number;
  };
}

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
  sessionCloseBufferBars: 2, openingRangeBars: 3,
  secondaryInterval: '5m', dataGranularity: '30m',
  confirmationObiThreshold: 0.0, confirmationMaxSpreadBps: 0.0, confirmationTrendPeriod: 10,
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
  sma_crossover: {
    entryRules: { primarySignal: { type: 'momentum', period: 10, threshold: 0 }, minEntryScore: 0.5 },
    smaCrossover: { fastPeriod: 10, slowPeriod: 30, positionSizePct: 5 },
    risk: { riskPerTradePercent: 1.0, maxPositionPercentOfAccount: 15, maxOpenPositions: 5, sizingMethod: 'fixed_fractional' },
    universe: { maxConcurrentSymbols: 5 },
  },
  momentum: {
    entryRules: { primarySignal: { type: 'momentum', period: 20, threshold: 0.5 }, minEntryScore: 0.60 },
    smaCrossover: { fastPeriod: 10, slowPeriod: 30, positionSizePct: 5 },
    risk: { riskPerTradePercent: 1.0, maxPositionPercentOfAccount: 15, maxOpenPositions: 5, sizingMethod: 'fixed_fractional' },
    universe: { maxConcurrentSymbols: 5 },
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
  },
};

const STRATEGY_TYPES: { value: StrategyType; label: string }[] = [
  { value: 'mean_reversion', label: 'Mean Reversion' },
  { value: 'sma_crossover', label: 'SMA Crossover' },
  { value: 'ml_signal', label: 'ML Signal (Gradient Boosting)' },
  { value: 'ml_signal_swing', label: 'ML Signal — Swing (daily / multi-day)' },
  { value: 'ml_signal_intraday', label: 'ML Signal — Intraday (15M / 30M / 1H)' },
  { value: 'momentum', label: 'Momentum' },
  { value: 'breakout', label: 'Breakout' },
  { value: 'order_book_imbalance', label: 'Order Book Imbalance' },
  { value: 'sentiment', label: 'Sentiment' },
  { value: 'market_making', label: 'Market Making' },
  { value: 'hybrid', label: 'Hybrid' },
];

@Component({
  selector: 'app-strategy-form',
  standalone: true,
  imports: [CommonModule, ReactiveFormsModule, RouterLink],
  template: `
    <div class="page">
      <div class="page-header">
        <a routerLink="/strategies" class="back-link">← Strategies</a>
        <h2 class="page-title">{{ isEdit ? 'Edit Strategy' : 'New Strategy' }}</h2>
      </div>

      @if (error$ | async; as error) {
        <div class="alert alert-error">{{ error }}</div>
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
                  <option [value]="t.value">{{ t.label }}</option>
                }
              </select>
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
            <input type="text" formControlName="symbolsInput" placeholder="AAPL, MSFT, NVDA" />
          </div>
        </section>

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
                  Intraday Session — bars outside session window are ignored; open positions are force-closed before market close.
                </p>
                <div class="form-row three-col">
                  <div class="form-field">
                    <label>Session Start <span class="hint">(UTC HH:MM)</span></label>
                    <input type="text" formControlName="sessionStartTime" placeholder="09:30" />
                  </div>
                  <div class="form-field">
                    <label>Session End <span class="hint">(UTC HH:MM)</span></label>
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

        <!-- Entry Rules (hidden for sma_crossover and ML Signal types — they use their own logic) -->
        @if (selectedType() !== 'sma_crossover' && !isMLSignalType()) {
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
    .page { padding: 1.5rem 2rem; max-width: 800px; }
    .page-header { margin-bottom: 1.5rem; }
    .back-link { color: #58a6ff; font-size: 0.875rem; display: block; margin-bottom: 0.5rem; }
    .page-title { font-size: 1.375rem; font-weight: 600; color: #e6edf3; }
    .strategy-form { display: flex; flex-direction: column; gap: 1.5rem; }
    .form-section {
      background: #161b22;
      border: 1px solid #30363d;
      border-radius: 8px;
      padding: 1.25rem;
    }
    .section-title {
      color: #c9d1d9;
      font-size: 0.9375rem;
      font-weight: 600;
      margin-bottom: 1rem;
      padding-bottom: 0.5rem;
      border-bottom: 1px solid #21262d;
    }
    .form-row { display: grid; gap: 1rem; }
    .two-col { grid-template-columns: 1fr 1fr; }
    .three-col { grid-template-columns: 1fr 1fr 1fr; }
    .form-field { display: flex; flex-direction: column; gap: 0.375rem; }
    label { color: #c9d1d9; font-size: 0.875rem; font-weight: 500; }
    .hint, .optional { color: #6e7681; font-size: 0.8125rem; font-weight: 400; }
    input, select, textarea {
      background: #0d1117;
      border: 1px solid #30363d;
      border-radius: 6px;
      color: #e6edf3;
      font-size: 0.9375rem;
      padding: 0.5rem 0.75rem;
      width: 100%;
      &:focus { outline: none; border-color: #58a6ff; }
    }
    textarea { resize: vertical; }
    .field-error { color: #f85149; font-size: 0.75rem; }
    .form-actions {
      display: flex;
      gap: 0.75rem;
      justify-content: flex-end;
      padding-top: 0.5rem;
    }
    .btn {
      border: none; border-radius: 6px; cursor: pointer;
      font-size: 0.9375rem; font-weight: 600; padding: 0.625rem 1.25rem;
      text-decoration: none; transition: opacity 0.15s;
      &:disabled { opacity: 0.5; cursor: not-allowed; }
    }
    .btn-primary { background: #238636; color: #fff; &:hover:not(:disabled) { background: #2ea043; } }
    .btn-ghost {
      background: transparent; border: 1px solid #30363d; color: #c9d1d9;
      &:hover { border-color: #8b949e; }
    }
    .alert-error {
      background: rgba(248, 81, 73, 0.1); border: 1px solid rgba(248, 81, 73, 0.4);
      border-radius: 6px; color: #f85149; font-size: 0.875rem;
      margin-bottom: 1rem; padding: 0.75rem 1rem;
    }
    .spinner {
      display: inline-block; width: 0.875rem; height: 0.875rem;
      border: 2px solid rgba(255,255,255,0.3); border-top-color: #fff;
      border-radius: 50%; animation: spin 0.6s linear infinite;
      vertical-align: middle; margin-right: 0.375rem;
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
  readonly isMLSignalType = computed(() =>
    ['ml_signal', 'ml_signal_swing', 'ml_signal_intraday'].includes(this.selectedType())
  );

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
          if (defaults.mlSignal) {
            patch['mlSignal'] = defaults.mlSignal;
          }
          this.form.patchValue(patch, { emitEvent: false });
        }
      });
  }

  ngOnInit(): void {
    this._patchFromStrategy(this.strategy);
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

  private _patchFromStrategy(strategy: typeof this.strategy): void {
    if (!strategy) return;
    this.form.patchValue(
      { name: strategy.name, type: strategy.type, description: strategy.description },
      { emitEvent: false },
    );
    this.selectedType.set(strategy.type);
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
    if (['ml_signal', 'ml_signal_swing', 'ml_signal_intraday'].includes(strategy.type)) {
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

  submit(): void {
    if (this.form.invalid) return;
    const v = this.form.getRawValue();
    const symbols = (v.universe.symbolsInput as string)
      .split(',').map((s) => s.trim()).filter(Boolean);

    const isSma = v.type === 'sma_crossover';

    const config: StrategyConfig = {
      ...createDefaultStrategyConfig(),
      name: v.name!,
      type: v.type as StrategyType,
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

    // SMA Crossover-specific params stored as top-level keys (strategy reads them directly)
    if (isSma) {
      const extra = config as unknown as Record<string, unknown>;
      extra['fast_period'] = Number(v.smaCrossover.fastPeriod);
      extra['slow_period'] = Number(v.smaCrossover.slowPeriod);
      extra['position_size_pct'] = Number(v.smaCrossover.positionSizePct);
    }

    // Breakout params — stored as top-level keys the strategy reads directly,
    // plus a parameters list for the Bayesian optimizer.
    if (v.type === 'breakout') {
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

    // ML Signal params — stored as top-level keys the strategy reads directly,
    // plus an explicit `parameters` list so the Bayesian optimizer knows the
    // search bounds for each one.
    const isML = ['ml_signal', 'ml_signal_swing', 'ml_signal_intraday'].includes(v.type ?? '');
    if (isML) {
      const ml = v.mlSignal;
      const extra = config as unknown as Record<string, unknown>;
      const isIntraday = v.type === 'ml_signal_intraday';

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
