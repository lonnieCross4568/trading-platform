import { createFeatureSelector, createSelector } from '@ngrx/store';
import { MarketDataState } from './market-data.reducer';

export const selectMarketDataState = createFeatureSelector<MarketDataState>('marketData');

export const selectWatchSymbols = createSelector(selectMarketDataState, (s) => s.watchSymbols);
export const selectAllQuotes = createSelector(selectMarketDataState, (s) => s.quotes);
export const selectWsConnected = createSelector(selectMarketDataState, (s) => s.wsConnected);

export const selectQuote = (symbol: string) =>
  createSelector(selectMarketDataState, (s) => s.quotes[symbol] ?? null);

export const selectBars = (symbol: string) =>
  createSelector(selectMarketDataState, (s) => s.bars[symbol] ?? []);
