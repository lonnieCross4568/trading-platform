import { APP_INITIALIZER, ApplicationConfig, inject, isDevMode } from '@angular/core';
import { provideRouter } from '@angular/router';
import { provideHttpClient, withInterceptors } from '@angular/common/http';
import { provideStore, Store } from '@ngrx/store';
import { provideEffects } from '@ngrx/effects';
import { provideStoreDevtools } from '@ngrx/store-devtools';

import { routes } from './app.routes';
import { authReducer } from './store/auth/auth.reducer';
import { strategyReducer } from './store/strategy/strategy.reducer';
import { AuthEffects } from './store/auth/auth.effects';
import { StrategyEffects } from './store/strategy/strategy.effects';
import { MarketDataEffects } from './store/market-data/market-data.effects';
import { marketDataReducer } from './store/market-data/market-data.reducer';
import { BacktestEffects } from './store/backtest/backtest.effects';
import { backtestReducer } from './store/backtest/backtest.reducer';
import { AIRecommendationEffects } from './store/ai-recommendation/ai-recommendation.effects';
import { aiRecommendationReducer } from './store/ai-recommendation/ai-recommendation.reducer';
import { authInterceptor } from './core/interceptors/auth.interceptor';
import { TokenService } from './core/auth/token.service';
import { ThemeService } from './core/services/theme.service';
import { loadCurrentUser, restoreSession } from './store/auth/auth.actions';

function shouldEnableStoreDevtools(): boolean {
  if (!isDevMode()) {
    return false;
  }

  const search =
    typeof globalThis !== 'undefined' && 'location' in globalThis
      ? globalThis.location?.search ?? ''
      : '';

  return new URLSearchParams(search).has('debugStore');
}

function initAuth(): () => void {
  const store = inject(Store);
  const tokenService = inject(TokenService);
  return () => {
    const token = tokenService.getToken();
    if (token) {
      store.dispatch(restoreSession({ token }));
      store.dispatch(loadCurrentUser());
    }
  };
}

function initTheme(): () => void {
  const themeService = inject(ThemeService);
  return () => {
    themeService.init();
  };
}

export const appConfig: ApplicationConfig = {
  providers: [
    provideRouter(routes),
    provideHttpClient(withInterceptors([authInterceptor])),
    provideStore({
      auth: authReducer,
      strategy: strategyReducer,
      marketData: marketDataReducer,
      backtest: backtestReducer,
      aiRecommendation: aiRecommendationReducer,
    }),
    provideEffects([AuthEffects, StrategyEffects, MarketDataEffects, BacktestEffects, AIRecommendationEffects]),
    {
      provide: APP_INITIALIZER,
      useFactory: initAuth,
      deps: [],
      multi: true,
    },
    {
      provide: APP_INITIALIZER,
      useFactory: initTheme,
      deps: [],
      multi: true,
    },
    ...(shouldEnableStoreDevtools()
      ? [
          provideStoreDevtools({
            maxAge: 25,
            logOnly: false,
            autoPause: true,
            trace: false,
            traceLimit: 75,
          }),
        ]
      : []),
  ],
};
