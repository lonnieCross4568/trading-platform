import { APP_INITIALIZER, ApplicationConfig, inject, isDevMode } from '@angular/core';
import { provideRouter } from '@angular/router';
import { provideHttpClient, withInterceptors } from '@angular/common/http';
import { provideAnimations } from '@angular/platform-browser/animations';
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
import { loadCurrentUser } from './store/auth/auth.actions';

function initAuth(): () => void {
  const store = inject(Store);
  const tokenService = inject(TokenService);
  return () => {
    if (tokenService.getToken()) {
      store.dispatch(loadCurrentUser());
    }
  };
}

export const appConfig: ApplicationConfig = {
  providers: [
    provideRouter(routes),
    provideHttpClient(withInterceptors([authInterceptor])),
    provideAnimations(),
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
    ...(isDevMode()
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
