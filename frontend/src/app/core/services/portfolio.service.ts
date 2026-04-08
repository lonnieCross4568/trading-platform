import { Injectable, inject } from '@angular/core';
import { HttpClient } from '@angular/common/http';
import { Observable } from 'rxjs';
import { map } from 'rxjs/operators';
import {
  PortfolioSummary,
  portfolioSummaryFromApi,
} from '../../shared/models/portfolio.model';
import {
  StrategyRuntimeFill,
  StrategyRuntimeSnapshot,
  strategyRuntimeFillFromApi,
  strategyRuntimeSnapshotFromApi,
} from '../../shared/models/strategy-runtime.model';

@Injectable({ providedIn: 'root' })
export class PortfolioService {
  private readonly http = inject(HttpClient);
  private readonly base = '/api/v1/portfolio';

  getSummary(): Observable<PortfolioSummary> {
    return this.http
      .get<Record<string, unknown>>(`${this.base}/summary`)
      .pipe(map(portfolioSummaryFromApi));
  }

  getSessionSnapshots(sessionId: string, limit = 180): Observable<StrategyRuntimeSnapshot[]> {
    return this.http
      .get<Record<string, unknown>[]>(`${this.base}/sessions/${sessionId}/snapshots`, {
        params: { limit },
      })
      .pipe(map((rows) => rows.map((row) => strategyRuntimeSnapshotFromApi(row))));
  }

  getSessionTrades(sessionId: string, limit = 50): Observable<StrategyRuntimeFill[]> {
    return this.http
      .get<Record<string, unknown>[]>(`${this.base}/sessions/${sessionId}/trades`, {
        params: { limit },
      })
      .pipe(map((rows) => rows.map((row) => strategyRuntimeFillFromApi(row))));
  }
}
