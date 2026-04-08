import { Injectable, inject } from '@angular/core';
import { HttpClient, HttpParams } from '@angular/common/http';
import { Observable } from 'rxjs';
import { map } from 'rxjs/operators';
import {
  OptimizationRunHistory,
  optimizationRunHistoryFromApi,
} from '../../shared/models/optimization-history.model';

@Injectable({ providedIn: 'root' })
export class OptimizationHistoryService {
  private readonly http = inject(HttpClient);
  private readonly base = '/api/v1/ai';

  listStrategyHistory(
    strategyId: string,
    opts?: { strategyVersionId?: string; limit?: number },
  ): Observable<OptimizationRunHistory[]> {
    let params = new HttpParams();
    if (opts?.strategyVersionId) {
      params = params.set('strategy_version_id', opts.strategyVersionId);
    }
    if (opts?.limit != null) {
      params = params.set('limit', String(opts.limit));
    }

    return this.http
      .get<Record<string, unknown>[]>(`${this.base}/optimization-history/${strategyId}`, { params })
      .pipe(map((items) => items.map(optimizationRunHistoryFromApi)));
  }
}
