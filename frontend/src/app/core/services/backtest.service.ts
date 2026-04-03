import { Injectable, inject } from '@angular/core';
import { HttpClient, HttpParams } from '@angular/common/http';
import { Observable } from 'rxjs';
import { map } from 'rxjs/operators';
import {
  BacktestJob,
  BacktestResult,
  BacktestTradesPage,
  SubmitBacktestRequest,
  jobFromApi,
  resultFromApi,
  tradesPageFromApi,
} from '../../shared/models/backtest.model';

@Injectable({ providedIn: 'root' })
export class BacktestService {
  private readonly http = inject(HttpClient);
  private readonly base = '/api/v1/backtests';

  submit(req: SubmitBacktestRequest): Observable<{ job_id: string; status: string }> {
    return this.http.post<{ job_id: string; status: string }>(this.base, req);
  }

  list(opts?: {
    strategy_id?: string;
    status?: string;
    limit?: number;
    offset?: number;
  }): Observable<BacktestJob[]> {
    let params = new HttpParams();
    if (opts?.strategy_id) params = params.set('strategy_id', opts.strategy_id);
    if (opts?.status) params = params.set('status', opts.status);
    if (opts?.limit != null) params = params.set('limit', String(opts.limit));
    if (opts?.offset != null) params = params.set('offset', String(opts.offset));
    return this.http
      .get<Record<string, unknown>[]>(this.base, { params })
      .pipe(map((items) => items.map(jobFromApi)));
  }

  getStatus(jobId: string): Observable<BacktestJob> {
    return this.http
      .get<Record<string, unknown>>(`${this.base}/${jobId}`)
      .pipe(map(jobFromApi));
  }

  getResult(jobId: string): Observable<BacktestResult> {
    return this.http
      .get<Record<string, unknown>>(`${this.base}/${jobId}/results`)
      .pipe(map(resultFromApi));
  }

  getTrades(
    jobId: string,
    opts?: { limit?: number; offset?: number; symbol?: string }
  ): Observable<BacktestTradesPage> {
    let params = new HttpParams();
    if (opts?.limit != null) params = params.set('limit', String(opts.limit));
    if (opts?.offset != null) params = params.set('offset', String(opts.offset));
    if (opts?.symbol) params = params.set('symbol', opts.symbol);
    return this.http
      .get<Record<string, unknown>>(`${this.base}/${jobId}/trades`, { params })
      .pipe(map(tradesPageFromApi));
  }

  cancel(jobId: string): Observable<{ job_id: string; status: string }> {
    return this.http.post<{ job_id: string; status: string }>(
      `${this.base}/${jobId}/cancel`,
      null
    );
  }
}
