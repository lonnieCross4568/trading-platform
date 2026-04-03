import { Injectable, inject } from '@angular/core';
import { HttpClient, HttpParams } from '@angular/common/http';
import { Observable } from 'rxjs';
import { map } from 'rxjs/operators';
import { Strategy, StrategyVersion } from '../../shared/models/strategy.model';

interface CreateStrategyPayload {
  name: string;
  type: string;
  description: string;
  config: Record<string, unknown>;
  tags: string[];
}

interface UpdateStrategyPayload {
  config: Record<string, unknown>;
  change_summary: string;
}

interface ApiStrategy {
  id: string;
  name: string;
  type: string;
  description: string;
  status: string;
  current_version_id: string | null;
  tags: string[];
  created_at: string;
  updated_at: string;
  config?: Record<string, unknown>;
}

interface ApiStrategyVersion {
  id: string;
  strategy_id: string;
  version: number;
  config: Record<string, unknown>;
  config_hash: string;
  change_summary: string;
  created_at: string;
  created_by: string;
}

function mapStrategy(api: ApiStrategy): Strategy {
  return {
    id: api.id,
    name: api.name,
    type: api.type as Strategy['type'],
    description: api.description,
    status: api.status as Strategy['status'],
    currentVersionId: api.current_version_id ?? undefined,
    tags: api.tags,
    createdAt: api.created_at,
    updatedAt: api.updated_at,
    userId: '',
    config: api.config,
  };
}

function mapVersion(api: ApiStrategyVersion): StrategyVersion {
  return {
    id: api.id,
    strategyId: api.strategy_id,
    version: api.version,
    config: api.config as unknown as StrategyVersion['config'],
    parameters: [],
    configHash: api.config_hash,
    changeSummary: api.change_summary,
    createdAt: api.created_at,
    createdBy: api.created_by,
  };
}

@Injectable({ providedIn: 'root' })
export class StrategyService {
  private readonly http = inject(HttpClient);
  private readonly base = '/api/v1/strategies';

  list(): Observable<Strategy[]> {
    return this.http.get<ApiStrategy[]>(this.base).pipe(
      map((items) => items.map(mapStrategy))
    );
  }

  get(id: string): Observable<Strategy> {
    return this.http.get<ApiStrategy>(`${this.base}/${id}`).pipe(map(mapStrategy));
  }

  create(payload: CreateStrategyPayload): Observable<Strategy> {
    return this.http.post<ApiStrategy>(this.base, payload).pipe(map(mapStrategy));
  }

  update(id: string, payload: UpdateStrategyPayload): Observable<{ versionId: string; configHash: string; version: number }> {
    return this.http.put<{ version_id: string; config_hash: string; version: number }>(`${this.base}/${id}`, payload).pipe(
      map((r) => ({ versionId: r.version_id, configHash: r.config_hash, version: r.version }))
    );
  }

  listVersions(id: string): Observable<StrategyVersion[]> {
    return this.http.get<ApiStrategyVersion[]>(`${this.base}/${id}/versions`).pipe(
      map((items) => items.map(mapVersion))
    );
  }

  activate(strategyId: string, versionId: string): Observable<void> {
    return this.http.post<void>(`${this.base}/${strategyId}/activate`, null, {
      params: new HttpParams().set('version_id', versionId),
    });
  }

  delete(id: string): Observable<void> {
    return this.http.delete<void>(`${this.base}/${id}`);
  }

  clone(strategyId: string, newName: string): Observable<Strategy> {
    return this.http.post<ApiStrategy>(`${this.base}/${strategyId}/clone`, null, {
      params: new HttpParams().set('new_name', newName),
    }).pipe(map(mapStrategy));
  }
}
