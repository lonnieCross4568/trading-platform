import { Injectable, inject } from '@angular/core';
import { HttpClient } from '@angular/common/http';
import { Observable, tap } from 'rxjs';
import { map } from 'rxjs/operators';
import { WorkspaceSettings, workspaceSettingsFromApi } from '../../shared/models/workspace-settings.model';

@Injectable({ providedIn: 'root' })
export class WorkspaceSettingsService {
  private readonly http = inject(HttpClient);
  private readonly base = '/api/v1/live/workspace';
  private readonly cacheKey = 'vectoralpha.workspace-preferences';

  getPreferences(): Observable<WorkspaceSettings> {
    return this.http
      .get<Record<string, unknown>>(`${this.base}/preferences`)
      .pipe(
        map((response) => workspaceSettingsFromApi((response['preferences'] as Record<string, unknown> | null | undefined) ?? null)),
        tap((preferences) => this.persistCache(preferences)),
      );
  }

  updatePreferences(preferences: WorkspaceSettings): Observable<WorkspaceSettings> {
    return this.http
      .put<Record<string, unknown>>(`${this.base}/preferences`, {
        default_landing: preferences.defaultLanding,
        density: preferences.density,
        chart_preset: preferences.chartPreset,
        theme_preference: preferences.themePreference,
        notifications: {
          risk: preferences.notifications.risk,
          execution: preferences.notifications.execution,
          ai: preferences.notifications.ai,
          reports: preferences.notifications.reports,
        },
      })
      .pipe(
        map((response) => workspaceSettingsFromApi((response['preferences'] as Record<string, unknown> | null | undefined) ?? null)),
        tap((nextPreferences) => this.persistCache(nextPreferences)),
      );
  }

  updateWatchlist(watchSymbols: string[]): Observable<string[]> {
    return this.http
      .put<Record<string, unknown>>(`${this.base}/watchlist`, {
        watch_symbols: watchSymbols,
      })
      .pipe(
        map((response) => {
          const rawSymbols = (response['watch_symbols'] as unknown[] | null | undefined) ?? [];
          return rawSymbols
            .map((raw) => String(raw ?? '').trim().toUpperCase())
            .filter((symbol, index, array) => symbol.length > 0 && array.indexOf(symbol) === index);
        }),
        tap((symbols) => {
          const cached = this.getCachedPreferences();
          if (!cached) {
            return;
          }
          this.persistCache({
            ...cached,
            watchSymbols: symbols,
          });
        }),
      );
  }

  getCachedPreferences(): WorkspaceSettings | null {
    try {
      const raw = globalThis.localStorage?.getItem(this.cacheKey);
      if (!raw) {
        return null;
      }
      return workspaceSettingsFromApi(JSON.parse(raw) as Record<string, unknown>);
    } catch {
      return null;
    }
  }

  private persistCache(preferences: WorkspaceSettings): void {
    try {
      globalThis.localStorage?.setItem(this.cacheKey, JSON.stringify({
        id: preferences.id,
        default_landing: preferences.defaultLanding,
        density: preferences.density,
        chart_preset: preferences.chartPreset,
        theme_preference: preferences.themePreference,
        watch_symbols: preferences.watchSymbols,
        notifications: preferences.notifications,
        updated_at: preferences.updatedAt,
      }));
    } catch {
      // Ignore storage failures; server remains the source of truth.
    }
  }
}
