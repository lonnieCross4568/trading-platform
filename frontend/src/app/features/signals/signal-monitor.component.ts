import { CommonModule } from '@angular/common';
import { ChangeDetectionStrategy, Component, computed, inject } from '@angular/core';
import { toSignal } from '@angular/core/rxjs-interop';
import { ChartData } from 'chart.js';
import { catchError, combineLatest, forkJoin, map, of, shareReplay, switchMap, timer } from 'rxjs';
import { AiRecommendationService } from '../../core/services/ai-recommendation.service';
import { StrategyRuntimeService } from '../../core/services/strategy-runtime.service';
import { StrategyService } from '../../core/services/strategy.service';
import { AIRecommendation } from '../../shared/models/ai-recommendation.model';
import { Strategy } from '../../shared/models/strategy.model';
import { StrategyRebalancePreview } from '../../shared/models/strategy-rebalance-preview.model';
import { StrategyRuntimeStatus } from '../../shared/models/strategy-runtime.model';
import { ChartCardComponent } from '../../shared/ui/chart-card.component';
import {
  DataTableColumn,
  DataTableComponent,
} from '../../shared/ui/data-table.component';
import { MetricCardComponent } from '../../shared/ui/metric-card.component';
import { StatusPillComponent } from '../../shared/ui/status-pill.component';

type MonitorSignalRow = {
  id: string;
  symbol: string;
  direction: string;
  strategy: string;
  regime: string;
  confidence: number;
  eta: string;
  status: string;
};

type MonitorAlertRow = {
  id: string;
  title: string;
  detail: string;
  severity: 'warning' | 'risk' | 'info';
  time: string;
};

type SignalMonitorState = {
  signals: MonitorSignalRow[];
  alerts: MonitorAlertRow[];
  recommendations: AIRecommendation[];
};

@Component({
  selector: 'app-signal-monitor',
  standalone: true,
  imports: [
    CommonModule,
    ChartCardComponent,
    DataTableComponent,
    MetricCardComponent,
    StatusPillComponent,
  ],
  template: `
    <div class="page-shell">
      <section class="page-header">
        <div>
          <p class="page-header__eyebrow">Execution</p>
          <h1 class="page-header__title">Signal Monitor</h1>
          <p class="page-header__description">
            Centralize live rebalance signals, pending AI review, and runtime
            alerts so the desk can triage actionable events without losing risk
            context.
          </p>
        </div>
      </section>

      <section class="metric-grid">
        <app-metric-card
          label="Live Signals"
          [value]="signalRows().length.toString()"
          caption="Current runtime + rebalance queue"
          [delta]="liveSignalDelta()"
          [deltaTone]="signalRows().length > 0 ? 'positive' : 'neutral'"
          icon="signal"
        ></app-metric-card>
        <app-metric-card
          label="Average Confidence"
          [value]="averageConfidenceValue()"
          caption="Rank-derived signal conviction"
          [delta]="averageConfidenceDelta()"
          [deltaTone]="averageConfidence() >= 0.6 ? 'positive' : averageConfidence() > 0 ? 'neutral' : 'negative'"
          icon="spark"
        ></app-metric-card>
        <app-metric-card
          label="AI Reviews Pending"
          [value]="recommendationCount().toString()"
          caption="Pending recommendations awaiting action"
          [delta]="aiReviewDelta()"
          [deltaTone]="recommendationCount() > 0 ? 'negative' : 'neutral'"
          icon="strategy"
        ></app-metric-card>
        <app-metric-card
          label="Alert Pressure"
          [value]="alertRows().length.toString()"
          caption="Guardrail, broker, and preview alerts"
          [delta]="alertPressureDelta()"
          [deltaTone]="riskAlertCount() > 0 ? 'negative' : warningAlertCount() > 0 ? 'neutral' : 'positive'"
          icon="alert"
        ></app-metric-card>
      </section>

      <section class="content-grid">
        <div class="signal-table">
          <app-data-table
            title="Live Signal Queue"
            subtitle="Confidence-ranked queue for active review."
            [columns]="signalColumns"
            [rows]="signalRows()"
            [pageSize]="8"
            [filterKeys]="['symbol', 'strategy', 'regime', 'status']"
            emptyTitle="No live signals yet"
            emptyDescription="Signals will appear here when runtime strategies publish actionable rebalance targets."
          ></app-data-table>
        </div>

        <div class="signal-chart">
          <app-chart-card
            title="Conviction by Strategy"
            subtitle="Average confidence across the live signal queue"
            type="bar"
            [data]="confidenceChartData()"
            height="18rem"
          ></app-chart-card>
        </div>

        <div class="signal-alerts surface-card">
          <div class="section-heading">
            <h3 class="section-heading__title">Alert Stream</h3>
            <span class="section-heading__meta">Latest runtime context</span>
          </div>

          @if (alertRows().length > 0) {
            <div class="alert-stream">
              @for (alert of alertRows(); track alert.id) {
                <article class="alert-item">
                  <div>
                    <h4>{{ alert.title }}</h4>
                    <p>{{ alert.detail }}</p>
                  </div>
                  <div class="alert-item__meta">
                    <app-status-pill [value]="alert.severity"></app-status-pill>
                    <span>{{ alert.time }}</span>
                  </div>
                </article>
              }
            </div>
          } @else {
            <div class="signal-empty">
              <h4>No escalated runtime alerts</h4>
              <p>The monitor will surface broker issues, guardrail blocks, and preview notes here as they happen.</p>
            </div>
          }
        </div>
      </section>
    </div>
  `,
  styles: [`
    .signal-table {
      grid-column: span 8;
    }

    .signal-chart,
    .signal-alerts {
      grid-column: span 4;
    }

    .signal-alerts {
      padding: 1.2rem 1.25rem;
    }

    .alert-stream {
      display: flex;
      flex-direction: column;
      gap: 0.9rem;
    }

    .alert-item {
      background: color-mix(in srgb, var(--surface-4) 72%, transparent);
      border: 1px solid var(--border-subtle);
      border-radius: var(--radius-md);
      display: flex;
      gap: 1rem;
      justify-content: space-between;
      padding: 0.95rem;
    }

    .alert-item h4 {
      font-size: 0.92rem;
      margin: 0;
    }

    .alert-item p,
    .signal-empty p {
      color: var(--text-muted);
      font-size: 0.82rem;
      line-height: 1.55;
      margin-top: 0.35rem;
    }

    .alert-item__meta {
      align-items: flex-end;
      display: flex;
      flex-direction: column;
      gap: 0.5rem;
      white-space: nowrap;
    }

    .alert-item__meta span {
      color: var(--text-soft);
      font-size: 0.74rem;
    }

    .signal-empty {
      align-items: flex-start;
      background: color-mix(in srgb, var(--surface-4) 72%, transparent);
      border: 1px dashed var(--border-subtle);
      border-radius: var(--radius-md);
      display: flex;
      flex-direction: column;
      gap: 0.3rem;
      padding: 1rem;
    }

    .signal-empty h4 {
      color: var(--text-strong);
      font-size: 0.92rem;
      margin: 0;
    }

    @media (max-width: 1200px) {
      .signal-table,
      .signal-chart,
      .signal-alerts {
        grid-column: span 12;
      }
    }
  `],
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class SignalMonitorComponent {
  private readonly strategyService = inject(StrategyService);
  private readonly strategyRuntimeService = inject(StrategyRuntimeService);
  private readonly aiRecommendationService = inject(AiRecommendationService);
  private readonly percentFormatter = new Intl.NumberFormat('en-US', {
    maximumFractionDigits: 0,
    minimumFractionDigits: 0,
  });
  private readonly relativeTimeFormatter = new Intl.RelativeTimeFormat('en-US', {
    numeric: 'auto',
  });

  private readonly monitorState = toSignal(
    timer(0, 30000).pipe(
      switchMap(() =>
        this.strategyService.list().pipe(
          catchError(() => of([] as Strategy[])),
          switchMap((strategies) => {
            const activeStrategies = strategies.filter((strategy) => strategy.status === 'active');
            return combineLatest({
              sessions: this.strategyRuntimeService.getLiveSessions().pipe(
                catchError(() => of([])),
              ),
              recommendations: this.aiRecommendationService.listRecommendations({
                status: 'pending',
                limit: 24,
              }).pipe(
                catchError(() => of([])),
              ),
            }).pipe(
              switchMap(({ sessions, recommendations }) => {
                const strategyIds = [...new Set(sessions.map((session) => session.strategyId).filter(Boolean))];
                const momentumStrategyIds = activeStrategies
                  .filter((strategy) => strategy.type === 'momentum')
                  .map((strategy) => strategy.id);
                const statuses$ = strategyIds.length
                  ? forkJoin(
                      strategyIds.map((strategyId) =>
                        this.strategyRuntimeService.getStrategyStatus(strategyId).pipe(
                          catchError(() => of(null)),
                        ),
                      ),
                    ).pipe(
                      map((statuses) =>
                        statuses.filter((status): status is StrategyRuntimeStatus => status !== null),
                      ),
                    )
                  : of([] as StrategyRuntimeStatus[]);
                const previews$ = momentumStrategyIds.length
                  ? forkJoin(
                      momentumStrategyIds.map((strategyId) =>
                        this.strategyRuntimeService.getRebalancePreview(strategyId).pipe(
                          catchError(() => of(null)),
                        ),
                      ),
                    ).pipe(
                      map((previews) =>
                        previews.filter((preview): preview is StrategyRebalancePreview => preview !== null),
                      ),
                    )
                  : of([] as StrategyRebalancePreview[]);

                return combineLatest({
                  statuses: statuses$,
                  previews: previews$,
                }).pipe(
                  map(({ statuses, previews }) =>
                    this.buildMonitorState(activeStrategies, statuses, previews, recommendations),
                  ),
                );
              }),
            );
          }),
        ),
      ),
      shareReplay({ bufferSize: 1, refCount: true }),
    ),
    {
      initialValue: {
        signals: [],
        alerts: [],
        recommendations: [],
      } as SignalMonitorState,
    },
  );

  readonly signalColumns: DataTableColumn[] = [
    { key: 'symbol', label: 'Symbol', sortable: true },
    { key: 'direction', label: 'Side' },
    { key: 'strategy', label: 'Strategy' },
    { key: 'regime', label: 'Regime' },
    { key: 'confidence', label: 'Confidence', type: 'percent', percentScale: 'fraction', align: 'right', sortable: true },
    { key: 'eta', label: 'ETA', align: 'right' },
    { key: 'status', label: 'Status', type: 'status' },
  ];

  readonly signalRows = computed(() => this.monitorState().signals);
  readonly alertRows = computed(() => this.monitorState().alerts);
  readonly recommendationCount = computed(() => this.monitorState().recommendations.length);
  readonly averageConfidence = computed(() => {
    const rows = this.signalRows();
    if (!rows.length) {
      return 0;
    }
    return rows.reduce((total, row) => total + row.confidence, 0) / rows.length;
  });
  readonly riskAlertCount = computed(
    () => this.alertRows().filter((alert) => alert.severity === 'risk').length,
  );
  readonly warningAlertCount = computed(
    () => this.alertRows().filter((alert) => alert.severity === 'warning').length,
  );
  readonly confidenceChartData = computed<ChartData<'bar'>>(() => {
    const grouped = new Map<string, { total: number; count: number }>();
    for (const row of this.signalRows()) {
      const current = grouped.get(row.strategy) ?? { total: 0, count: 0 };
      current.total += row.confidence;
      current.count += 1;
      grouped.set(row.strategy, current);
    }

    const labels = [...grouped.keys()];
    const data = labels.map((label) => {
      const entry = grouped.get(label);
      return entry && entry.count > 0 ? Number((entry.total / entry.count * 100).toFixed(1)) : 0;
    });

    return {
      labels,
      datasets: [
        {
          data,
          backgroundColor: ['#39c6df', '#5fe2a1', '#f7bf53', '#ff7f8f', '#7bdff2', '#8ba0ff'],
          borderRadius: 10,
        },
      ],
    };
  });

  liveSignalDelta(): string {
    const queued = this.signalRows().filter((row) => row.status === 'queued').length;
    return queued > 0
      ? `${queued} ready for review`
      : 'No queued rebalance actions';
  }

  averageConfidenceValue(): string {
    return `${this.percentFormatter.format(this.averageConfidence() * 100)}%`;
  }

  averageConfidenceDelta(): string {
    const rows = this.signalRows();
    if (!rows.length) {
      return 'Waiting for runtime signals';
    }
    const liveCount = rows.filter((row) => row.status === 'live').length;
    return `${liveCount} already in-book targets`;
  }

  aiReviewDelta(): string {
    return this.recommendationCount() > 0
      ? `${this.recommendationCount()} pending recommendation${this.recommendationCount() === 1 ? '' : 's'}`
      : 'No AI reviews waiting';
  }

  alertPressureDelta(): string {
    if (this.riskAlertCount() > 0) {
      return `${this.riskAlertCount()} risk-critical`;
    }
    if (this.warningAlertCount() > 0) {
      return `${this.warningAlertCount()} advisory`;
    }
    return 'No active escalations';
  }

  private buildMonitorState(
    strategies: Strategy[],
    statuses: StrategyRuntimeStatus[],
    previews: StrategyRebalancePreview[],
    recommendations: AIRecommendation[],
  ): SignalMonitorState {
    const strategiesById = new Map(strategies.map((strategy) => [strategy.id, strategy]));
    const statusesByStrategyId = new Map(statuses.map((status) => [status.strategyId, status]));
    return {
      signals: this.buildSignalRows(previews, strategiesById),
      alerts: this.buildAlertRows(previews, statusesByStrategyId, strategiesById, recommendations),
      recommendations,
    };
  }

  private buildSignalRows(
    previews: StrategyRebalancePreview[],
    strategiesById: Map<string, Strategy>,
  ): MonitorSignalRow[] {
    const rows: MonitorSignalRow[] = [];
    const seen = new Set<string>();

    for (const preview of previews) {
      const strategyName = strategiesById.get(preview.strategyId)?.name ?? 'Momentum';
      const targetBySymbol = new Map(preview.targets.map((target) => [target.symbol, target]));

      for (const order of preview.suggestedOrders) {
        const target = targetBySymbol.get(order.symbol);
        const confidence = target
          ? this.rankConfidence(target.rank, preview.rankedUniverseSize)
          : 0.55;
        const id = `${preview.strategyId}-${order.symbol}-${order.side}-queued`;
        if (seen.has(id)) {
          continue;
        }
        seen.add(id);
        rows.push({
          id,
          symbol: order.symbol,
          direction: order.side.trim().toLowerCase() === 'sell' ? 'Short' : 'Long',
          strategy: strategyName,
          confidence,
          regime: this.formatSignalReason(order.reason),
          eta: preview.hasOpenOrders ? 'Await fills' : 'Ready now',
          status: 'queued',
        });
      }

      for (const target of preview.targets) {
        const id = `${preview.strategyId}-${target.symbol}-target`;
        if (seen.has(id)) {
          continue;
        }
        seen.add(id);
        rows.push({
          id,
          symbol: target.symbol,
          direction: 'Long',
          strategy: strategyName,
          confidence: this.rankConfidence(target.rank, preview.rankedUniverseSize),
          regime: preview.rebalanceMonth
            ? `Rotation ${preview.rebalanceMonth}`
            : 'Monthly rotation',
          eta: target.currentQuantity > 0 ? 'In book' : 'Next rotation',
          status: target.currentQuantity > 0 ? 'live' : 'monitoring',
        });
      }
    }

    const statusRank: Record<string, number> = {
      queued: 0,
      live: 1,
      monitoring: 2,
    };
    return rows
      .sort((left, right) => {
        const statusDelta = (statusRank[left.status] ?? 9) - (statusRank[right.status] ?? 9);
        if (statusDelta !== 0) {
          return statusDelta;
        }
        return right.confidence - left.confidence;
      })
      .slice(0, 16);
  }

  private buildAlertRows(
    previews: StrategyRebalancePreview[],
    statusesByStrategyId: Map<string, StrategyRuntimeStatus>,
    strategiesById: Map<string, Strategy>,
    recommendations: AIRecommendation[],
  ): MonitorAlertRow[] {
    const rows: Array<MonitorAlertRow & { severityRank: number; timeRank: number }> = [];

    for (const [strategyId, status] of statusesByStrategyId.entries()) {
      const strategyName = strategiesById.get(strategyId)?.name ?? 'Strategy';
      if (status.brokerError) {
        rows.push({
          id: `broker-${strategyId}`,
          title: `${strategyName}: broker runtime degraded`,
          detail: status.brokerError,
          severity: 'risk',
          time: this.formatRelativeTime(status.session?.startedAt),
          severityRank: 0,
          timeRank: this.parseTimestamp(status.session?.startedAt),
        });
      }

      const blockingReasons = status.riskState.blockingReasons;
      if (blockingReasons.length > 0) {
        const severe = blockingReasons.some((reason) =>
          ['manual_kill_switch', 'catastrophe_stop', 'max_drawdown', 'broker_error'].includes(reason),
        );
        rows.push({
          id: `guardrail-${strategyId}`,
          title: `${strategyName}: guardrails are active`,
          detail: `Approval is blocked by ${blockingReasons.join(', ')}.`,
          severity: severe ? 'risk' : 'warning',
          time: this.formatRelativeTime(status.session?.startedAt),
          severityRank: severe ? 0 : 1,
          timeRank: this.parseTimestamp(status.session?.startedAt),
        });
      }
    }

    for (const preview of previews) {
      const strategyName = strategiesById.get(preview.strategyId)?.name ?? 'Momentum';
      if (preview.notes.length > 0 || preview.missingSymbols.length > 0) {
        const detailParts = [...preview.notes];
        if (preview.missingSymbols.length > 0) {
          detailParts.push(`Missing symbols: ${preview.missingSymbols.join(', ')}.`);
        }
        rows.push({
          id: `preview-note-${preview.strategyId}`,
          title: `${strategyName}: rebalance preview needs review`,
          detail: detailParts.join(' '),
          severity: 'warning',
          time: this.formatRelativeTime(preview.snapshotTimestamp),
          severityRank: 1,
          timeRank: this.parseTimestamp(preview.snapshotTimestamp),
        });
      } else if (preview.suggestedOrders.length > 0 && !preview.hasOpenOrders) {
        rows.push({
          id: `preview-ready-${preview.strategyId}`,
          title: `${strategyName}: rebalance actions ready`,
          detail: `${preview.suggestedOrders.length} suggested order${preview.suggestedOrders.length === 1 ? '' : 's'} are ready for review.`,
          severity: 'info',
          time: this.formatRelativeTime(preview.snapshotTimestamp),
          severityRank: 2,
          timeRank: this.parseTimestamp(preview.snapshotTimestamp),
        });
      }
    }

    const recommendationCounts = new Map<string, number>();
    let latestRecommendationTimestamp = 0;
    for (const recommendation of recommendations) {
      recommendationCounts.set(
        recommendation.strategyId,
        (recommendationCounts.get(recommendation.strategyId) ?? 0) + 1,
      );
      latestRecommendationTimestamp = Math.max(
        latestRecommendationTimestamp,
        this.parseTimestamp(recommendation.createdAt),
      );
    }

    for (const [strategyId, count] of recommendationCounts.entries()) {
      const strategyName = strategiesById.get(strategyId)?.name ?? 'Strategy';
      rows.push({
        id: `recommendation-${strategyId}`,
        title: `${strategyName}: AI review queue is building`,
        detail: `${count} recommendation${count === 1 ? '' : 's'} are still pending approval or rejection.`,
        severity: count > 2 ? 'warning' : 'info',
        time: this.formatRelativeTime(new Date(latestRecommendationTimestamp).toISOString()),
        severityRank: count > 2 ? 1 : 2,
        timeRank: latestRecommendationTimestamp,
      });
    }

    return rows
      .sort((left, right) => {
        const severityDelta = left.severityRank - right.severityRank;
        if (severityDelta !== 0) {
          return severityDelta;
        }
        return right.timeRank - left.timeRank;
      })
      .slice(0, 10)
      .map(({ severityRank: _severityRank, timeRank: _timeRank, ...row }) => row);
  }

  private rankConfidence(rank: number, rankedUniverseSize: number): number {
    const safeRank = Number.isFinite(rank) && rank > 0 ? rank : rankedUniverseSize;
    const safeUniverse = Number.isFinite(rankedUniverseSize) && rankedUniverseSize > 0 ? rankedUniverseSize : 1;
    const percentile = Math.max(0, 1 - (safeRank - 1) / safeUniverse);
    return Number(Math.min(0.95, 0.55 + percentile * 0.35).toFixed(2));
  }

  private formatSignalReason(reason: string): string {
    return reason
      .replace(/_/g, ' ')
      .replace(/\b\w/g, (match) => match.toUpperCase());
  }

  private formatRelativeTime(value: string | null | undefined): string {
    const timestamp = this.parseTimestamp(value);
    if (!timestamp) {
      return 'Just now';
    }
    const deltaMinutes = Math.round((timestamp - Date.now()) / 60000);
    if (Math.abs(deltaMinutes) < 60) {
      return this.relativeTimeFormatter.format(deltaMinutes, 'minute');
    }
    const deltaHours = Math.round(deltaMinutes / 60);
    if (Math.abs(deltaHours) < 24) {
      return this.relativeTimeFormatter.format(deltaHours, 'hour');
    }
    return this.relativeTimeFormatter.format(Math.round(deltaHours / 24), 'day');
  }

  private parseTimestamp(value: string | null | undefined): number {
    const timestamp = Date.parse(String(value ?? ''));
    return Number.isNaN(timestamp) ? 0 : timestamp;
  }
}
