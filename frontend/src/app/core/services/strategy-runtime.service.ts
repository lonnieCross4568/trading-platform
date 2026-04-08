import { Injectable, inject } from '@angular/core';
import { HttpClient } from '@angular/common/http';
import { Observable } from 'rxjs';
import { map } from 'rxjs/operators';
import {
  StrategyAlertDelivery,
  StrategyAlertTestResult,
  StrategyRuntimeGuardrails,
  StrategyOperatorJournalEntry,
  StrategyRuntimeSession,
  StrategyRuntimeStatus,
  strategyAlertDeliveryHistoryFromApi,
  strategyAlertTestResultFromApi,
  strategyOperatorJournalFromApi,
  strategyRuntimeGuardrailsFromApi,
  strategyRuntimeStatusFromApi,
  strategyRuntimeSessionFromApi,
} from '../../shared/models/strategy-runtime.model';
import {
  StrategyRebalancePlan,
  strategyRebalancePlanResponseFromApi,
} from '../../shared/models/strategy-rebalance-plan.model';
import {
  StrategyRebalancePreview,
  strategyRebalancePreviewFromApi,
} from '../../shared/models/strategy-rebalance-preview.model';

@Injectable({ providedIn: 'root' })
export class StrategyRuntimeService {
  private readonly http = inject(HttpClient);
  private readonly base = '/api/v1/live';

  getStrategyStatus(strategyId: string): Observable<StrategyRuntimeStatus> {
    return this.http
      .get<Record<string, unknown>>(`${this.base}/strategies/${strategyId}/status`)
      .pipe(map(strategyRuntimeStatusFromApi));
  }

  getLiveSessions(): Observable<StrategyRuntimeSession[]> {
    return this.http
      .get<Record<string, unknown>[]>(`${this.base}/sessions`)
      .pipe(
        map((rows) =>
          rows
            .map((row) => strategyRuntimeSessionFromApi(row))
            .filter((session): session is StrategyRuntimeSession => session !== null),
        ),
      );
  }

  getRebalancePreview(strategyId: string): Observable<StrategyRebalancePreview> {
    return this.http
      .get<Record<string, unknown>>(`${this.base}/strategies/${strategyId}/rebalance-preview`)
      .pipe(map(strategyRebalancePreviewFromApi));
  }

  getRebalancePlan(strategyId: string): Observable<StrategyRebalancePlan | null> {
    return this.http
      .get<Record<string, unknown>>(`${this.base}/strategies/${strategyId}/rebalance-plan`)
      .pipe(map(strategyRebalancePlanResponseFromApi));
  }

  sendSystemTestAlert(): Observable<StrategyAlertTestResult> {
    return this.http
      .post<Record<string, unknown>>(`${this.base}/alerts/test`, {})
      .pipe(map(strategyAlertTestResultFromApi));
  }

  sendTestAlert(strategyId: string): Observable<StrategyAlertTestResult> {
    return this.http
      .post<Record<string, unknown>>(`${this.base}/strategies/${strategyId}/alerts/test`, {})
      .pipe(map(strategyAlertTestResultFromApi));
  }

  stageRebalancePlan(strategyId: string): Observable<StrategyRebalancePlan | null> {
    return this.http
      .post<Record<string, unknown>>(`${this.base}/strategies/${strategyId}/rebalance-stage`, {})
      .pipe(map(strategyRebalancePlanResponseFromApi));
  }

  approveRebalancePlan(planId: string): Observable<StrategyRebalancePlan | null> {
    return this.http
      .post<Record<string, unknown>>(`${this.base}/rebalance-plans/${planId}/approve`, {})
      .pipe(map(strategyRebalancePlanResponseFromApi));
  }

  rejectRebalancePlan(planId: string, reason?: string): Observable<StrategyRebalancePlan | null> {
    return this.http
      .post<Record<string, unknown>>(`${this.base}/rebalance-plans/${planId}/reject`, {
        reason: reason?.trim() || undefined,
      })
      .pipe(map(strategyRebalancePlanResponseFromApi));
  }

  updateGuardrails(
    strategyId: string,
    body: StrategyRuntimeGuardrails,
  ): Observable<StrategyRuntimeGuardrails> {
    return this.http
      .put<Record<string, unknown>>(`${this.base}/strategies/${strategyId}/guardrails`, {
        catastrophe_stop_pct: body.catastropheStopPct,
        max_strategy_drawdown_pct: body.maxStrategyDrawdownPct,
        block_approval_on_broker_error: body.blockApprovalOnBrokerError,
        block_approval_with_open_orders: body.blockApprovalWithOpenOrders,
        block_after_hours_equity_rebalance: body.blockAfterHoursEquityRebalance,
        require_rebalance_confirmation: body.requireRebalanceConfirmation,
        review_month_open_drift: body.reviewMonthOpenDrift,
        auto_stage_rebalance_plans: body.autoStageRebalancePlans,
        auto_pause_on_breach: body.autoPauseOnBreach,
        kill_switch_active: body.killSwitchActive,
      })
      .pipe(map((response) => strategyRuntimeGuardrailsFromApi((response['guardrails'] as Record<string, unknown> | null | undefined) ?? null)));
  }

  getAlertDeliveryHistory(limit = 20): Observable<StrategyAlertDelivery[]> {
    return this.http
      .get<Record<string, unknown>>(`${this.base}/alerts/history`, {
        params: { limit },
      })
      .pipe(map(strategyAlertDeliveryHistoryFromApi));
  }

  getOperatorJournal(strategyId: string, limit = 20): Observable<StrategyOperatorJournalEntry[]> {
    return this.http
      .get<Record<string, unknown>>(`${this.base}/strategies/${strategyId}/operator-journal`, {
        params: { limit },
      })
      .pipe(map(strategyOperatorJournalFromApi));
  }
}
