import { BacktestConfig, BacktestJob, BacktestResult, PerformanceMetrics } from '../models/backtest.model';
import { OptimizationRunHistory } from '../models/optimization-history.model';

export type ValidationMode =
  | 'in_sample'
  | 'out_of_sample'
  | 'partial_overlap'
  | 'mismatched_basket'
  | 'no_reference';

export type ValidationTone = 'ok' | 'info' | 'warning';

export interface ValidationClassification {
  mode: ValidationMode;
  label: string;
  tone: ValidationTone;
  description: string;
  basketAligned: boolean;
  exactWindow: boolean;
}

export interface ClassifiedBacktestRun {
  job: BacktestJob;
  result: BacktestResult;
  classification: ValidationClassification;
  passed: boolean;
}

export type CandidateState =
  | 'no_optimization'
  | 'awaiting_in_sample'
  | 'in_sample_failed'
  | 'awaiting_out_of_sample'
  | 'holdout_failed'
  | 'candidate_ready'
  | 'candidate_promoted';

export interface CandidateSummary {
  optimizationRun: OptimizationRunHistory | null;
  inSampleRun: ClassifiedBacktestRun | null;
  outOfSampleRun: ClassifiedBacktestRun | null;
  state: CandidateState;
  title: string;
  description: string;
}

export interface BacktestSetupReference {
  startDate: string;
  endDate: string;
  symbols: string[];
}

export function latestOptimizationForVersion(
  runs: OptimizationRunHistory[],
  versionId: string | null | undefined,
): OptimizationRunHistory | null {
  if (!versionId) {
    return null;
  }

  const completedRuns = runs.filter(
    (run) =>
      run.status === 'completed' &&
      run.symbols.length > 0 &&
      (run.strategyVersionId === versionId || run.resultingStrategyVersionId === versionId),
  );
  if (completedRuns.length === 0) {
    return null;
  }

  const optimizedVersionRuns = completedRuns.filter(
    (run) => run.resultingStrategyVersionId === versionId,
  );
  const candidates = optimizedVersionRuns.length > 0 ? optimizedVersionRuns : completedRuns;

  return [...candidates].sort((left, right) => {
    const leftTimestamp = Date.parse(left.completedAt ?? left.createdAt ?? '');
    const rightTimestamp = Date.parse(right.completedAt ?? right.createdAt ?? '');
    return rightTimestamp - leftTimestamp;
  })[0] ?? null;
}

export function extractBacktestSetup(
  source: { config: Record<string, unknown> } | BacktestConfig,
): BacktestSetupReference | null {
  const config = (
    'config' in source && source.config && typeof source.config === 'object'
      ? source.config
      : source
  ) as Record<string, unknown>;
  const startDate = String(config['start_date'] ?? config['startDate'] ?? '');
  const endDate = String(config['end_date'] ?? config['endDate'] ?? '');
  const rawSymbols = config['symbols'];
  const symbols = Array.isArray(rawSymbols)
    ? rawSymbols.map((symbol) => String(symbol))
    : [];

  if (!startDate || !endDate || symbols.length === 0) {
    return null;
  }

  return {
    startDate,
    endDate,
    symbols,
  };
}

export function classifyBacktestSetup(
  setup: BacktestSetupReference | null,
  optimizationRun: OptimizationRunHistory | null,
): ValidationClassification {
  if (!setup || !optimizationRun?.startDate || !optimizationRun?.endDate) {
    return {
      mode: 'no_reference',
      label: 'No Reference',
      tone: 'info',
      description: 'Run an optimization first so backtests can be classified against a training window.',
      basketAligned: false,
      exactWindow: false,
    };
  }

  const basketAligned = sameSymbolSet(setup.symbols, optimizationRun.symbols);
  const exactWindow =
    setup.startDate === optimizationRun.startDate &&
    setup.endDate === optimizationRun.endDate;
  const overlapping = dateRangesOverlap(
    setup.startDate,
    setup.endDate,
    optimizationRun.startDate,
    optimizationRun.endDate,
  );

  if (exactWindow && basketAligned) {
    return {
      mode: 'in_sample',
      label: 'In-Sample',
      tone: 'ok',
      description: 'This matches the optimized training window and symbol basket, so it is suitable for reproduction checks.',
      basketAligned,
      exactWindow,
    };
  }

  if (!overlapping && basketAligned) {
    return {
      mode: 'out_of_sample',
      label: 'Out-of-Sample',
      tone: 'ok',
      description: 'This uses the optimized basket on a fresh non-overlapping window, so it is a clean holdout validation.',
      basketAligned,
      exactWindow,
    };
  }

  if (!basketAligned) {
    return {
      mode: 'mismatched_basket',
      label: 'Basket Mismatch',
      tone: 'warning',
      description: 'The date range may be valid, but the symbol basket differs from the optimization setup.',
      basketAligned,
      exactWindow,
    };
  }

  return {
    mode: 'partial_overlap',
    label: 'Partial Overlap',
    tone: 'warning',
    description: 'This window overlaps the training period, so the result is neither a clean reproduction nor a clean holdout.',
    basketAligned,
    exactWindow,
  };
}

export function buildCandidateSummary(
  versionId: string | null | undefined,
  optimizationRuns: OptimizationRunHistory[],
  completedRuns: Array<{ job: BacktestJob; result: BacktestResult }>,
  promotedVersionId?: string | null,
): CandidateSummary {
  const optimizationRun = latestOptimizationForVersion(optimizationRuns, versionId);
  if (!versionId || !optimizationRun) {
    return {
      optimizationRun,
      inSampleRun: null,
      outOfSampleRun: null,
      state: 'no_optimization',
      title: 'No Optimization Baseline',
      description: 'Run and apply an optimization first so this version has a defined training window and basket to validate against.',
    };
  }

  const classifiedRuns = completedRuns
    .filter(({ job }) => job.strategyVersionId === versionId)
    .map(({ job, result }) => {
      const classification = classifyBacktestSetup(extractBacktestSetup(job), optimizationRun);
      return {
        job,
        result,
        classification,
        passed: passesValidationGate(result.metrics, classification.mode, optimizationRun),
      };
    })
    .sort(
      (left, right) =>
        Date.parse(right.job.completedAt ?? right.job.createdAt) -
        Date.parse(left.job.completedAt ?? left.job.createdAt),
    );

  const inSampleRun =
    classifiedRuns.find((run) => run.classification.mode === 'in_sample') ?? null;
  const outOfSampleRun =
    classifiedRuns.find((run) => run.classification.mode === 'out_of_sample') ?? null;

  if (!inSampleRun) {
    return {
      optimizationRun,
      inSampleRun,
      outOfSampleRun,
      state: 'awaiting_in_sample',
      title: 'Reproduce In-Sample',
      description: 'Backtest the optimized version on the same training window and basket to confirm the saved strategy reproduces the optimization.',
    };
  }

  if (!inSampleRun.passed) {
    return {
      optimizationRun,
      inSampleRun,
      outOfSampleRun,
      state: 'in_sample_failed',
      title: 'In-Sample Reproduction Is Weak',
      description: 'The saved version is not reproducing the optimization strongly enough, so it should be revised before holdout testing.',
    };
  }

  if (!outOfSampleRun) {
    return {
      optimizationRun,
      inSampleRun,
      outOfSampleRun,
      state: 'awaiting_out_of_sample',
      title: 'Awaiting Holdout Validation',
      description: 'The version reproduced in-sample. Run a fresh non-overlapping holdout backtest next.',
    };
  }

  if (!outOfSampleRun.passed) {
    return {
      optimizationRun,
      inSampleRun,
      outOfSampleRun,
      state: 'holdout_failed',
      title: 'Holdout Validation Failed',
      description: 'The optimized version reproduced on the training window but did not hold up on a clean out-of-sample run.',
    };
  }

  if (promotedVersionId && promotedVersionId === versionId) {
    return {
      optimizationRun,
      inSampleRun,
      outOfSampleRun,
      state: 'candidate_promoted',
      title: 'Candidate Promoted',
      description: 'This version passed both the in-sample reproduction and out-of-sample holdout checks and is marked as your active candidate.',
    };
  }

  return {
    optimizationRun,
    inSampleRun,
    outOfSampleRun,
    state: 'candidate_ready',
    title: 'Candidate Ready',
    description: 'This version passed both reproduction and holdout checks and is ready for paper trading or manual candidate promotion.',
  };
}

function passesValidationGate(
  metrics: PerformanceMetrics,
  mode: ValidationMode,
  optimizationRun: OptimizationRunHistory | null,
): boolean {
  if (mode !== 'in_sample' && mode !== 'out_of_sample') {
    return false;
  }

  if (metrics.totalTrades < (mode === 'in_sample' ? 10 : 8)) {
    return false;
  }
  if (metrics.sharpeRatio <= 0) {
    return false;
  }
  if (metrics.maxDrawdownPct > 40) {
    return false;
  }

  if (mode === 'out_of_sample' && metrics.totalReturnPct < 0) {
    return false;
  }

  const bestSharpe = Number(optimizationRun?.bestMetrics?.['sharpe_ratio'] ?? 0);
  if (mode === 'in_sample' && bestSharpe > 0) {
    return metrics.sharpeRatio / bestSharpe >= 0.35;
  }

  return true;
}

function sameSymbolSet(left: string[], right: string[]): boolean {
  return normalizeSymbols(left).join('|') === normalizeSymbols(right).join('|');
}

function normalizeSymbols(symbols: string[]): string[] {
  return [...new Set(symbols.map((symbol) => symbol.trim().toUpperCase()).filter(Boolean))].sort();
}

function dateRangesOverlap(
  firstStart: string,
  firstEnd: string,
  secondStart: string,
  secondEnd: string,
): boolean {
  const firstStartTime = dateStringToUtcTime(firstStart);
  const firstEndTime = dateStringToUtcTime(firstEnd);
  const secondStartTime = dateStringToUtcTime(secondStart);
  const secondEndTime = dateStringToUtcTime(secondEnd);
  return firstStartTime <= secondEndTime && secondStartTime <= firstEndTime;
}

function dateStringToUtcTime(date: string): number {
  const [year, month, day] = date.split('-').map(Number);
  return Date.UTC(year, month - 1, day);
}
