import {
  effect,
  ChangeDetectorRef,
  ChangeDetectionStrategy,
  Component,
  ElementRef,
  EventEmitter,
  HostListener,
  Input,
  OnChanges,
  OnDestroy,
  Output,
  SimpleChanges,
  ViewChild,
  inject,
  signal,
} from '@angular/core';
import { CommonModule, DOCUMENT } from '@angular/common';
import { Store } from '@ngrx/store';
import { Subscription } from 'rxjs';
import {
  CandlestickData,
  ColorType,
  CrosshairMode,
  HistogramData,
  IChartApi,
  ISeriesApi,
  LineStyle,
  SeriesMarker,
  Time,
  createChart,
} from 'lightweight-charts';
import { selectBars } from '../../store/market-data/market-data.selectors';
import { LiveBar } from '../../shared/models/market-data.model';
import { ThemeService } from '../../core/services/theme.service';

function toTime(timestamp: string): Time {
  return (new Date(timestamp).getTime() / 1000) as Time;
}

function toChartBar(bar: LiveBar): CandlestickData<Time> {
  return {
    time: toTime(bar.timestamp),
    open: bar.open,
    high: bar.high,
    low: bar.low,
    close: bar.close,
  };
}

function toVolumeBar(bar: LiveBar): HistogramData<Time> {
  return {
    time: toTime(bar.timestamp),
    value: bar.volume,
    color: bar.close >= bar.open ? 'rgba(95, 226, 161, 0.38)' : 'rgba(255, 127, 143, 0.34)',
  };
}

function isFiniteValue(value: number | null | undefined): value is number {
  return typeof value === 'number' && Number.isFinite(value);
}

function isValidTimestamp(timestamp: string): boolean {
  return !Number.isNaN(new Date(timestamp).getTime());
}

export interface ChartTimeframeOption {
  value: string;
  label: string;
}

export const DEFAULT_CHART_TIMEFRAMES: readonly ChartTimeframeOption[] = [
  { value: '1Min', label: '1m' },
  { value: '5Min', label: '5m' },
  { value: '15Min', label: '15m' },
  { value: '1Hour', label: '1H' },
  { value: '1Day', label: '1D' },
];

@Component({
  selector: 'app-candlestick-chart',
  standalone: true,
  imports: [CommonModule],
  template: `
    <div class="chart-shell">
      <div class="chart-shell__toolbar">
        <div class="toolbar-group">
          <span class="symbol-pill">{{ symbol || 'Select symbol' }}</span>
          @for (item of timeframeOptions; track item.value) {
            <button
              type="button"
              class="toolbar-button"
              [class.active]="timeframe === item.value"
              (click)="handleTimeframeChange(item.value)"
            >
              {{ item.label }}
            </button>
          }
        </div>
        <div class="toolbar-group toolbar-group--secondary">
          <button type="button" class="toolbar-button active" disabled>Candles</button>
          <button
            type="button"
            class="toolbar-button"
            [class.active]="showVolume()"
            (click)="toggleVolume()"
          >
            Volume
          </button>
          <button
            type="button"
            class="toolbar-button"
            [class.active]="showMarkers()"
            (click)="toggleMarkers()"
          >
            Markers
          </button>
        </div>
      </div>

      @if (!symbol) {
        <div class="chart-shell__empty">
          Select a symbol from the watchlist to load price action, volume, and signal markers.
        </div>
      } @else {
        <div class="chart-shell__body">
          <div #chartContainer class="chart-shell__container"></div>
          @if (barCount === 0) {
            <div class="chart-shell__waiting">
              <span>Waiting for bar data…</span>
            </div>
          }
        </div>
      }
    </div>
  `,
  styles: [`
    :host {
      display: block;
      min-width: 0;
      width: 100%;
    }

    .chart-shell {
      display: flex;
      flex-direction: column;
      gap: 0.9rem;
      min-height: 0;
      width: 100%;
    }

    .chart-shell__toolbar {
      align-items: center;
      display: flex;
      flex-wrap: wrap;
      gap: 0.75rem;
      justify-content: space-between;
    }

    .toolbar-group {
      display: flex;
      flex-wrap: wrap;
      gap: 0.55rem;
    }

    .symbol-pill,
    .toolbar-button {
      align-items: center;
      background: color-mix(in srgb, var(--surface-4) 78%, transparent);
      border: 1px solid var(--border-subtle);
      border-radius: 999px;
      color: var(--text-main);
      display: inline-flex;
      font-size: 0.78rem;
      font-weight: 600;
      gap: 0.35rem;
      min-height: 2rem;
      padding: 0.35rem 0.7rem;
    }

    .symbol-pill {
      color: var(--text-strong);
    }

    .toolbar-button {
      cursor: pointer;
      font-family: inherit;
    }

    .toolbar-button.active {
      color: var(--accent-300);
      border-color: color-mix(in srgb, var(--accent-300) 28%, var(--border-subtle));
      background: color-mix(in srgb, var(--surface-5) 84%, transparent);
    }

    .toolbar-button:disabled {
      cursor: default;
      opacity: 0.88;
    }

    .chart-shell__body {
      background: var(--chart-panel-background);
      border: 1px solid var(--border-subtle);
      border-radius: var(--radius-xl);
      height: clamp(21rem, 40vh, 28rem);
      isolation: isolate;
      min-height: 21rem;
      min-width: 0;
      overflow: hidden;
      position: relative;
      width: 100%;
    }

    .chart-shell__container {
      height: 100%;
      min-width: 0;
      position: relative;
      width: 100%;
      z-index: 0;
    }

    .chart-shell__empty,
    .chart-shell__waiting {
      align-items: center;
      color: var(--text-muted);
      display: flex;
      font-size: 0.92rem;
      justify-content: center;
      text-align: center;
    }

    .chart-shell__empty {
      background: color-mix(in srgb, var(--surface-4) 72%, transparent);
      border: 1px dashed var(--border-subtle);
      border-radius: var(--radius-xl);
      flex: 1;
      min-height: 21rem;
      padding: 1rem;
    }

    .chart-shell__waiting {
      inset: 0;
      pointer-events: none;
      position: absolute;
      z-index: 3;
    }

    .chart-shell__waiting span {
      background: var(--chart-overlay-background);
      border: 1px solid color-mix(in srgb, var(--accent-300) 18%, var(--border-subtle));
      border-radius: 999px;
      box-shadow: var(--chart-overlay-shadow);
      padding: 0.55rem 0.9rem;
    }

    @media (max-width: 720px) {
      .chart-shell__body {
        height: clamp(17rem, 48vh, 22rem);
      }
    }
  `],
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class CandlestickChartComponent implements OnChanges, OnDestroy {
  @Input() symbol = '';
  @Input() timeframe = '5Min';
  @Input() timeframeOptions: readonly ChartTimeframeOption[] = DEFAULT_CHART_TIMEFRAMES;
  @Output() timeframeChange = new EventEmitter<string>();
  @ViewChild('chartContainer', { static: false }) containerRef!: ElementRef<HTMLDivElement>;

  private readonly store = inject(Store);
  private readonly cdr = inject(ChangeDetectorRef);
  private readonly document = inject(DOCUMENT);
  private readonly themeService = inject(ThemeService);
  private chart: IChartApi | null = null;
  private candleSeries: ISeriesApi<'Candlestick'> | null = null;
  private volumeSeries: ISeriesApi<'Histogram'> | null = null;
  private barsSub: Subscription | null = null;
  private resizeFrame: number | null = null;
  private lastChartWidth = 0;
  private lastChartHeight = 0;
  private lastBars: LiveBar[] = [];
  private lastCandleData: CandlestickData<Time>[] = [];
  private lastVolumeData: HistogramData<Time>[] = [];

  barCount = 0;
  readonly showVolume = signal(true);
  readonly showMarkers = signal(true);

  constructor() {
    effect(() => {
      this.themeService.resolvedTheme();
      this.applyChartTheme();
    });
  }

  ngOnChanges(changes: SimpleChanges): void {
    if (!changes['symbol']) {
      return;
    }

    this.destroyChart();
    this.barCount = 0;

    if (this.symbol) {
      setTimeout(() => this.initChart(), 0);
    }
  }

  handleTimeframeChange(timeframe: string): void {
    if (timeframe === this.timeframe) {
      return;
    }

    this.timeframeChange.emit(timeframe);
  }

  toggleVolume(): void {
    this.showVolume.update((value) => !value);
    this.renderFromCache();
  }

  toggleMarkers(): void {
    this.showMarkers.update((value) => !value);
    this.renderFromCache();
  }

  private initChart(): void {
    if (!this.containerRef?.nativeElement) {
      return;
    }

    const element = this.containerRef.nativeElement;

    try {
      this._buildChart(element);
    } catch {
      // lightweight-charts can throw in SES-sandboxed environments (e.g. MetaMask).
      // Destroy any partial state and bail — the component will remain in the empty state.
      this.destroyChart();
    }
  }

  private _buildChart(element: HTMLDivElement): void {
    const palette = this.getChartPalette();

    this.chart = createChart(element, {
      layout: {
        background: { type: ColorType.Solid, color: palette.canvasBackground },
        fontSize: 12,
        textColor: palette.textColor,
      },
      grid: {
        vertLines: { color: palette.gridColor },
        horzLines: { color: palette.gridColor },
      },
      crosshair: {
        mode: CrosshairMode.Normal,
        vertLine: {
          color: palette.priceLineColor,
          style: LineStyle.Dashed,
          labelBackgroundColor: palette.crosshairLabelBackground,
        },
        horzLine: {
          color: palette.priceLineColor,
          style: LineStyle.Dashed,
          labelBackgroundColor: palette.crosshairLabelBackground,
        },
      },
      rightPriceScale: {
        borderColor: palette.axisBorderColor,
        scaleMargins: {
          top: 0.12,
          bottom: 0.25,
        },
      },
      timeScale: {
        borderColor: palette.axisBorderColor,
        fixLeftEdge: true,
        rightOffset: 4,
        secondsVisible: false,
        timeVisible: true,
      },
    });

    this.candleSeries = this.chart.addCandlestickSeries({
      upColor: palette.upColor,
      downColor: palette.downColor,
      borderVisible: true,
      borderUpColor: palette.upColor,
      borderDownColor: palette.downColor,
      wickUpColor: palette.upColor,
      wickDownColor: palette.downColor,
      priceLineColor: palette.priceLineColor,
    });

    this.volumeSeries = this.chart.addHistogramSeries({
      priceFormat: {
        type: 'volume',
      },
      priceLineVisible: false,
      priceScaleId: '',
    });
    this.volumeSeries.priceScale().applyOptions({
      scaleMargins: {
        top: 0.76,
        bottom: 0,
      },
    });

    this.scheduleResize();
    this.subscribeBars();
  }

  @HostListener('window:resize')
  onWindowResize(): void {
    this.scheduleResize();
  }

  private scheduleResize(): void {
    if (this.resizeFrame !== null) {
      cancelAnimationFrame(this.resizeFrame);
    }

    this.resizeFrame = requestAnimationFrame(() => {
      this.resizeFrame = null;
      this.applyChartSize();
    });
  }

  private applyChartSize(): void {
    const element = this.containerRef?.nativeElement;
    if (!this.chart || !element) {
      return;
    }

    const width = Math.floor(element.clientWidth);
    const height = Math.floor(element.clientHeight);

    if (width < 40 || height < 40) {
      return;
    }

    if (width === this.lastChartWidth && height === this.lastChartHeight) {
      return;
    }

    this.lastChartWidth = width;
    this.lastChartHeight = height;
    this.chart.resize(width, height);
    this.chart.timeScale().applyOptions({
      rightOffset: width < 720 ? 1 : 4,
    });
  }

  private subscribeBars(): void {
    this.barsSub?.unsubscribe();

    this.barsSub = this.store.select(selectBars(this.symbol)).subscribe({
      next: (bars) => {
      const validBars = bars.filter((bar) =>
        isValidTimestamp(bar.timestamp) &&
        isFiniteValue(bar.open) &&
        isFiniteValue(bar.high) &&
        isFiniteValue(bar.low) &&
        isFiniteValue(bar.close) &&
        isFiniteValue(bar.volume)
      );

      this.barCount = validBars.length;
      this.cdr.markForCheck();

      if (!this.candleSeries || !this.volumeSeries || validBars.length === 0) {
        return;
      }

      const sortedBars = [...validBars].sort(
        (left, right) =>
          new Date(left.timestamp).getTime() - new Date(right.timestamp).getTime()
      );

      const candleData = sortedBars.map(toChartBar);
      const volumeData = sortedBars.map(toVolumeBar);
      this.lastBars = sortedBars;
      this.lastCandleData = candleData;
      this.lastVolumeData = volumeData;

      try {
        this.renderDataset(candleData, volumeData, sortedBars);
      } catch {
        // Recreate the chart from scratch if lightweight-charts gets into a bad state.
        // Do not call renderDataset here — initChart() will call subscribeBars()
        // which re-renders once the new chart instance is ready.
        this.destroyChart();
        setTimeout(() => this.initChart(), 0);
      }
    },
    error: () => { /* swallow — prevents SES from catching unhandled stream errors */ }
    });
  }

  private buildMarkers(bars: LiveBar[]): SeriesMarker<Time>[] {
    if (bars.length < 8) {
      return [];
    }

    const candidates = [0.2, 0.45, 0.75].map((ratio) =>
      bars[Math.floor((bars.length - 1) * ratio)]
    );

    return [
      {
        time: toTime(candidates[0].timestamp),
        color: '#5fe2a1',
        position: 'belowBar',
        shape: 'arrowUp',
        text: 'Signal',
      },
      {
        time: toTime(candidates[1].timestamp),
        color: '#f7bf53',
        position: 'aboveBar',
        shape: 'circle',
        text: 'Scale',
      },
      {
        time: toTime(candidates[2].timestamp),
        color: '#ff7f8f',
        position: 'aboveBar',
        shape: 'arrowDown',
        text: 'Exit',
      },
    ];
  }

  private renderDataset(
    candleData: CandlestickData<Time>[],
    volumeData: HistogramData<Time>[],
    bars: LiveBar[]
  ): void {
    if (!this.candleSeries || !this.volumeSeries) {
      return;
    }

    this.candleSeries.setData(candleData);
    this.volumeSeries.setData(this.showVolume() ? volumeData : []);
    this.candleSeries.setMarkers(this.showMarkers() ? this.buildMarkers(bars) : []);
    this.chart?.timeScale().fitContent();
  }

  private renderFromCache(): void {
    if (this.lastBars.length === 0 || !this.candleSeries || !this.volumeSeries) {
      return;
    }

    this.renderDataset(this.lastCandleData, this.lastVolumeData, this.lastBars);
    this.cdr.markForCheck();
  }

  private getChartPalette(): {
    axisBorderColor: string;
    canvasBackground: string;
    crosshairLabelBackground: string;
    downColor: string;
    gridColor: string;
    priceLineColor: string;
    textColor: string;
    upColor: string;
  } {
    const styles = getComputedStyle(this.document.documentElement);

    return {
      axisBorderColor: styles.getPropertyValue('--chart-axis-border').trim() || 'rgba(115, 126, 166, 0.2)',
      canvasBackground: styles.getPropertyValue('--chart-canvas-background').trim() || '#09101f',
      crosshairLabelBackground:
        styles.getPropertyValue('--chart-crosshair-label-background').trim() || '#15243f',
      downColor: styles.getPropertyValue('--negative-300').trim() || '#ff7f8f',
      gridColor: styles.getPropertyValue('--chart-grid-color').trim() || 'rgba(115, 126, 166, 0.08)',
      priceLineColor: styles.getPropertyValue('--accent-300').trim() || '#7bdff2',
      textColor: styles.getPropertyValue('--chart-text-color').trim() || '#8d98b9',
      upColor: styles.getPropertyValue('--positive-300').trim() || '#5fe2a1',
    };
  }

  private applyChartTheme(): void {
    if (!this.chart) {
      return;
    }

    const palette = this.getChartPalette();
    this.chart.applyOptions({
      layout: {
        background: { type: ColorType.Solid, color: palette.canvasBackground },
        textColor: palette.textColor,
      },
      grid: {
        vertLines: { color: palette.gridColor },
        horzLines: { color: palette.gridColor },
      },
      crosshair: {
        vertLine: {
          color: palette.priceLineColor,
          labelBackgroundColor: palette.crosshairLabelBackground,
        },
        horzLine: {
          color: palette.priceLineColor,
          labelBackgroundColor: palette.crosshairLabelBackground,
        },
      },
      rightPriceScale: {
        borderColor: palette.axisBorderColor,
      },
      timeScale: {
        borderColor: palette.axisBorderColor,
      },
    });

    this.candleSeries?.applyOptions({
      upColor: palette.upColor,
      downColor: palette.downColor,
      borderUpColor: palette.upColor,
      borderDownColor: palette.downColor,
      wickUpColor: palette.upColor,
      wickDownColor: palette.downColor,
      priceLineColor: palette.priceLineColor,
    });

    this.renderFromCache();
  }

  private destroyChart(): void {
    this.barsSub?.unsubscribe();
    this.barsSub = null;
    if (this.resizeFrame !== null) {
      cancelAnimationFrame(this.resizeFrame);
      this.resizeFrame = null;
    }
    this.chart?.remove();
    this.chart = null;
    this.candleSeries = null;
    this.volumeSeries = null;
    this.lastChartWidth = 0;
    this.lastChartHeight = 0;
    this.lastBars = [];
    this.lastCandleData = [];
    this.lastVolumeData = [];
  }

  ngOnDestroy(): void {
    this.destroyChart();
  }
}
