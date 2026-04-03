import {
  Component, ElementRef, Input, OnChanges, OnDestroy, OnInit,
  SimpleChanges, ViewChild, inject,
} from '@angular/core';
import { CommonModule } from '@angular/common';
import { Store } from '@ngrx/store';
import { Subscription } from 'rxjs';
import {
  createChart, IChartApi, ISeriesApi, CandlestickData,
  ColorType, CrosshairMode, LineStyle,
} from 'lightweight-charts';
import { selectBars, selectQuote } from '../../store/market-data/market-data.selectors';
import { LiveBar, ChartBar } from '../../shared/models/market-data.model';

function toChartBar(bar: LiveBar): CandlestickData {
  return {
    time: (new Date(bar.timestamp).getTime() / 1000) as CandlestickData['time'],
    open: bar.open,
    high: bar.high,
    low: bar.low,
    close: bar.close,
  };
}

@Component({
  selector: 'app-candlestick-chart',
  standalone: true,
  imports: [CommonModule],
  template: `
    <div class="chart-wrapper">
      <div class="chart-header">
        <span class="chart-symbol">{{ symbol || '—' }}</span>
        @if (symbol) {
          <span class="chart-interval">5m</span>
        }
      </div>
      @if (!symbol) {
        <div class="chart-empty">Select a symbol from the watchlist</div>
      } @else {
        <div #chartContainer class="chart-container"></div>
        @if (barCount === 0) {
          <div class="chart-waiting">Waiting for bar data…</div>
        }
      }
    </div>
  `,
  styles: [`
    .chart-wrapper {
      background: #161b22;
      border: 1px solid #30363d;
      border-radius: 8px;
      display: flex;
      flex-direction: column;
      height: 100%;
      min-height: 320px;
      overflow: hidden;
    }
    .chart-header {
      align-items: center;
      border-bottom: 1px solid #30363d;
      display: flex;
      gap: 0.75rem;
      padding: 0.625rem 1rem;
    }
    .chart-symbol { color: #e6edf3; font-size: 1rem; font-weight: 700; }
    .chart-interval {
      background: rgba(88,166,255,0.12);
      border-radius: 4px;
      color: #58a6ff;
      font-size: 0.75rem;
      font-weight: 600;
      padding: 0.125rem 0.5rem;
    }
    .chart-container { flex: 1; width: 100%; }
    .chart-empty, .chart-waiting {
      align-items: center;
      color: #6e7681;
      display: flex;
      flex: 1;
      font-size: 0.9375rem;
      justify-content: center;
    }
  `],
})
export class CandlestickChartComponent implements OnInit, OnChanges, OnDestroy {
  @Input() symbol = '';
  @ViewChild('chartContainer', { static: false }) containerRef!: ElementRef<HTMLDivElement>;

  private readonly store = inject(Store);
  private chart: IChartApi | null = null;
  private series: ISeriesApi<'Candlestick'> | null = null;
  private barsSub: Subscription | null = null;
  private quoteSub: Subscription | null = null;
  private liveBar: CandlestickData | null = null;
  private renderedFirstBarTime: number | null = null;
  private renderedLastBarTime: number | null = null;
  private renderedBarCount = 0;
  private readonly BAR_SECONDS = 5 * 60; // matches 5Min timeframe
  barCount = 0;

  ngOnInit(): void {}

  ngOnChanges(changes: SimpleChanges): void {
    if (changes['symbol']) {
      this._destroyChart();
      this.barCount = 0;
      if (this.symbol) {
        // Defer until #chartContainer renders
        setTimeout(() => this._initChart(), 0);
      }
    }
  }

  private _initChart(): void {
    if (!this.containerRef?.nativeElement) return;
    const el = this.containerRef.nativeElement;

    this.chart = createChart(el, {
      layout: {
        background: { type: ColorType.Solid, color: '#0d1117' },
        textColor: '#8b949e',
        fontSize: 12,
      },
      grid: {
        vertLines: { color: '#21262d' },
        horzLines: { color: '#21262d' },
      },
      crosshair: {
        mode: CrosshairMode.Normal,
        vertLine: { color: '#58a6ff', style: LineStyle.Dashed, labelBackgroundColor: '#161b22' },
        horzLine: { color: '#58a6ff', style: LineStyle.Dashed, labelBackgroundColor: '#161b22' },
      },
      rightPriceScale: { borderColor: '#30363d' },
      timeScale: { borderColor: '#30363d', timeVisible: true, secondsVisible: false },
      width: el.clientWidth,
      height: el.clientHeight || 300,
    });

    this.series = this.chart.addCandlestickSeries({
      upColor: '#3fb950',
      downColor: '#f85149',
      borderUpColor: '#3fb950',
      borderDownColor: '#f85149',
      wickUpColor: '#3fb950',
      wickDownColor: '#f85149',
    });

    // Resize observer
    const ro = new ResizeObserver(() => {
      if (this.chart && el) {
        this.chart.resize(el.clientWidth, el.clientHeight || 300);
      }
    });
    ro.observe(el);

    this._subscribeBars();
  }

  private _subscribeBars(): void {
    this.barsSub?.unsubscribe();

    this.barsSub = this.store.select(selectBars(this.symbol)).subscribe((bars) => {
      this.barCount = bars.length;
      if (!this.series || bars.length === 0) return;

      const data = bars
        .map(toChartBar)
        .sort((a, b) => (a.time as number) - (b.time as number));

      const firstBarTime = data[0].time as number;
      const isNewDataset =
        this.renderedFirstBarTime === null ||
        firstBarTime !== this.renderedFirstBarTime ||
        data.length < this.renderedBarCount;

      if (isNewDataset) {
        // Full replace (initial load or symbol switch): render all bars and fit viewport
        this.series.setData(data);
        this.chart?.timeScale().fitContent();
        this.liveBar = null; // stale liveBar would be behind the new dataset's last bar
      } else {
        // Single bar appended at close: update last point, preserve viewport
        this.series.update(data[data.length - 1]);
        this.liveBar = null;
      }

      this.renderedFirstBarTime = firstBarTime;
      this.renderedLastBarTime = data[data.length - 1].time as number;
      this.renderedBarCount = data.length;
    });

    this._subscribeQuoteTicks();
  }

  private _subscribeQuoteTicks(): void {
    this.quoteSub?.unsubscribe();
    this.quoteSub = this.store.select(selectQuote(this.symbol)).subscribe((quote) => {
      if (!this.series || !quote) return;

      const price = quote.lastPrice ?? quote.bidPrice;
      // Ensure the live bar never sits before the last closed bar already in the chart.
      // renderedLastBarTime is the most recent bar's open time; if Date.now() is somehow
      // behind that (clock skew, rapid bar delivery), clamp up to avoid a
      // "Cannot update oldest data" error from lightweight-charts.
      const nowSeconds = Math.floor(Date.now() / 1000 / this.BAR_SECONDS) * this.BAR_SECONDS;
      const barTime = Math.max(nowSeconds, this.renderedLastBarTime ?? nowSeconds);

      if (!this.liveBar || (this.liveBar.time as number) < barTime) {
        this.liveBar = {
          time: barTime as CandlestickData['time'],
          open: price,
          high: price,
          low: price,
          close: price,
        };
      } else {
        this.liveBar = {
          ...this.liveBar,
          high: Math.max(this.liveBar.high as number, price),
          low: Math.min(this.liveBar.low as number, price),
          close: price,
        };
      }

      this.series.update(this.liveBar);
    });
  }

  private _destroyChart(): void {
    this.barsSub?.unsubscribe();
    this.barsSub = null;
    this.quoteSub?.unsubscribe();
    this.quoteSub = null;
    this.liveBar = null;
    this.renderedFirstBarTime = null;
    this.renderedLastBarTime = null;
    this.renderedBarCount = 0;
    this.chart?.remove();
    this.chart = null;
    this.series = null;
  }

  ngOnDestroy(): void {
    this._destroyChart();
  }
}
