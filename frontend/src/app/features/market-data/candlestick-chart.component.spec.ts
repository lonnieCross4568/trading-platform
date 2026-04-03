/**
 * CandlestickChartComponent tests.
 *
 * lightweight-charts' createChart is a non-configurable ES module export and
 * cannot be spied on in the Karma/esbuild environment. Tests that cover the
 * _subscribeBars and _subscribeQuoteTicks logic therefore bypass _initChart
 * entirely by wiring up a fake series/chart directly onto the component
 * instance. This focuses coverage on the two behaviours that matter most:
 *   1. setData + fitContent on initial / replaced dataset
 *   2. series.update() only on incremental bar append (viewport preserved)
 *   3. live-bar synthesis from quote ticks
 */
import { ComponentFixture, TestBed } from '@angular/core/testing';
import { SimpleChange } from '@angular/core';
import { MockStore, provideMockStore } from '@ngrx/store/testing';
import { CandlestickChartComponent } from './candlestick-chart.component';

// ── Fake chart / series stubs ──────────────────────────────────────────────

class FakeSeries {
  setData = jasmine.createSpy('setData');
  update  = jasmine.createSpy('update');
}

class FakeTimeScale {
  fitContent = jasmine.createSpy('fitContent');
}

class FakeChart {
  _timeScale = new FakeTimeScale();
  timeScale  = jasmine.createSpy('timeScale').and.callFake(() => this._timeScale);
  remove     = jasmine.createSpy('remove');
}

// ── Store state helpers ───────────────────────────────────────────────────

const BASE_STATE = {
  marketData: {
    watchSymbols: ['BTC/USD'],
    quotes: {},
    bars: {},
    wsConnected: false,
  },
};

function makeBar(timestamp: string, close = 60000) {
  return {
    symbol: 'BTC/USD', interval: '5Min',
    open: close - 100, high: close + 200, low: close - 200, close,
    volume: 10, timestamp,
  };
}

function makeQuote(symbol: string, price: number, lastPrice: number | null = price) {
  return {
    symbol, bidPrice: price, askPrice: price + 10, lastPrice,
    spread: 10, timestamp: new Date().toISOString(),
  };
}

// ── Wire fake chart/series onto the component (bypasses createChart) ────────

function wireFakeChart(component: CandlestickChartComponent) {
  const chart  = new FakeChart();
  const series = new FakeSeries();
  (component as any).chart  = chart;
  (component as any).series = series;
  return { chart, series };
}

// ── Spec ────────────────────────────────────────────────────────────────────

describe('CandlestickChartComponent', () => {
  let fixture: ComponentFixture<CandlestickChartComponent>;
  let component: CandlestickChartComponent;
  let store: MockStore;

  beforeEach(async () => {
    (window as any).ResizeObserver = class {
      observe()    {}
      disconnect() {}
    };

    await TestBed.configureTestingModule({
      imports: [CandlestickChartComponent],
      providers: [provideMockStore({ initialState: BASE_STATE })],
    }).compileComponents();

    store = TestBed.inject(MockStore);
    fixture = TestBed.createComponent(CandlestickChartComponent);
    component = fixture.componentInstance;
  });

  afterEach(() => {
    store.resetSelectors();
    fixture.destroy();
  });

  // ── Lifecycle ──────────────────────────────────────────────────────────────

  it('chart and series are null before a symbol is set', () => {
    fixture.detectChanges();
    expect((component as any).chart).toBeNull();
    expect((component as any).series).toBeNull();
  });

  it('resets barCount and cleans up subscriptions on symbol change', () => {
    component.symbol = 'BTC/USD';
    // ngOnChanges is not auto-triggered when setting properties directly in tests;
    // call it manually with a SimpleChange to simulate an @Input binding update.
    component.ngOnChanges({ symbol: new SimpleChange(undefined, 'BTC/USD', true) });
    (component as any).barCount = 5;
    const { chart } = wireFakeChart(component);

    component.symbol = 'ETH/USD';
    component.ngOnChanges({ symbol: new SimpleChange('BTC/USD', 'ETH/USD', false) });

    expect(chart.remove).toHaveBeenCalledTimes(1);
    expect(component.barCount).toBe(0);
    expect((component as any).barsSub).toBeNull();
    expect((component as any).quoteSub).toBeNull();
  });

  it('calls chart.remove() on ngOnDestroy', () => {
    component.symbol = 'BTC/USD';
    fixture.detectChanges();
    const { chart } = wireFakeChart(component);

    fixture.destroy();
    expect(chart.remove).toHaveBeenCalledTimes(1);
  });

  // ── Initial bar load: setData + fitContent ─────────────────────────────────

  it('calls setData and fitContent on initial bar load', () => {
    component.symbol = 'BTC/USD';
    fixture.detectChanges();
    const { series, chart } = wireFakeChart(component);
    (component as any)._subscribeBars();

    const bars = [makeBar('2026-01-01T00:00:00Z', 60000), makeBar('2026-01-01T00:05:00Z', 60500)];
    store.setState({ marketData: { ...BASE_STATE.marketData, bars: { 'BTC/USD': bars } } });
    fixture.detectChanges();

    expect(series.setData).toHaveBeenCalledTimes(1);
    expect(chart._timeScale.fitContent).toHaveBeenCalledTimes(1);
    expect(component.barCount).toBe(2);
  });

  it('sorts bars by time before calling setData', () => {
    component.symbol = 'BTC/USD';
    fixture.detectChanges();
    const { series } = wireFakeChart(component);
    (component as any)._subscribeBars();

    // Provide bars in reverse order
    const bars = [makeBar('2026-01-01T00:05:00Z', 60500), makeBar('2026-01-01T00:00:00Z', 60000)];
    store.setState({ marketData: { ...BASE_STATE.marketData, bars: { 'BTC/USD': bars } } });
    fixture.detectChanges();

    const data: { time: number }[] = series.setData.calls.mostRecent().args[0];
    expect(data[0].time).toBeLessThan(data[1].time);
  });

  // ── Incremental bar append: series.update() only ──────────────────────────

  it('calls series.update() (not setData) when a single bar is appended', () => {
    component.symbol = 'BTC/USD';
    fixture.detectChanges();
    const { series, chart } = wireFakeChart(component);
    (component as any)._subscribeBars();

    const bars = [makeBar('2026-01-01T00:00:00Z', 60000)];
    store.setState({ marketData: { ...BASE_STATE.marketData, bars: { 'BTC/USD': bars } } });
    fixture.detectChanges(); // initial → setData called

    series.setData.calls.reset();
    chart._timeScale.fitContent.calls.reset();

    const barsPlus = [...bars, makeBar('2026-01-01T00:05:00Z', 60500)];
    store.setState({ marketData: { ...BASE_STATE.marketData, bars: { 'BTC/USD': barsPlus } } });
    fixture.detectChanges(); // incremental → update only

    expect(series.setData).not.toHaveBeenCalled();
    expect(chart._timeScale.fitContent).not.toHaveBeenCalled();
    expect(series.update).toHaveBeenCalled();
    expect(series.update.calls.mostRecent().args[0].close).toBe(60500);
  });

  it('calls setData again when fewer bars arrive (full dataset replacement)', () => {
    component.symbol = 'BTC/USD';
    fixture.detectChanges();
    const { series, chart } = wireFakeChart(component);
    (component as any)._subscribeBars();

    const bars = [makeBar('2026-01-01T00:00:00Z'), makeBar('2026-01-01T00:05:00Z')];
    store.setState({ marketData: { ...BASE_STATE.marketData, bars: { 'BTC/USD': bars } } });
    fixture.detectChanges(); // initial load

    series.setData.calls.reset();
    chart._timeScale.fitContent.calls.reset();

    const fewerBars = [makeBar('2026-01-01T00:05:00Z')];
    store.setState({ marketData: { ...BASE_STATE.marketData, bars: { 'BTC/USD': fewerBars } } });
    fixture.detectChanges(); // fewer bars = new dataset

    expect(series.setData).toHaveBeenCalledTimes(1);
    expect(chart._timeScale.fitContent).toHaveBeenCalledTimes(1);
  });

  it('clears liveBar when setData is called (prevents Cannot update oldest data)', () => {
    component.symbol = 'BTC/USD';
    fixture.detectChanges();
    const { series } = wireFakeChart(component);
    (component as any)._subscribeBars();

    // Set a stale liveBar manually (simulates a live tick that arrived before setData)
    (component as any).liveBar = { time: 1000, open: 100, high: 100, low: 100, close: 100 };

    const bars = [makeBar('2026-01-01T00:00:00Z', 60000)];
    store.setState({ marketData: { ...BASE_STATE.marketData, bars: { 'BTC/USD': bars } } });
    fixture.detectChanges(); // isNewDataset → setData path

    expect(series.setData).toHaveBeenCalledTimes(1);
    expect((component as any).liveBar).toBeNull(); // must be cleared
  });

  it('live bar time is clamped to renderedLastBarTime to prevent going backwards', () => {
    component.symbol = 'BTC/USD';
    fixture.detectChanges();
    const { series } = wireFakeChart(component);
    (component as any)._subscribeBars();

    // Load a bar that is FAR in the future relative to Date.now() in the test env
    // by faking renderedLastBarTime to be larger than Math.floor(now/300)*300
    const bars = [makeBar('2026-01-01T00:00:00Z', 60000)];
    store.setState({ marketData: { ...BASE_STATE.marketData, bars: { 'BTC/USD': bars } } });
    fixture.detectChanges();

    // Manually advance renderedLastBarTime beyond what Date.now()/300 would give
    const futureBarTime = Math.floor(Date.now() / 1000 / 300) * 300 + 300;
    (component as any).renderedLastBarTime = futureBarTime;
    series.update.calls.reset();

    // Quote tick fires — barTime from Date.now() would be < futureBarTime
    const quote = makeQuote('BTC/USD', 60100);
    store.setState({
      marketData: { ...BASE_STATE.marketData, bars: { 'BTC/USD': bars }, quotes: { 'BTC/USD': quote } },
    });
    fixture.detectChanges();

    const candle = series.update.calls.mostRecent().args[0];
    expect(candle.time as number).toBeGreaterThanOrEqual(futureBarTime);
  });

  // ── Tick-level live bar synthesis ──────────────────────────────────────────

  it('calls series.update() with a live candle on each quote tick', () => {
    component.symbol = 'BTC/USD';
    fixture.detectChanges();
    const { series } = wireFakeChart(component);
    (component as any)._subscribeBars();

    const bars = [makeBar('2026-01-01T00:00:00Z', 60000)];
    store.setState({ marketData: { ...BASE_STATE.marketData, bars: { 'BTC/USD': bars } } });
    fixture.detectChanges();
    series.update.calls.reset();

    store.setState({
      marketData: {
        ...BASE_STATE.marketData,
        bars: { 'BTC/USD': bars },
        quotes: { 'BTC/USD': makeQuote('BTC/USD', 60100, 60105) },
      },
    });
    fixture.detectChanges();

    expect(series.update).toHaveBeenCalled();
    const candle = series.update.calls.mostRecent().args[0];
    expect(candle.open).toBe(60105);
    expect(candle.close).toBe(60105);
  });

  it('tracks high/low/close across multiple ticks within the same bar period', () => {
    component.symbol = 'BTC/USD';
    fixture.detectChanges();
    const { series } = wireFakeChart(component);
    (component as any)._subscribeBars();

    const bars = [makeBar('2026-01-01T00:00:00Z', 60000)];
    const base = { ...BASE_STATE.marketData, bars: { 'BTC/USD': bars } };
    store.setState({ marketData: base });
    fixture.detectChanges();
    series.update.calls.reset();

    store.setState({ marketData: { ...base, quotes: { 'BTC/USD': makeQuote('BTC/USD', 60200) } } });
    fixture.detectChanges();
    store.setState({ marketData: { ...base, quotes: { 'BTC/USD': makeQuote('BTC/USD', 60300) } } });
    fixture.detectChanges();
    store.setState({ marketData: { ...base, quotes: { 'BTC/USD': makeQuote('BTC/USD', 60100) } } });
    fixture.detectChanges();

    const last = series.update.calls.mostRecent().args[0];
    expect(last.open).toBe(60200);  // first tick price
    expect(last.high).toBe(60300);  // highest seen
    expect(last.low).toBe(60100);   // lowest seen
    expect(last.close).toBe(60100); // latest price
  });

  it('uses bidPrice when lastPrice is null', () => {
    component.symbol = 'BTC/USD';
    fixture.detectChanges();
    const { series } = wireFakeChart(component);
    (component as any)._subscribeBars();

    const bars = [makeBar('2026-01-01T00:00:00Z', 60000)];
    store.setState({
      marketData: {
        ...BASE_STATE.marketData,
        bars: { 'BTC/USD': bars },
        quotes: { 'BTC/USD': makeQuote('BTC/USD', 60050, null) },
      },
    });
    fixture.detectChanges();

    const candle = series.update.calls.mostRecent().args[0];
    expect(candle.open).toBe(60050);
    expect(candle.close).toBe(60050);
  });
});
