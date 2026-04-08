import { TestBed } from '@angular/core/testing';
import { provideMockActions } from '@ngrx/effects/testing';
import { MockStore, provideMockStore } from '@ngrx/store/testing';
import { HttpClientTestingModule, HttpTestingController } from '@angular/common/http/testing';
import { BehaviorSubject, Subject } from 'rxjs';
import { MarketDataEffects } from './market-data.effects';
import { WebSocketService, ConnectionStatus, WsMessage } from '../../core/services/websocket.service';
import { loginSuccess, loadCurrentUserSuccess } from '../auth/auth.actions';
import * as MarketDataActions from './market-data.actions';

const INITIAL_STATE = {
  marketData: {
    watchSymbols: ['BTC/USD', 'ETH/USD'],
    quotes: {},
    bars: {},
    barTimeframes: {},
    wsConnected: false,
  },
};

class MockWebSocketService {
  status$ = new BehaviorSubject<ConnectionStatus>('disconnected');
  private messages$ = new Subject<WsMessage>();
  subscribedChannels = new Set<string>();

  connect = jasmine.createSpy('connect');
  disconnect = jasmine.createSpy('disconnect');
  subscribe = jasmine.createSpy('subscribe').and.callFake((channels: string[]) => {
    channels.forEach((c: string) => this.subscribedChannels.add(c));
  });
  unsubscribe = jasmine.createSpy('unsubscribe').and.callFake((channels: string[]) => {
    channels.forEach((c: string) => this.subscribedChannels.delete(c));
  });
  channel = jasmine.createSpy('channel').and.returnValue(this.messages$.asObservable());

  simulateConnected(): void {
    this.status$.next('connected');
  }

  simulateMessage(msg: WsMessage): void {
    this.messages$.next(msg);
  }
}

describe('MarketDataEffects', () => {
  let effects: MarketDataEffects;
  let actions$: Subject<any>;
  let store: MockStore;
  let wsMock: MockWebSocketService;
  let httpMock: HttpTestingController;

  beforeEach(() => {
    actions$ = new Subject();
    wsMock = new MockWebSocketService();

    TestBed.configureTestingModule({
      imports: [HttpClientTestingModule],
      providers: [
        MarketDataEffects,
        provideMockActions(() => actions$),
        provideMockStore({ initialState: INITIAL_STATE }),
        { provide: WebSocketService, useValue: wsMock },
      ],
    });

    effects = TestBed.inject(MarketDataEffects);
    store = TestBed.inject(MockStore);
    httpMock = TestBed.inject(HttpTestingController);
  });

  afterEach(() => {
    httpMock.verify();
    store.resetSelectors();
  });

  describe('connectOnAuth$', () => {
    it('calls ws.connect() on loadCurrentUserSuccess', () => {
      // Subscribe to effect to activate it
      effects.connectOnAuth$.subscribe();

      actions$.next(loadCurrentUserSuccess({ user: { id: '1', email: 'a@b.com', name: 'A', role: 'trader' } as any }));

      expect(wsMock.connect).toHaveBeenCalledTimes(1);
    });

    it('calls ws.connect() on loginSuccess', () => {
      effects.connectOnAuth$.subscribe();

      actions$.next(loginSuccess({ user: { id: '1', email: 'a@b.com', name: 'A', role: 'trader' } as any, token: 'tok' }));

      expect(wsMock.connect).toHaveBeenCalledTimes(1);
    });

    it('subscribes streams when status$ emits connected', () => {
      effects.connectOnAuth$.subscribe();

      actions$.next(loadCurrentUserSuccess({ user: { id: '1', email: 'a@b.com', name: 'A', role: 'trader' } as any }));
      wsMock.simulateConnected();

      expect(wsMock.subscribe).toHaveBeenCalled();
      // allArgs() → [ [ [channels] ] ] (calls × args × channels), so flat(2) to get channel strings
      const allChannels = (wsMock.subscribe.calls.allArgs() as any[]).flat(2) as string[];
      expect(allChannels).toContain('market.quote.BTC/USD');
      expect(allChannels).toContain('market.quote.ETH/USD');
      expect(allChannels).not.toContain('market.quote.*');
      expect(allChannels).not.toContain('market.bar.*');
    });

    it('re-subscribes on every reconnect without re-auth', () => {
      effects.connectOnAuth$.subscribe();

      actions$.next(loadCurrentUserSuccess({ user: { id: '1', email: 'a@b.com', name: 'A', role: 'trader' } as any }));

      wsMock.simulateConnected(); // first connect
      const callsAfterFirst = wsMock.subscribe.calls.count();

      wsMock.status$.next('disconnected');
      wsMock.simulateConnected(); // reconnect — no auth action

      expect(wsMock.subscribe.calls.count()).toBeGreaterThan(callsAfterFirst);
    });

    it('does not set up duplicate wsSub on second auth action', () => {
      effects.connectOnAuth$.subscribe();

      actions$.next(loadCurrentUserSuccess({ user: { id: '1' } as any }));
      actions$.next(loginSuccess({ user: { id: '1' } as any, token: 'tok' }));
      wsMock.simulateConnected();

      // _listenForConnection guard: wsSub should only be created once
      // Verify subscribe called exactly once (not twice for one connected event)
      const subscribeCalls = wsMock.subscribe.calls.count();
      expect(subscribeCalls).toBe(1);
    });
  });

  describe('loadBars$', () => {
    it('dispatches barsLoaded on successful HTTP response', (done) => {
      const bars = [
        { symbol: 'BTC/USD', interval: '5Min', open: 60000, high: 61000, low: 59000, close: 60500, volume: 10, timestamp: '2026-01-01T00:00:00Z' },
      ];

      effects.loadBars$.subscribe((action) => {
        expect(action.type).toBe(MarketDataActions.barsLoaded.type);
        expect((action as any).symbol).toBe('BTC/USD');
        expect((action as any).bars).toEqual(bars);
        done();
      });

      actions$.next(MarketDataActions.loadBars({ symbol: 'BTC/USD' }));

      const req = httpMock.expectOne(r => r.url.includes('/market-data/bars'));
      expect(req.request.url).toContain('/market-data/bars/BTC%2FUSD');
      expect(req.request.urlWithParams).toContain('timeframe=5Min');
      req.flush(bars);
    });

    it('completes silently on HTTP error (no dispatch)', () => {
      const dispatched: any[] = [];
      effects.loadBars$.subscribe(a => dispatched.push(a));

      actions$.next(MarketDataActions.loadBars({ symbol: 'INVALID' }));

      const req = httpMock.expectOne(r => r.url.includes('/market-data/bars'));
      req.flush('error', { status: 502, statusText: 'Bad Gateway' });

      expect(dispatched.length).toBe(0);
    });

    it('cancels prior request when symbol changes quickly (switchMap)', () => {
      const dispatched: any[] = [];
      effects.loadBars$.subscribe(a => dispatched.push(a));

      actions$.next(MarketDataActions.loadBars({ symbol: 'BTC/USD', timeframe: '1Min' }));
      actions$.next(MarketDataActions.loadBars({ symbol: 'ETH/USD', timeframe: '15Min' })); // cancels BTC

      const reqs = httpMock.match(r => r.url.includes('/market-data/bars'));
      expect(reqs.length).toBe(2);
      expect(reqs[0].request.urlWithParams).toContain('timeframe=1Min');
      expect(reqs[1].request.urlWithParams).toContain('timeframe=15Min');
      // reqs[0] (BTC) was cancelled by switchMap — flushing a cancelled request throws, so skip it
      reqs[1].flush([{ symbol: 'ETH/USD', interval: '5Min', open: 2000, high: 2100, low: 1900, close: 2050, volume: 5, timestamp: '2026-01-01T00:00:00Z' }]);

      expect(dispatched.length).toBe(1);
      expect((dispatched[0] as any).symbol).toBe('ETH/USD');
    });
  });

  describe('quote message handling', () => {
    it('dispatches quoteReceived when a market.quote.* message arrives', () => {
      const dispatched: any[] = [];
      // eslint-disable-next-line @typescript-eslint/no-explicit-any
      spyOn(store as any, 'dispatch').and.callFake((a: any) => dispatched.push(a));

      effects.connectOnAuth$.subscribe();
      actions$.next(loadCurrentUserSuccess({ user: { id: '1' } as any }));
      wsMock.simulateConnected();

      wsMock.simulateMessage({
        channel: 'market.quote.BTC/USD',
        data: {
          symbol: 'BTC/USD',
          bid_price: '66000',
          ask_price: '66010',
          last_price: null,
          spread: '10',
        },
        timestamp: '2026-03-28T20:00:00Z',
      });

      const quoteAction = dispatched.find(a => a.type === MarketDataActions.quoteReceived.type);
      expect(quoteAction).toBeDefined();
      expect(quoteAction.quote.symbol).toBe('BTC/USD');
      expect(quoteAction.quote.bidPrice).toBe(66000);
    });
  });
});
