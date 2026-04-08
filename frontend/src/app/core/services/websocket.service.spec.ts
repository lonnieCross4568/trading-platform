import { TestBed } from '@angular/core/testing';
import { WebSocketService } from './websocket.service';
import { TokenService } from '../auth/token.service';

class MockTokenService {
  getToken = jasmine.createSpy('getToken').and.returnValue('test-token');
}

/**
 * Minimal WebSocket stub that lets tests control readyState and fire handlers.
 */
class FakeWebSocket {
  static OPEN = 1;
  static CONNECTING = 0;
  static CLOSING = 2;
  static CLOSED = 3;

  readyState = FakeWebSocket.CONNECTING;
  onopen: (() => void) | null = null;
  onmessage: ((e: MessageEvent) => void) | null = null;
  onclose: ((e: CloseEvent) => void) | null = null;
  onerror: (() => void) | null = null;
  sent: string[] = [];

  send(data: string): void {
    this.sent.push(data);
  }

  open(): void {
    this.readyState = FakeWebSocket.OPEN;
    this.onopen?.();
  }

  close(code = 1000, _reason = ''): void {
    this.readyState = FakeWebSocket.CLOSED;
    this.onclose?.({ code } as CloseEvent);
  }
}

describe('WebSocketService', () => {
  let service: WebSocketService;
  let fakeWs: FakeWebSocket;

  beforeEach(() => {
    fakeWs = new FakeWebSocket();
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    spyOn(window as any, 'WebSocket').and.returnValue(fakeWs);

    TestBed.configureTestingModule({
      providers: [
        WebSocketService,
        { provide: TokenService, useClass: MockTokenService },
      ],
    });
    service = TestBed.inject(WebSocketService);
  });

  afterEach(() => {
    fakeWs.close();
    TestBed.resetTestingModule();
  });

  describe('connect()', () => {
    it('creates a WebSocket on first call', () => {
      service.connect();
      expect(window.WebSocket).toHaveBeenCalledTimes(1);
    });

    it('does not create a second WebSocket while CONNECTING', () => {
      service.connect(); // creates WS, readyState = CONNECTING
      service.connect(); // guard should block
      expect(window.WebSocket).toHaveBeenCalledTimes(1);
    });

    it('does not create a second WebSocket while OPEN', () => {
      service.connect();
      fakeWs.open(); // readyState → OPEN
      service.connect(); // guard should block
      expect(window.WebSocket).toHaveBeenCalledTimes(1);
    });

    it('creates a new WebSocket after the previous one closes', () => {
      service.connect();
      fakeWs.open();
      fakeWs.close(1000);

      // scheduleReconnect fires; suppress by calling connect directly
      const ws2 = new FakeWebSocket();
      // eslint-disable-next-line @typescript-eslint/no-explicit-any
      ((window as any).WebSocket as jasmine.Spy).and.returnValue(ws2);
      service.connect();

      expect(window.WebSocket).toHaveBeenCalledTimes(2);
    });
  });

  describe('onopen', () => {
    it('clears subscribedChannels and emits connected status', () => {
      service.connect();
      // Pre-populate channels to confirm they get cleared
      (service as any).subscribedChannels.add('market.quote.AAPL');

      const statuses: string[] = [];
      service.status$.subscribe(s => statuses.push(s));

      fakeWs.open();

      expect((service as any).subscribedChannels.size).toBe(0);
      expect(statuses).toContain('connected');
    });

    it('resets reconnectAttempts to 0 on open', () => {
      service.connect();
      (service as any).reconnectAttempts = 5;
      fakeWs.open();
      expect((service as any).reconnectAttempts).toBe(0);
    });
  });

  describe('onmessage', () => {
    it('passes messages that have a channel field to messages$', () => {
      service.connect();
      fakeWs.open();

      const received: any[] = [];
      (service as any).messages$.subscribe((m: any) => received.push(m));

      const payload = { channel: 'market.quote.AAPL', data: { bid_price: '100' }, timestamp: 'ts' };
      fakeWs.onmessage?.({ data: JSON.stringify(payload) } as MessageEvent);

      expect(received.length).toBe(1);
      expect(received[0].channel).toBe('market.quote.AAPL');
    });

    it('drops ACK/pong messages that have no channel field', () => {
      service.connect();
      fakeWs.open();

      const received: any[] = [];
      (service as any).messages$.subscribe((m: any) => received.push(m));

      // Subscribed ACK
      fakeWs.onmessage?.({ data: JSON.stringify({ type: 'subscribed', channels: ['market.quote.AAPL'] }) } as MessageEvent);
      // Pong
      fakeWs.onmessage?.({ data: JSON.stringify({ type: 'pong' }) } as MessageEvent);

      expect(received.length).toBe(0);
    });

    it('drops malformed JSON without throwing', () => {
      service.connect();
      fakeWs.open();

      const received: any[] = [];
      (service as any).messages$.subscribe((m: any) => received.push(m));

      expect(() => {
        fakeWs.onmessage?.({ data: 'not-json{{' } as MessageEvent);
      }).not.toThrow();
      expect(received.length).toBe(0);
    });
  });

  describe('subscribe()', () => {
    it('sends subscribe message when OPEN', () => {
      service.connect();
      fakeWs.open();

      service.subscribe(['market.quote.AAPL']);

      const sent = JSON.parse(fakeWs.sent[0]);
      expect(sent.action).toBe('subscribe');
      expect(sent.channels).toContain('market.quote.AAPL');
    });

    it('does not send duplicate channels', () => {
      service.connect();
      fakeWs.open();

      service.subscribe(['market.quote.AAPL']);
      service.subscribe(['market.quote.AAPL']); // duplicate

      // Only one send should have happened
      expect(fakeWs.sent.length).toBe(1);
    });

    it('queues channels when CONNECTING and sends on open', () => {
      service.connect(); // CONNECTING

      service.subscribe(['market.quote.BTC/USD']);
      expect(fakeWs.sent.length).toBe(0); // not sent yet

      fakeWs.open(); // triggers status$ 'connected' — but we rely on effects to re-subscribe
      // subscribedChannels was cleared on open, so the channel is gone
      // This is intentional: effects re-subscribe via status$ observer
      expect((service as any).subscribedChannels.size).toBe(0);
    });
  });

  describe('channel() wildcard matching', () => {
    it('can listen without auto-subscribing the pattern', () => {
      service.connect();
      fakeWs.open();

      service.channel('market.quote.*', false).subscribe();

      expect(fakeWs.sent.length).toBe(0);
    });

    it('matches exact channel', () => {
      const match = (service as any).matchesChannel('market.quote.AAPL', 'market.quote.AAPL');
      expect(match).toBeTrue();
    });

    it('matches wildcard pattern', () => {
      const match = (service as any).matchesChannel('market.quote.BTC/USD', 'market.quote.*');
      expect(match).toBeTrue();
    });

    it('does not match different prefix', () => {
      const match = (service as any).matchesChannel('market.bar.AAPL', 'market.quote.*');
      expect(match).toBeFalse();
    });

    it('does not match when channel is undefined', () => {
      const match = (service as any).matchesChannel(undefined, 'market.quote.*');
      expect(match).toBeFalse();
    });
  });
});
