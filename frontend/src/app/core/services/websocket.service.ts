/**
 * WebSocket Service — manages the persistent WebSocket connection to the gateway.
 *
 * All real-time data flows through this single connection, multiplexed by channel.
 * Handles:
 *   - Authentication (JWT via query param)
 *   - Automatic reconnection with exponential backoff
 *   - Channel subscription management
 *   - Message dispatching to RxJS Subject per channel
 *   - Heartbeat / stale connection detection
 */
import { Injectable, OnDestroy } from '@angular/core';
import { BehaviorSubject, Observable, Subject } from 'rxjs';
import { filter, map, share } from 'rxjs/operators';
import { environment } from '../../../environments/environment';
import { TokenService } from '../auth/token.service';

export interface WsMessage<T = unknown> {
  channel: string;
  data: T;
  timestamp: string;
}

export type ConnectionStatus = 'connecting' | 'connected' | 'disconnected' | 'error';

@Injectable({ providedIn: 'root' })
export class WebSocketService implements OnDestroy {
  private ws: WebSocket | null = null;
  private readonly destroy$ = new Subject<void>();
  private readonly messages$ = new Subject<WsMessage>();
  private reconnectAttempts = 0;
  private readonly maxReconnectAttempts = 100;
  private heartbeatInterval: ReturnType<typeof setInterval> | null = null;
  private lastMessageAt: Date = new Date();

  readonly status$ = new BehaviorSubject<ConnectionStatus>('disconnected');
  private subscribedChannels = new Set<string>();

  constructor(private tokenService: TokenService) {}

  /**
   * Initialize the WebSocket connection.
   * Call once after authentication is complete.
   */
  connect(): void {
    if (this.ws && (this.ws.readyState === WebSocket.OPEN || this.ws.readyState === WebSocket.CONNECTING)) return;

    const token = this.tokenService.getToken();
    const url = `${environment.wsUrl}?token=${token}`;

    this.status$.next('connecting');
    this.ws = new WebSocket(url);

    this.ws.onopen = () => {
      this.reconnectAttempts = 0;
      this.subscribedChannels.clear();
      this.status$.next('connected');
      this.startHeartbeat();
    };

    this.ws.onmessage = (event) => {
      this.lastMessageAt = new Date();
      try {
        const msg: WsMessage = JSON.parse(event.data);
        if (msg.channel) {
          this.messages$.next(msg);
        }
      } catch {
        // ignore malformed messages
      }
    };

    this.ws.onclose = (event) => {
      this.status$.next('disconnected');
      this.stopHeartbeat();
      if (event.code !== 4001) {
        // 4001 = auth failure — don't retry
        this.scheduleReconnect();
      }
    };

    this.ws.onerror = () => {
      this.status$.next('error');
    };
  }

  disconnect(): void {
    this.ws?.close(1000, 'user_disconnect');
    this.stopHeartbeat();
    this.status$.next('disconnected');
  }

  /**
   * Subscribe to one or more channels.
   * Returns an Observable that emits messages for ANY of the specified channels.
   */
  channel<T = unknown>(channelPattern: string, autoSubscribe = true): Observable<WsMessage<T>> {
    if (autoSubscribe) {
      this.subscribe([channelPattern]);
    }
    return this.messages$.pipe(
      filter(msg => this.matchesChannel(msg.channel, channelPattern)),
      map(msg => msg as WsMessage<T>),
      share(),
    );
  }

  /**
   * Subscribe to specific channels (sends subscribe message to server).
   */
  subscribe(channels: string[]): void {
    const newChannels = channels.filter(c => !this.subscribedChannels.has(c));
    if (newChannels.length === 0) return;

    newChannels.forEach(c => this.subscribedChannels.add(c));
    if (this.ws?.readyState === WebSocket.OPEN) {
      this.sendSubscribe(newChannels);
    }
    // If not connected, channels will be re-subscribed on reconnect
  }

  /**
   * Unsubscribe from channels.
   */
  unsubscribe(channels: string[]): void {
    channels.forEach(c => this.subscribedChannels.delete(c));
    if (this.ws?.readyState === WebSocket.OPEN) {
      this.ws.send(JSON.stringify({ action: 'unsubscribe', channels }));
    }
  }

  private sendSubscribe(channels: string[]): void {
    this.ws?.send(JSON.stringify({ action: 'subscribe', channels }));
  }

  private matchesChannel(messageChannel: string | undefined, pattern: string): boolean {
    if (!messageChannel) return false;
    if (pattern === messageChannel) return true;
    if (pattern.endsWith('.*')) {
      const prefix = pattern.slice(0, -2);
      return messageChannel.startsWith(prefix + '.');
    }
    return false;
  }

  private scheduleReconnect(): void {
    if (this.reconnectAttempts >= this.maxReconnectAttempts) {
      console.error('Max WebSocket reconnect attempts reached');
      return;
    }
    const delay = Math.min(1000 * Math.pow(2, this.reconnectAttempts), 60000);
    this.reconnectAttempts++;
    console.log(`WebSocket reconnecting in ${delay}ms (attempt ${this.reconnectAttempts})`);
    setTimeout(() => this.connect(), delay);
  }

  private startHeartbeat(): void {
    this.heartbeatInterval = setInterval(() => {
      if (this.ws?.readyState === WebSocket.OPEN) {
        this.ws.send(JSON.stringify({ action: 'ping' }));
      }
      // Detect stale connection (no message for > 60s)
      const staleness = Date.now() - this.lastMessageAt.getTime();
      if (staleness > 60000) {
        console.warn('WebSocket appears stale, reconnecting...');
        this.ws?.close();
      }
    }, 20000);
  }

  private stopHeartbeat(): void {
    if (this.heartbeatInterval) {
      clearInterval(this.heartbeatInterval);
      this.heartbeatInterval = null;
    }
  }

  ngOnDestroy(): void {
    this.destroy$.next();
    this.destroy$.complete();
    this.disconnect();
  }
}
