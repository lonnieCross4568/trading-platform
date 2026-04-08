import { ChangeDetectionStrategy, Component, Input } from '@angular/core';
import { CommonModule } from '@angular/common';

type PillTone = 'positive' | 'negative' | 'warning' | 'info' | 'neutral';

const POSITIVE_VALUES = new Set([
  'active',
  'approved',
  'applied',
  'completed',
  'connected',
  'healthy',
  'live',
  'open',
  'online',
  'ready',
  'synced',
]);

const NEGATIVE_VALUES = new Set([
  'cancelled',
  'error',
  'expired',
  'failed',
  'offline',
  'rejected',
  'risk',
  'stale',
  'stopped',
]);

const WARNING_VALUES = new Set([
  'archived',
  'degraded',
  'paused',
  'queued',
  'warning',
]);

const INFO_VALUES = new Set([
  'draft',
  'monitoring',
  'paper',
  'running',
  'scheduled',
]);

@Component({
  selector: 'app-status-pill',
  standalone: true,
  imports: [CommonModule],
  template: `
    <span class="status-pill" [class]="'status-pill tone-' + resolvedTone">
      <span class="status-dot"></span>
      <span>{{ label || value }}</span>
    </span>
  `,
  styles: [`
    .status-pill {
      align-items: center;
      background: color-mix(in srgb, var(--surface-4) 78%, transparent);
      border: 1px solid color-mix(in srgb, currentColor 28%, transparent);
      border-radius: 999px;
      display: inline-flex;
      font-size: 0.75rem;
      font-weight: 600;
      gap: 0.4rem;
      letter-spacing: 0.02em;
      line-height: 1;
      padding: 0.38rem 0.68rem;
      text-transform: capitalize;
      white-space: nowrap;
    }

    .status-dot {
      background: currentColor;
      border-radius: 999px;
      box-shadow: 0 0 12px color-mix(in srgb, currentColor 48%, transparent);
      height: 0.42rem;
      width: 0.42rem;
    }

    .tone-positive {
      color: var(--positive-300);
    }

    .tone-negative {
      color: var(--negative-300);
    }

    .tone-warning {
      color: var(--warning-300);
    }

    .tone-info {
      color: var(--accent-300);
    }

    .tone-neutral {
      color: var(--text-muted);
    }
  `],
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class StatusPillComponent {
  @Input() value = '';
  @Input() label = '';
  @Input() tone: PillTone | null = null;

  get resolvedTone(): PillTone {
    if (this.tone) {
      return this.tone;
    }

    const normalized = this.value.trim().toLowerCase();

    if (POSITIVE_VALUES.has(normalized)) {
      return 'positive';
    }
    if (NEGATIVE_VALUES.has(normalized)) {
      return 'negative';
    }
    if (WARNING_VALUES.has(normalized)) {
      return 'warning';
    }
    if (INFO_VALUES.has(normalized)) {
      return 'info';
    }

    return 'neutral';
  }
}
