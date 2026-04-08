import { ChangeDetectionStrategy, Component, Input } from '@angular/core';
import { CommonModule } from '@angular/common';
import { AppIconComponent, AppIconName } from './app-icon.component';

@Component({
  selector: 'app-metric-card',
  standalone: true,
  imports: [CommonModule, AppIconComponent],
  template: `
    <section class="metric-card">
      <div class="metric-card__header">
        <div>
          <p class="metric-card__label">{{ label }}</p>
          @if (caption) {
            <p class="metric-card__caption">{{ caption }}</p>
          }
        </div>
        @if (icon) {
          <span class="metric-card__icon">
            <app-icon [name]="icon" [size]="18"></app-icon>
          </span>
        }
      </div>

      <div class="metric-card__value">{{ value }}</div>

      @if (delta || helper) {
        <div class="metric-card__footer">
          @if (delta) {
            <span class="metric-card__delta" [class.positive]="deltaTone === 'positive'" [class.negative]="deltaTone === 'negative'">
              {{ delta }}
            </span>
          }
          @if (helper) {
            <span class="metric-card__helper">{{ helper }}</span>
          }
        </div>
      }
    </section>
  `,
  styles: [`
    .metric-card {
      background: linear-gradient(180deg, color-mix(in srgb, var(--surface-2) 94%, transparent), color-mix(in srgb, var(--surface-3) 90%, transparent));
      border: 1px solid var(--border-subtle);
      border-radius: var(--radius-lg);
      box-shadow: var(--shadow-soft);
      display: flex;
      flex-direction: column;
      gap: 1rem;
      min-height: 10.5rem;
      padding: 1.2rem 1.25rem;
      position: relative;
      overflow: hidden;
    }

    .metric-card::after {
      background: radial-gradient(circle at top right, color-mix(in srgb, var(--accent-500) 14%, transparent), transparent 58%);
      content: '';
      inset: 0;
      pointer-events: none;
      position: absolute;
    }

    .metric-card__header,
    .metric-card__footer {
      align-items: flex-start;
      display: flex;
      justify-content: space-between;
      gap: 0.75rem;
      position: relative;
      z-index: 1;
    }

    .metric-card__label {
      color: var(--text-muted);
      font-size: 0.76rem;
      font-weight: 600;
      letter-spacing: 0.08em;
      margin: 0;
      text-transform: uppercase;
    }

    .metric-card__caption,
    .metric-card__helper {
      color: var(--text-muted);
      font-size: 0.82rem;
      margin: 0;
    }

    .metric-card__icon {
      align-items: center;
      background: color-mix(in srgb, var(--surface-4) 82%, transparent);
      border: 1px solid var(--border-subtle);
      border-radius: 0.9rem;
      color: var(--accent-300);
      display: inline-flex;
      height: 2.3rem;
      justify-content: center;
      width: 2.3rem;
    }

    .metric-card__value {
      color: var(--text-strong);
      font-size: clamp(1.55rem, 1.1rem + 1vw, 2.2rem);
      font-variant-numeric: tabular-nums;
      font-weight: 700;
      letter-spacing: -0.04em;
      line-height: 1;
      position: relative;
      z-index: 1;
    }

    .metric-card__delta {
      font-size: 0.84rem;
      font-weight: 600;
    }

    .metric-card__delta.positive {
      color: var(--positive-300);
    }

    .metric-card__delta.negative {
      color: var(--negative-300);
    }
  `],
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class MetricCardComponent {
  @Input() label = '';
  @Input() value = '';
  @Input() caption = '';
  @Input() helper = '';
  @Input() delta = '';
  @Input() deltaTone: 'positive' | 'negative' | 'neutral' = 'neutral';
  @Input() icon: AppIconName | null = null;
}
