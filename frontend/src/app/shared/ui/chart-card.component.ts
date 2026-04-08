import {
  ChangeDetectionStrategy,
  Component,
  Input,
  inject,
} from '@angular/core';
import { CommonModule, DOCUMENT } from '@angular/common';
import {
  Chart,
  ChartConfiguration,
  ChartData,
  ChartOptions,
  ChartType,
  registerables,
} from 'chart.js';
import { BaseChartDirective } from 'ng2-charts';
import { ThemeService } from '../../core/services/theme.service';

Chart.register(...registerables);

@Component({
  selector: 'app-chart-card',
  standalone: true,
  imports: [CommonModule, BaseChartDirective],
  template: `
    <section class="chart-card">
      <header class="chart-card__header">
        <div>
          <h3 class="chart-card__title">{{ title }}</h3>
          @if (subtitle) {
            <p class="chart-card__subtitle">{{ subtitle }}</p>
          }
        </div>
        <ng-content select="[chart-actions]"></ng-content>
      </header>

      <div class="chart-card__canvas" [style.height]="height">
        <canvas baseChart [data]="data" [type]="type" [options]="resolvedOptions"></canvas>
      </div>
    </section>
  `,
  styles: [`
    .chart-card {
      background: linear-gradient(180deg, color-mix(in srgb, var(--surface-2) 92%, transparent), color-mix(in srgb, var(--surface-3) 88%, transparent));
      border: 1px solid var(--border-subtle);
      border-radius: var(--radius-xl);
      box-shadow: var(--shadow-soft);
      display: flex;
      flex-direction: column;
      gap: 1rem;
      min-height: 100%;
      padding: 1.2rem 1.25rem;
    }

    .chart-card__header {
      align-items: flex-start;
      display: flex;
      justify-content: space-between;
      gap: 1rem;
    }

    .chart-card__title {
      color: var(--text-strong);
      font-size: 1rem;
      letter-spacing: -0.02em;
      margin: 0;
    }

    .chart-card__subtitle {
      color: var(--text-muted);
      font-size: 0.84rem;
      margin: 0.35rem 0 0;
    }

    .chart-card__canvas {
      min-height: 14rem;
      position: relative;
    }
  `],
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class ChartCardComponent {
  private readonly document = inject(DOCUMENT);
  private readonly themeService = inject(ThemeService);

  @Input() title = '';
  @Input() subtitle = '';
  @Input() height = '18rem';
  @Input() type: ChartType = 'line';
  @Input() data: ChartData = { datasets: [] };
  @Input() options: ChartOptions = {};

  get resolvedOptions(): ChartConfiguration['options'] {
    this.themeService.resolvedTheme();
    const styles = getComputedStyle(this.document.documentElement);
    const textStrong = styles.getPropertyValue('--text-strong').trim() || '#ebf1ff';
    const textMuted = styles.getPropertyValue('--text-muted').trim() || '#8d98b9';
    const borderSubtle = styles.getPropertyValue('--border-subtle').trim() || 'rgba(115, 126, 166, 0.22)';
    const chartGrid = styles.getPropertyValue('--chart-grid-color').trim() || 'rgba(115, 126, 166, 0.08)';
    const tooltipBackground =
      styles.getPropertyValue('--chart-tooltip-background').trim() || 'rgba(11, 16, 31, 0.94)';

    const mergedOptions: ChartOptions = {
      animation: false,
      maintainAspectRatio: false,
      interaction: {
        intersect: false,
        mode: 'index',
      },
      plugins: {
        legend: {
          display: false,
          labels: {
            color: textStrong,
            font: {
              family: 'IBM Plex Sans, Avenir Next, Segoe UI, sans-serif',
            },
          },
        },
        tooltip: {
          backgroundColor: tooltipBackground,
          borderColor: borderSubtle,
          borderWidth: 1,
          bodyColor: textStrong,
          displayColors: true,
          padding: 12,
          titleColor: textStrong,
        },
      },
      scales: {
        x: {
          border: {
            display: false,
          },
          grid: {
            color: chartGrid,
            drawTicks: false,
          },
          ticks: {
            color: textMuted,
            font: {
              family: 'IBM Plex Sans, Avenir Next, Segoe UI, sans-serif',
              size: 11,
            },
          },
        },
        y: {
          border: {
            display: false,
          },
          grid: {
            color: chartGrid,
            drawTicks: false,
          },
          ticks: {
            color: textMuted,
            font: {
              family: 'IBM Plex Sans, Avenir Next, Segoe UI, sans-serif',
              size: 11,
            },
          },
        },
      },
      ...this.options,
    };

    return mergedOptions;
  }
}
