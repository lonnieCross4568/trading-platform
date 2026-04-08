import { ChangeDetectionStrategy, Component, Input } from '@angular/core';
import { CommonModule } from '@angular/common';

export type AppIconName =
  | 'dashboard'
  | 'market'
  | 'strategy'
  | 'backtest'
  | 'portfolio'
  | 'signal'
  | 'report'
  | 'settings'
  | 'search'
  | 'bell'
  | 'menu'
  | 'watchlist'
  | 'chart'
  | 'trade'
  | 'alert'
  | 'spark'
  | 'user'
  | 'logout'
  | 'download'
  | 'play'
  | 'clock'
  | 'filter'
  | 'risk'
  | 'book'
  | 'plus';

type IconDefinition = {
  paths: string[];
  circle?: string;
};

const ICONS: Record<AppIconName, IconDefinition> = {
  dashboard: {
    paths: [
      'M4 5.5h7v5H4z',
      'M13 5.5h7v8h-7z',
      'M4 12.5h7V20H4z',
      'M13 15.5h7V20h-7z',
    ],
  },
  market: {
    paths: [
      'M4 17.5 9 12l3.5 3.5L20 7',
      'M17 7h3v3',
      'M4 20h16',
    ],
  },
  strategy: {
    paths: [
      'M12 4 19 8v4c0 4.2-2.5 7.6-7 8-4.5-.4-7-3.8-7-8V8l7-4Z',
      'm9.5 6.2-7.5 4.1-7.5-4.1',
      'M12 10.3v9.5',
    ],
  },
  backtest: {
    paths: [
      'M5 4.5h14',
      'M7 4.5v4.2l3.3 4.1L7 17v2.5h10V17l-3.3-4.2L17 8.7V4.5',
      'M9.3 10.7h5.4',
    ],
  },
  portfolio: {
    paths: [
      'M4 8.5h16v10a1.5 1.5 0 0 1-1.5 1.5h-13A1.5 1.5 0 0 1 4 18.5z',
      'M4 8.5 7.4 5h10.2L20 8.5',
      'M14.5 13.5h3',
    ],
  },
  signal: {
    paths: [
      'M4 14c2.2 0 2.2-4 4.4-4s2.2 8 4.4 8 2.2-12 4.4-12S19.8 14 22 14',
      'M4 19.5h18',
    ],
  },
  report: {
    paths: [
      'M6 20V10',
      'M12 20V4',
      'M18 20v-7',
      'M4 20h16',
    ],
  },
  settings: {
    paths: [
      'M4 7h8',
      'M16 7h4',
      'M12 7a2 2 0 1 0 0 .01',
      'M4 17h4',
      'M12 17h8',
      'M8 17a2 2 0 1 0 0 .01',
    ],
  },
  search: {
    paths: [
      'm20 20-3.8-3.8',
    ],
    circle: 'M10.5 17a6.5 6.5 0 1 1 0-13 6.5 6.5 0 0 1 0 13Z',
  },
  bell: {
    paths: [
      'M6.5 17.5h11l-1.1-1.8a4.4 4.4 0 0 1-.6-2.3V11a3.8 3.8 0 0 0-7.6 0v2.4c0 .8-.2 1.6-.6 2.3Z',
      'M10 19.5a2 2 0 0 0 4 0',
    ],
  },
  menu: {
    paths: [
      'M4 7h16',
      'M4 12h16',
      'M4 17h16',
    ],
  },
  watchlist: {
    paths: [
      'M2.5 12s3.6-5.5 9.5-5.5S21.5 12 21.5 12s-3.6 5.5-9.5 5.5S2.5 12 2.5 12Z',
      'M12 14.5a2.5 2.5 0 1 0 0-5 2.5 2.5 0 0 0 0 5Z',
    ],
  },
  chart: {
    paths: [
      'M5 18V9',
      'M10 18V6',
      'M15 18v-8',
      'M20 18v-5',
      'M3.5 20h17',
    ],
  },
  trade: {
    paths: [
      'M5 7h11',
      'm12 3 4 4-4 4',
      'M19 17H8',
      'm12 13-4 4 4 4',
    ],
  },
  alert: {
    paths: [
      'M12 4.5 20 19.5H4L12 4.5Z',
      'M12 10v4.5',
      'M12 17.1a.1.1 0 1 0 0 .2.1.1 0 0 0 0-.2',
    ],
  },
  spark: {
    paths: [
      'M4 15.5 8 11l3 2 5-6 4 3',
      'M4 19.5h16',
    ],
  },
  user: {
    paths: [
      'M12 13a4 4 0 1 0 0-8 4 4 0 0 0 0 8Z',
      'M5.5 20a6.5 6.5 0 0 1 13 0',
    ],
  },
  logout: {
    paths: [
      'M10 20H6.5A1.5 1.5 0 0 1 5 18.5v-13A1.5 1.5 0 0 1 6.5 4H10',
      'M14 16l4-4-4-4',
      'M18 12H9',
    ],
  },
  download: {
    paths: [
      'M12 4v10',
      'm8 10-4 4-4-4',
      'M4 19.5h16',
    ],
  },
  play: {
    paths: [
      'm9 7 8 5-8 5Z',
    ],
  },
  clock: {
    paths: [
      'M12 7v5l3 2',
    ],
    circle: 'M12 20a8 8 0 1 1 0-16 8 8 0 0 1 0 16Z',
  },
  filter: {
    paths: [
      'M4 6.5h16',
      'M7 12h10',
      'M10 17.5h4',
    ],
  },
  risk: {
    paths: [
      'M12 4 19 8v4c0 4.2-2.5 7.6-7 8-4.5-.4-7-3.8-7-8V8l7-4Z',
      'M12 8.5v6',
      'M12 17.1a.1.1 0 1 0 0 .2.1.1 0 0 0 0-.2',
    ],
  },
  book: {
    paths: [
      'M6 4.5h9.5A2.5 2.5 0 0 1 18 7v12.5H8.5A2.5 2.5 0 0 0 6 22Z',
      'M6 4.5A2.5 2.5 0 0 0 3.5 7v12.5H13',
      'M8.5 9.5h6',
    ],
  },
  plus: {
    paths: [
      'M12 5v14',
      'M5 12h14',
    ],
  },
};

@Component({
  selector: 'app-icon',
  standalone: true,
  imports: [CommonModule],
  template: `
    <svg
      class="app-icon"
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      stroke-linecap="round"
      stroke-linejoin="round"
      [attr.width]="size"
      [attr.height]="size"
      [attr.aria-label]="ariaLabel || null"
      [attr.role]="ariaLabel ? 'img' : 'presentation'"
      [style.stroke-width]="strokeWidth"
    >
      @if (definition.circle) {
        <path [attr.d]="definition.circle"></path>
      }
      @for (path of definition.paths; track path) {
        <path [attr.d]="path"></path>
      }
    </svg>
  `,
  styles: [`
    :host {
      align-items: center;
      color: inherit;
      display: inline-flex;
      flex-shrink: 0;
      justify-content: center;
      line-height: 1;
    }

    .app-icon {
      display: block;
      overflow: visible;
    }
  `],
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class AppIconComponent {
  @Input() name: AppIconName = 'spark';
  @Input() size = 18;
  @Input() strokeWidth = 1.8;
  @Input() ariaLabel = '';

  get definition(): IconDefinition {
    return ICONS[this.name] ?? ICONS.spark;
  }
}
