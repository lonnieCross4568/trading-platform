import { CommonModule } from '@angular/common';
import {
  ChangeDetectionStrategy,
  Component,
  HostListener,
  inject,
  signal,
} from '@angular/core';
import { ActivatedRoute, NavigationEnd, Router, RouterLink, RouterLinkActive, RouterOutlet } from '@angular/router';
import { Store } from '@ngrx/store';
import { filter } from 'rxjs';
import { takeUntilDestroyed, toSignal } from '@angular/core/rxjs-interop';
import { logout } from '../../store/auth/auth.actions';
import { selectCurrentUser } from '../../store/auth/auth.selectors';
import { AppIconComponent, AppIconName } from '../../shared/ui/app-icon.component';
import { StatusPillComponent } from '../../shared/ui/status-pill.component';
import { selectWsConnected } from '../../store/market-data/market-data.selectors';

interface NavigationItem {
  label: string;
  route: string;
  icon: AppIconName;
  group: string;
  helper: string;
}

const NAVIGATION: NavigationItem[] = [
  {
    label: 'Trading Workspace',
    route: '/dashboard',
    icon: 'dashboard',
    group: 'Workspace',
    helper: 'Execution-centric command center',
  },
  {
    label: 'Market Overview',
    route: '/market',
    icon: 'market',
    group: 'Research',
    helper: 'Watchlists, price structure, and market context',
  },
  {
    label: 'Strategies',
    route: '/strategies',
    icon: 'strategy',
    group: 'Research',
    helper: 'Configs, AI tuning, and versioning',
  },
  {
    label: 'Backtests',
    route: '/backtests',
    icon: 'backtest',
    group: 'Research',
    helper: 'Simulation review and validation',
  },
  {
    label: 'Portfolio',
    route: '/portfolio',
    icon: 'portfolio',
    group: 'Execution',
    helper: 'Exposure, P&L, and allocation',
  },
  {
    label: 'Signal Monitor',
    route: '/signals',
    icon: 'signal',
    group: 'Execution',
    helper: 'Live signal triage and desk alerts',
  },
  {
    label: 'Reports',
    route: '/reports',
    icon: 'report',
    group: 'Control',
    helper: 'Performance reporting and exports',
  },
  {
    label: 'Settings',
    route: '/settings',
    icon: 'settings',
    group: 'Control',
    helper: 'Risk, broker, and workspace controls',
  },
];

@Component({
  selector: 'app-shell',
  standalone: true,
  imports: [
    CommonModule,
    RouterOutlet,
    RouterLink,
    RouterLinkActive,
    AppIconComponent,
    StatusPillComponent,
  ],
  template: `
    <div class="shell" [class.nav-open]="navOpen()">
      <div class="shell__overlay" (click)="closeNav()"></div>

      <aside class="shell__sidebar">
        <div class="shell__brand">
          <div class="brand-mark">
            <app-icon name="spark" [size]="20"></app-icon>
          </div>
          <div class="brand-copy">
            <span class="brand-kicker">AI-native systematic trading</span>
            <strong>VectorAlpha</strong>
            <p>Research, validate, rebalance</p>
          </div>
        </div>

        <div class="shell__status surface">
          <div>
            <span class="label">Environment</span>
            <strong>Paper trading</strong>
          </div>
          <app-status-pill [value]="wsConnected() ? 'connected' : 'degraded'"></app-status-pill>
        </div>

        <div class="shell__nav">
          @for (group of groups; track group) {
            <section class="nav-group">
              <p class="nav-group__label">{{ group }}</p>
              <div class="nav-list">
                @for (item of navigationByGroup[group]; track item.route) {
                  <a
                    [routerLink]="item.route"
                    routerLinkActive="active"
                    class="nav-item"
                    (click)="closeNav()"
                  >
                    <span class="nav-item__icon">
                      <app-icon [name]="item.icon" [size]="17"></app-icon>
                    </span>
                    <span class="nav-item__body">
                      <span class="nav-item__label">{{ item.label }}</span>
                      <span class="nav-item__helper">{{ item.helper }}</span>
                    </span>
                  </a>
                }
              </div>
            </section>
          }
        </div>

        <div class="shell__footer">
          @if (user(); as user) {
            <div class="account">
              <div class="account__avatar">{{ user.name.charAt(0).toUpperCase() }}</div>
              <div class="account__meta">
                <strong>{{ user.name }}</strong>
                <span>{{ user.role | titlecase }}</span>
              </div>
            </div>
          }

          <button type="button" class="logout-button" (click)="logout()">
            <app-icon name="logout" [size]="15"></app-icon>
            Sign out
          </button>
        </div>
      </aside>

      <div class="shell__main">
        <header class="shell__topbar">
          <div class="topbar__left">
            <button type="button" class="icon-button mobile-only" (click)="toggleNav()">
              <app-icon name="menu" [size]="18"></app-icon>
            </button>
            <div>
              <p class="topbar__eyebrow">{{ routeTitle().group }}</p>
              <h2>{{ routeTitle().title }}</h2>
            </div>
          </div>

          <div class="topbar__right">
            <label class="topbar__search">
              <app-icon name="search" [size]="15"></app-icon>
              <input placeholder="Search symbols, strategies, reports" />
            </label>
            <button type="button" class="icon-button">
              <app-icon name="bell" [size]="17"></app-icon>
            </button>
            <app-status-pill [value]="wsConnected() ? 'live' : 'warning'" [label]="wsConnected() ? 'Market feed live' : 'Feed degraded'"></app-status-pill>
          </div>
        </header>

        <main class="shell__content">
          <router-outlet></router-outlet>
        </main>
      </div>
    </div>
  `,
  styles: [`
    :host {
      display: block;
      min-height: 100vh;
    }

    .shell {
      display: grid;
      grid-template-columns: 18.5rem minmax(0, 1fr);
      min-height: 100vh;
      position: relative;
    }

    .shell__overlay {
      display: none;
    }

    .shell__sidebar {
      backdrop-filter: blur(24px);
      background: var(--shell-sidebar-background);
      border-right: 1px solid var(--border-subtle);
      display: flex;
      flex-direction: column;
      gap: 1.25rem;
      min-height: 100vh;
      padding: 1.25rem;
      position: sticky;
      top: 0;
    }

    .shell__main {
      display: flex;
      flex-direction: column;
      min-width: 0;
    }

    .shell__topbar {
      align-items: center;
      backdrop-filter: blur(24px);
      background: var(--shell-topbar-background);
      border-bottom: 1px solid var(--border-subtle);
      display: flex;
      gap: 1rem;
      justify-content: space-between;
      padding: 1rem 1.25rem;
      position: sticky;
      top: 0;
      z-index: 5;
    }

    .topbar__left,
    .topbar__right {
      align-items: center;
      display: flex;
      gap: 0.9rem;
    }

    .topbar__eyebrow {
      color: var(--text-soft);
      font-size: 0.75rem;
      font-weight: 700;
      letter-spacing: 0.1em;
      text-transform: uppercase;
    }

    .topbar__left h2 {
      color: var(--text-strong);
      font-size: 1.05rem;
      margin-top: 0.2rem;
    }

    .topbar__search {
      align-items: center;
      background: color-mix(in srgb, var(--surface-4) 78%, transparent);
      border: 1px solid var(--border-subtle);
      border-radius: 999px;
      color: var(--text-muted);
      display: inline-flex;
      gap: 0.55rem;
      min-width: min(21rem, 42vw);
      padding: 0.72rem 0.95rem;
    }

    .topbar__search input {
      background: transparent;
      border: none;
      color: var(--text-strong);
      outline: none;
      width: 100%;
    }

    .shell__content {
      min-width: 0;
    }

    .shell__brand,
    .shell__status,
    .account,
    .nav-item,
    .logout-button {
      border-radius: var(--radius-lg);
    }

    .shell__brand {
      align-items: center;
      display: flex;
      gap: 0.9rem;
      padding: 0.6rem 0.2rem;
    }

    .brand-copy {
      min-width: 0;
    }

    .brand-kicker {
      color: var(--accent-300);
      display: block;
      font-size: 0.68rem;
      font-weight: 700;
      letter-spacing: 0.14em;
      margin-bottom: 0.22rem;
      text-transform: uppercase;
    }

    .brand-mark {
      align-items: center;
      background: var(--brand-mark-background);
      border: 1px solid var(--brand-mark-border);
      border-radius: 1rem;
      color: var(--accent-300);
      display: inline-flex;
      height: 2.7rem;
      justify-content: center;
      width: 2.7rem;
    }

    .shell__brand strong {
      color: var(--text-strong);
      display: block;
      font-size: 1.08rem;
      letter-spacing: -0.04em;
    }

    .shell__brand p {
      color: var(--text-muted);
      font-size: 0.8rem;
      margin-top: 0.15rem;
    }

    .shell__status {
      align-items: center;
      background: color-mix(in srgb, var(--surface-3) 82%, transparent);
      border: 1px solid var(--border-subtle);
      display: flex;
      justify-content: space-between;
      padding: 0.95rem;
    }

    .shell__status .label {
      color: var(--text-muted);
      display: block;
      font-size: 0.75rem;
      letter-spacing: 0.08em;
      margin-bottom: 0.3rem;
      text-transform: uppercase;
    }

    .shell__status strong {
      color: var(--text-strong);
      font-size: 0.95rem;
    }

    .shell__nav {
      display: flex;
      flex: 1;
      flex-direction: column;
      gap: 1rem;
      min-height: 0;
      overflow: auto;
      padding-right: 0.25rem;
    }

    .nav-group {
      display: flex;
      flex-direction: column;
      gap: 0.55rem;
    }

    .nav-group__label {
      color: var(--text-soft);
      font-size: 0.74rem;
      font-weight: 700;
      letter-spacing: 0.12em;
      text-transform: uppercase;
    }

    .nav-list {
      display: flex;
      flex-direction: column;
      gap: 0.35rem;
    }

    .nav-item {
      align-items: center;
      border: 1px solid transparent;
      color: var(--text-main);
      display: flex;
      gap: 0.8rem;
      padding: 0.8rem 0.85rem;
      transition: border-color 140ms ease, background 140ms ease, transform 140ms ease;
    }

    .nav-item:hover,
    .nav-item.active {
      background: color-mix(in srgb, var(--surface-4) 78%, transparent);
      border-color: color-mix(in srgb, var(--accent-500) 28%, var(--border-subtle));
      transform: translateX(1px);
    }

    .nav-item__icon {
      align-items: center;
      background: color-mix(in srgb, var(--surface-5) 74%, transparent);
      border: 1px solid var(--border-subtle);
      border-radius: 0.9rem;
      color: var(--accent-300);
      display: inline-flex;
      height: 2.25rem;
      justify-content: center;
      width: 2.25rem;
    }

    .nav-item__body {
      display: flex;
      flex: 1;
      flex-direction: column;
      min-width: 0;
    }

    .nav-item__label {
      color: var(--text-strong);
      font-size: 0.92rem;
      font-weight: 600;
    }

    .nav-item__helper {
      color: var(--text-muted);
      font-size: 0.76rem;
      margin-top: 0.15rem;
    }

    .shell__footer {
      border-top: 1px solid var(--border-subtle);
      display: flex;
      flex-direction: column;
      gap: 0.9rem;
      padding-top: 1rem;
    }

    .account {
      align-items: center;
      background: color-mix(in srgb, var(--surface-3) 82%, transparent);
      border: 1px solid var(--border-subtle);
      display: flex;
      gap: 0.75rem;
      padding: 0.85rem;
    }

    .account__avatar {
      align-items: center;
      background: var(--avatar-background);
      border-radius: 999px;
      color: var(--text-strong);
      display: inline-flex;
      font-size: 0.95rem;
      font-weight: 700;
      height: 2.4rem;
      justify-content: center;
      width: 2.4rem;
    }

    .account__meta {
      display: flex;
      flex-direction: column;
      min-width: 0;
    }

    .account__meta strong {
      color: var(--text-strong);
      font-size: 0.9rem;
      overflow: hidden;
      text-overflow: ellipsis;
      white-space: nowrap;
    }

    .account__meta span {
      color: var(--text-muted);
      font-size: 0.76rem;
      margin-top: 0.2rem;
    }

    .logout-button,
    .icon-button {
      align-items: center;
      background: color-mix(in srgb, var(--surface-4) 78%, transparent);
      border: 1px solid var(--border-subtle);
      color: var(--text-main);
      cursor: pointer;
      display: inline-flex;
      gap: 0.5rem;
      justify-content: center;
      min-height: 2.65rem;
      padding: 0.75rem 0.95rem;
      transition: border-color 140ms ease, transform 140ms ease;
    }

    .logout-button:hover,
    .icon-button:hover {
      border-color: color-mix(in srgb, var(--accent-400) 32%, var(--border-subtle));
      transform: translateY(-1px);
    }

    .icon-button {
      border-radius: 999px;
      padding: 0.7rem;
    }

    .mobile-only {
      display: none;
    }

    @media (max-width: 1180px) {
      .topbar__search {
        min-width: 15rem;
      }
    }

    @media (max-width: 980px) {
      .shell {
        grid-template-columns: 1fr;
      }

      .shell__overlay {
        background: var(--shell-overlay-background);
        inset: 0;
        opacity: 0;
        pointer-events: none;
        position: fixed;
        transition: opacity 160ms ease;
        z-index: 11;
      }

      .shell.nav-open .shell__overlay {
        opacity: 1;
        pointer-events: auto;
      }

      .shell__sidebar {
        box-shadow: var(--shell-mobile-shadow);
        inset: 0 auto 0 0;
        max-width: 22rem;
        position: fixed;
        transform: translateX(-102%);
        transition: transform 160ms ease;
        width: min(86vw, 22rem);
        z-index: 12;
      }

      .shell.nav-open .shell__sidebar {
        transform: translateX(0);
      }

      .mobile-only {
        display: inline-flex;
      }

      .topbar__search {
        display: none;
      }
    }

    @media (max-width: 720px) {
      .shell__topbar {
        align-items: flex-start;
        flex-direction: column;
      }

      .topbar__right {
        width: 100%;
        justify-content: space-between;
      }
    }
  `],
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class ShellComponent {
  private readonly store = inject(Store);
  private readonly router = inject(Router);
  private readonly route = inject(ActivatedRoute);

  readonly user = toSignal(this.store.select(selectCurrentUser), {
    initialValue: null,
  });
  readonly wsConnected = toSignal(this.store.select(selectWsConnected), {
    initialValue: false,
  });
  readonly navOpen = signal(false);
  readonly routeTitle = signal({
    group: 'Workspace',
    title: 'Trading Workspace',
  });

  readonly navigationByGroup = NAVIGATION.reduce<Record<string, NavigationItem[]>>(
    (groups, item) => {
      groups[item.group] ??= [];
      groups[item.group].push(item);
      return groups;
    },
    {}
  );
  readonly groups = Object.keys(this.navigationByGroup);

  constructor() {
    this._updateRouteTitle();

    this.router.events
      .pipe(
        filter((event): event is NavigationEnd => event instanceof NavigationEnd),
        takeUntilDestroyed()
      )
      .subscribe(() => {
        this._updateRouteTitle();
        if (window.innerWidth < 980) {
          this.navOpen.set(false);
        }
      });
  }

  @HostListener('window:resize')
  onResize(): void {
    if (window.innerWidth >= 980 && this.navOpen()) {
      this.navOpen.set(false);
    }
  }

  toggleNav(): void {
    this.navOpen.update((value) => !value);
  }

  closeNav(): void {
    this.navOpen.set(false);
  }

  logout(): void {
    this.store.dispatch(logout());
  }

  private _updateRouteTitle(): void {
    const activeRoute = this.findDeepestRoute(this.route);
    const snapshot = activeRoute?.snapshot;
    if (!snapshot) {
      return;
    }
    const data = snapshot.data ?? {};
    const group = this.resolveGroup(snapshot.routeConfig?.path ?? this.router.url);
    this.routeTitle.set({
      group,
      title: data['title'] ?? 'Trading Workspace',
    });
  }

  private findDeepestRoute(route: ActivatedRoute): ActivatedRoute {
    let current = route;
    while (current.firstChild) {
      current = current.firstChild;
    }
    return current;
  }

  private resolveGroup(currentPath: string): string {
    const currentRoute = NAVIGATION.find((item) => currentPath.startsWith(item.route.replace('/', '')));
    return currentRoute?.group ?? 'Workspace';
  }
}
