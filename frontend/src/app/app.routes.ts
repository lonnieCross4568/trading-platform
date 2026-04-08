import { Routes } from '@angular/router';
import { authGuard, guestGuard } from './core/guards/auth.guard';

export const routes: Routes = [
  { path: '', redirectTo: '/dashboard', pathMatch: 'full' },
  {
    path: 'login',
    canActivate: [guestGuard],
    data: {
      title: 'Sign in',
      description: 'Access your trading workspace',
    },
    loadComponent: () =>
      import('./features/auth/login.component').then((m) => m.LoginComponent),
  },
  {
    path: 'signup',
    canActivate: [guestGuard],
    data: {
      title: 'Create account',
      description: 'Set up your VectorAlpha workspace',
    },
    loadComponent: () =>
      import('./features/auth/signup.component').then((m) => m.SignupComponent),
  },
  {
    path: '',
    canActivate: [authGuard],
    loadComponent: () =>
      import('./features/shell/shell.component').then((m) => m.ShellComponent),
    children: [
      {
        path: 'dashboard',
        data: {
          title: 'Trading Workspace',
          description: 'Command center for execution, alerts, and live context',
        },
        loadComponent: () =>
          import('./features/dashboard/dashboard.component').then((m) => m.DashboardComponent),
      },
      {
        path: 'market',
        data: {
          title: 'Market Overview',
          description: 'Research live symbols, leadership, and market breadth',
        },
        loadComponent: () =>
          import('./features/market/market-overview.component').then((m) => m.MarketOverviewComponent),
      },
      {
        path: 'strategies',
        data: {
          title: 'Strategies',
          description: 'Manage configurations, AI recommendations, and deployment readiness',
        },
        loadComponent: () =>
          import('./features/strategies/strategy-list.component').then((m) => m.StrategyListComponent),
      },
      {
        path: 'strategies/new',
        data: {
          title: 'New Strategy',
          description: 'Create a new strategy configuration',
        },
        loadComponent: () =>
          import('./features/strategies/strategy-form.component').then((m) => m.StrategyFormComponent),
      },
      {
        path: 'strategies/:id',
        data: {
          title: 'Strategy Detail',
          description: 'Edit strategy parameters and review AI guidance',
        },
        loadComponent: () =>
          import('./features/strategies/strategy-detail.component').then((m) => m.StrategyDetailComponent),
      },
      {
        path: 'backtests',
        data: {
          title: 'Backtests',
          description: 'Launch, monitor, and review strategy simulations',
        },
        loadComponent: () =>
          import('./features/backtests/backtest-list.component').then((m) => m.BacktestListComponent),
      },
      {
        path: 'backtests/:jobId',
        data: {
          title: 'Backtest Detail',
          description: 'Inspect results, trade distribution, and risk metrics',
        },
        loadComponent: () =>
          import('./features/backtests/backtest-detail.component').then((m) => m.BacktestDetailComponent),
      },
      {
        path: 'portfolio',
        data: {
          title: 'Portfolio',
          description: 'Exposure, P&L, and portfolio analytics',
        },
        loadComponent: () =>
          import('./features/portfolio/portfolio-overview.component').then((m) => m.PortfolioOverviewComponent),
      },
      {
        path: 'signals',
        data: {
          title: 'Signal Monitor',
          description: 'Live model output, confidence, and alert triage',
        },
        loadComponent: () =>
          import('./features/signals/signal-monitor.component').then((m) => m.SignalMonitorComponent),
      },
      {
        path: 'reports',
        data: {
          title: 'Reports',
          description: 'Performance reporting and export-ready review views',
        },
        loadComponent: () =>
          import('./features/reports/reports.component').then((m) => m.ReportsComponent),
      },
      {
        path: 'settings',
        data: {
          title: 'Settings',
          description: 'Risk controls, broker connectivity, and workspace preferences',
        },
        loadComponent: () =>
          import('./features/settings/settings.component').then((m) => m.SettingsComponent),
      },
    ],
  },
  { path: '**', redirectTo: '/dashboard' },
];
