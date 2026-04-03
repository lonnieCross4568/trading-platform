import { Routes } from '@angular/router';
import { authGuard, guestGuard } from './core/guards/auth.guard';

export const routes: Routes = [
  // Redirect root based on auth state
  { path: '', redirectTo: '/dashboard', pathMatch: 'full' },

  // Guest-only routes (redirect to dashboard if already logged in)
  {
    path: 'login',
    canActivate: [guestGuard],
    loadComponent: () =>
      import('./features/auth/login.component').then((m) => m.LoginComponent),
  },
  {
    path: 'signup',
    canActivate: [guestGuard],
    loadComponent: () =>
      import('./features/auth/signup.component').then((m) => m.SignupComponent),
  },

  // Authenticated routes — all nested inside ShellComponent
  {
    path: '',
    canActivate: [authGuard],
    loadComponent: () =>
      import('./features/shell/shell.component').then((m) => m.ShellComponent),
    children: [
      {
        path: 'dashboard',
        loadComponent: () =>
          import('./features/dashboard/dashboard.component').then((m) => m.DashboardComponent),
      },
      {
        path: 'strategies',
        loadComponent: () =>
          import('./features/strategies/strategy-list.component').then((m) => m.StrategyListComponent),
      },
      {
        path: 'strategies/new',
        loadComponent: () =>
          import('./features/strategies/strategy-form.component').then((m) => m.StrategyFormComponent),
      },
      {
        path: 'strategies/:id',
        loadComponent: () =>
          import('./features/strategies/strategy-detail.component').then((m) => m.StrategyDetailComponent),
      },
      {
        path: 'backtests',
        loadComponent: () =>
          import('./features/backtests/backtest-list.component').then((m) => m.BacktestListComponent),
      },
      {
        path: 'backtests/:jobId',
        loadComponent: () =>
          import('./features/backtests/backtest-detail.component').then((m) => m.BacktestDetailComponent),
      },
    ],
  },

  { path: '**', redirectTo: '/dashboard' },
];
