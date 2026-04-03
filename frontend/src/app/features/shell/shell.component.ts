import { Component, inject } from '@angular/core';
import { CommonModule } from '@angular/common';
import { RouterOutlet, RouterLink, RouterLinkActive } from '@angular/router';
import { Store } from '@ngrx/store';
import { logout } from '../../store/auth/auth.actions';
import { selectCurrentUser } from '../../store/auth/auth.selectors';

@Component({
  selector: 'app-shell',
  standalone: true,
  imports: [CommonModule, RouterOutlet, RouterLink, RouterLinkActive],
  template: `
    <div class="shell">
      <nav class="sidebar">
        <div class="sidebar-logo">
          <span class="logo-icon">⚡</span>
          <span class="logo-text">AlgoTrade AI</span>
        </div>

        <ul class="nav-list">
          <li>
            <a routerLink="/dashboard" routerLinkActive="active" class="nav-item">
              <span class="nav-icon">📊</span>
              <span>Dashboard</span>
            </a>
          </li>
          <li>
            <a routerLink="/strategies" routerLinkActive="active" class="nav-item">
              <span class="nav-icon">🎯</span>
              <span>Strategies</span>
            </a>
          </li>
          <li>
            <a routerLink="/backtests" routerLinkActive="active" class="nav-item">
              <span class="nav-icon">📈</span>
              <span>Backtests</span>
            </a>
          </li>
        </ul>

        <div class="sidebar-footer">
          @if (user$ | async; as user) {
            <div class="user-info">
              <div class="avatar">{{ user.name.charAt(0).toUpperCase() }}</div>
              <div class="user-details">
                <span class="user-name">{{ user.name }}</span>
                <span class="user-role">{{ user.role }}</span>
              </div>
            </div>
          }
          <button class="btn-logout" (click)="logout()">Sign out</button>
        </div>
      </nav>

      <main class="main-content">
        <router-outlet />
      </main>
    </div>
  `,
  styles: [`
    .shell {
      display: flex;
      height: 100vh;
      overflow: hidden;
    }
    .sidebar {
      background: #161b22;
      border-right: 1px solid #30363d;
      display: flex;
      flex-direction: column;
      flex-shrink: 0;
      width: 220px;
    }
    .sidebar-logo {
      align-items: center;
      border-bottom: 1px solid #30363d;
      display: flex;
      gap: 0.625rem;
      padding: 1.25rem 1rem;
    }
    .logo-icon { font-size: 1.25rem; }
    .logo-text { color: #e6edf3; font-size: 1rem; font-weight: 700; letter-spacing: 0.3px; }
    .nav-list {
      flex: 1;
      list-style: none;
      padding: 0.75rem 0.5rem;
      display: flex;
      flex-direction: column;
      gap: 0.125rem;
    }
    .nav-item {
      align-items: center;
      border-radius: 6px;
      color: #8b949e;
      display: flex;
      font-size: 0.9375rem;
      gap: 0.625rem;
      padding: 0.5625rem 0.875rem;
      text-decoration: none;
      transition: background 0.15s, color 0.15s;
      &:hover { background: rgba(255,255,255,0.05); color: #c9d1d9; text-decoration: none; }
      &.active { background: rgba(88, 166, 255, 0.1); color: #58a6ff; }
    }
    .nav-icon { font-size: 1rem; width: 1.25rem; text-align: center; }
    .sidebar-footer {
      border-top: 1px solid #30363d;
      padding: 1rem;
      display: flex;
      flex-direction: column;
      gap: 0.75rem;
    }
    .user-info { display: flex; align-items: center; gap: 0.625rem; }
    .avatar {
      background: #21262d;
      border: 1px solid #30363d;
      border-radius: 50%;
      color: #c9d1d9;
      font-size: 0.875rem;
      font-weight: 600;
      height: 2rem;
      line-height: 2rem;
      min-width: 2rem;
      text-align: center;
    }
    .user-details { display: flex; flex-direction: column; overflow: hidden; }
    .user-name { color: #c9d1d9; font-size: 0.875rem; font-weight: 500; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
    .user-role { color: #6e7681; font-size: 0.75rem; text-transform: capitalize; }
    .btn-logout {
      background: transparent;
      border: 1px solid #30363d;
      border-radius: 6px;
      color: #8b949e;
      cursor: pointer;
      font-size: 0.8125rem;
      padding: 0.375rem 0.75rem;
      text-align: center;
      transition: border-color 0.15s, color 0.15s;
      width: 100%;
      &:hover { border-color: #f85149; color: #f85149; }
    }
    .main-content {
      flex: 1;
      overflow-y: auto;
      background: #0d1117;
    }
  `],
})
export class ShellComponent {
  private readonly store = inject(Store);
  readonly user$ = this.store.select(selectCurrentUser);

  logout(): void {
    this.store.dispatch(logout());
  }
}
