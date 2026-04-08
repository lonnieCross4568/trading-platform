import { Component, inject } from '@angular/core';
import { CommonModule } from '@angular/common';
import { ReactiveFormsModule, FormBuilder, Validators } from '@angular/forms';
import { RouterLink } from '@angular/router';
import { Store } from '@ngrx/store';
import { login } from '../../store/auth/auth.actions';
import { selectAuthLoading, selectAuthError } from '../../store/auth/auth.selectors';
import { AppIconComponent } from '../../shared/ui/app-icon.component';

@Component({
  selector: 'app-login',
  standalone: true,
  imports: [CommonModule, ReactiveFormsModule, RouterLink, AppIconComponent],
  template: `
    <div class="auth-page">
      <div class="auth-layout">
        <section class="auth-hero">
          <div class="brand-mark">
            <app-icon name="spark" [size]="20"></app-icon>
          </div>
          <p class="auth-eyebrow">VectorAlpha</p>
          <h1>Trade with research, execution, and reporting in one workspace.</h1>
          <p class="auth-copy">
            VectorAlpha keeps market context, strategy controls, backtests, and portfolio
            analytics connected so serious trading workflows stay fast.
          </p>

          <div class="feature-list">
            <div class="feature-row"><span></span> Live workspace with watchlist, chart, order ticket, and alerts</div>
            <div class="feature-row"><span></span> Strategy management and AI recommendation review</div>
            <div class="feature-row"><span></span> Backtesting, reporting, and risk-aware portfolio monitoring</div>
          </div>
        </section>

        <section class="auth-card">
          <div class="auth-logo">
            <span class="logo-text">Welcome back</span>
            <p>Sign in to continue into your trading workspace.</p>
          </div>

          @if (error$ | async; as error) {
            <div class="alert alert-error">{{ error }}</div>
          }

          <form [formGroup]="form" (ngSubmit)="submit()" class="auth-form">
            <div class="form-field">
              <label for="email">Email</label>
              <input
                id="email"
                type="email"
                formControlName="email"
                placeholder="you@example.com"
                autocomplete="email"
              />
              @if (form.get('email')?.invalid && form.get('email')?.touched) {
                <span class="field-error">Valid email required</span>
              }
            </div>

            <div class="form-field">
              <label for="password">Password</label>
              <input
                id="password"
                type="password"
                formControlName="password"
                placeholder="••••••••"
                autocomplete="current-password"
              />
              @if (form.get('password')?.invalid && form.get('password')?.touched) {
                <span class="field-error">Password required</span>
              }
            </div>

            <button
              type="submit"
              class="btn btn-primary"
              [disabled]="form.invalid || (loading$ | async)"
            >
              @if (loading$ | async) {
                <span class="spinner"></span> Signing in…
              } @else {
                Sign in
              }
            </button>
          </form>

          <p class="auth-footer">
            Don't have an account?
            <a routerLink="/signup">Create one</a>
          </p>
        </section>
      </div>
    </div>
  `,
  styles: [`
    .auth-page {
      min-height: 100vh;
      align-items: center;
      display: flex;
      justify-content: center;
      padding: 1.5rem;
    }
    .auth-layout {
      display: grid;
      gap: 1rem;
      grid-template-columns: minmax(0, 1.15fr) minmax(22rem, 26rem);
      max-width: 72rem;
      width: 100%;
    }
    .auth-hero,
    .auth-card {
      background: linear-gradient(180deg, color-mix(in srgb, var(--surface-2) 92%, transparent), color-mix(in srgb, var(--surface-3) 88%, transparent));
      border: 1px solid var(--border-subtle);
      border-radius: var(--radius-xl);
      box-shadow: var(--shadow-soft);
    }
    .auth-hero {
      display: flex;
      flex-direction: column;
      gap: 1rem;
      justify-content: center;
      padding: 2rem;
    }
    .brand-mark {
      align-items: center;
      background: var(--brand-mark-background);
      border: 1px solid var(--brand-mark-border);
      border-radius: 1rem;
      color: var(--accent-300);
      display: inline-flex;
      height: 2.9rem;
      justify-content: center;
      width: 2.9rem;
    }
    .auth-eyebrow {
      color: var(--accent-300);
      font-size: 0.78rem;
      font-weight: 700;
      letter-spacing: 0.14em;
      text-transform: uppercase;
    }
    .auth-hero h1 {
      font-size: clamp(2rem, 1.5rem + 1vw, 3.1rem);
      max-width: 14ch;
    }
    .auth-copy {
      color: var(--text-muted);
      max-width: 52ch;
    }
    .feature-list {
      display: flex;
      flex-direction: column;
      gap: 0.75rem;
      margin-top: 0.5rem;
    }
    .feature-row {
      align-items: center;
      color: var(--text-main);
      display: flex;
      gap: 0.75rem;
    }
    .feature-row span {
      background: var(--positive-300);
      border-radius: 999px;
      height: 0.45rem;
      width: 0.45rem;
    }
    .auth-card {
      padding: 2rem;
    }
    .auth-logo p {
      color: var(--text-muted);
      margin-top: 0.4rem;
    }
    .logo-text {
      color: var(--text-strong);
      display: block;
      font-size: 1.6rem;
      font-weight: 650;
      letter-spacing: -0.03em;
    }
    .auth-form {
      display: flex;
      flex-direction: column;
      gap: 1rem;
      margin-bottom: 1.5rem;
    }
    .form-field {
      display: flex;
      flex-direction: column;
      gap: 0.375rem;
    }
    label {
      font-size: 0.875rem;
      color: var(--text-main);
      font-weight: 500;
    }
    input {
      background: color-mix(in srgb, var(--surface-4) 78%, transparent);
      border: 1px solid var(--border-subtle);
      border-radius: 1rem;
      color: var(--text-strong);
      font-size: 0.9375rem;
      padding: 0.8rem 0.95rem;
      width: 100%;
      transition: border-color 0.15s;
      &:focus {
        outline: none;
        border-color: color-mix(in srgb, var(--accent-400) 42%, transparent);
      }
    }
    .field-error {
      font-size: 0.75rem;
      color: var(--negative-300);
    }
    .btn {
      border: 1px solid color-mix(in srgb, var(--accent-300) 32%, transparent);
      border-radius: 999px;
      cursor: pointer;
      font-size: 0.9375rem;
      font-weight: 600;
      padding: 0.75rem 1rem;
      transition: opacity 0.15s;
      &:disabled { opacity: 0.5; cursor: not-allowed; }
    }
    .btn-primary {
      background: linear-gradient(135deg, var(--accent-500), var(--accent-400));
      color: var(--accent-contrast);
      margin-top: 0.5rem;
    }
    .alert-error {
      background: rgba(217, 78, 99, 0.12);
      border: 1px solid rgba(255, 127, 143, 0.24);
      border-radius: var(--radius-md);
      color: var(--negative-300);
      font-size: 0.875rem;
      margin-bottom: 1rem;
      padding: 0.625rem 0.875rem;
    }
    .spinner {
      display: inline-block;
      width: 0.875rem;
      height: 0.875rem;
      border: 2px solid rgba(255,255,255,0.3);
      border-top-color: #fff;
      border-radius: 50%;
      animation: spin 0.6s linear infinite;
      vertical-align: middle;
      margin-right: 0.375rem;
    }
    @keyframes spin { to { transform: rotate(360deg); } }
    .auth-footer {
      color: var(--text-muted);
      font-size: 0.875rem;
      margin-top: 1.25rem;
      a { color: var(--accent-300); }
    }
    @media (max-width: 960px) {
      .auth-layout {
        grid-template-columns: 1fr;
      }
    }
  `],
})
export class LoginComponent {
  private readonly store = inject(Store);
  private readonly fb = inject(FormBuilder);

  readonly loading$ = this.store.select(selectAuthLoading);
  readonly error$ = this.store.select(selectAuthError);

  readonly form = this.fb.group({
    email: ['', [Validators.required, Validators.email]],
    password: ['', Validators.required],
  });

  submit(): void {
    if (this.form.invalid) return;
    const { email, password } = this.form.getRawValue();
    this.store.dispatch(login({ email: email!, password: password! }));
  }
}
