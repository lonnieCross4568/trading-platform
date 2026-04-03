import { Component, inject } from '@angular/core';
import { CommonModule } from '@angular/common';
import { ReactiveFormsModule, FormBuilder, Validators, AbstractControl, ValidationErrors } from '@angular/forms';
import { RouterLink } from '@angular/router';
import { Store } from '@ngrx/store';
import { signup } from '../../store/auth/auth.actions';
import { selectAuthLoading, selectAuthError } from '../../store/auth/auth.selectors';

function passwordsMatch(group: AbstractControl): ValidationErrors | null {
  const pw = group.get('password')?.value;
  const confirm = group.get('confirmPassword')?.value;
  return pw === confirm ? null : { passwordMismatch: true };
}

@Component({
  selector: 'app-signup',
  standalone: true,
  imports: [CommonModule, ReactiveFormsModule, RouterLink],
  template: `
    <div class="auth-page">
      <div class="auth-card">
        <div class="auth-logo">
          <span class="logo-text">AlgoTrade AI</span>
        </div>
        <h1 class="auth-title">Create account</h1>

        @if (error$ | async; as error) {
          <div class="alert alert-error">{{ error }}</div>
        }

        <form [formGroup]="form" (ngSubmit)="submit()" class="auth-form">
          <div class="form-field">
            <label for="name">Full name</label>
            <input
              id="name"
              type="text"
              formControlName="name"
              placeholder="Jane Smith"
              autocomplete="name"
            />
            @if (form.get('name')?.invalid && form.get('name')?.touched) {
              <span class="field-error">Name required</span>
            }
          </div>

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
              placeholder="At least 8 characters"
              autocomplete="new-password"
            />
            @if (form.get('password')?.invalid && form.get('password')?.touched) {
              <span class="field-error">Minimum 8 characters</span>
            }
          </div>

          <div class="form-field">
            <label for="confirmPassword">Confirm password</label>
            <input
              id="confirmPassword"
              type="password"
              formControlName="confirmPassword"
              placeholder="••••••••"
              autocomplete="new-password"
            />
            @if (form.errors?.['passwordMismatch'] && form.get('confirmPassword')?.touched) {
              <span class="field-error">Passwords do not match</span>
            }
          </div>

          <button
            type="submit"
            class="btn btn-primary"
            [disabled]="form.invalid || (loading$ | async)"
          >
            @if (loading$ | async) {
              <span class="spinner"></span> Creating account…
            } @else {
              Create account
            }
          </button>
        </form>

        <p class="auth-footer">
          Already have an account?
          <a routerLink="/login">Sign in</a>
        </p>
      </div>
    </div>
  `,
  styles: [`
    .auth-page {
      min-height: 100vh;
      display: flex;
      align-items: center;
      justify-content: center;
      background: #0d1117;
      padding: 1rem;
    }
    .auth-card {
      background: #161b22;
      border: 1px solid #30363d;
      border-radius: 8px;
      padding: 2rem;
      width: 100%;
      max-width: 400px;
    }
    .auth-logo {
      text-align: center;
      margin-bottom: 1.5rem;
    }
    .logo-text {
      font-size: 1.25rem;
      font-weight: 700;
      color: #58a6ff;
      letter-spacing: 0.5px;
    }
    .auth-title {
      font-size: 1.25rem;
      font-weight: 600;
      color: #e6edf3;
      margin-bottom: 1.25rem;
    }
    .auth-form {
      display: flex;
      flex-direction: column;
      gap: 1rem;
    }
    .form-field {
      display: flex;
      flex-direction: column;
      gap: 0.375rem;
    }
    label {
      font-size: 0.875rem;
      color: #c9d1d9;
      font-weight: 500;
    }
    input {
      background: #0d1117;
      border: 1px solid #30363d;
      border-radius: 6px;
      color: #e6edf3;
      font-size: 0.9375rem;
      padding: 0.5rem 0.75rem;
      width: 100%;
      transition: border-color 0.15s;
      &:focus {
        outline: none;
        border-color: #58a6ff;
      }
    }
    .field-error {
      font-size: 0.75rem;
      color: #f85149;
    }
    .btn {
      border: none;
      border-radius: 6px;
      cursor: pointer;
      font-size: 0.9375rem;
      font-weight: 600;
      padding: 0.625rem 1rem;
      transition: opacity 0.15s;
      &:disabled { opacity: 0.5; cursor: not-allowed; }
    }
    .btn-primary {
      background: #238636;
      color: #fff;
      margin-top: 0.5rem;
      &:hover:not(:disabled) { background: #2ea043; }
    }
    .alert-error {
      background: rgba(248, 81, 73, 0.1);
      border: 1px solid rgba(248, 81, 73, 0.4);
      border-radius: 6px;
      color: #f85149;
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
      color: #8b949e;
      font-size: 0.875rem;
      margin-top: 1.25rem;
      text-align: center;
      a { color: #58a6ff; }
    }
  `],
})
export class SignupComponent {
  private readonly store = inject(Store);
  private readonly fb = inject(FormBuilder);

  readonly loading$ = this.store.select(selectAuthLoading);
  readonly error$ = this.store.select(selectAuthError);

  readonly form = this.fb.group(
    {
      name: ['', Validators.required],
      email: ['', [Validators.required, Validators.email]],
      password: ['', [Validators.required, Validators.minLength(8)]],
      confirmPassword: ['', Validators.required],
    },
    { validators: passwordsMatch }
  );

  submit(): void {
    if (this.form.invalid) return;
    const { email, name, password } = this.form.getRawValue();
    this.store.dispatch(signup({ email: email!, name: name!, password: password! }));
  }
}
