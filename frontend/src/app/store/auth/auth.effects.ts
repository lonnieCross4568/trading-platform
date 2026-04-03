import { Injectable, inject } from '@angular/core';
import { Router } from '@angular/router';
import { Actions, createEffect, ofType } from '@ngrx/effects';
import { catchError, map, of, switchMap, tap } from 'rxjs';
import { AuthService } from '../../core/services/auth.service';
import { TokenService } from '../../core/auth/token.service';
import * as AuthActions from './auth.actions';

@Injectable()
export class AuthEffects {
  private readonly actions$ = inject(Actions);
  private readonly authService = inject(AuthService);
  private readonly tokenService = inject(TokenService);
  private readonly router = inject(Router);

  login$ = createEffect(() =>
    this.actions$.pipe(
      ofType(AuthActions.login),
      switchMap(({ email, password }) =>
        this.authService.login(email, password).pipe(
          tap(({ access_token }) => this.tokenService.setToken(access_token)),
          switchMap(({ access_token }) =>
            this.authService.me().pipe(
              map((user) => AuthActions.loginSuccess({ user, token: access_token })),
              catchError(() => of(AuthActions.loginFailure({ error: 'Failed to load profile' })))
            )
          ),
          catchError((err) =>
            of(AuthActions.loginFailure({
              error: err?.error?.detail ?? 'Login failed',
            }))
          )
        )
      )
    )
  );

  loginSuccess$ = createEffect(
    () =>
      this.actions$.pipe(
        ofType(AuthActions.loginSuccess),
        tap(() => this.router.navigate(['/dashboard']))
      ),
    { dispatch: false }
  );

  signup$ = createEffect(() =>
    this.actions$.pipe(
      ofType(AuthActions.signup),
      switchMap(({ email, name, password }) =>
        this.authService.signup(email, name, password).pipe(
          tap(({ access_token }) => this.tokenService.setToken(access_token)),
          map(({ access_token }) => AuthActions.signupSuccess({ token: access_token })),
          catchError((err) =>
            of(AuthActions.signupFailure({
              error: err?.error?.detail ?? 'Signup failed',
            }))
          )
        )
      )
    )
  );

  signupSuccess$ = createEffect(() =>
    this.actions$.pipe(
      ofType(AuthActions.signupSuccess),
      switchMap(() =>
        this.authService.me().pipe(
          map((user) => AuthActions.loadCurrentUserSuccess({ user })),
          catchError(() => of(AuthActions.loadCurrentUserFailure({ error: 'Failed to load profile' })))
        )
      )
    )
  );

  signupNavigate$ = createEffect(
    () =>
      this.actions$.pipe(
        ofType(AuthActions.loadCurrentUserSuccess),
        tap(() => {
          if (this.router.url === '/login' || this.router.url === '/signup') {
            this.router.navigate(['/dashboard']);
          }
        })
      ),
    { dispatch: false }
  );

  loadCurrentUser$ = createEffect(() =>
    this.actions$.pipe(
      ofType(AuthActions.loadCurrentUser),
      switchMap(() =>
        this.authService.me().pipe(
          map((user) => AuthActions.loadCurrentUserSuccess({ user })),
          catchError(() => of(AuthActions.loadCurrentUserFailure({ error: 'Session expired' })))
        )
      )
    )
  );

  logout$ = createEffect(
    () =>
      this.actions$.pipe(
        ofType(AuthActions.logout),
        tap(() => {
          this.tokenService.removeToken();
          this.router.navigate(['/login']);
        })
      ),
    { dispatch: false }
  );
}
