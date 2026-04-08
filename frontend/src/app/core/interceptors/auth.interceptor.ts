import { HttpErrorResponse, HttpInterceptorFn } from '@angular/common/http';
import { inject } from '@angular/core';
import { Store } from '@ngrx/store';
import { catchError, throwError } from 'rxjs';
import { TokenService } from '../auth/token.service';
import { sessionInvalid } from '../../store/auth/auth.actions';

export const authInterceptor: HttpInterceptorFn = (req, next) => {
  const tokenService = inject(TokenService);
  const store = inject(Store);
  const token = tokenService.getToken();
  const isAuthMutation =
    req.url.includes('/auth/login') || req.url.includes('/auth/signup');

  if (token) {
    req = req.clone({ setHeaders: { Authorization: `Bearer ${token}` } });
  }

  return next(req).pipe(
    catchError((error: unknown) => {
      if (
        token &&
        !isAuthMutation &&
        error instanceof HttpErrorResponse &&
        (error.status === 401 || error.status === 403)
      ) {
        store.dispatch(sessionInvalid({ error: 'Session expired' }));
      }
      return throwError(() => error);
    }),
  );
};
