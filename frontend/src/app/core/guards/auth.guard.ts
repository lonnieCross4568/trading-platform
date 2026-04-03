import { inject } from '@angular/core';
import { CanActivateFn, Router } from '@angular/router';
import { Store } from '@ngrx/store';
import { map, take } from 'rxjs';
import { selectIsAuthenticated } from '../../store/auth/auth.selectors';
import { TokenService } from '../auth/token.service';

export const authGuard: CanActivateFn = () => {
  const store = inject(Store);
  const router = inject(Router);
  const tokenService = inject(TokenService);

  // Fast-path: if no token in storage at all, redirect immediately
  if (!tokenService.getToken()) {
    return router.createUrlTree(['/login']);
  }

  return store.select(selectIsAuthenticated).pipe(
    take(1),
    map((isAuth) => (isAuth ? true : router.createUrlTree(['/login'])))
  );
};

export const guestGuard: CanActivateFn = () => {
  const store = inject(Store);
  const router = inject(Router);

  return store.select(selectIsAuthenticated).pipe(
    take(1),
    map((isAuth) => (isAuth ? router.createUrlTree(['/dashboard']) : true))
  );
};
