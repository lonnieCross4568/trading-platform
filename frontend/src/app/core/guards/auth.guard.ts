import { inject } from '@angular/core';
import { CanActivateFn, Router } from '@angular/router';
import { TokenService } from '../auth/token.service';

export const authGuard: CanActivateFn = () => {
  const router = inject(Router);
  const tokenService = inject(TokenService);

  if (!tokenService.getToken()) {
    return router.createUrlTree(['/login']);
  }
  return true;
};

export const guestGuard: CanActivateFn = () => {
  const router = inject(Router);
  const tokenService = inject(TokenService);

  return tokenService.getToken() ? router.createUrlTree(['/dashboard']) : true;
};
