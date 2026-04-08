import { createReducer, on } from '@ngrx/store';
import { User } from '../../shared/models/user.model';
import * as AuthActions from './auth.actions';

export interface AuthState {
  user: User | null;
  token: string | null;
  loading: boolean;
  error: string | null;
}

const initialState: AuthState = {
  user: null,
  token: null,
  loading: false,
  error: null,
};

export const authReducer = createReducer(
  initialState,

  on(AuthActions.restoreSession, (state, { token }) => ({
    ...state, token, error: null
  })),

  on(AuthActions.login, AuthActions.signup, AuthActions.loadCurrentUser,
    (state) => ({ ...state, loading: true, error: null })
  ),

  on(AuthActions.loginSuccess, (state, { user, token }) => ({
    ...state, user, token, loading: false, error: null
  })),

  on(AuthActions.signupSuccess, (state, { token }) => ({
    ...state, token, loading: false, error: null
  })),

  on(AuthActions.loadCurrentUserSuccess, (state, { user }) => ({
    ...state, user, loading: false, error: null
  })),

  on(AuthActions.loginFailure, AuthActions.signupFailure, AuthActions.loadCurrentUserFailure,
    (state, { error }) => ({ ...state, loading: false, error })
  ),

  on(AuthActions.sessionInvalid, (state, { error }) => ({
    ...initialState, error
  })),

  on(AuthActions.logout, () => initialState),
);
