import { Injectable, inject } from '@angular/core';
import { HttpClient } from '@angular/common/http';
import { Observable } from 'rxjs';
import { map } from 'rxjs/operators';
import { User } from '../../shared/models/user.model';

interface TokenResponse {
  access_token: string;
  token_type: string;
  expires_in: number;
}

interface ApiUser {
  id: string;
  email: string;
  name: string;
  role: string;
  is_active: boolean;
  created_at: string;
}

@Injectable({ providedIn: 'root' })
export class AuthService {
  private readonly http = inject(HttpClient);
  private readonly base = '/api/v1/auth';

  login(email: string, password: string): Observable<TokenResponse> {
    return this.http.post<TokenResponse>(`${this.base}/login`, { email, password });
  }

  signup(email: string, name: string, password: string): Observable<TokenResponse> {
    return this.http.post<TokenResponse>(`${this.base}/signup`, { email, name, password });
  }

  me(): Observable<User> {
    return this.http.get<ApiUser>(`${this.base}/me`).pipe(
      map((api) => ({
        id: api.id,
        email: api.email,
        name: api.name,
        role: api.role,
        isActive: api.is_active,
        createdAt: api.created_at,
      }))
    );
  }
}
