import { DOCUMENT } from '@angular/common';
import { Injectable, inject, signal } from '@angular/core';

export type ThemePreference = 'light' | 'dark' | 'auto';
export type ResolvedTheme = 'light' | 'dark';

@Injectable({ providedIn: 'root' })
export class ThemeService {
  private readonly document = inject(DOCUMENT);
  private readonly storageKey = 'vectoralpha.theme-preference';
  private readonly mediaQuery =
    typeof window !== 'undefined' && typeof window.matchMedia === 'function'
      ? window.matchMedia('(prefers-color-scheme: dark)')
      : null;
  private readonly systemThemeListener = (event: MediaQueryListEvent): void => {
    if (this.preference() === 'auto') {
      this.applyResolvedTheme(event.matches ? 'dark' : 'light');
    }
  };

  readonly preference = signal<ThemePreference>('auto');
  readonly resolvedTheme = signal<ResolvedTheme>('dark');

  constructor() {
    if (!this.mediaQuery) {
      return;
    }

    if (typeof this.mediaQuery.addEventListener === 'function') {
      this.mediaQuery.addEventListener('change', this.systemThemeListener);
      return;
    }

    if (typeof this.mediaQuery.addListener === 'function') {
      this.mediaQuery.addListener(this.systemThemeListener);
    }
  }

  init(): void {
    const preference = this.readStoredPreference();
    this.preference.set(preference);
    this.applyResolvedTheme(this.resolveTheme(preference));
  }

  setPreference(preference: ThemePreference): void {
    this.preference.set(preference);
    this.persistPreference(preference);
    this.applyResolvedTheme(this.resolveTheme(preference));
  }

  private readStoredPreference(): ThemePreference {
    try {
      const stored = globalThis.localStorage?.getItem(this.storageKey);
      if (stored === 'light' || stored === 'dark' || stored === 'auto') {
        return stored;
      }
    } catch {
      // Ignore unavailable storage and fall back to auto.
    }

    return 'auto';
  }

  private persistPreference(preference: ThemePreference): void {
    try {
      globalThis.localStorage?.setItem(this.storageKey, preference);
    } catch {
      // Ignore storage failures; the theme will still apply for the current session.
    }
  }

  private resolveTheme(preference: ThemePreference): ResolvedTheme {
    if (preference === 'auto') {
      return this.mediaQuery?.matches ? 'dark' : 'light';
    }

    return preference;
  }

  private applyResolvedTheme(theme: ResolvedTheme): void {
    this.resolvedTheme.set(theme);

    const root = this.document.documentElement;
    root.dataset['theme'] = theme;
    root.dataset['themePreference'] = this.preference();
    root.style.colorScheme = theme;
  }
}
