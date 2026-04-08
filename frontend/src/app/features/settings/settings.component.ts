import { CommonModule } from '@angular/common';
import { ChangeDetectionStrategy, Component, inject, signal } from '@angular/core';
import { FormsModule } from '@angular/forms';
import { StrategyRuntimeService } from '../../core/services/strategy-runtime.service';
import { ThemePreference, ThemeService } from '../../core/services/theme.service';
import { WorkspaceSettingsService } from '../../core/services/workspace-settings.service';
import { StrategyAlertDelivery } from '../../shared/models/strategy-runtime.model';
import { WorkspaceSettings } from '../../shared/models/workspace-settings.model';
import { StatusPillComponent } from '../../shared/ui/status-pill.component';

@Component({
  selector: 'app-settings',
  standalone: true,
  imports: [CommonModule, FormsModule, StatusPillComponent],
  template: `
    <div class="page-shell">
      <section class="page-header">
        <div>
          <p class="page-header__eyebrow">Control</p>
          <h1 class="page-header__title">Settings & Controls</h1>
          <p class="page-header__description">
            Workspace preferences, notifications, and broker connectivity in
            one place. Strategy-specific runtime guardrails still live on each
            strategy’s paper-trade desk.
          </p>
        </div>
      </section>

      <section class="content-grid">
        <div class="settings-card surface-card">
          <div class="section-heading">
            <h3 class="section-heading__title">Workspace Preferences</h3>
            <app-status-pill value="paper"></app-status-pill>
          </div>
          <div class="field-grid">
            <div class="field">
              <label>Default workspace</label>
              <select [(ngModel)]="workspace.defaultLanding" [disabled]="preferencesLoading()">
                <option value="dashboard">Trading Workspace</option>
                <option value="market">Market Overview</option>
                <option value="portfolio">Portfolio</option>
              </select>
            </div>
            <div class="field">
              <label>Density</label>
              <select [(ngModel)]="workspace.density" [disabled]="preferencesLoading()">
                <option value="comfortable">Comfortable</option>
                <option value="compact">Compact</option>
              </select>
            </div>
            <div class="field">
              <label>Chart focus</label>
              <select [(ngModel)]="workspace.chartPreset" [disabled]="preferencesLoading()">
                <option value="execution">Execution</option>
                <option value="analysis">Analysis</option>
              </select>
            </div>
            <div class="field field--full">
              <label>Theme mode</label>
              <div class="theme-toggle" role="radiogroup" aria-label="Theme mode">
                @for (option of themeOptions; track option.value) {
                  <button
                    type="button"
                    class="theme-option"
                    [class.active]="themePreference() === option.value"
                    [attr.aria-pressed]="themePreference() === option.value"
                    (click)="setThemePreference(option.value)"
                  >
                    <strong>{{ option.label }}</strong>
                    <span>{{ option.helper }}</span>
                  </button>
                }
              </div>
              <p class="settings-note settings-note--inline">
                @if (themePreference() === 'auto') {
                  Following your device preference. Current resolved theme: {{ resolvedTheme() | titlecase }}.
                } @else {
                  {{ resolvedTheme() | titlecase }} theme is active across workspace panels and charts.
                }
              </p>
            </div>
          </div>
          <div class="settings-actions">
            <button
              type="button"
              class="app-button"
              [disabled]="preferencesLoading() || preferencesSaving()"
              (click)="saveWorkspacePreferences()"
            >
              {{ preferencesSaving() ? 'Saving…' : 'Save Workspace Preferences' }}
            </button>
            <span class="settings-chip">
              {{ workspaceUpdatedAt() ? ('Synced ' + workspaceUpdatedAt()) : 'Server-backed' }}
            </span>
          </div>
          @if (preferencesNotice(); as notice) {
            <p
              class="settings-note"
              [style.color]="notice.tone === 'positive'
                ? 'var(--positive-300)'
                : notice.tone === 'negative'
                  ? 'var(--negative-300)'
                  : null"
            >
              {{ notice.message }}
            </p>
          }
          <p class="settings-note">
            Theme, landing page, layout preferences, notifications, and the
            market watchlist are now persisted to your account. Watchlist symbol
            changes sync automatically from the market workspace.
          </p>
        </div>

        <div class="settings-card surface-card">
          <div class="section-heading">
            <h3 class="section-heading__title">Risk Guardrails</h3>
            <app-status-pill value="active"></app-status-pill>
          </div>
          <div class="field-grid">
            <div class="field">
              <label>Daily loss limit %</label>
              <input type="number" [(ngModel)]="risk.dailyLossLimit" />
            </div>
            <div class="field">
              <label>Portfolio heat %</label>
              <input type="number" [(ngModel)]="risk.portfolioHeatLimit" />
            </div>
            <div class="field">
              <label>Max VaR 95 %</label>
              <input type="number" [(ngModel)]="risk.maxVar95" />
            </div>
          </div>
          <p class="settings-note">
            These are desk-level reference limits. Active live guardrails and
            approval blocks still run on each strategy's paper-trade desk.
          </p>
        </div>

        <div class="settings-card surface-card">
          <div class="section-heading">
            <h3 class="section-heading__title">Notifications</h3>
            <app-status-pill value="monitoring"></app-status-pill>
          </div>
          <div class="toggle-list">
            <label><input type="checkbox" [(ngModel)]="notifications.risk" [disabled]="preferencesLoading()" /> Risk escalations</label>
            <label><input type="checkbox" [(ngModel)]="notifications.execution" [disabled]="preferencesLoading()" /> Execution quality alerts</label>
            <label><input type="checkbox" [(ngModel)]="notifications.ai" [disabled]="preferencesLoading()" /> AI recommendation approvals</label>
            <label><input type="checkbox" [(ngModel)]="notifications.reports" [disabled]="preferencesLoading()" /> End-of-day report digest</label>
          </div>
          <div class="settings-actions">
            <button
              type="button"
              class="app-button"
              [disabled]="preferencesLoading() || preferencesSaving()"
              (click)="saveWorkspacePreferences()"
            >
              {{ preferencesSaving() ? 'Saving…' : 'Save Notification Preferences' }}
            </button>
            <button
              type="button"
              class="app-button--ghost"
              [disabled]="testAlertInFlight() || preferencesLoading()"
              (click)="sendTestAlert()"
            >
              {{ testAlertInFlight() ? 'Sending test alert…' : 'Send Test Alert' }}
            </button>
            <span class="settings-chip">Webhook + SMS if configured</span>
          </div>
          @if (testAlertNotice(); as notice) {
            <p
              class="settings-note"
              [style.color]="notice.tone === 'positive'
                ? 'var(--positive-300)'
                : notice.tone === 'negative'
                  ? 'var(--negative-300)'
                  : null"
            >
              {{ notice.message }}
            </p>
          }
          @if (alertHistory().length > 0) {
            <div class="alert-history">
              <p class="settings-note settings-note--inline">Recent delivery attempts</p>
              @for (delivery of alertHistory(); track delivery.id) {
                <div class="alert-history__row">
                  <div>
                    <strong>{{ delivery.channel | uppercase }}</strong>
                    <span>{{ delivery.title }}</span>
                  </div>
                  <div>
                    <strong>{{ alertDeliveryLabel(delivery) }}</strong>
                    <span>
                      {{ (delivery.updatedAt ?? delivery.occurredAt) ? ((delivery.updatedAt ?? delivery.occurredAt) | date:'short') : 'Just now' }}
                      @if (delivery.messageId) {
                        · {{ delivery.messageId }}
                      }
                    </span>
                  </div>
                </div>
              }
            </div>
          }
        </div>

        <div class="settings-card surface-card">
          <div class="section-heading">
            <h3 class="section-heading__title">Broker Connectivity</h3>
            <app-status-pill value="connected"></app-status-pill>
          </div>
          <div class="broker-list">
            <div class="broker-row">
              <div>
                <strong>Alpaca</strong>
                <p>Primary equities route</p>
              </div>
              <app-status-pill value="connected"></app-status-pill>
            </div>
            <div class="broker-row">
              <div>
                <strong>Coinbase</strong>
                <p>Crypto venue</p>
              </div>
              <app-status-pill value="connected"></app-status-pill>
            </div>
            <div class="broker-row">
              <div>
                <strong>Alerts Webhook</strong>
                <p>Operational escalation path</p>
              </div>
              <app-status-pill value="healthy"></app-status-pill>
            </div>
          </div>
        </div>
      </section>
    </div>
  `,
  styles: [`
    .settings-card {
      grid-column: span 6;
      padding: 1.2rem 1.25rem;
    }

    .settings-note {
      color: var(--text-muted);
      font-size: 0.84rem;
      margin-top: 1rem;
    }

    .settings-note--inline {
      margin-top: 0.75rem;
    }

    .field--full {
      grid-column: 1 / -1;
    }

    .toggle-list,
    .broker-list {
      display: flex;
      flex-direction: column;
      gap: 0.9rem;
    }

    .theme-toggle {
      display: grid;
      gap: 0.75rem;
      grid-template-columns: repeat(3, minmax(0, 1fr));
    }

    .theme-option {
      align-items: flex-start;
      background: color-mix(in srgb, var(--surface-4) 76%, transparent);
      border: 1px solid var(--border-subtle);
      border-radius: var(--radius-md);
      color: var(--text-main);
      cursor: pointer;
      display: flex;
      flex-direction: column;
      gap: 0.35rem;
      min-height: 5rem;
      padding: 0.9rem 1rem;
      text-align: left;
      transition: border-color 140ms ease, background 140ms ease, transform 140ms ease;
    }

    .theme-option:hover {
      border-color: color-mix(in srgb, var(--accent-400) 26%, var(--border-subtle));
      transform: translateY(-1px);
    }

    .theme-option.active {
      background: color-mix(in srgb, var(--surface-5) 86%, transparent);
      border-color: color-mix(in srgb, var(--accent-300) 34%, var(--border-subtle));
      box-shadow: var(--shadow-focus);
    }

    .theme-option strong {
      color: var(--text-strong);
      font-size: 0.92rem;
    }

    .theme-option span {
      color: var(--text-muted);
      font-size: 0.8rem;
      line-height: 1.45;
    }

    .settings-actions {
      align-items: center;
      display: flex;
      flex-wrap: wrap;
      gap: 0.75rem;
      margin-top: 1rem;
    }

    .settings-chip {
      background: color-mix(in srgb, var(--surface-3) 75%, transparent);
      border: 1px solid var(--border-subtle);
      border-radius: 999px;
      color: var(--text-muted);
      font-size: 0.78rem;
      font-weight: 600;
      letter-spacing: 0.04em;
      padding: 0.45rem 0.7rem;
      text-transform: uppercase;
    }

    .toggle-list label {
      align-items: center;
      color: var(--text-main);
      display: flex;
      gap: 0.7rem;
    }

    .toggle-list input[type='checkbox'] {
      accent-color: var(--accent-400);
      height: 1rem;
      width: 1rem;
    }

    .broker-row {
      align-items: center;
      background: color-mix(in srgb, var(--surface-4) 72%, transparent);
      border: 1px solid var(--border-subtle);
      border-radius: var(--radius-md);
      display: flex;
      justify-content: space-between;
      gap: 1rem;
      padding: 0.9rem;
    }

    .broker-row strong {
      color: var(--text-strong);
      font-size: 0.95rem;
    }

    .broker-row p {
      color: var(--text-muted);
      font-size: 0.82rem;
      margin-top: 0.2rem;
    }

    .alert-history {
      border-top: 1px solid var(--border-subtle);
      display: flex;
      flex-direction: column;
      gap: 0.75rem;
      margin-top: 1rem;
      padding-top: 1rem;
    }

    .alert-history__row {
      align-items: center;
      display: flex;
      justify-content: space-between;
      gap: 1rem;
    }

    .alert-history__row div {
      display: flex;
      flex-direction: column;
      gap: 0.18rem;
      min-width: 0;
    }

    .alert-history__row strong {
      color: var(--text-strong);
      font-size: 0.82rem;
    }

    .alert-history__row span {
      color: var(--text-muted);
      font-size: 0.78rem;
      overflow-wrap: anywhere;
    }

    @media (max-width: 1200px) {
      .settings-card {
        grid-column: span 12;
      }
    }

    @media (max-width: 800px) {
      .theme-toggle {
        grid-template-columns: 1fr;
      }
    }
  `],
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class SettingsComponent {
  private readonly strategyRuntimeService = inject(StrategyRuntimeService);
  private readonly themeService = inject(ThemeService);
  private readonly workspaceSettingsService = inject(WorkspaceSettingsService);
  readonly testAlertNotice = signal<{ tone: 'positive' | 'negative' | 'neutral'; message: string } | null>(null);
  readonly testAlertInFlight = signal(false);
  readonly alertHistory = signal<StrategyAlertDelivery[]>([]);
  readonly preferencesLoading = signal(true);
  readonly preferencesSaving = signal(false);
  readonly preferencesNotice = signal<{ tone: 'positive' | 'negative' | 'neutral'; message: string } | null>(null);
  readonly themePreference = this.themeService.preference;
  readonly resolvedTheme = this.themeService.resolvedTheme;
  readonly themeOptions: ReadonlyArray<{ value: ThemePreference; label: string; helper: string }> = [
    { value: 'dark', label: 'Dark', helper: 'Terminal-style default for dense trading work.' },
    { value: 'light', label: 'Light', helper: 'Crisp daytime workspace for reports and review.' },
    { value: 'auto', label: 'Auto', helper: 'Follow your operating system preference.' },
  ];

  workspace = {
    defaultLanding: 'dashboard',
    density: 'comfortable',
    chartPreset: 'execution',
  };

  risk = {
    dailyLossLimit: 3,
    portfolioHeatLimit: 5,
    maxVar95: 4,
  };

  notifications = {
    risk: true,
    execution: true,
    ai: true,
    reports: false,
  };

  constructor() {
    this.loadWorkspacePreferences();
    this.loadAlertHistory();
  }

  setThemePreference(preference: ThemePreference): void {
    if (this.themePreference() === preference) {
      return;
    }

    this.themeService.setPreference(preference);
  }

  workspaceUpdatedAt(): string | null {
    const cached = this.workspaceSettingsService.getCachedPreferences();
    if (!cached?.updatedAt) {
      return null;
    }
    return new Intl.DateTimeFormat(undefined, {
      month: 'short',
      day: 'numeric',
      hour: 'numeric',
      minute: '2-digit',
    }).format(new Date(cached.updatedAt));
  }

  saveWorkspacePreferences(): void {
    if (this.preferencesLoading() || this.preferencesSaving()) {
      return;
    }
    this.preferencesSaving.set(true);
    this.preferencesNotice.set(null);
    const body: WorkspaceSettings = {
      id: this.workspaceSettingsService.getCachedPreferences()?.id ?? null,
      defaultLanding: this.workspace.defaultLanding as WorkspaceSettings['defaultLanding'],
      density: this.workspace.density as WorkspaceSettings['density'],
      chartPreset: this.workspace.chartPreset as WorkspaceSettings['chartPreset'],
      themePreference: this.themePreference(),
      watchSymbols: this.workspaceSettingsService.getCachedPreferences()?.watchSymbols ?? [],
      notifications: {
        risk: this.notifications.risk,
        execution: this.notifications.execution,
        ai: this.notifications.ai,
        reports: this.notifications.reports,
      },
      updatedAt: this.workspaceSettingsService.getCachedPreferences()?.updatedAt ?? null,
    };

    this.workspaceSettingsService.updatePreferences(body).subscribe({
      next: (preferences) => {
        this.preferencesSaving.set(false);
        this.applyWorkspacePreferences(preferences);
        this.preferencesNotice.set({
          tone: 'positive',
          message: 'Workspace preferences saved to your account.',
        });
      },
      error: (error) => {
        this.preferencesSaving.set(false);
        this.preferencesNotice.set({
          tone: 'negative',
          message: String(error?.error?.detail ?? 'Unable to save workspace preferences right now.'),
        });
      },
    });
  }

  sendTestAlert(): void {
    if (this.testAlertInFlight()) {
      return;
    }
    this.testAlertInFlight.set(true);
    this.testAlertNotice.set(null);
    this.strategyRuntimeService.sendSystemTestAlert().subscribe({
      next: (result) => {
        this.testAlertInFlight.set(false);
        this.loadAlertHistory();
        const sentChannels = result.channels
          .filter((channel) => channel.status === 'sent')
          .map((channel) => channel.channel);
        const disabledChannels = result.channels
          .filter((channel) => channel.status === 'disabled')
          .map((channel) => channel.channel);
        const failedChannels = result.channels
          .filter((channel) => channel.status === 'failed')
          .map((channel) =>
            channel.reason && channel.reason.trim().length > 0
              ? `${channel.channel}: ${channel.reason}`
              : channel.channel,
          );
        this.testAlertNotice.set({
          tone:
            result.status === 'sent'
              ? 'positive'
              : result.status === 'disabled'
                ? 'neutral'
                : 'negative',
          message:
            result.status === 'sent'
              ? `Sent a test alert${sentChannels.length > 0 ? ` via ${sentChannels.join(', ')}` : ''}. Check your configured destinations.${disabledChannels.length > 0 ? ` Disabled: ${disabledChannels.join(', ')}.` : ''}`
              : result.status === 'disabled'
                ? `${result.message} Configure the backend env and restart the gateway to enable delivery.${disabledChannels.length > 0 ? ` Disabled: ${disabledChannels.join(', ')}.` : ''}`
                : `${result.message || 'Unable to confirm test alert delivery.'}${failedChannels.length > 0 ? ` Failed: ${failedChannels.join(', ')}.` : ''}`,
        });
      },
      error: (error) => {
        this.testAlertInFlight.set(false);
        this.loadAlertHistory();
        this.testAlertNotice.set({
          tone: 'negative',
          message: String(error?.error?.detail ?? 'Unable to send a test alert right now.'),
        });
      },
    });
  }

  alertDeliveryLabel(delivery: StrategyAlertDelivery): string {
    if (delivery.status === 'failed') {
      return 'Failed';
    }
    if (delivery.channel === 'sms' && delivery.deliveryStatus === 'accepted') {
      return 'Provider accepted';
    }
    if (delivery.channel === 'sms' && delivery.deliveryStatus === 'in_transit') {
      return 'In transit';
    }
    if (delivery.channel === 'sms' && delivery.deliveryStatus === 'delivered') {
      return 'Delivered';
    }
    if (delivery.deliveryStatus) {
      return delivery.deliveryStatus.replace(/_/g, ' ');
    }
    return delivery.status;
  }

  private loadAlertHistory(): void {
    this.strategyRuntimeService.getAlertDeliveryHistory(6).subscribe({
      next: (rows) => this.alertHistory.set(rows),
      error: () => this.alertHistory.set([]),
    });
  }

  private loadWorkspacePreferences(): void {
    this.preferencesLoading.set(true);
    this.preferencesNotice.set(null);
    this.workspaceSettingsService.getPreferences().subscribe({
      next: (preferences) => {
        this.preferencesLoading.set(false);
        this.applyWorkspacePreferences(preferences);
      },
      error: () => {
        this.preferencesLoading.set(false);
        const cached = this.workspaceSettingsService.getCachedPreferences();
        if (cached) {
          this.applyWorkspacePreferences(cached);
        } else {
          this.preferencesNotice.set({
            tone: 'neutral',
            message: 'Using local defaults until workspace preferences can be loaded.',
          });
        }
      },
    });
  }

  private applyWorkspacePreferences(preferences: WorkspaceSettings): void {
    this.workspace = {
      defaultLanding: preferences.defaultLanding,
      density: preferences.density,
      chartPreset: preferences.chartPreset,
    };
    this.notifications = {
      risk: preferences.notifications.risk,
      execution: preferences.notifications.execution,
      ai: preferences.notifications.ai,
      reports: preferences.notifications.reports,
    };
    if (this.themePreference() !== preferences.themePreference) {
      this.themeService.setPreference(preferences.themePreference);
    }
  }
}
