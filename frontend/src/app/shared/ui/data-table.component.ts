import {
  ChangeDetectionStrategy,
  Component,
  EventEmitter,
  Input,
  Output,
  computed,
  signal,
} from '@angular/core';
import { CommonModule } from '@angular/common';
import { FormsModule } from '@angular/forms';
import { AppIconComponent, AppIconName } from './app-icon.component';
import { StatusPillComponent } from './status-pill.component';

export type DataTableCellType =
  | 'text'
  | 'number'
  | 'currency'
  | 'percent'
  | 'datetime'
  | 'status'
  | 'trend';

export interface DataTableColumn {
  key: string;
  label: string;
  type?: DataTableCellType;
  align?: 'left' | 'center' | 'right';
  width?: string;
  sortable?: boolean;
  percentScale?: 'fraction' | 'whole';
}

export interface DataTableAction {
  id: string;
  label: string;
  icon?: AppIconName;
  tone?: 'neutral' | 'primary' | 'danger';
}

type RowRecord = object;

@Component({
  selector: 'app-data-table',
  standalone: true,
  imports: [CommonModule, FormsModule, AppIconComponent, StatusPillComponent],
  template: `
    <section class="data-table">
      <header class="data-table__header">
        <div>
          <h3 class="data-table__title">{{ title }}</h3>
          @if (subtitle) {
            <p class="data-table__subtitle">{{ subtitle }}</p>
          }
        </div>

        <div class="data-table__toolbar">
          @if (showSearch) {
            <label class="data-table__search">
              <app-icon name="search" [size]="15"></app-icon>
              <input
                [ngModel]="searchTerm()"
                (ngModelChange)="onSearchChange($event)"
                [placeholder]="searchPlaceholder"
              />
            </label>
          }
          <ng-content select="[table-actions]"></ng-content>
        </div>
      </header>

      <div class="data-table__viewport">
        <table>
          <thead>
            <tr>
              @for (column of columns; track column.key) {
                <th
                  [style.width]="column.width || null"
                  [class.sortable]="column.sortable"
                  [class.align-right]="column.align === 'right'"
                  [class.align-center]="column.align === 'center'"
                  (click)="toggleSort(column)"
                >
                  <span>{{ column.label }}</span>
                  @if (column.sortable && sortKey() === column.key) {
                    <app-icon [name]="sortDirection() === 'asc' ? 'spark' : 'filter'" [size]="13"></app-icon>
                  }
                </th>
              }
              @if (rowActions.length > 0) {
                <th class="align-right">Actions</th>
              }
            </tr>
          </thead>

          <tbody>
            @if (pagedRows().length === 0) {
              <tr>
                <td class="data-table__empty" [attr.colspan]="columns.length + (rowActions.length > 0 ? 1 : 0)">
                  <div class="data-table__empty-state">
                    <app-icon name="book" [size]="18"></app-icon>
                    <div>
                      <p>{{ emptyTitle }}</p>
                      <span>{{ emptyDescription }}</span>
                    </div>
                  </div>
                </td>
              </tr>
            } @else {
              @for (row of pagedRows(); track trackByValue(row)) {
                <tr (click)="selectRow(row)" [class.row-selectable]="selectableRows">
                  @for (column of columns; track column.key) {
                    <td
                      [class.align-right]="column.align === 'right'"
                      [class.align-center]="column.align === 'center'"
                    >
                      @switch (column.type) {
                        @case ('status') {
                          <app-status-pill [value]="asString(rowValue(row, column.key))"></app-status-pill>
                        }
                        @case ('trend') {
                          <span class="trend" [class.positive]="toNumber(rowValue(row, column.key)) > 0" [class.negative]="toNumber(rowValue(row, column.key)) < 0">
                            {{ formatTrend(rowValue(row, column.key)) }}
                          </span>
                        }
                        @default {
                          <span class="cell-text">{{ formatCell(rowValue(row, column.key), column) }}</span>
                        }
                      }
                    </td>
                  }

                  @if (rowActions.length > 0) {
                    <td class="align-right">
                      <div class="data-table__actions" (click)="$event.stopPropagation()">
                        @for (action of rowActions; track action.id) {
                          <button
                            type="button"
                            class="action-button"
                            [class.primary]="action.tone === 'primary'"
                            [class.danger]="action.tone === 'danger'"
                            (click)="emitAction(action.id, row)"
                          >
                            @if (action.icon) {
                              <app-icon [name]="action.icon" [size]="14"></app-icon>
                            }
                            <span>{{ action.label }}</span>
                          </button>
                        }
                      </div>
                    </td>
                  }
                </tr>
              }
            }
          </tbody>
        </table>
      </div>

      @if (totalPages() > 1) {
        <footer class="data-table__footer">
          <span>Showing {{ pageStart() }}-{{ pageEnd() }} of {{ filteredRows().length }}</span>
          <div class="data-table__pager">
            <button type="button" (click)="previousPage()" [disabled]="currentPage() === 1">Previous</button>
            <span>Page {{ currentPage() }} / {{ totalPages() }}</span>
            <button type="button" (click)="nextPage()" [disabled]="currentPage() === totalPages()">Next</button>
          </div>
        </footer>
      }
    </section>
  `,
  styles: [`
    :host {
      display: block;
      min-width: 0;
    }

    .data-table {
      background: linear-gradient(180deg, color-mix(in srgb, var(--surface-2) 92%, transparent), color-mix(in srgb, var(--surface-3) 88%, transparent));
      border: 1px solid var(--border-subtle);
      border-radius: var(--radius-xl);
      box-shadow: var(--shadow-soft);
      overflow: hidden;
    }

    .data-table__header,
    .data-table__footer {
      align-items: center;
      display: flex;
      gap: 1rem;
      justify-content: space-between;
      padding: 1rem 1.15rem;
    }

    .data-table__header {
      border-bottom: 1px solid var(--border-subtle);
    }

    .data-table__title {
      color: var(--text-strong);
      font-size: 1rem;
      margin: 0;
    }

    .data-table__subtitle,
    .data-table__footer span {
      color: var(--text-muted);
      font-size: 0.82rem;
      margin: 0.35rem 0 0;
    }

    .data-table__toolbar {
      align-items: center;
      display: flex;
      gap: 0.75rem;
    }

    .data-table__search {
      align-items: center;
      background: color-mix(in srgb, var(--surface-4) 78%, transparent);
      border: 1px solid var(--border-subtle);
      border-radius: 999px;
      color: var(--text-muted);
      display: inline-flex;
      gap: 0.5rem;
      min-width: min(18rem, 40vw);
      padding: 0.7rem 0.9rem;
    }

    .data-table__search input {
      background: transparent;
      border: none;
      color: var(--text-strong);
      font: inherit;
      outline: none;
      width: 100%;
    }

    .data-table__viewport {
      background: color-mix(in srgb, var(--surface-1) 82%, transparent);
      overflow: auto;
    }

    table {
      border-collapse: separate;
      border-spacing: 0;
      min-width: 100%;
      width: 100%;
    }

    th,
    td {
      padding: 0.9rem 1.15rem;
      text-align: left;
      white-space: nowrap;
    }

    th {
      background: color-mix(in srgb, var(--surface-4) 92%, var(--surface-2));
      border-bottom: 1px solid var(--border-subtle);
      color: var(--text-soft);
      cursor: default;
      font-size: 0.76rem;
      font-weight: 700;
      letter-spacing: 0.08em;
      position: sticky;
      text-transform: uppercase;
      top: 0;
      z-index: 1;
    }

    th.sortable {
      cursor: pointer;
      user-select: none;
    }

    th span,
    td span {
      display: inline-flex;
      align-items: center;
      gap: 0.35rem;
    }

    tbody tr {
      background: color-mix(in srgb, var(--surface-1) 78%, transparent);
      transition: background 140ms ease;
    }

    tbody tr:nth-child(even) {
      background: color-mix(in srgb, var(--surface-2) 78%, transparent);
    }

    tbody tr:hover {
      background: color-mix(in srgb, var(--surface-4) 52%, transparent);
    }

    tbody tr + tr td {
      border-top: 1px solid color-mix(in srgb, var(--border-subtle) 70%, transparent);
    }

    .row-selectable {
      cursor: pointer;
    }

    .align-right {
      text-align: right;
    }

    .align-center {
      text-align: center;
    }

    .cell-text {
      color: var(--text-main);
      font-variant-numeric: tabular-nums;
    }

    .trend {
      font-variant-numeric: tabular-nums;
      font-weight: 600;
    }

    .trend.positive {
      color: var(--positive-300);
    }

    .trend.negative {
      color: var(--negative-300);
    }

    .data-table__actions {
      display: inline-flex;
      gap: 0.5rem;
      justify-content: flex-end;
    }

    .action-button,
    .data-table__pager button {
      align-items: center;
      background: color-mix(in srgb, var(--surface-4) 82%, transparent);
      border: 1px solid var(--border-subtle);
      border-radius: 999px;
      color: var(--text-main);
      cursor: pointer;
      display: inline-flex;
      font: inherit;
      gap: 0.35rem;
      padding: 0.46rem 0.72rem;
      transition: border-color 140ms ease, color 140ms ease, transform 140ms ease;
    }

    .action-button:hover,
    .data-table__pager button:hover:not(:disabled) {
      border-color: color-mix(in srgb, var(--accent-500) 36%, var(--border-subtle));
      color: var(--text-strong);
      transform: translateY(-1px);
    }

    .action-button.primary {
      color: var(--accent-300);
    }

    .action-button.danger {
      color: var(--negative-300);
    }

    .data-table__pager {
      align-items: center;
      display: flex;
      gap: 0.75rem;
    }

    .data-table__pager button:disabled {
      cursor: not-allowed;
      opacity: 0.45;
      transform: none;
    }

    .data-table__empty {
      padding: 2rem 1.15rem;
      text-align: center;
    }

    .data-table__empty-state {
      align-items: center;
      color: var(--text-muted);
      display: inline-flex;
      gap: 0.85rem;
      justify-content: center;
    }

    .data-table__empty-state p {
      color: var(--text-main);
      margin: 0;
    }

    .data-table__empty-state span {
      color: var(--text-muted);
      font-size: 0.84rem;
      margin-top: 0.2rem;
    }

    @media (max-width: 780px) {
      .data-table__header,
      .data-table__footer {
        align-items: flex-start;
        flex-direction: column;
      }

      .data-table__toolbar,
      .data-table__pager {
        width: 100%;
      }

      .data-table__search {
        min-width: 100%;
      }
    }
  `],
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class DataTableComponent {
  @Input() title = '';
  @Input() subtitle = '';
  @Input() emptyTitle = 'No rows available';
  @Input() emptyDescription = 'Data will appear here once this workflow is active.';
  @Input() showSearch = true;
  @Input() searchPlaceholder = 'Filter rows';
  @Input() pageSize = 6;
  @Input() selectableRows = false;
  @Input() filterKeys: string[] = [];
  @Input() rowActions: DataTableAction[] = [];

  @Input()
  set columns(value: DataTableColumn[]) {
    this._columns.set(value);
    const firstSortable = value.find((column) => column.sortable)?.key ?? null;
    if (!this.sortKey() && firstSortable) {
      this.sortKey.set(firstSortable);
    }
  }

  @Input()
  set rows(value: readonly RowRecord[]) {
    this._rows.set([...(value ?? [])]);
    this.currentPage.set(1);
  }

  @Output() rowSelected = new EventEmitter<RowRecord>();
  @Output() actionTriggered = new EventEmitter<{ actionId: string; row: RowRecord }>();

  private readonly _columns = signal<DataTableColumn[]>([]);
  private readonly _rows = signal<RowRecord[]>([]);

  readonly searchTerm = signal('');
  readonly currentPage = signal(1);
  readonly sortKey = signal<string | null>(null);
  readonly sortDirection = signal<'asc' | 'desc'>('asc');

  readonly columnsRef = computed(() => this._columns());
  readonly rowsRef = computed(() => this._rows());
  readonly filteredRows = computed(() => {
    const term = this.searchTerm().trim().toLowerCase();
    const rows = [...this._rows()];

    const filtered = term
      ? rows.filter((row) => {
          const keys = this.filterKeys.length > 0
            ? this.filterKeys
            : this._columns().map((column) => column.key);

          return keys.some((key) =>
            String(this.rowValue(row, key) ?? '').toLowerCase().includes(term)
          );
        })
      : rows;

    const sortKey = this.sortKey();
    if (!sortKey) {
      return filtered;
    }

    const direction = this.sortDirection() === 'asc' ? 1 : -1;

    return filtered.sort((left, right) => {
      const a = this.rowValue(left, sortKey);
      const b = this.rowValue(right, sortKey);
      const aNumber = this.toSortableNumber(a);
      const bNumber = this.toSortableNumber(b);

      if (aNumber !== null && bNumber !== null) {
        return (aNumber - bNumber) * direction;
      }

      const aText = String(a ?? '').toLowerCase();
      const bText = String(b ?? '').toLowerCase();

      if (aText < bText) {
        return -1 * direction;
      }
      if (aText > bText) {
        return 1 * direction;
      }
      return 0;
    });
  });

  readonly totalPages = computed(() => Math.max(1, Math.ceil(this.filteredRows().length / this.pageSize)));
  readonly pagedRows = computed(() => {
    const safePage = Math.min(this.currentPage(), this.totalPages());
    if (safePage !== this.currentPage()) {
      this.currentPage.set(safePage);
    }
    const start = (safePage - 1) * this.pageSize;
    return this.filteredRows().slice(start, start + this.pageSize);
  });
  readonly pageStart = computed(() => {
    if (this.filteredRows().length === 0) {
      return 0;
    }
    return (this.currentPage() - 1) * this.pageSize + 1;
  });
  readonly pageEnd = computed(() =>
    Math.min(this.currentPage() * this.pageSize, this.filteredRows().length)
  );

  onSearchChange(value: string): void {
    this.searchTerm.set(value);
    this.currentPage.set(1);
  }

  toggleSort(column: DataTableColumn): void {
    if (!column.sortable) {
      return;
    }

    if (this.sortKey() === column.key) {
      this.sortDirection.set(this.sortDirection() === 'asc' ? 'desc' : 'asc');
      return;
    }

    this.sortKey.set(column.key);
    this.sortDirection.set('asc');
  }

  previousPage(): void {
    this.currentPage.update((page) => Math.max(1, page - 1));
  }

  nextPage(): void {
    this.currentPage.update((page) => Math.min(this.totalPages(), page + 1));
  }

  selectRow(row: RowRecord): void {
    if (!this.selectableRows) {
      return;
    }
    this.rowSelected.emit(row);
  }

  emitAction(actionId: string, row: RowRecord): void {
    this.actionTriggered.emit({ actionId, row });
  }

  formatCell(value: unknown, column: DataTableColumn): string {
    switch (column.type) {
      case 'currency':
        return this.formatCurrency(this.toNumber(value));
      case 'number':
        return this.formatNumber(this.toNumber(value));
      case 'percent': {
        const numericValue = this.toNumber(value);
        const scaledValue = column.percentScale === 'fraction' ? numericValue * 100 : numericValue;
        return `${this.formatNumber(scaledValue, 1)}%`;
      }
      case 'datetime':
        return this.formatDate(value);
      default:
        return String(value ?? '—');
    }
  }

  formatTrend(value: unknown): string {
    const numericValue = this.toNumber(value);
    if (numericValue === 0) {
      return '0.00%';
    }
    const prefix = numericValue > 0 ? '+' : '';
    return `${prefix}${this.formatNumber(numericValue, 2)}%`;
  }

  asString(value: unknown): string {
    return String(value ?? 'unknown');
  }

  toNumber(value: unknown): number {
    const numericValue = typeof value === 'number' ? value : Number(value);
    return Number.isFinite(numericValue) ? numericValue : 0;
  }

  trackByValue(row: RowRecord): string {
    return String(this.rowValue(row, 'id') ?? this.rowValue(row, 'symbol') ?? JSON.stringify(row));
  }

  rowValue(row: RowRecord, key: string): unknown {
    return (row as Record<string, unknown>)[key];
  }

  get columns(): DataTableColumn[] {
    return this._columns();
  }

  get rows(): RowRecord[] {
    return this._rows();
  }

  private toSortableNumber(value: unknown): number | null {
    if (typeof value === 'number' && Number.isFinite(value)) {
      return value;
    }

    if (typeof value === 'string') {
      const dateValue = Date.parse(value);
      if (!Number.isNaN(dateValue) && value.includes('-')) {
        return dateValue;
      }

      const numericValue = Number(value);
      if (Number.isFinite(numericValue)) {
        return numericValue;
      }
    }

    return null;
  }

  private formatNumber(value: number, fractionDigits = 2): string {
    return new Intl.NumberFormat('en-US', {
      maximumFractionDigits: fractionDigits,
      minimumFractionDigits: fractionDigits,
    }).format(value);
  }

  private formatCurrency(value: number): string {
    return new Intl.NumberFormat('en-US', {
      currency: 'USD',
      maximumFractionDigits: 2,
      minimumFractionDigits: 2,
      style: 'currency',
    }).format(value);
  }

  private formatDate(value: unknown): string {
    const date = new Date(String(value ?? ''));
    if (Number.isNaN(date.getTime())) {
      return '—';
    }

    return new Intl.DateTimeFormat('en-US', {
      day: 'numeric',
      hour: 'numeric',
      minute: '2-digit',
      month: 'short',
    }).format(date);
  }
}
