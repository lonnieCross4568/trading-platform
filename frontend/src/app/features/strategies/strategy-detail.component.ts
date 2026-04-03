import { Component, OnInit, inject } from '@angular/core';
import { CommonModule } from '@angular/common';
import { ActivatedRoute, RouterLink } from '@angular/router';
import { Store } from '@ngrx/store';
import { switchMap, map } from 'rxjs';
import { loadStrategy } from '../../store/strategy/strategy.actions';
import { selectStrategyEntities, selectStrategyLoading } from '../../store/strategy/strategy.selectors';
import { StrategyFormComponent } from './strategy-form.component';
import { RecommendationsPanelComponent } from './recommendations-panel.component';

@Component({
  selector: 'app-strategy-detail',
  standalone: true,
  imports: [CommonModule, RouterLink, StrategyFormComponent, RecommendationsPanelComponent],
  template: `
    @if (loading$ | async) {
      <div style="padding:2rem;color:#8b949e">Loading…</div>
    } @else if (strategy$ | async; as strategy) {
      <app-strategy-form [strategy]="strategy" />
      <div style="padding: 0 2rem 2rem">
        <app-recommendations-panel [strategyId]="strategy.id" />
      </div>
    } @else {
      <div style="padding:2rem;color:#f85149">Strategy not found. <a routerLink="/strategies">Back</a></div>
    }
  `,
})
export class StrategyDetailComponent implements OnInit {
  private readonly store = inject(Store);
  private readonly route = inject(ActivatedRoute);

  readonly loading$ = this.store.select(selectStrategyLoading);
  readonly strategy$ = this.route.paramMap.pipe(
    switchMap((params) => {
      const id = params.get('id')!;
      this.store.dispatch(loadStrategy({ id }));
      return this.store.select(selectStrategyEntities).pipe(
        map((entities) => entities[id] ?? null)
      );
    })
  );

  ngOnInit(): void {}
}
