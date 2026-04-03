import { createEntityAdapter, EntityAdapter, EntityState } from '@ngrx/entity';
import { createReducer, on } from '@ngrx/store';
import { Strategy, StrategyConfig, StrategyVersion } from '../../shared/models/strategy.model';
import * as StrategyActions from './strategy.actions';

export interface StrategyState extends EntityState<Strategy> {
  selectedStrategyId: string | null;
  editingConfig: StrategyConfig | null;
  versions: Record<string, StrategyVersion[]>;  // strategyId → versions
  loading: boolean;
  error: string | null;
}

const adapter: EntityAdapter<Strategy> = createEntityAdapter<Strategy>({
  selectId: (s) => s.id,
  sortComparer: (a, b) => new Date(b.updatedAt).getTime() - new Date(a.updatedAt).getTime(),
});

const initialState: StrategyState = adapter.getInitialState({
  selectedStrategyId: null,
  editingConfig: null,
  versions: {},
  loading: false,
  error: null,
});

export const strategyReducer = createReducer(
  initialState,

  on(StrategyActions.loadStrategies, (state) => ({ ...state, loading: true, error: null })),

  on(StrategyActions.loadStrategiesSuccess, (state, { strategies }) =>
    adapter.setAll(strategies, { ...state, loading: false })
  ),

  on(StrategyActions.loadStrategiesFailure, (state, { error }) => ({
    ...state, loading: false, error
  })),

  on(StrategyActions.loadStrategySuccess, (state, { strategy }) =>
    adapter.upsertOne(strategy, state)
  ),

  on(StrategyActions.createStrategySuccess, (state, { strategy }) =>
    adapter.addOne(strategy, { ...state, selectedStrategyId: strategy.id })
  ),

  on(StrategyActions.updateStrategySuccess, (state, { id, versionId }) =>
    adapter.updateOne(
      { id, changes: { currentVersionId: versionId } },
      state
    )
  ),

  on(StrategyActions.loadStrategyVersionsSuccess, (state, { strategyId, versions }) => ({
    ...state,
    versions: { ...state.versions, [strategyId]: versions },
  })),

  on(StrategyActions.deleteStrategy, (state) => ({ ...state, loading: true, error: null })),

  on(StrategyActions.deleteStrategySuccess, (state, { id }) =>
    adapter.removeOne(id, { ...state, loading: false, selectedStrategyId: state.selectedStrategyId === id ? null : state.selectedStrategyId })
  ),

  on(StrategyActions.deleteStrategyFailure, (state, { error }) => ({
    ...state, loading: false, error
  })),

  on(StrategyActions.selectStrategy, (state, { id }) => ({
    ...state, selectedStrategyId: id
  })),

  on(StrategyActions.setEditingConfig, (state, { config }) => ({
    ...state, editingConfig: { ...config }
  })),

  on(StrategyActions.clearEditingConfig, (state) => ({
    ...state, editingConfig: null
  })),
);

export const { selectAll, selectEntities, selectIds, selectTotal } = adapter.getSelectors();
