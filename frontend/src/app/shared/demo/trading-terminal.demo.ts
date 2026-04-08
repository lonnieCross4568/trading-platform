export interface TerminalPosition {
  id: string;
  symbol: string;
  side: 'Long' | 'Short';
  strategy: string;
  quantity: number;
  avgPrice: number;
  markPrice: number;
  pnlPct: number;
  pnlValue: number;
  exposure: number;
  status: 'open' | 'hedged';
}

export interface TerminalOrder {
  id: string;
  symbol: string;
  side: 'Buy' | 'Sell';
  type: 'Limit' | 'Market' | 'Stop';
  quantity: number;
  price: number;
  tif: 'DAY' | 'GTC' | 'IOC';
  status: 'working' | 'filled' | 'cancelled';
  submittedAt: string;
}

export interface TerminalSignal {
  id: string;
  symbol: string;
  direction: 'Long' | 'Short';
  confidence: number;
  regime: string;
  strategy: string;
  eta: string;
  status: 'live' | 'monitoring' | 'queued';
}

export interface TerminalAlert {
  id: string;
  title: string;
  detail: string;
  severity: 'warning' | 'risk' | 'info';
  time: string;
}

export interface MarketMover {
  id: string;
  symbol: string;
  last: number;
  changePct: number;
  volume: string;
  theme: string;
}

export const DEMO_POSITIONS: TerminalPosition[] = [
  {
    id: 'pos-aapl',
    symbol: 'AAPL',
    side: 'Long',
    strategy: 'ML Signal Intraday',
    quantity: 180,
    avgPrice: 214.38,
    markPrice: 218.91,
    pnlPct: 2.11,
    pnlValue: 815.4,
    exposure: 39403.8,
    status: 'open',
  },
  {
    id: 'pos-nvda',
    symbol: 'NVDA',
    side: 'Long',
    strategy: 'Momentum Rotation',
    quantity: 48,
    avgPrice: 903.2,
    markPrice: 896.7,
    pnlPct: -0.72,
    pnlValue: -312,
    exposure: 43041.6,
    status: 'open',
  },
  {
    id: 'pos-spy',
    symbol: 'SPY',
    side: 'Short',
    strategy: 'Portfolio Hedge',
    quantity: 30,
    avgPrice: 509.5,
    markPrice: 503.22,
    pnlPct: 1.23,
    pnlValue: 188.4,
    exposure: 15096.6,
    status: 'hedged',
  },
  {
    id: 'pos-btc',
    symbol: 'BTC/USD',
    side: 'Long',
    strategy: 'Hybrid Crypto',
    quantity: 0.64,
    avgPrice: 68250,
    markPrice: 69580,
    pnlPct: 1.95,
    pnlValue: 851.2,
    exposure: 44531.2,
    status: 'open',
  },
];

export const DEMO_ORDERS: TerminalOrder[] = [
  {
    id: 'ord-1',
    symbol: 'MSFT',
    side: 'Buy',
    type: 'Limit',
    quantity: 120,
    price: 428.5,
    tif: 'DAY',
    status: 'working',
    submittedAt: '2026-04-05T13:31:00Z',
  },
  {
    id: 'ord-2',
    symbol: 'AMD',
    side: 'Sell',
    type: 'Stop',
    quantity: 85,
    price: 162.3,
    tif: 'GTC',
    status: 'working',
    submittedAt: '2026-04-05T13:24:00Z',
  },
  {
    id: 'ord-3',
    symbol: 'AAPL',
    side: 'Sell',
    type: 'Limit',
    quantity: 60,
    price: 220.1,
    tif: 'DAY',
    status: 'filled',
    submittedAt: '2026-04-05T13:12:00Z',
  },
  {
    id: 'ord-4',
    symbol: 'QQQ',
    side: 'Buy',
    type: 'Market',
    quantity: 30,
    price: 443.92,
    tif: 'IOC',
    status: 'cancelled',
    submittedAt: '2026-04-05T12:58:00Z',
  },
];

export const DEMO_SIGNALS: TerminalSignal[] = [
  {
    id: 'sig-1',
    symbol: 'META',
    direction: 'Long',
    confidence: 0.81,
    regime: 'Bull trend',
    strategy: 'ML Signal Swing',
    eta: 'Now',
    status: 'live',
  },
  {
    id: 'sig-2',
    symbol: 'TSLA',
    direction: 'Short',
    confidence: 0.68,
    regime: 'Range expansion',
    strategy: 'Breakout',
    eta: '2m',
    status: 'monitoring',
  },
  {
    id: 'sig-3',
    symbol: 'ETH/USD',
    direction: 'Long',
    confidence: 0.74,
    regime: 'Trend acceleration',
    strategy: 'Hybrid Crypto',
    eta: '6m',
    status: 'queued',
  },
  {
    id: 'sig-4',
    symbol: 'SPY',
    direction: 'Short',
    confidence: 0.59,
    regime: 'Macro hedge',
    strategy: 'Portfolio Hedge',
    eta: '10m',
    status: 'monitoring',
  },
];

export const DEMO_ALERTS: TerminalAlert[] = [
  {
    id: 'alert-1',
    title: 'Correlation limit approaching',
    detail: 'Tech basket effective-N dropped to 2.3. New longs will tighten sizing.',
    severity: 'risk',
    time: '2m ago',
  },
  {
    id: 'alert-2',
    title: 'Execution quality soft warning',
    detail: 'AMD realized slippage is 38 bps above model expectation over the last 12 fills.',
    severity: 'warning',
    time: '9m ago',
  },
  {
    id: 'alert-3',
    title: 'AI review ready',
    detail: 'Momentum Rotation has 3 pending parameter recommendations ready for approval.',
    severity: 'info',
    time: '22m ago',
  },
];

export const DEMO_MARKET_MOVERS: MarketMover[] = [
  {
    id: 'mover-1',
    symbol: 'SMCI',
    last: 1041.22,
    changePct: 5.42,
    volume: '18.4M',
    theme: 'AI infrastructure',
  },
  {
    id: 'mover-2',
    symbol: 'AVGO',
    last: 1472.1,
    changePct: 2.14,
    volume: '6.3M',
    theme: 'Semiconductor momentum',
  },
  {
    id: 'mover-3',
    symbol: 'IWM',
    last: 211.54,
    changePct: -1.37,
    volume: '23.1M',
    theme: 'Small-cap risk-off',
  },
  {
    id: 'mover-4',
    symbol: 'BTC/USD',
    last: 69580,
    changePct: 3.06,
    volume: '2.1B',
    theme: 'Crypto beta',
  },
];

export const PORTFOLIO_EQUITY_SERIES = [100, 101.4, 102.8, 101.9, 103.2, 104.7, 106.1, 107.4, 108.2, 109.6, 111.8, 113.1];
export const PORTFOLIO_DRAWDOWN_SERIES = [0, -0.8, -1.1, -0.6, -1.8, -1.2, -0.9, -1.6, -1.1, -0.7, -0.9, -0.4];
export const PORTFOLIO_SERIES_LABELS = ['May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec', 'Jan', 'Feb', 'Mar', 'Apr'];

export const STRATEGY_RETURN_SERIES = [
  { label: 'ML Signal Intraday', value: 18.4 },
  { label: 'Momentum Rotation', value: 13.1 },
  { label: 'Breakout', value: 9.8 },
  { label: 'Hybrid Crypto', value: 16.7 },
];

export const ASSET_ALLOCATION_SERIES = [
  { label: 'Large Cap Equities', value: 44 },
  { label: 'Crypto', value: 23 },
  { label: 'Index Hedge', value: 12 },
  { label: 'Cash', value: 21 },
];

export const KPI_STRIP = [
  {
    label: 'Net Liquidation',
    value: '$247,840',
    delta: '+2.8% MTD',
    deltaTone: 'positive' as const,
    caption: 'Paper account',
    icon: 'portfolio' as const,
  },
  {
    label: 'Daily Realized P&L',
    value: '$1,284',
    delta: '+0.52%',
    deltaTone: 'positive' as const,
    caption: 'Versus prior close',
    icon: 'report' as const,
  },
  {
    label: 'Open Risk',
    value: '3.4%',
    delta: 'Within guardrails',
    deltaTone: 'neutral' as const,
    caption: 'Portfolio heat',
    icon: 'risk' as const,
  },
  {
    label: 'Execution Quality',
    value: '91 / 100',
    delta: '2 alerts',
    deltaTone: 'negative' as const,
    caption: 'Slippage + fill quality',
    icon: 'trade' as const,
  },
];
