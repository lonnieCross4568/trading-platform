# Frontend Setup

This frontend targets Angular 21 and is verified with:

- Node `22.12.0` (recommended via `.nvmrc`)
- Node `20.19.x` or newer within the supported range
- npm `10.x`

The repo root includes [`.nvmrc`](../.nvmrc) so `nvm use` selects the recommended Node version.

## First-Time Setup

```bash
cd /Users/lonniecross/trading-platform
nvm install
nvm use

cd frontend
npm ci
```

## Common Commands

Run the dev server:

```bash
cd /Users/lonniecross/trading-platform/frontend
npm start
```

`npm start` uses the local proxy config and expects the gateway API on `http://localhost:8000`.

Create a production build:

```bash
cd /Users/lonniecross/trading-platform/frontend
npm run build
```

## Troubleshooting

### `Could not find the '@angular/build:application' builder's node package`

This usually means dependencies were installed incompletely, often because:

- `node_modules` is stale
- dev dependencies were omitted
- install happened under the wrong Node version

Fix:

```bash
cd /Users/lonniecross/trading-platform
nvm use

cd frontend
rm -rf node_modules
npm ci
```

### Build crashes or behaves strangely under Node 23

Angular 21 does not target odd-numbered Node releases like Node 23. Use the pinned version from `.nvmrc`:

```bash
cd /Users/lonniecross/trading-platform
nvm use
node -v
```

You should see `v22.12.0`.

## Docker Dev Image

The dev image in [`Dockerfile.dev`](./Dockerfile.dev) uses Node 22 and installs dependencies with `npm ci` for reproducible builds.
