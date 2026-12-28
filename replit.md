# Football AI Analytics

Web en español para analizar la Premier League con datos reales y predicciones transparentes.

## Run & Operate

- `pnpm --filter @workspace/api-server run dev` — run the API server (port 5000)
- `pnpm run typecheck` — full typecheck across all packages
- `pnpm run build` — typecheck + build all packages
- `pnpm --filter @workspace/api-spec run codegen` — regenerate API hooks and Zod schemas from the OpenAPI spec
- `pnpm --filter @workspace/db run push` — push DB schema changes (dev only)
- Required env: `DATABASE_URL` — Postgres connection string

## Stack

- pnpm workspaces, Node.js 24, TypeScript 5.9
- API: Express 5
- DB: PostgreSQL + Drizzle ORM
- Validation: Zod (`zod/v4`), `drizzle-zod`
- API codegen: Orval (from OpenAPI spec)
- Build: esbuild (CJS bundle)

## Where things live

- Modelos (Python): `artifacts/api-server/src/football/models.py`
- Importación CSV y calendario: `artifacts/api-server/src/football/data.ts`
- Contrato: `lib/api-spec/openapi.yaml`; esquema: `lib/db/src/schema/football.ts`
- Interfaz: `artifacts/football-ai-analytics/src/App.tsx`

## Architecture decisions

- La temporada actual se refresca al visitar la app si tiene más de 6 h (sin temporizadores, por Autoscale).
- Poisson Dixon-Coles es el 1X2 principal; la logística se muestra aparte porque valida peor.
- Próximos partidos requieren el secreto `FOOTBALL_DATA_API_KEY`.

## Product

Resumen, partidos, analizador, córners, estadísticas de equipo e historial con backtesting.

## User preferences

- Nunca usar datos inventados o de ejemplo; mostrar «no disponible».
- No presentar probabilidades como certezas ni recomendar apuestas.

## Gotchas

_Populate as you build — sharp edges, "always run X before Y" rules._

## Pointers

- See the `pnpm-workspace` skill for workspace structure, TypeScript setup, and package details
