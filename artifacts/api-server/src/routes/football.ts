import { Router, type IRouter } from "express";
import { desc } from "drizzle-orm";
import { db, footballPredictionsTable } from "@workspace/db";
import {
  AnalyzeFootballMatchBody,
  GetFootballTeamStatisticsQueryParams,
  ListFootballMatchesQueryParams,
  SaveFootballPredictionBody,
} from "@workspace/api-zod";
import {
  allMatches,
  CSV_SOURCE,
  ensureData,
  fixtures,
  latestUpdate,
  LEAGUE,
  refreshAll,
  seasons,
  sourceRows,
} from "../football/data";
import { ModelError, runModel } from "../football/python";

// Responses are built to match openapi.yaml; Zod response schemas are not
// applied because they would coerce the date strings into Date objects.
const router: IRouter = Router();

type Match = Awaited<ReturnType<typeof allMatches>>[number];
type Market = {
  market: string;
  selection: string;
  occurred?: boolean | null;
} & Record<string, unknown>;
type Report = {
  league: string;
  dataSource: string;
  dataUpdatedAt: string | null;
  homeTeam: string;
  awayTeam: string;
  markets: Market[];
};

function teamList(matches: Match[]) {
  const current = seasons().at(-1);
  const map = new Map<
    string,
    { name: string; matches: number; current: boolean }
  >();
  for (const m of matches) {
    for (const name of [m.homeTeam, m.awayTeam]) {
      const t = map.get(name) ?? { name, matches: 0, current: false };
      t.matches++;
      if (m.season === current) t.current = true;
      map.set(name, t);
    }
  }
  return [...map.values()].sort((a, b) => a.name.localeCompare(b.name));
}

router.get("/football/bootstrap", async (_req, res): Promise<void> => {
  const [matches, upcoming] = await Promise.all([allMatches(), fixtures()]);
  const sources = (await sourceRows()).map((r) => ({
    league: r.league,
    source: `${r.source} · ${r.season}`,
    status: r.status,
    updatedAt: r.dataUpdatedAt?.toISOString() ?? null,
    matches: r.matchCount,
    message:
      r.status === "ok"
        ? "CSV importado"
        : `Error de descarga: ${r.errorText ?? "desconocido"}${r.matchCount ? " (se muestran los datos anteriores)" : ""}`,
  }));
  sources.push({
    league: LEAGUE.name,
    source: "football-data.org",
    status: upcoming.status,
    updatedAt: upcoming.updatedAt,
    matches: upcoming.items.length,
    message: upcoming.message,
  });
  res.json({
    league: LEAGUE.name,
    seasons: seasons(),
    sources,
    totalMatches: matches.length,
    recent: matches.slice(-10).reverse(),
    upcoming: upcoming.items,
    teams: teamList(matches),
    unavailableMetrics: ["posesión", "lesiones", "córners por tiempo"],
  });
});

router.get("/football/matches", async (req, res): Promise<void> => {
  // Dates are compared as YYYY-MM-DD strings, so keep them out of Zod coercion.
  const { dateFrom, dateTo, ...rest } = req.query;
  const parsed = ListFootballMatchesQueryParams.safeParse(rest);
  const validDate = (v: unknown) =>
    v === undefined || (typeof v === "string" && /^\d{4}-\d{2}-\d{2}$/.test(v));
  if (!parsed.success || !validDate(dateFrom) || !validDate(dateTo)) {
    res.status(400).json({ error: "Filtros no válidos." });
    return;
  }
  const { team, limit = 100 } = parsed.data;
  const items = (await allMatches())
    .filter(
      (m) =>
        (!team || m.homeTeam === team || m.awayTeam === team) &&
        (!dateFrom || m.date >= (dateFrom as string)) &&
        (!dateTo || m.date <= (dateTo as string)),
    )
    .reverse();
  res.json({ items: items.slice(0, limit), total: items.length });
});

router.get("/football/teams", async (_req, res): Promise<void> => {
  res.json({ items: teamList(await allMatches()) });
});

router.get("/football/team-statistics", async (req, res): Promise<void> => {
  const parsed = GetFootballTeamStatisticsQueryParams.safeParse({
    ...req.query,
    window: Number(req.query["window"] ?? 10),
  });
  if (!parsed.success) {
    res.status(400).json({ error: "Parámetros no válidos." });
    return;
  }
  const matches = await allMatches();
  const { team, window = 10, venue = "all", h2hWith } = parsed.data;
  res.json(
    await runModel("team", {
      matches,
      team,
      window,
      venue,
      h2hWith,
      dataUpdatedAt: latestUpdate(matches),
    }),
  );
});

async function analyze(homeTeam: string, awayTeam: string): Promise<Report> {
  const matches = await allMatches();
  return (await runModel("analyze", {
    matches,
    homeTeam,
    awayTeam,
    dataUpdatedAt: latestUpdate(matches),
  })) as Report;
}

router.post("/football/analyze", async (req, res): Promise<void> => {
  const parsed = AnalyzeFootballMatchBody.safeParse(req.body);
  if (!parsed.success) {
    res.status(400).json({ error: "Elige equipo local y visitante." });
    return;
  }
  res.json(await analyze(parsed.data.homeTeam, parsed.data.awayTeam));
});

/** Did the selection happen? null when the source cannot answer it. */
function occurred({ market, selection }: Market, m: Match): boolean | null {
  const h = m.homeGoals;
  const a = m.awayGoals;
  if (h == null || a == null) return null;
  const over = selection.startsWith("Más");
  const line = Number(selection.split(" ").at(-1));
  const above = (x: number | null, y: number | null) =>
    x == null || y == null ? null : x + y > line === over;
  const pick = (x: number, y: number) =>
    selection.startsWith("Local") ? x > y : selection === "Empate" ? x === y : x < y;
  switch (market) {
    case "1X2 segundo modelo (logística)":
    case "1X2":
      return pick(h, a);
    case "Doble oportunidad":
      return selection === "Local o empate"
        ? h >= a
        : selection === "Local o visitante"
          ? h !== a
          : h <= a;
    case "Draw No Bet":
      return h === a ? null : pick(h, a);
    case "Total de goles":
      return above(h, a);
    case "Goles del local":
      return above(h, 0);
    case "Goles del visitante":
      return above(a, 0);
    case "Ambos marcan":
      return (h > 0 && a > 0) === (selection === "Sí");
    case "Resultado al descanso":
      return m.halfHomeGoals == null || m.halfAwayGoals == null
        ? null
        : pick(m.halfHomeGoals, m.halfAwayGoals);
    case "Córners totales":
      return above(m.homeCorners, m.awayCorners);
    case "Tiros totales":
      return above(m.homeShots, m.awayShots);
    case "Tarjetas totales":
      return above(
        m.homeYellowCards == null || m.homeRedCards == null
          ? null
          : m.homeYellowCards + m.homeRedCards,
        m.awayYellowCards == null || m.awayRedCards == null
          ? null
          : m.awayYellowCards + m.awayRedCards,
      );
    default:
      return null;
  }
}

// CSV kick-off times are UK local time.
function kickoffUtc(m: Match): number {
  const naive = Date.parse(`${m.date}T${m.kickoff ?? "00:00"}:00Z`);
  const london = new Intl.DateTimeFormat("en-GB", {
    timeZone: "Europe/London",
    hour: "2-digit",
    hourCycle: "h23",
  }).format(naive);
  const offset = (Number(london) - new Date(naive).getUTCHours() + 24) % 24;
  return naive - offset * 3_600_000;
}

function toSaved(
  row: typeof footballPredictionsTable.$inferSelect,
  matches: Match[],
) {
  const report = row.report as unknown as Report;
  // Only a match that kicked off after the prediction was saved counts.
  const match = matches.find(
    (m) =>
      m.homeTeam === row.homeTeam &&
      m.awayTeam === row.awayTeam &&
      m.homeGoals != null &&
      kickoffUtc(m) > row.createdAt.getTime(),
  );
  return {
    id: row.id,
    league: report.league,
    dataSource: report.dataSource,
    dataUpdatedAt: report.dataUpdatedAt,
    homeTeam: row.homeTeam,
    awayTeam: row.awayTeam,
    createdAt: row.createdAt.toISOString(),
    markets: report.markets.map((mk) => ({
      ...mk,
      occurred: match ? occurred(mk, match) : null,
    })),
    matchedResult: match
      ? {
          date: match.date,
          homeGoals: match.homeGoals,
          awayGoals: match.awayGoals,
          source: match.source,
        }
      : null,
  };
}

router.get("/football/predictions", async (_req, res): Promise<void> => {
  const matches = await allMatches();
  const rows = await db
    .select()
    .from(footballPredictionsTable)
    .orderBy(desc(footballPredictionsTable.createdAt))
    .limit(50);
  res.json({ items: rows.map((r) => toSaved(r, matches)) });
});

router.post("/football/predictions", async (req, res): Promise<void> => {
  const parsed = SaveFootballPredictionBody.safeParse(req.body);
  if (!parsed.success) {
    res.status(400).json({ error: "Elige equipo local y visitante." });
    return;
  }
  const report = await analyze(parsed.data.homeTeam, parsed.data.awayTeam);
  const [row] = await db
    .insert(footballPredictionsTable)
    .values({
      homeTeam: report.homeTeam,
      awayTeam: report.awayTeam,
      report: report as unknown as Record<string, unknown>,
    })
    .returning();
  res.status(201).json(toSaved(row!, []));
});

let backtestCache: { key: string; value: Promise<unknown> } | null = null;

router.get("/football/backtest", async (_req, res): Promise<void> => {
  const matches = await allMatches();
  const key = `${matches.length}|${latestUpdate(matches)}`;
  if (backtestCache?.key !== key) {
    const value = runModel("backtest", { matches, source: CSV_SOURCE });
    backtestCache = { key, value };
    value.catch(() => {
      backtestCache = null;
    });
  }
  res.json(await backtestCache.value);
});

router.post("/football/refresh", async (_req, res): Promise<void> => {
  res.json({ results: await refreshAll() });
});

router.use(
  (
    err: unknown,
    req: import("express").Request,
    res: import("express").Response,
    _next: import("express").NextFunction,
  ) => {
    req.log.error({ err }, "Football request failed");
    const status = err instanceof ModelError ? err.status : 500;
    res.status(status).json({
      error:
        err instanceof ModelError
          ? err.message
          : "Error del servidor al procesar los datos.",
    });
  },
);

// Warm the import on startup; requests also refresh lazily.
ensureData().catch(() => {});

export default router;
