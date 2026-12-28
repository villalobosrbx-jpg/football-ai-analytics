import { and, asc, eq, sql } from "drizzle-orm";
import {
  db,
  footballDataSourcesTable,
  footballMatchesTable,
  type FootballMatch,
} from "@workspace/db";
import { logger } from "../lib/logger";
import {
  missingWarning,
  parseCsv,
  toMatches,
  validateSeason,
  type CsvMatch,
} from "./validate";

// Add leagues here (football-data.co.uk code and football-data.org code).
export const LEAGUE = {
  name: "Premier League",
  csvCode: "E0",
  apiCode: "PL",
};
export const CSV_SOURCE = "football-data.co.uk";
const FIXTURE_SOURCE = "football-data.org";
const FIRST_SEASON = 22;
const CURRENT_STALE_MS = 6 * 60 * 60 * 1000;
const RETRY_MS = 5 * 60 * 1000;

export function seasons(now = new Date()): string[] {
  const y = now.getUTCFullYear() % 100;
  const start = now.getUTCMonth() >= 7 ? y : y - 1;
  const out: string[] = [];
  for (let s = FIRST_SEASON; s <= start; s++) out.push(`${s}${s + 1}`);
  return out;
}

const STATS = [
  "halfHomeGoals", "halfAwayGoals", "homeShots", "awayShots",
  "homeShotsOnTarget", "awayShotsOnTarget", "homeCorners", "awayCorners",
  "homeYellowCards", "awayYellowCards", "homeRedCards", "awayRedCards",
  "homeXg", "awayXg", "kickoff", "avgCloseHome", "avgCloseDraw",
  "avgCloseAway", "avgCloseOver25", "avgCloseUnder25",
] as const;
const ALWAYS = [
  "source", "sourceUpdatedAt", "matchDate", "homeGoals", "awayGoals",
] as const;
// Bump to re-import every season once (new CSV columns).
const IMPORT_VERSION = 2;

async function downloadCsv(season: string) {
  const url = `https://www.football-data.co.uk/mmz4281/${season}/${LEAGUE.csvCode}.csv`;
  const res = await fetch(url, { signal: AbortSignal.timeout(30_000) });
  if (!res.ok) throw new Error(`HTTP ${res.status} al descargar ${url}`);
  const modified = res.headers.get("last-modified");
  return {
    text: await res.text(),
    updatedAt: modified ? new Date(modified) : new Date(),
  };
}

/** Validates against what is stored and upserts. Never deletes rows. */
async function writeSeason(season: string, matches: CsvMatch[]) {
  return db.transaction(async (tx) => {
    await tx.execute(
      sql`select pg_advisory_xact_lock(hashtext(${`${LEAGUE.csvCode}-${season}`}))`,
    );
    const stored = await tx
      .select({ key: footballMatchesTable.externalKey })
      .from(footballMatchesTable)
      .where(
        and(
          eq(footballMatchesTable.league, LEAGUE.name),
          eq(footballMatchesTable.season, season),
        ),
      );
    validateSeason(matches, season, stored.length);
    const column = (name: string) =>
      sql.identifier(
        footballMatchesTable[name as keyof CsvMatch].name,
      );
    const set = Object.fromEntries([
      ...ALWAYS.map((c) => [c, sql`excluded.${column(c)}`]),
      // A value that disappears from the CSV does not erase the stored one.
      ...STATS.map((c) => [
        c,
        sql`coalesce(excluded.${column(c)}, ${footballMatchesTable[c]})`,
      ]),
    ]);
    await tx
      .insert(footballMatchesTable)
      .values(matches)
      .onConflictDoUpdate({ target: footballMatchesTable.externalKey, set });
    const warning = missingWarning(
      stored.map((r) => r.key),
      matches,
    );
    const added = matches.filter(
      (m) => !stored.some((r) => r.key === m.externalKey),
    ).length;
    return { warning, total: stored.length + added };
  });
}

export async function importSeason(
  season: string,
  { download = downloadCsv, recordStatus = saveStatus } = {},
) {
  const attemptedAt = new Date();
  try {
    const { text, updatedAt } = await download(season);
    const matches = toMatches(
      parseCsv(text),
      season,
      LEAGUE,
      CSV_SOURCE,
      updatedAt,
    );
    const { warning, total } = await writeSeason(season, matches);
    await recordStatus(season, {
      status: "ok",
      attemptedAt,
      dataUpdatedAt: updatedAt,
      matchCount: total,
      errorText: null,
      warningText: warning,
      importVersion: IMPORT_VERSION,
    });
    return {
      season,
      status: "ok",
      imported: matches.length,
      updatedAt: updatedAt.toISOString(),
      error: null,
      warning,
    };
  } catch (err) {
    // Drizzle wraps database errors; keep the message short and readable.
    const raw = err instanceof Error ? err.message : String(err);
    const message = raw.startsWith("Failed query")
      ? "Error al guardar en la base de datos."
      : raw;
    logger.error({ err, season }, "CSV import failed");
    await recordStatus(season, {
      status: "error",
      attemptedAt,
      errorText: message,
    });
    return {
      season,
      status: "error",
      imported: 0,
      updatedAt: null,
      error: message,
      warning: null,
    };
  }
}

async function saveStatus(
  season: string,
  values: Partial<typeof footballDataSourcesTable.$inferInsert>,
) {
  await db
    .insert(footballDataSourcesTable)
    .values({ league: LEAGUE.name, season, source: CSV_SOURCE, ...values })
    .onConflictDoUpdate({
      target: [
        footballDataSourcesTable.league,
        footballDataSourcesTable.season,
      ],
      set: values,
    });
}

export function sourceRows() {
  return db
    .select()
    .from(footballDataSourcesTable)
    .where(eq(footballDataSourcesTable.league, LEAGUE.name))
    .orderBy(asc(footballDataSourcesTable.season));
}

let running: Promise<Awaited<ReturnType<typeof importSeason>>[]> | null = null;

function runImport(list: string[]) {
  running ??= (async () => {
    const results = [];
    for (const s of list) results.push(await importSeason(s));
    return results;
  })().finally(() => {
    running = null;
  });
  return running;
}

/** Lazy refresh: missing seasons once, the current season every 6 hours. */
export async function ensureData() {
  const known = new Map((await sourceRows()).map((r) => [r.season, r]));
  const all = seasons();
  const current = all.at(-1);
  const pending = all.filter((s) => {
    const row = known.get(s);
    if (!row?.attemptedAt) return true;
    const age = Date.now() - row.attemptedAt.getTime();
    if (row.status !== "ok") return age > RETRY_MS;
    if (row.importVersion !== IMPORT_VERSION) return true;
    return s === current && age > CURRENT_STALE_MS;
  });
  if (pending.length) await runImport(pending);
}

let lastManual = 0;
export async function refreshAll() {
  if (Date.now() - lastManual < 60_000 && !running) {
    return (await sourceRows()).map((r) => ({
      season: r.season,
      status: r.status,
      imported: r.matchCount,
      updatedAt: r.dataUpdatedAt?.toISOString() ?? null,
      error: r.errorText,
      warning: r.warningText,
    }));
  }
  lastManual = Date.now();
  if (running) await running;
  return runImport(seasons());
}

export function toRecord(m: FootballMatch) {
  const {
    externalKey: _key,
    matchDate,
    sourceUpdatedAt,
    // Market odds stay out of responses and model inputs; see oddsByMatch.
    avgCloseHome: _h,
    avgCloseDraw: _d,
    avgCloseAway: _a,
    avgCloseOver25: _o,
    avgCloseUnder25: _u,
    ...rest
  } = m;
  return {
    ...rest,
    date: matchDate,
    sourceUpdatedAt: sourceUpdatedAt?.toISOString() ?? null,
  };
}

async function storedMatches() {
  await ensureData();
  const rows = await db
    .select()
    .from(footballMatchesTable)
    .where(eq(footballMatchesTable.league, LEAGUE.name))
    .orderBy(
      asc(footballMatchesTable.matchDate),
      asc(footballMatchesTable.kickoff),
      asc(footballMatchesTable.homeTeam),
    );
  return rows;
}

export async function allMatches() {
  return (await storedMatches()).map(toRecord);
}

/** Matches with closing odds, only for the backtest benchmark rows. */
export async function matchesWithOdds() {
  return (await storedMatches()).map((m) => ({
    ...toRecord(m),
    avgCloseHome: m.avgCloseHome,
    avgCloseDraw: m.avgCloseDraw,
    avgCloseAway: m.avgCloseAway,
    avgCloseOver25: m.avgCloseOver25,
    avgCloseUnder25: m.avgCloseUnder25,
  }));
}

export function latestUpdate(matches: { sourceUpdatedAt: string | null }[]) {
  return (
    matches
      .map((m) => m.sourceUpdatedAt)
      .filter((v): v is string => !!v)
      .sort()
      .at(-1) ?? null
  );
}

// football-data.org names -> CSV names
const ALIASES: Record<string, string> = {
  "Manchester United": "Man United",
  "Manchester City": "Man City",
  "Nottingham Forest": "Nott'm Forest",
  "Wolverhampton Wanderers": "Wolves",
  "Tottenham Hotspur": "Tottenham",
  "West Ham United": "West Ham",
  "Newcastle United": "Newcastle",
  "Brighton & Hove Albion": "Brighton",
  "Leeds United": "Leeds",
  "Leicester City": "Leicester",
  "Luton Town": "Luton",
  "Ipswich Town": "Ipswich",
  "Hull City": "Hull",
  "Coventry City": "Coventry",
};

type Fixtures = {
  items: {
    date: string;
    homeTeam: string;
    awayTeam: string;
    source: string;
    league: string;
    updatedAt: string;
  }[];
  status: string;
  message: string;
  updatedAt: string | null;
};
let fixtureCache: { at: number; value: Fixtures } | null = null;

export async function fixtures(): Promise<Fixtures> {
  const key = process.env["FOOTBALL_DATA_API_KEY"];
  if (!key) {
    return {
      items: [],
      status: "missing_key",
      message:
        "Falta el secreto FOOTBALL_DATA_API_KEY: los próximos partidos no están disponibles.",
      updatedAt: null,
    };
  }
  if (fixtureCache && Date.now() - fixtureCache.at < 10 * 60_000)
    return fixtureCache.value;
  let value: Fixtures;
  try {
    const res = await fetch(
      `https://api.football-data.org/v4/competitions/${LEAGUE.apiCode}/matches`,
      {
        headers: { "X-Auth-Token": key },
        signal: AbortSignal.timeout(20_000),
      },
    );
    if (!res.ok)
      throw new Error(`football-data.org respondió HTTP ${res.status}`);
    const body = (await res.json()) as {
      matches: {
        utcDate: string;
        status: string;
        homeTeam: { name: string };
        awayTeam: { name: string };
      }[];
    };
    const updatedAt = new Date().toISOString();
    const name = (n: string) => {
      const base = n.replace(/^AFC | A?FC$/g, "");
      return ALIASES[base] ?? base;
    };
    const items = body.matches
      .filter(
        (m) =>
          ["SCHEDULED", "TIMED"].includes(m.status) &&
          Date.parse(m.utcDate) > Date.now(),
      )
      .sort((a, b) => a.utcDate.localeCompare(b.utcDate))
      .slice(0, 10)
      .map((m) => ({
        date: m.utcDate,
        homeTeam: name(m.homeTeam.name),
        awayTeam: name(m.awayTeam.name),
        source: FIXTURE_SOURCE,
        league: LEAGUE.name,
        updatedAt,
      }));
    value = {
      items,
      status: "ok",
      message: "Calendario actualizado.",
      updatedAt,
    };
  } catch (err) {
    logger.error({ err }, "Fixture download failed");
    value = {
      items: [],
      status: "error",
      message: `Error al descargar el calendario: ${err instanceof Error ? err.message : String(err)}`,
      updatedAt: null,
    };
  }
  fixtureCache = { at: Date.now(), value };
  return value;
}
