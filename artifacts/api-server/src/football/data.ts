import { and, asc, eq, sql } from "drizzle-orm";
import {
  db,
  footballDataSourcesTable,
  footballMatchesTable,
  type FootballMatch,
} from "@workspace/db";
import { logger } from "../lib/logger";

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

function parseCsv(text: string): Record<string, string>[] {
  const lines = text.replace(/^\uFEFF/, "").split(/\r?\n/);
  const split = (line: string) => {
    const cells: string[] = [];
    let cell = "";
    let quoted = false;
    for (let i = 0; i < line.length; i++) {
      const c = line[i];
      if (c === '"') {
        if (quoted && line[i + 1] === '"') {
          cell += '"';
          i++;
        } else quoted = !quoted;
      } else if (c === "," && !quoted) {
        cells.push(cell);
        cell = "";
      } else cell += c;
    }
    cells.push(cell);
    return cells;
  };
  const header = split(lines[0] ?? "");
  if (!header.includes("HomeTeam") || !header.includes("FTHG"))
    throw new Error("La descarga no es un CSV de resultados válido.");
  return lines
    .slice(1)
    .filter((l) => l.trim())
    .map((l) => {
      const cells = split(l);
      return Object.fromEntries(header.map((h, i) => [h, cells[i] ?? ""]));
    });
}

const num = (v: string | undefined) => {
  if (v == null || v.trim() === "") return null;
  const n = Number(v);
  return Number.isFinite(n) ? n : null;
};

async function importSeason(season: string) {
  const attemptedAt = new Date();
  try {
    const url = `https://www.football-data.co.uk/mmz4281/${season}/${LEAGUE.csvCode}.csv`;
    const res = await fetch(url, { signal: AbortSignal.timeout(30_000) });
    if (!res.ok) throw new Error(`HTTP ${res.status} al descargar ${url}`);
    const modified = res.headers.get("last-modified");
    const updatedAt = modified ? new Date(modified) : attemptedAt;
    const rows = parseCsv(await res.text()).flatMap((r) => {
      const [d, m, y] = (r.Date ?? "").split("/");
      if (!d || !m || !y || !r.HomeTeam || !r.AwayTeam) return [];
      const date = `${y.length === 2 ? `20${y}` : y}-${m.padStart(2, "0")}-${d.padStart(2, "0")}`;
      return [
        {
          externalKey: `${LEAGUE.csvCode}|${season}|${r.HomeTeam}|${r.AwayTeam}`,
          league: LEAGUE.name,
          season,
          source: CSV_SOURCE,
          sourceUpdatedAt: updatedAt,
          matchDate: date,
          kickoff: r.Time || null,
          homeTeam: r.HomeTeam,
          awayTeam: r.AwayTeam,
          homeGoals: num(r.FTHG),
          awayGoals: num(r.FTAG),
          halfHomeGoals: num(r.HTHG),
          halfAwayGoals: num(r.HTAG),
          homeShots: num(r.HS),
          awayShots: num(r.AS),
          homeShotsOnTarget: num(r.HST),
          awayShotsOnTarget: num(r.AST),
          homeCorners: num(r.HC),
          awayCorners: num(r.AC),
          homeYellowCards: num(r.HY),
          awayYellowCards: num(r.AY),
          homeRedCards: num(r.HR),
          awayRedCards: num(r.AR),
          homeXg: num(r.HxG),
          awayXg: num(r.AxG),
        },
      ];
    });
    if (!rows.length) throw new Error("El CSV no contiene partidos.");

    // Replace the season atomically so source corrections are applied.
    await db.transaction(async (tx) => {
      await tx.execute(
        sql`select pg_advisory_xact_lock(hashtext(${`${LEAGUE.csvCode}-${season}`}))`,
      );
      await tx
        .delete(footballMatchesTable)
        .where(
          and(
            eq(footballMatchesTable.league, LEAGUE.name),
            eq(footballMatchesTable.season, season),
          ),
        );
      await tx.insert(footballMatchesTable).values(rows);
    });
    await saveStatus(season, {
      status: "ok",
      attemptedAt,
      dataUpdatedAt: updatedAt,
      matchCount: rows.length,
      errorText: null,
    });
    return {
      season,
      status: "ok",
      imported: rows.length,
      updatedAt: updatedAt.toISOString(),
      error: null,
    };
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err);
    logger.error({ err, season }, "CSV import failed");
    await saveStatus(season, {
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
    }));
  }
  lastManual = Date.now();
  if (running) await running;
  return runImport(seasons());
}

export function toRecord(m: FootballMatch) {
  const { externalKey: _key, matchDate, sourceUpdatedAt, ...rest } = m;
  return {
    ...rest,
    date: matchDate,
    sourceUpdatedAt: sourceUpdatedAt?.toISOString() ?? null,
  };
}

export async function allMatches() {
  await ensureData();
  const rows = await db
    .select()
    .from(footballMatchesTable)
    .where(eq(footballMatchesTable.league, LEAGUE.name))
    .orderBy(
      asc(footballMatchesTable.matchDate),
      asc(footballMatchesTable.kickoff),
    );
  return rows.map(toRecord);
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
