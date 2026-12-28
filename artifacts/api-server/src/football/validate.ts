export const MAX_MATCHES = 380;
export const MAX_TEAMS = 20;

export function parseCsv(text: string): Record<string, string>[] {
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
  for (const col of ["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "HTHG", "HTAG"])
    if (!header.includes(col))
      throw new Error(`La descarga no es un CSV válido: falta la columna ${col}.`);
  return (
    lines
      .slice(1)
      // football-data pads some files with empty ",,,," lines.
      .filter((l) => l.replace(/,/g, "").trim())
      .map((l) => {
        const cells = split(l);
        return Object.fromEntries(header.map((h, i) => [h, cells[i] ?? ""]));
      })
  );
}

const num = (v: string | undefined) => {
  if (v == null || v.trim() === "") return null;
  const n = Number(v);
  return Number.isFinite(n) ? n : null;
};

export type CsvMatch = ReturnType<typeof toMatches>[number];

export function toMatches(
  rows: Record<string, string>[],
  season: string,
  league: { name: string; csvCode: string },
  source: string,
  updatedAt: Date,
) {
  return rows.map((r, i) => {
    const [d, m, y] = (r.Date ?? "").split("/");
    const date = `${y?.length === 2 ? `20${y}` : y}-${m?.padStart(2, "0")}-${d?.padStart(2, "0")}`;
    if (!/^\d{4}-\d{2}-\d{2}$/.test(date) || !r.HomeTeam || !r.AwayTeam)
      throw new Error(`Fila ${i + 2}: falta la fecha o un equipo.`);
    return {
      externalKey: `${league.csvCode}|${season}|${r.HomeTeam}|${r.AwayTeam}`,
      league: league.name,
      season,
      source,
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
      // Closing market averages: external benchmark only, never a model input.
      avgCloseHome: num(r.AvgCH),
      avgCloseDraw: num(r.AvgCD),
      avgCloseAway: num(r.AvgCA),
      avgCloseOver25: num(r["AvgC>2.5"]),
      avgCloseUnder25: num(r["AvgC<2.5"]),
    };
  });
}

/** Throws with every reason when the season must not be written. */
export function validateSeason(
  matches: CsvMatch[],
  season: string,
  storedCount: number,
) {
  const errors: string[] = [];
  const first = 2000 + Number(season.slice(0, 2));
  const from = `${first}-07-01`;
  const to = `${first + 1}-06-30`;
  if (!matches.length) errors.push("el CSV no contiene partidos");
  if (matches.length < storedCount)
    errors.push(
      `trae ${matches.length} partidos, menos que los ${storedCount} guardados`,
    );
  if (matches.length > MAX_MATCHES)
    errors.push(`trae ${matches.length} partidos (máximo ${MAX_MATCHES})`);
  if (new Set(matches.map((m) => m.externalKey)).size !== matches.length)
    errors.push("hay partidos duplicados");
  const teams = new Set(matches.flatMap((m) => [m.homeTeam, m.awayTeam]));
  if (teams.size > MAX_TEAMS)
    errors.push(`aparecen ${teams.size} equipos (máximo ${MAX_TEAMS})`);
  const label = (m: CsvMatch) => `${m.homeTeam}–${m.awayTeam} (${m.matchDate})`;
  const outside = matches.find(
    (m) =>
      m.matchDate < from ||
      m.matchDate > to ||
      Number.isNaN(Date.parse(m.matchDate)),
  );
  if (outside)
    errors.push(`fecha fuera de la temporada: ${label(outside)}`);
  const goal = (v: number | null) => v != null && Number.isInteger(v) && v >= 0;
  const badGoals = matches.find(
    (m) => !goal(m.homeGoals) || !goal(m.awayGoals),
  );
  if (badGoals) errors.push(`goles ausentes o negativos: ${label(badGoals)}`);
  const badHalf = matches.find(
    (m) =>
      (m.halfHomeGoals != null &&
        (!goal(m.halfHomeGoals) || m.halfHomeGoals > (m.homeGoals ?? -1))) ||
      (m.halfAwayGoals != null &&
        (!goal(m.halfAwayGoals) || m.halfAwayGoals > (m.awayGoals ?? -1))),
  );
  if (badHalf) errors.push(`descanso mayor que el final: ${label(badHalf)}`);
  if (errors.length)
    throw new Error(`Temporada rechazada: ${errors.join("; ")}.`);
}

/** Stored matches that the new CSV no longer lists. They are kept. */
export function missingWarning(
  storedKeys: string[],
  matches: CsvMatch[],
): string | null {
  const incoming = new Set(matches.map((m) => m.externalKey));
  const missing = storedKeys.filter((k) => !incoming.has(k));
  if (!missing.length) return null;
  const names = missing
    .slice(0, 5)
    .map((k) => k.split("|").slice(2).join("–"))
    .join(", ");
  return `${missing.length} partido(s) guardado(s) ya no vienen en el CSV y se conservan: ${names}.`;
}
