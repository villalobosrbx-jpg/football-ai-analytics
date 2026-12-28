import { useMemo, useState } from 'react';
import { QueryClient, QueryClientProvider, useQueryClient } from '@tanstack/react-query';
import type { UseQueryResult } from '@tanstack/react-query';
import { ErrorBoundary } from '@/components/error-boundary';
import { Toaster } from '@/components/ui/toaster';
import { TooltipProvider } from '@/components/ui/tooltip';
import NotFound from '@/pages/not-found';
import {
  getGetFootballBootstrapQueryKey,
  getGetFootballBacktestQueryKey,
  getGetFootballTeamStatisticsQueryKey,
  getListFootballMatchesQueryKey,
  getListFootballTeamsQueryKey,
  getListSavedPredictionsQueryKey,
  useAnalyzeFootballMatch,
  useGetFootballBacktest,
  useGetFootballBootstrap,
  useGetFootballTeamStatistics,
  useListFootballMatches,
  useListFootballTeams,
  useListSavedPredictions,
  useRefreshFootballData,
  useSaveFootballPrediction,
} from '@workspace/api-client-react';
import type { FixtureRecord, MatchRecord, PredictionReport, SavedPrediction, TeamRecord, TeamStatisticsResponse } from '@workspace/api-client-react';
import {
  Activity, AlertCircle, ArrowDownRight, ArrowRight, BarChart3, CalendarDays, Check,
  ChevronRight, CircleHelp, Database, FileBarChart2, Gauge, History,
  Home, RefreshCw, Search, ShieldCheck, Target, TrendingUp, Trophy,
} from 'lucide-react';
import { Bar, BarChart, CartesianGrid, Legend, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { Link, Route, Switch, useLocation, Router as WouterRouter } from 'wouter';

const queryClient = new QueryClient({ defaultOptions: { queries: { staleTime: 30_000, retry: 1 } } });
const navItems = [
  { href: '/', label: 'Resumen', icon: Home },
  { href: '/partidos', label: 'Partidos', icon: CalendarDays },
  { href: '/ai-analyzer', label: 'Analizador AI', icon: Activity },
  { href: '/corner-analyzer', label: 'Córners', icon: Target },
  { href: '/team-statistics', label: 'Estadísticas', icon: BarChart3 },
  { href: '/historial', label: 'Historial', icon: History },
];

function prettyDate(date?: string | null, withYear = false) {
  if (!date) return 'Fecha no disponible';
  // Calendar-only dates are read at midday so the time zone cannot shift the day.
  const parsed = new Date(date.length === 10 ? `${date}T12:00:00` : date);
  if (Number.isNaN(parsed.getTime())) return date;
  return new Intl.DateTimeFormat('es-ES', { day: '2-digit', month: 'short', ...(withYear ? { year: 'numeric' } : {}) }).format(parsed);
}
function niceError(error: unknown) {
  if (error instanceof Error && error.message) return error.message;
  return 'No se pudo completar la solicitud. Comprueba la conexión con la API e inténtalo de nuevo.';
}
function LoadError({ error, retry, label = 'Error de API' }: { error: unknown; retry?: () => void; label?: string }) {
  return <div className="alert" role="alert" data-testid="status-api-error"><AlertCircle size={16} /> <div><strong>{label}.</strong> {niceError(error)}{retry && <button className="btn btn-quiet" onClick={retry} data-testid="button-retry" style={{ marginLeft: 7, padding: '3px 6px' }}>Reintentar</button>}</div></div>;
}
function LoadingRows({ count = 3 }: { count?: number }) {
  return <div aria-label="Cargando datos" data-testid="status-loading">{Array.from({ length: count }, (_, i) => <div className="skeleton skeleton-line" key={i} />)}</div>;
}
function Empty({ title, detail, icon: Icon = Database }: { title: string; detail: string; icon?: typeof Database }) {
  return <div className="empty-state" data-testid="state-empty"><div className="empty-icon"><Icon size={17} /></div><strong>{title}</strong><div>{detail}</div></div>;
}
function PageHeader({ eyebrow, title, description, action }: { eyebrow: string; title: string; description?: string; action?: React.ReactNode }) {
  return <div className="page-head"><div><div className="eyebrow">{eyebrow}</div><h1 className="page-title">{title}</h1>{description && <p className="page-sub">{description}</p>}</div>{action}</div>;
}
function MatchTeams({ home, away }: { home: string; away: string }) {
  return <div className="teams-line" data-testid="text-match-teams">{home}<span>·</span>{away}</div>;
}
function SourceStatus({ sources }: { sources: { league: string; source: string; status: string; updatedAt: string | null; matches: number; message: string }[] }) {
  if (!sources.length) return <Empty title="Fuentes sin estado" detail="La API no ha devuelto información de fuentes." />;
  return <div className="source-grid" data-testid="list-source-status">{sources.map((s, i) => {
    const ok = s.status === 'ok';
    return <div className="source-row" key={`${s.league}-${s.source}-${i}`} data-testid={`source-row-${i}`}>
      <span className={`source-status ${ok ? '' : /error|fail/i.test(s.status) ? 'bad' : 'wait'}`} />
      <div><div className="source-name">{s.source} <span className="subtle" style={{ fontWeight: 400 }}>· {s.league}</span></div><div className="source-detail">{s.message || s.status} · {s.matches} partidos</div></div>
      <div className="source-updated">{s.updatedAt ? prettyDate(s.updatedAt, true) : 'Sin actualización'}</div>
    </div>;
  })}</div>;
}
function MatchResult({ match }: { match: MatchRecord }) {
  return <div className="result-row" data-testid={`row-recent-${match.id}`}>
    <div className="date-block"><strong>{prettyDate(match.date)}</strong>{match.league}</div>
    <div><MatchTeams home={match.homeTeam} away={match.awayTeam} /><div className="match-meta">{match.source} · {match.season} · act. {prettyDate(match.sourceUpdatedAt, true)}</div></div>
    <div className="score" data-testid={`score-${match.id}`}>{match.homeGoals ?? '–'} : {match.awayGoals ?? '–'}</div>
  </div>;
}
function Fixture({ fixture, index }: { fixture: FixtureRecord; index: number }) {
  return <div className="fixture-row" data-testid={`row-fixture-${index}`}>
    <div className="date-block"><strong>{prettyDate(fixture.date)}</strong>{fixture.league}</div>
    <div><MatchTeams home={fixture.homeTeam} away={fixture.awayTeam} /><div className="match-meta">{fixture.source}</div></div>
    <span className="fixture-badge">Programado{fixture.updatedAt ? ` · act. ${prettyDate(fixture.updatedAt)}` : ''}</span>
  </div>;
}
function Shell({ children }: { children: React.ReactNode }) {
  const [location] = useLocation();
  const pageName = navItems.find(item => item.href === location)?.label ?? 'Análisis';
  return <div className="app-shell">
    <aside className="sidebar">
      <Link href="/" className="brand" data-testid="link-brand"><span className="brand-mark"><Activity size={20} /></span><span><span className="brand-name">Football AI<br />Analytics</span><span className="brand-sub">PREMIER LEAGUE / DATA</span></span></Link>
      <div className="nav-label">Espacio de trabajo</div>
      <nav aria-label="Navegación principal">{navItems.map(({ href, label, icon: Icon }) => <Link href={href} key={href} className={`nav-link ${location === href ? 'active' : ''}`} data-testid={`link-nav-${href === '/' ? 'dashboard' : href.slice(1)}`}><Icon size={16} strokeWidth={1.8} /><span>{label}</span>{location === href && <ChevronRight size={14} style={{ marginLeft: 'auto' }} />}</Link>)}</nav>
      <div className="sidebar-bottom"><div style={{ display: 'flex', gap: 7, alignItems: 'center', color: '#b2c5b7' }}><ShieldCheck size={14} /> Análisis auditable</div><div>Solo estadísticas y evidencia histórica.<br />Sin recomendaciones de apuestas.</div></div>
    </aside>
    <main className="main-area">
      <header className="topbar"><div className="top-context"><span className="top-dot" /> <span>Premier League</span><span>/</span><strong style={{ color: 'hsl(var(--foreground))' }}>{pageName}</strong></div><div className="top-tag">DATOS · TRAZABLES</div></header>
      {children}
    </main>
    <nav className="mobile-nav" aria-label="Navegación móvil">{navItems.map(({ href, label, icon: Icon }) => <Link href={href} key={href} className={location === href ? 'active' : ''} data-testid={`mobile-nav-${href === '/' ? 'dashboard' : href.slice(1)}`}><Icon /><span>{label}</span></Link>)}</nav>
  </div>;
}

function ImportOutcome({ results }: { results: { season: string; status: string; error: string | null; warning: string | null }[] }) {
  const failed = results.filter(r => r.status !== 'ok');
  const warned = results.filter(r => r.warning);
  return <div style={{ marginBottom: 16, display: 'grid', gap: 8 }}>
    {failed.length ? <div className="alert" role="alert" data-testid="status-import-failed"><AlertCircle size={16} /><div><strong>La importación no se completó.</strong>{failed.map(r => <div key={r.season}>Temporada {r.season}: {r.error ?? 'sin detalle'}</div>)}<div>Los datos guardados no se borraron.</div></div></div>
      : <div className="info-box" data-testid="status-import-success"><Check size={14} style={{ verticalAlign: 'middle', marginRight: 6 }} /> Importación completada en todas las temporadas.</div>}
    {warned.map(r => <div className="info-box" key={r.season} data-testid={`status-import-warning-${r.season}`}>Aviso {r.season}: {r.warning}</div>)}
  </div>;
}

function Dashboard() {
  const queryClient = useQueryClient();
  const bootstrap = useGetFootballBootstrap();
  const refresh = useRefreshFootballData();
  const data = bootstrap.data;
  const importData = () => refresh.mutate(undefined, { onSuccess: async () => {
    await Promise.all([
      queryClient.invalidateQueries({ queryKey: getGetFootballBootstrapQueryKey() }),
      queryClient.invalidateQueries({ queryKey: getListFootballMatchesQueryKey() }),
      queryClient.invalidateQueries({ queryKey: getListFootballTeamsQueryKey() }),
    ]);
  } });
  return <div className="page">
    <PageHeader eyebrow="Panel de temporada · Premier League" title="Centro de análisis" description="Resultados documentados, estado de fuentes y próximos encuentros disponibles." action={<button onClick={importData} disabled={refresh.isPending} className="btn btn-primary" data-testid="button-refresh-import"><RefreshCw size={14} className={refresh.isPending ? 'animate-spin' : ''} />{refresh.isPending ? 'Actualizando…' : 'Actualizar / importar'}</button>} />
    {refresh.isError && <div style={{ marginBottom: 16 }}><LoadError error={refresh.error} label="Error al importar datos" /></div>}
    {refresh.data && <ImportOutcome results={refresh.data.results} />}
    {data?.sources.some(s => s.status === 'error') && !refresh.data && <div className="alert" role="alert" style={{ marginBottom: 16 }} data-testid="status-season-failed"><AlertCircle size={16} /><div><strong>Falló la importación:</strong> {data.sources.filter(s => s.status === 'error').map(s => s.source).join(', ')}. Se muestran los datos guardados.</div></div>}
    {bootstrap.isError && <div style={{ marginBottom: 16 }}><LoadError error={bootstrap.error} retry={() => bootstrap.refetch()} label="Error al descargar los datos del panel" /></div>}
    <div className="dashboard-grid">
      <div className="stack">
        <section className="card card-pad">
          <div className="section-head"><div><h2 className="section-title">Próximos partidos</h2><div className="section-note">Calendario devuelto por la fuente configurada</div></div><CalendarDays size={17} className="subtle" /></div>
          {bootstrap.isLoading ? <LoadingRows /> : data?.upcoming?.length ? <div className="fixture-list" data-testid="list-upcoming">{data.upcoming.map((f, i) => <Fixture fixture={f} index={i} key={`${f.date}-${f.homeTeam}-${f.awayTeam}`} />)}</div> :
            data ? <Empty title="Calendario no disponible" detail={data.sources.find(s => s.source === 'football-data.org')?.message ?? 'No hay próximos partidos en la respuesta.'} icon={CalendarDays} /> : null}
        </section>
        <section className="card card-pad">
          <div className="section-head"><div><h2 className="section-title">Últimos resultados</h2><div className="section-note">Marcadores importados · sin estimaciones</div></div><Link href="/partidos" className="btn btn-quiet" data-testid="link-all-matches">Ver partidos <ArrowRight size={13} /></Link></div>
          {bootstrap.isLoading ? <LoadingRows count={4} /> : data?.recent?.length ? <div className="result-list" data-testid="list-recent-results">{data.recent.map(match => <MatchResult key={match.id} match={match} />)}</div> : data ? <Empty title="Sin resultados disponibles" detail="La API no devolvió resultados recientes para mostrar." icon={Trophy} /> : null}
        </section>
      </div>
      <div className="stack">
        <section className="card card-pad">
          <div className="section-head"><div><h2 className="section-title">Integridad de fuentes</h2><div className="section-note">Proveniencia y fecha de actualización</div></div><Database size={17} className="subtle" /></div>
          {bootstrap.isLoading ? <LoadingRows count={3} /> : data && <SourceStatus sources={data.sources ?? []} />}
        </section>
        <section className="card card-pad">
          <div className="section-head"><div><h2 className="section-title">Alcance de los datos</h2><div className="section-note">Métricas admitidas por los CSV históricos</div></div><CircleHelp size={16} className="subtle" /></div>
          {bootstrap.isLoading ? <LoadingRows count={2} /> : data && <>
            <div className="info-box" data-testid="text-data-coverage">Disponibles cuando la fuente las incluye: goles, descanso, tiros, tiros a puerta, córners y tarjetas.</div>
            <p className="section-note" style={{ lineHeight: 1.65, marginTop: 12 }}>No disponibles en estas fuentes: posesión, lesiones y córners por tiempo. El xG solo aparece en las temporadas cuyo CSV lo incluye y no se usa en los modelos. La ausencia de un dato no se interpreta como cero.</p>
            {data.unavailableMetrics?.length > 0 && <div className="section-note" data-testid="list-unavailable-metrics" style={{ marginTop: 8 }}>No disponibles: {data.unavailableMetrics.join(', ')}</div>}
          </>}
        </section>
        <section className="card card-pad">
          <div className="section-head"><div><h2 className="section-title">Base cargada</h2><div className="section-note">Tamaño reportado por el servidor</div></div><FileBarChart2 size={17} className="subtle" /></div>
          {bootstrap.isLoading ? <LoadingRows count={2} /> : data && <div className="stat-pair" data-testid="dashboard-dataset-counts"><div className="stat-cell"><span>Partidos</span><strong>{data.totalMatches}</strong></div><div className="stat-cell"><span>Equipos</span><strong>{data.teams?.length ?? '—'}</strong></div></div>}
        </section>
      </div>
    </div>
  </div>;
}

function MatchesPage() {
  const [team, setTeam] = useState('');
  const [dateFrom, setDateFrom] = useState('');
  const [dateTo, setDateTo] = useState('');
  const params = useMemo(() => ({ ...(team ? { team } : {}), ...(dateFrom >= '2000' ? { dateFrom } : {}), ...(dateTo >= '2000' ? { dateTo } : {}), limit: 200 }), [team, dateFrom, dateTo]);
  const matches = useListFootballMatches(params);
  const teams = useListFootballTeams();
  return <div className="page">
    <PageHeader eyebrow="Archivo de encuentros" title="Partidos" description="Filtra resultados importados por equipo y fecha. Los datos reflejan únicamente la respuesta del servidor." />
    {teams.isError && <div style={{ marginBottom: 12 }}><LoadError error={teams.error} label="No se pudieron cargar los equipos para el filtro" retry={() => teams.refetch()} /></div>}
    <div className="filters" data-testid="filters-matches">
      <div className="field"><label htmlFor="match-team">Equipo</label><select id="match-team" className="control" value={team} onChange={e => setTeam(e.target.value)} data-testid="select-match-team"><option value="">Todos los equipos</option>{teams.data?.items?.map(t => <option value={t.name} key={t.name}>{t.name}</option>)}</select></div>
      <div className="field"><label htmlFor="match-date-from">Desde</label><input id="match-date-from" type="date" className="control" value={dateFrom} onChange={e => setDateFrom(e.target.value)} data-testid="input-date-from" /></div>
      <div className="field"><label htmlFor="match-date-to">Hasta</label><input id="match-date-to" type="date" className="control" value={dateTo} onChange={e => setDateTo(e.target.value)} data-testid="input-date-to" /></div>
      <button className="btn" onClick={() => { setTeam(''); setDateFrom(''); setDateTo(''); }} data-testid="button-clear-filters">Limpiar filtros</button>
    </div>
    {matches.isError && <LoadError error={matches.error} retry={() => matches.refetch()} label="Error al descargar partidos" />}
    {matches.isLoading ? <section className="card card-pad"><LoadingRows count={6} /></section> : matches.data && <section className="card table-wrap" data-testid="table-matches">
      {matches.data.items.length ? <table className="data-table"><thead><tr><th>Fecha</th><th>Encuentro</th><th>Marcador</th><th>Descanso</th><th>Córners</th><th>Tiros (a puerta)</th><th>Tarjetas A/R</th><th>xG</th><th>Fuente / liga</th></tr></thead><tbody>{matches.data.items.map(m => <tr key={m.id} data-testid={`row-match-${m.id}`}><td className="mono">{prettyDate(m.date, true)}</td><td><MatchTeams home={m.homeTeam} away={m.awayTeam} /></td><td className="mono">{m.homeGoals ?? '—'} : {m.awayGoals ?? '—'}</td><td className="mono">{m.halfHomeGoals == null || m.halfAwayGoals == null ? 'No disponible' : `${m.halfHomeGoals} : ${m.halfAwayGoals}`}</td><td className="mono">{m.homeCorners == null || m.awayCorners == null ? 'No disponible' : `${m.homeCorners} : ${m.awayCorners}`}</td><td className="mono">{m.homeShots == null ? 'No disponible' : `${m.homeShots} (${m.homeShotsOnTarget ?? '—'}) : ${m.awayShots} (${m.awayShotsOnTarget ?? '—'})`}</td><td className="mono">{m.homeYellowCards == null ? 'No disponible' : `${m.homeYellowCards}/${m.homeRedCards ?? '—'} : ${m.awayYellowCards}/${m.awayRedCards ?? '—'}`}</td><td className="mono">{m.homeXg == null || m.awayXg == null ? 'No disponible' : `${m.homeXg.toFixed(2)} : ${m.awayXg.toFixed(2)}`}</td><td><span>{m.source}</span><div className="section-note">{m.league} · act. {prettyDate(m.sourceUpdatedAt, true)}</div></td></tr>)}</tbody></table> :
        <div className="card-pad"><Empty title="No hay partidos para estos filtros" detail="Prueba otro equipo o un intervalo de fechas distinto." icon={Search} /></div>}
      <div className="section-note" style={{ padding: '12px 14px', borderTop: '1px solid hsl(var(--border))' }} data-testid="text-match-total">{matches.data.total} partidos en la respuesta de la API</div>
    </section>}
  </div>;
}

function TeamOptions({ teams, value, onChange, testId, label }: { teams?: TeamRecord[]; value: string; onChange: (v: string) => void; testId: string; label: string }) {
  return <div className="field"><label>{label}</label><select className="control" value={value} onChange={e => onChange(e.target.value)} data-testid={testId}><option value="">Selecciona un equipo</option><optgroup label="Temporada actual">{teams?.filter(t => t.current).map(t => <option key={t.name} value={t.name}>{t.name}</option>)}</optgroup><optgroup label="Temporadas anteriores">{teams?.filter(t => !t.current).map(t => <option key={t.name} value={t.name}>{t.name}</option>)}</optgroup></select></div>;
}
/** Nunca muestra 0 % ni 100 %. */
function pct(p: number, digits = 1) {
  if (p < 0.001) return '<0,1 %';
  if (p > 0.999) return '>99,9 %';
  const value = p * 100;
  const safe = digits === 0 && (value < 1 || value > 99) ? 1 : digits;
  return `${value.toFixed(safe).replace('.', ',')} %`;
}
function Verdict({ text }: { text?: string | null }) {
  const good = text?.startsWith('supera');
  return <span className={`verdict ${good ? 'good' : ''}`}>{text ?? 'validación no disponible'}</span>;
}
function MarketCard({ market, index }: { market: PredictionReport['markets'][number]; index: number }) {
  return <article className="market-card" data-testid={`card-market-${index}`}>
    <div className="market-head"><span>{market.selection}</span><span className="confidence">muestra reciente: {market.recentSample}</span></div>
    <div className="probability">{pct(market.probability)}</div><div className="meter"><span style={{ width: `${Math.min(99.9, market.probability * 100)}%` }} /></div>
    <div className="market-detail" data-testid={`text-range-${index}`}>{market.rangeLow == null || market.rangeHigh == null ? 'Sin rango para este cálculo' : `Rango ${pct(market.rangeLow)} a ${pct(market.rangeHigh)}`}</div>
    <div className="market-detail"><Verdict text={market.validation} /></div>
    <div className="market-detail"><strong>{market.matchesUsed}</strong> partidos{market.effectiveMatches == null ? '' : ` · ${market.effectiveMatches.toFixed(1).replace('.', ',')} efectivos ponderados`}{market.occurred == null ? '' : market.occurred ? ' · Ocurrió' : ' · No ocurrió'}</div>
    <details className="market-detail"><summary data-testid={`toggle-market-${index}`}>Respaldo, factores y límites</summary>
      <p><strong>Respaldo</strong><br />{market.evidence.join(' ')}</p>
      <p><strong>Factores que pueden alterarla</strong><br />{market.factors.join(' ')}</p>
      <p><strong>Limitaciones</strong><br />{market.limitations.join(' ')}</p>
    </details>
  </article>;
}
function MarketGroups({ markets }: { markets: PredictionReport['markets'] }) {
  const groups = [...new Set(markets.map(m => m.market))];
  return <div className="stack">{groups.map((group, g) => <details key={group} open={g === 0} className="market-group"><summary data-testid={`toggle-group-${g}`}>{group}</summary>
    <div className="market-grid">{markets.filter(m => m.market === group).map((m, i) => <MarketCard market={m} index={g * 100 + i} key={m.selection} />)}</div>
  </details>)}</div>;
}
function PredictionReportView({ report, onSave, saving, saved }: { report: PredictionReport; onSave: () => void; saving: boolean; saved: boolean }) {
  const [selectedCorner, setSelectedCorner] = useState<number | null>(null);
  const selectedDistribution = report.cornerDistribution.find(item => item.totalCorners === selectedCorner);
  return <div className="stack" data-testid="panel-analysis-report">
    <section className="report-hero">
      <div className="eyebrow" style={{ color: '#a6d5b6' }}>Informe estadístico · {report.dataSource}</div>
      <div className="report-match">{report.homeTeam} <span style={{ color: '#9cb2a2', fontWeight: 400 }}>vs</span> {report.awayTeam}</div>
      <div className="report-stats"><div className="report-stat"><small>Goles esperados · local</small><strong>{Number.isFinite(report.expectedHomeGoals) ? report.expectedHomeGoals.toFixed(2) : '—'}</strong></div><div className="report-stat"><small>Goles esperados · visitante</small><strong>{Number.isFinite(report.expectedAwayGoals) ? report.expectedAwayGoals.toFixed(2) : '—'}</strong></div></div>
      <div className="report-meta">{report.league} · {report.matchesUsed} partidos{report.effectiveMatches == null ? '' : ` (${report.effectiveMatches.toFixed(1)} efectivos ponderados)`} · Datos actualizados {prettyDate(report.dataUpdatedAt, true)} · Generado {prettyDate(report.generatedAt, true)}</div>
    </section>
    <section className="card card-pad"><div className="section-head"><div><h2 className="section-title">Lecturas del modelo</h2><div className="section-note">Estimaciones con incertidumbre; no son certezas ni recomendaciones</div></div><Gauge size={17} className="subtle" /></div>
      {report.markets.length ? <MarketGroups markets={report.markets} /> : <Empty title="Sin mercados en el informe" detail="El servidor no devolvió métricas de mercado." />}
      <div className="disclaimer">Las probabilidades son estimaciones, no certezas. El rango muestra cuánto cambian al remuestrear los partidos de entrenamiento y no es una garantía. «Supera la media histórica» se refiere al conjunto de partidos evaluados, no a este encuentro.</div>
    </section>
    <section className="card card-pad" data-testid="panel-count-projections"><h2 className="section-title">Valores esperados por modelos de conteo</h2>
      <div className="stat-pair" style={{ marginTop: 12 }}>
        <div className="stat-cell"><span>Córners local / visitante</span><strong>{report.countProjections.expectedHomeCorners?.toFixed(1) ?? '—'} / {report.countProjections.expectedAwayCorners?.toFixed(1) ?? '—'}</strong></div>
        <div className="stat-cell"><span>Tarjetas totales</span><strong>{report.countProjections.expectedCards?.toFixed(1) ?? 'No disponible'}</strong></div>
        <div className="stat-cell"><span>Tiros totales</span><strong>{report.countProjections.expectedShots?.toFixed(1) ?? 'No disponible'}</strong></div>
        <div className="stat-cell"><span>Goles al descanso</span><strong>{report.countProjections.expectedHalfTimeHomeGoals?.toFixed(2) ?? '—'} / {report.countProjections.expectedHalfTimeAwayGoals?.toFixed(2) ?? '—'}</strong></div>
      </div></section>
    {report.unavailableMetrics?.length > 0 && <div className="info-box" data-testid="report-unavailable">Métricas no disponibles: {report.unavailableMetrics.join(', ')}. No se han inferido valores ausentes.</div>}
    {report.cornerDistribution?.length > 0 && <section className="card card-pad"><div className="section-head"><div><h2 className="section-title">Distribución de córners</h2><div className="section-note">Selecciona una barra para inspeccionar el valor del modelo</div></div><Target size={17} className="subtle" /></div><div className="mini-bars" data-testid="chart-corner-distribution">{report.cornerDistribution.map((item, i) => <button className={`bar-row chart-row ${selectedCorner === item.totalCorners ? 'selected' : ''}`} key={`${item.totalCorners}-${i}`} onClick={() => setSelectedCorner(item.totalCorners)} aria-pressed={selectedCorner === item.totalCorners} title={`${item.totalCorners} córners: ${pct(item.probability)}`} data-testid={`corner-distribution-${item.totalCorners}`}><span>{item.totalCorners} córners</span><span className="bar-track"><span className="bar-fill" style={{ width: `${Math.max(0, Math.min(100, item.probability * 100))}%` }} /></span><span style={{ textAlign: 'right' }}>{pct(item.probability)}</span></button>)}</div>{selectedDistribution && <div className="chart-inspector" role="status" data-testid="text-selected-corner-probability">{selectedDistribution.totalCorners} córners <strong>{pct(selectedDistribution.probability)}</strong> · estimación del modelo{selectedDistribution.rangeLow == null || selectedDistribution.rangeHigh == null ? '' : ` (rango ${pct(selectedDistribution.rangeLow)} a ${pct(selectedDistribution.rangeHigh)}, no es garantía)`}</div>}</section>}
    {report.modelNotes?.length > 0 && <section className="card card-pad"><h2 className="section-title">Notas y limitaciones del modelo</h2><ul style={{ paddingLeft: 18, fontSize: 12, lineHeight: 1.8, color: 'hsl(var(--muted-foreground))' }}>{report.modelNotes.map((n, i) => <li key={i}>{n}</li>)}</ul></section>}
    <div className="button-row"><button className="btn btn-primary" onClick={onSave} disabled={saving || saved} data-testid="button-save-prediction">{saving ? 'Guardando…' : saved ? <><Check size={14} /> Guardado en historial</> : 'Guardar este análisis'}</button></div>
  </div>;
}
function AnalyzerPage() {
  const teams = useListFootballTeams();
  const analyze = useAnalyzeFootballMatch();
  const save = useSaveFootballPrediction();
  const queryClient = useQueryClient();
  const [home, setHome] = useState('');
  const [away, setAway] = useState('');
  const [report, setReport] = useState<PredictionReport | null>(null);
  const [saved, setSaved] = useState(false);
  function runAnalysis() {
    setSaved(false);
    analyze.mutate({ data: { homeTeam: home, awayTeam: away } }, { onSuccess: result => setReport(result) });
  }
  function saveReport() {
    if (!report) return;
    save.mutate({ data: { homeTeam: report.homeTeam, awayTeam: report.awayTeam } }, { onSuccess: async () => {
      setSaved(true);
      await queryClient.invalidateQueries({ queryKey: getListSavedPredictionsQueryKey() });
    } });
  }
  return <div className="page">
    <PageHeader eyebrow="Modelo transparente" title="Analizador de partidos" description="Solicita un informe a la API. El modelo se ejecuta en el servidor y expone muestra, evidencia, factores y limitaciones." />
    {teams.isError && <div style={{ marginBottom: 16 }}><LoadError error={teams.error} retry={() => teams.refetch()} label="Error al descargar opciones de equipo" /></div>}
    <div className="analysis-layout">
      <section className="card selector-card"><div className="section-head"><div><h2 className="section-title">Configurar análisis</h2><div className="section-note">Elige los dos equipos</div></div><Activity size={17} className="subtle" /></div>
        <div className="select-stack">
          <TeamOptions teams={teams.data?.items} value={home} onChange={setHome} testId="select-home-team" label="Equipo local" />
          <div className="versus">CONTRA</div>
          <TeamOptions teams={teams.data?.items} value={away} onChange={setAway} testId="select-away-team" label="Equipo visitante" />
          <button className="btn btn-primary" onClick={runAnalysis} disabled={!home || !away || home === away || analyze.isPending} data-testid="button-run-analysis"><Activity size={14} />{analyze.isPending ? 'Analizando…' : 'Generar informe'}</button>
          {home && away && home === away && <div className="section-note" role="status">Selecciona dos equipos distintos.</div>}
          {analyze.isError && <LoadError error={analyze.error} label="Error al generar el análisis" />}
          {teams.isLoading && <LoadingRows count={2} />}
          {teams.data?.items?.length === 0 && <Empty title="No hay equipos importados" detail="Importa datos históricos desde el panel para habilitar el análisis." />}
        </div>
        <div className="disclaimer">El informe no representa una certeza ni ofrece sugerencias de apuestas. Los resultados dependen de la cobertura real de los datos.</div>
      </section>
      <div>{report ? <PredictionReportView report={report} onSave={saveReport} saving={save.isPending} saved={saved} /> : analyze.isPending ? <section className="card card-pad"><LoadingRows count={7} /></section> : <section className="card card-pad"><Empty title="Informe aún no generado" detail="Selecciona local y visitante para consultar el modelo. El informe aparecerá aquí cuando la API responda." icon={FileBarChart2} /></section>}
        {save.isError && <div style={{ marginTop: 12 }}><LoadError error={save.error} label="Error al guardar el análisis" /></div>}
      </div>
    </div>
  </div>;
}

function CornerAnalyzerPage() {
  const teams = useListFootballTeams();
  const [team, setTeam] = useState('');
  const [windowSize, setWindowSize] = useState(10);
  const [venue, setVenue] = useState<'all' | 'home' | 'away'>('all');
  const params = useMemo(() => ({ team, window: windowSize as 5 | 10 | 15, venue }), [team, windowSize, venue]);
  const stats = useGetFootballTeamStatistics(params, { query: { enabled: !!team, queryKey: getGetFootballTeamStatisticsQueryKey(params) } });
  const lines = [6.5, 7.5, 8.5, 9.5, 10.5, 11.5];
  const threshold = (line: number) => stats.data?.cornerThresholds?.find(v => v.line === line);
  return <div className="page">
    <PageHeader eyebrow="Tendencias de saques de esquina" title="Analizador de córners" description="Medias y distribución devueltas por el modelo estadístico. Cada línea muestra el tamaño de su muestra." />
    {teams.isError && <div style={{ marginBottom: 14 }}><LoadError error={teams.error} label="Error al cargar equipos" retry={() => teams.refetch()} /></div>}
    <section className="card card-pad" style={{ marginBottom: 18 }}>
      <div className="filters" style={{ margin: 0, padding: 0, background: 'transparent', border: 0 }}>
        <TeamOptions teams={teams.data?.items} value={team} onChange={setTeam} testId="select-corner-team" label="Equipo" />
        <div className="field"><label>Ventana</label><div className="segment">{[5, 10, 15].map(n => <button key={n} className={windowSize === n ? 'selected' : ''} onClick={() => setWindowSize(n)} data-testid={`button-corner-window-${n}`}>{n} partidos</button>)}</div></div>
        <div className="field"><label>Localía</label><div className="segment">{[['all', 'Todos'], ['home', 'Local'], ['away', 'Visitante']].map(([k, label]) => <button key={k} className={venue === k ? 'selected' : ''} onClick={() => setVenue(k as typeof venue)} data-testid={`button-corner-venue-${k}`}>{label}</button>)}</div></div>
      </div>
    </section>
    {stats.isError && <div style={{ marginBottom: 16 }}><LoadError error={stats.error} label="Error al descargar estadísticas de córners" retry={() => stats.refetch()} /></div>}
    {!team ? <Empty title="Elige un equipo" detail="Selecciona un equipo para consultar medias, tendencia y distribución." icon={Target} /> : stats.isLoading ? <section className="card card-pad"><LoadingRows count={6} /></section> : stats.data && <>
      <div className="section-note" style={{ marginBottom: 12 }} data-testid="text-corner-sample">{stats.data.team} · {stats.data.matchesUsed} partidos usados · ventana {stats.data.window} · {stats.data.venue}</div>
      <div className="two-col" style={{ marginBottom: 18 }}>
        <section className="card card-pad"><div className="section-head"><div><h2 className="section-title">Medias por partido</h2><div className="section-note">Córners a favor y en contra</div></div><TrendingUp size={17} className="subtle" /></div>
          <div className="stat-pair"><div className="stat-cell"><span>A favor</span><strong data-testid="value-corners-for">{stats.data.cornersForAverage == null ? 'No disponible' : stats.data.cornersForAverage.toFixed(2)}</strong></div><div className="stat-cell"><span>En contra</span><strong data-testid="value-corners-against">{stats.data.cornersAgainstAverage == null ? 'No disponible' : stats.data.cornersAgainstAverage.toFixed(2)}</strong></div></div></section>
        <section className="card card-pad"><div className="section-head"><div><h2 className="section-title">Tendencia observada</h2><div className="section-note">Descripción proporcionada por el servidor</div></div><Activity size={17} className="subtle" /></div><div style={{ font: '700 20px var(--app-font-serif)' }} data-testid="text-corner-trend">{stats.data.totalCornerTrend || 'No disponible'}</div><div className="section-note" style={{ marginTop: 9 }}>No equivale a una garantía para próximos partidos.</div></section>
      </div>
      <CornerCharts data={stats.data} />
      <section className="card card-pad" style={{ marginBottom: 18 }}><div className="section-head"><div><h2 className="section-title">Probabilidad por línea</h2><div className="section-note">Distribución estimada over / under</div></div><ArrowDownRight size={17} className="subtle" /></div>
        <div className="table-wrap"><table className="data-table" data-testid="table-corner-lines"><thead><tr><th>Línea</th><th>Más de</th><th>Rango (más de)</th><th>Menos de</th><th>Observado</th><th>Validación</th></tr></thead><tbody>{lines.map(line => { const item = threshold(line); return <tr key={line} data-testid={`row-corner-line-${line}`}><td className="mono">{line.toFixed(1)}</td><td className="mono">{item ? pct(item.overProbability) : 'No disponible'}</td><td className="mono">{item?.rangeLow == null || item.rangeHigh == null ? '—' : `${pct(item.rangeLow, 0)} a ${pct(item.rangeHigh, 0)}`}</td><td className="mono">{item ? pct(item.underProbability) : 'No disponible'}</td><td className="mono">{item?.observedCount == null ? '—' : `${item.observedCount} de ${item.sampleSize}`}</td><td><Verdict text={item?.validation} /></td></tr>; })}</tbody></table></div>
        <div className="section-note" style={{ marginTop: 10, lineHeight: 1.7 }} data-testid="text-corner-transparency">Muestra reciente: {stats.data.recentSample} · {stats.data.matchesUsed} partidos, {stats.data.effectiveMatches.toFixed(1)} efectivos ponderados. Modelo: {stats.data.cornerModel}. «Observado» es la frecuencia real en la ventana. El rango no es una garantía. Factores: {stats.data.factors.join(' ')} Límites: {stats.data.limitations.join(' ')}<br />{stats.data.league} · {stats.data.dataSource} · actualizado {prettyDate(stats.data.dataUpdatedAt, true)}</div>
      </section>
      {stats.data.unavailableMetrics?.length > 0 && <div className="info-box" data-testid="corner-unavailable">Métricas no disponibles: {stats.data.unavailableMetrics.join(', ')}.</div>}
    </>}
    <MatchupCorners teams={teams.data?.items} />
  </div>;
}
const tooltipStyle = { background: '#0b1424', border: '1px solid #223049', borderRadius: 8, fontSize: 12 };
function CornerCharts({ data }: { data: TeamStatisticsResponse }) {
  return <>
    <section className="card card-pad" style={{ marginBottom: 18 }}><h2 className="section-title">Local y visitante</h2><div className="section-note">Últimos {data.window} partidos en cada condición</div>
      <div className="table-wrap"><table className="data-table compact" data-testid="table-corner-splits"><thead><tr><th>Condición</th><th>A favor</th><th>En contra</th><th>n</th></tr></thead><tbody>{data.cornerSplits.map(s => <tr key={s.venue}><td>{s.venue}</td><td className="mono">{s.cornersFor?.toFixed(2) ?? 'No disp.'}</td><td className="mono">{s.cornersAgainst?.toFixed(2) ?? 'No disp.'}</td><td className="mono">{s.matches}</td></tr>)}</tbody></table></div></section>
    <div className="two-col" style={{ marginBottom: 18 }}>
      <section className="card card-pad" data-testid="chart-corner-trend"><h2 className="section-title">Partido a partido</h2><div className="section-note">A favor, en contra y total</div>
        <ResponsiveContainer width="100%" height={220}><LineChart data={data.cornerSeries} margin={{ left: -28, right: 6, top: 10 }}><CartesianGrid stroke="#1b2740" vertical={false} /><XAxis dataKey="date" tickFormatter={d => prettyDate(d)} tick={{ fontSize: 10 }} /><YAxis allowDecimals={false} tick={{ fontSize: 10 }} /><Tooltip contentStyle={tooltipStyle} labelFormatter={(d, p) => `${prettyDate(String(d), true)} · ${p[0]?.payload.opponent ?? ''} (${p[0]?.payload.venue ?? ''})`} /><Legend wrapperStyle={{ fontSize: 11 }} /><Line dataKey="total" name="Total" stroke="#34d399" strokeWidth={2} /><Line dataKey="cornersFor" name="A favor" stroke="#60a5fa" /><Line dataKey="cornersAgainst" name="En contra" stroke="#94a3b8" strokeDasharray="4 3" /></LineChart></ResponsiveContainer></section>
      <section className="card card-pad" data-testid="chart-corner-histogram"><h2 className="section-title">Distribución del total</h2><div className="section-note">Toca una barra: observado como «x de n» frente al modelo</div>
        <ResponsiveContainer width="100%" height={220}><BarChart data={data.cornerHistogram.map(h => ({ total: h.totalCorners, count: h.observed, p: h.probability, Observado: data.cornerSeries.length ? h.observed / data.cornerSeries.length * 100 : 0, Modelo: h.probability * 100 }))} margin={{ left: -28, right: 6, top: 10 }}><CartesianGrid stroke="#1b2740" vertical={false} /><XAxis dataKey="total" tick={{ fontSize: 10 }} /><YAxis tick={{ fontSize: 10 }} /><Tooltip contentStyle={tooltipStyle} cursor={{ fill: '#ffffff10' }} labelFormatter={v => `${v} córners`} formatter={(_value, name, item) => name === 'Observado' ? `${item.payload.count} de ${data.cornerSeries.length}` : pct(item.payload.p)} /><Legend wrapperStyle={{ fontSize: 11 }} /><Bar dataKey="Observado" fill="#64748b" /><Bar dataKey="Modelo" fill="#34d399" /></BarChart></ResponsiveContainer></section>
    </div>
  </>;
}
function MatchupCorners({ teams }: { teams?: TeamRecord[] }) {
  const analyze = useAnalyzeFootballMatch();
  const [home, setHome] = useState('');
  const [away, setAway] = useState('');
  const corners = analyze.data?.markets.filter(m => m.market === 'Córners totales') ?? [];
  return <section className="card card-pad" style={{ marginTop: 18 }} data-testid="panel-matchup-corners">
    <h2 className="section-title">Córners de un cruce concreto</h2><div className="section-note" style={{ marginBottom: 12 }}>Combina lo que genera y concede cada equipo en su condición</div>
    <div className="filters" style={{ margin: 0, padding: 0, background: 'transparent', border: 0 }}>
      <TeamOptions teams={teams} value={home} onChange={v => { setHome(v); analyze.reset(); }} testId="select-matchup-home" label="Local" />
      <TeamOptions teams={teams} value={away} onChange={v => { setAway(v); analyze.reset(); }} testId="select-matchup-away" label="Visitante" />
      <button className="btn btn-primary" disabled={!home || !away || home === away || analyze.isPending} onClick={() => analyze.mutate({ data: { homeTeam: home, awayTeam: away } })} data-testid="button-matchup-corners">{analyze.isPending ? 'Calculando…' : 'Calcular'}</button>
    </div>
    {analyze.isError && <LoadError error={analyze.error} label="Error al calcular el cruce" />}
    {analyze.data && <div style={{ marginTop: 14 }}>
      <div className="section-note" style={{ marginBottom: 10 }}>Esperados: {analyze.data.homeTeam} {analyze.data.countProjections.expectedHomeCorners?.toFixed(2) ?? '—'} · {analyze.data.awayTeam} {analyze.data.countProjections.expectedAwayCorners?.toFixed(2) ?? '—'}</div>
      <div className="market-grid">{corners.map((m, i) => <MarketCard market={m} index={900 + i} key={m.selection} />)}</div></div>}
  </section>;
}

function TeamStatsPanel({ stats, title }: { stats: UseQueryResult<TeamStatisticsResponse, unknown>; title: string }) {
  if (stats.isLoading) return <section className="card card-pad"><LoadingRows count={4} /></section>;
  if (stats.isError) return <LoadError error={stats.error} label={`Error al cargar estadísticas: ${title}`} retry={() => stats.refetch()} />;
  const d = stats.data;
  if (!d) return <Empty title="Sin estadísticas" detail="No hay respuesta para esta selección." />;
  return <section className="card card-pad" data-testid={`panel-team-stats-${title.toLowerCase().replace(/\s/g, '-')}`}>
    <div className="section-head"><div><h2 className="section-title">{d.team} <span className="subtle">· {title}</span></h2><div className="section-note">{d.matchesUsed} partidos usados · últimos {d.window} · {d.venue}</div></div><BarChart3 size={17} className="subtle" /></div>
    <div className="stat-pair"><div className="stat-cell"><span>Córners a favor</span><strong>{d.cornersForAverage == null ? 'No disponible' : d.cornersForAverage.toFixed(2)}</strong></div><div className="stat-cell"><span>Córners en contra</span><strong>{d.cornersAgainstAverage == null ? 'No disponible' : d.cornersAgainstAverage.toFixed(2)}</strong></div></div>
    <div style={{ marginTop: 18 }}><div className="section-note" style={{ marginBottom: 9 }}>Forma reciente (orden devuelto por la API)</div>{d.form.length ? <div className="form-dots" data-testid={`form-${title}`} title="G: victoria, E: empate, P: derrota">{d.form.map((f, i) => <span className={`form-dot ${f.result === 'P' ? 'loss' : f.result === 'E' ? 'draw' : ''}`} key={`${f.match.id}-${i}`} data-testid={`form-match-${title}-${f.match.id}`}>{f.result.slice(0, 1).toUpperCase()}</span>)}</div> : <span className="subtle" style={{ fontSize: 11 }}>No disponible</span>}</div>
    <div className="table-wrap" style={{ marginTop: 14 }}><table className="data-table compact"><thead><tr><th>Media por partido</th><th>A favor</th><th>En contra</th><th>n</th></tr></thead><tbody>{d.averages.map(a => <tr key={a.label}><td>{a.label}</td><td className="mono">{a.valueFor?.toFixed(2) ?? 'No disp.'}</td><td className="mono">{a.valueAgainst?.toFixed(2) ?? 'No disp.'}</td><td className="mono">{a.matches}</td></tr>)}</tbody></table></div>
    <div className="section-note" style={{ marginTop: 8 }}>{d.league} · {d.dataSource} · actualizado {prettyDate(d.dataUpdatedAt, true)}</div>
    <div className="section-note" style={{ marginTop: 10 }}>Tendencia de córners: {d.totalCornerTrend || 'No disponible'}</div>
    {d.unavailableMetrics?.length > 0 && <div className="section-note" style={{ marginTop: 9 }}>No disponibles: {d.unavailableMetrics.join(', ')}</div>}
  </section>;
}
function TeamStatisticsPage() {
  const teams = useListFootballTeams();
  const [home, setHome] = useState('');
  const [away, setAway] = useState('');
  const [windowSize, setWindowSize] = useState(10);
  const [venue, setVenue] = useState<'all' | 'home' | 'away'>('all');
  const paramsHome = useMemo(() => ({ team: home, window: windowSize as 5 | 10 | 15, venue, ...(away ? { h2hWith: away } : {}) }), [home, away, windowSize, venue]);
  const paramsAway = useMemo(() => ({ team: away, window: windowSize as 5 | 10 | 15, venue, ...(home ? { h2hWith: home } : {}) }), [home, away, windowSize, venue]);
  const statHome = useGetFootballTeamStatistics(paramsHome, { query: { enabled: !!home, queryKey: getGetFootballTeamStatisticsQueryKey(paramsHome) } });
  const statAway = useGetFootballTeamStatistics(paramsAway, { query: { enabled: !!away, queryKey: getGetFootballTeamStatisticsQueryKey(paramsAway) } });
  const h2h = statHome.data?.h2h;
  return <div className="page">
    <PageHeader eyebrow="Comparativa de equipos" title="Estadísticas de equipo" description="Consulta ventanas recientes, rendimiento por localía y enfrentamientos directos desde las estadísticas de la API." />
    {teams.isError && <div style={{ marginBottom: 14 }}><LoadError error={teams.error} label="Error al cargar los equipos" retry={() => teams.refetch()} /></div>}
    <section className="card card-pad" style={{ marginBottom: 18 }}><div className="filters" style={{ margin: 0, padding: 0, background: 'transparent', border: 0 }}>
      <TeamOptions teams={teams.data?.items} value={home} onChange={setHome} testId="select-stats-home" label="Equipo para comparar" />
      <TeamOptions teams={teams.data?.items} value={away} onChange={setAway} testId="select-stats-away" label="Rival / H2H" />
      <div className="field"><label>Ventana</label><div className="segment">{[5, 10, 15].map(n => <button key={n} className={windowSize === n ? 'selected' : ''} onClick={() => setWindowSize(n)} data-testid={`button-stats-window-${n}`}>{n} partidos</button>)}</div></div>
      <div className="field"><label>Localía</label><div className="segment">{[['all', 'Todos'], ['home', 'Local'], ['away', 'Visitante']].map(([k, label]) => <button key={k} className={venue === k ? 'selected' : ''} onClick={() => setVenue(k as typeof venue)} data-testid={`button-stats-venue-${k}`}>{label}</button>)}</div></div>
    </div></section>
    {!home ? <Empty title="Selecciona un equipo" detail="Elige un equipo para consultar la forma y sus estadísticas disponibles." icon={BarChart3} /> : <div className="stack">
      <div className="two-col"><TeamStatsPanel stats={statHome} title="Comparación" />{away ? <TeamStatsPanel stats={statAway} title="Rival" /> : <section className="card card-pad"><Empty title="Añade un rival" detail="Selecciona el segundo equipo para comparar sus estadísticas." /></section>}</div>
      {away && <section className="card card-pad"><div className="section-head"><div><h2 className="section-title">Enfrentamientos directos</h2><div className="section-note">{home} · {away} · muestra del endpoint de estadísticas</div></div><Trophy size={17} className="subtle" /></div>
        {statHome.isLoading ? <LoadingRows count={3} /> : statHome.isError ? <LoadError error={statHome.error} label="Error al cargar H2H" /> : h2h?.length ? <div className="result-list" data-testid="list-h2h">{h2h.map(m => <MatchResult key={m.id} match={m} />)}</div> : <Empty title="H2H no disponible" detail="No hay enfrentamientos directos devueltos para este par de equipos." />}</section>}
    </div>}
  </div>;
}

function HistoryPage() {
  const history = useListSavedPredictions();
  const backtest = useGetFootballBacktest();
  return <div className="page">
    <PageHeader eyebrow="Registro de análisis" title="Historial y evaluación" description="Análisis guardados y resultados asociados cuando están disponibles. El backtest informa su propia cobertura y calibración." />
    <section className="card card-pad" style={{ marginBottom: 18 }}><div className="section-head"><div><h2 className="section-title">Análisis guardados</h2><div className="section-note">Los resultados coincidentes dependen de los datos importados</div></div><History size={17} className="subtle" /></div>
      {history.isError && <LoadError error={history.error} retry={() => history.refetch()} label="Error al descargar el historial" />}
      {history.isLoading ? <LoadingRows count={4} /> : history.data && (history.data.items.length ? <div className="stack" data-testid="list-saved-predictions">{history.data.items.map(p => <SavedPredictionCard item={p} key={p.id} />)}</div> : <Empty title="Todavía no hay análisis guardados" detail="Genera un informe y guárdalo para que aparezca aquí." icon={History} />)}
    </section>
    <section className="card card-pad"><div className="section-head"><div><h2 className="section-title">Evaluación histórica del modelo</h2><div className="section-note">Brier, log loss y calibración según la evaluación cronológica del servidor</div></div><Gauge size={17} className="subtle" /></div>
      {backtest.isError && <LoadError error={backtest.error} retry={() => backtest.refetch()} label="Error al cargar la evaluación" />}
      {backtest.isLoading ? <LoadingRows count={4} /> : backtest.data && <>
        <div className="info-box" data-testid="text-backtest-summary">Método: {backtest.data.method} · Fuente: {backtest.data.dataSource} · {backtest.data.evaluatedMatches} partidos evaluados. {backtest.data.note}</div>
        {backtest.data.metrics.length ? <div className="table-wrap" style={{ marginTop: 14 }}><table className="data-table" data-testid="table-backtest"><thead><tr><th>Mercado</th><th>Validación</th><th>Brier / referencia</th><th>Log loss / referencia</th><th>Muestra</th><th>Por periodo (log loss / referencia)</th><th>Calibración (prevista → observada)</th></tr></thead><tbody>{backtest.data.metrics.map((m, i) => <tr key={m.market} data-testid={`row-backtest-${i}`}><td>{m.market}</td><td>{m.verdict ? <Verdict text={m.verdict} /> : 'Punto de comparación'}</td><td className="mono">{m.brierScore?.toFixed(4) ?? '—'} / {m.referenceBrier?.toFixed(4) ?? '—'}</td><td className="mono">{m.logLoss?.toFixed(4) ?? '—'} / {m.referenceLogLoss?.toFixed(4) ?? '—'}</td><td className="mono">{m.sampleSize}</td><td>{m.periods.map(p => <div className="mono" key={p.label}>{p.label}: {p.logLoss.toFixed(4)} / {p.referenceLogLoss.toFixed(4)}</div>)}</td><td>{m.calibration.map(b => <span key={b.range} className="line-chip" style={{ display: 'inline-block', margin: 2 }}>{pct(b.predicted, 0)} → {b.observedCount} de {b.count}</span>)}</td></tr>)}</tbody></table></div> : <div style={{ marginTop: 14 }}><Empty title="Sin métricas de evaluación" detail="El servidor no devolvió métricas de backtest para la muestra actual." /></div>}
      </>}
    </section>
  </div>;
}
function SavedPredictionCard({ item }: { item: SavedPrediction }) {
  return <article className="card card-pad" data-testid={`card-saved-prediction-${item.id}`} style={{ background: 'hsl(var(--background))' }}>
    <div className="section-head" style={{ marginBottom: 13 }}><div><MatchTeams home={item.homeTeam} away={item.awayTeam} /><div className="section-note">Guardado {prettyDate(item.createdAt, true)}</div></div><div style={{ textAlign: 'right' }}>{item.matchedResult ? <><div className="score">{item.matchedResult.homeGoals ?? '—'} : {item.matchedResult.awayGoals ?? '—'}</div><div className="section-note">{item.matchedResult.date ? prettyDate(item.matchedResult.date, true) : 'Resultado asociado'}{item.matchedResult.source ? ` · ${item.matchedResult.source}` : ''}</div></> : <span className="fixture-badge">Resultado no disponible</span>}</div></div>
    <div className="section-note" style={{ marginBottom: 10 }}>{item.league} · {item.dataSource} · datos de {prettyDate(item.dataUpdatedAt, true)}</div>
    {item.markets.length ? <MarketGroups markets={item.markets} /> : <div className="section-note">Mercados no disponibles</div>}
  </article>;
}
function Router() {
  return <Switch>
    <Route path="/"><Shell><Dashboard /></Shell></Route>
    <Route path="/partidos"><Shell><MatchesPage /></Shell></Route>
    <Route path="/ai-analyzer"><Shell><AnalyzerPage /></Shell></Route>
    <Route path="/corner-analyzer"><Shell><CornerAnalyzerPage /></Shell></Route>
    <Route path="/team-statistics"><Shell><TeamStatisticsPage /></Shell></Route>
    <Route path="/historial"><Shell><HistoryPage /></Shell></Route>
    <Route component={NotFound} />
  </Switch>;
}
function App() {
  return <QueryClientProvider client={queryClient}><TooltipProvider><WouterRouter base={import.meta.env.BASE_URL.replace(/\/$/, '')}><ErrorBoundary><Router /></ErrorBoundary></WouterRouter><Toaster /></TooltipProvider></QueryClientProvider>;
}
export default App;
