// How history/events.csv was made. Reads public data in a web page and picks events by fixed rules, so that nobody
// chooses the events the model happens to be good at. To repeat it, open https://api.worldbank.org/v2/country/FIN in a
// browser, paste this into the developer console, then run:  await load(); console.log(select())
//
// Sources: World Bank World Development Indicators and Global Financial Development (banking-crisis dummy, which follows
// Laeven and Valencia); Our World in Data (disaster damage from EM-DAT, conflict deaths from UCDP, crude oil price);
// Oxford COVID-19 Government Response Tracker (stringency index).
//
// The rules are explained in history/PROTOCOL.md. They were fixed before the model was run on any event.
//
// Round two: select(24, 20261222, 'rest') returns the events that the limit of 24 a kind left out, plus wars in poorer
// countries, with inputs and outcomes as separate tables so that the outcomes can be saved unseen.

const API = location.hostname === 'api.worldbank.org' ? '' : 'https://api.worldbank.org';
const IND = {g: 'NY.GDP.MKTP.KD.ZG', pc: 'NY.GDP.PCAP.KD', pop: 'SP.POP.TOTL', agr: 'NV.AGR.TOTL.ZS', yld: 'AG.YLD.CREL.KG',
  xg: 'NE.EXP.GNFS.KD.ZG', xs: 'NE.EXP.GNFS.ZS', ms: 'NE.IMP.GNFS.ZS', mf: 'TM.VAL.FUEL.ZS.UN', xf: 'TX.VAL.FUEL.ZS.UN',
  mm: 'TM.VAL.MRCH.CD.WT', xm: 'TX.VAL.MRCH.CD.WT', gdp: 'NY.GDP.MKTP.CD', un: 'SL.UEM.TOTL.NE.ZS', pi: 'FP.CPI.TOTL.ZG',
  debt: 'GC.DOD.TOTL.GD.ZS', tour: 'ST.INT.RCPT.XP.ZS'};
const GFD = {bank: 'GFDD.OI.19', cr: 'GFDD.DI.01'};  // crisis dummy; bank credit to the private sector, % of GDP

const csv = t => t.trim().split(/\r?\n/).map(l => { const o = []; let q = false, c = '';
  for (const ch of l) { if (ch === '"') q = !q; else if (ch === ',' && !q) { o.push(c); c = ''; } else c += ch; } o.push(c); return o; });

async function load() {
  const W = window; W.D = {}; W.C = {};
  const j = async u => (await fetch(u)).json();
  (await j(`${API}/v2/country?format=json&per_page=400`))[1].filter(x => x.region.value !== 'Aggregates').forEach(x => W.C[x.id] = x.name);
  const put = (k, rows) => { const m = W.D[k] = {}; rows.forEach(o => { if (o.value != null && W.C[o.countryiso3code]) (m[o.countryiso3code] ??= {})[+o.date] = o.value; }); };
  for (const [k, id] of Object.entries(IND)) put(k, (await j(`${API}/v2/country/all/indicator/${id}?format=json&per_page=20000&date=1960:2025`))[1]);
  for (const [k, id] of Object.entries(GFD)) put(k, (await j(`${API}/v2/country/all/indicator/${id}?format=json&per_page=20000&source=32`))[1]);
  const t = async u => csv(await (await fetch(u)).text()), owid = 'https://ourworldindata.org/grapher/';
  W.D.dis = {}; (await t(owid + 'economic-damages-from-natural-disasters-as-a-share-of-gdp.csv')).slice(1).forEach(x => { const v = +x.at(-1); if (x[1] && v) (W.D.dis[x[1]] ??= {})[+x[2]] = v; });
  W.D.oil = {}; (await t(owid + 'crude-oil-prices.csv')).slice(1).forEach(x => W.D.oil[+x[2]] = +x[3]);
  W.D.war = {}; (await t(owid + 'deaths-in-armed-conflicts-by-country.csv')).slice(1).forEach(x => { if (x[1]) (W.D.war[x[1]] ??= {})[+x[2]] = +x[3]; });
  const s = await t('https://raw.githubusercontent.com/OxCGRT/covid-policy-dataset/main/data/timeseries_indices/OxCGRT_timeseries_StringencyIndex_v1.csv');
  const h = s[0], a = h.indexOf('01Mar2020'), b = h.indexOf('31Dec2020'), e = h.indexOf('31Dec2021');
  W.D.s20 = {}; W.D.s21 = {};
  s.slice(1).filter(r => r[6] === 'NAT_TOTAL').forEach(r => { const m = (p, q) => { const x = r.slice(p, q + 1).filter(z => z !== '').map(Number); return x.length ? x.reduce((u, z) => u + z, 0) / x.length : null; };
    W.D.s20[r[0]] = m(a, b); W.D.s21[r[0]] = m(b + 1, e); });
}

function select(perClass = 24, seed = 20261222, part = 'first') {
  const D = window.D, C = window.C, v = (k, c, y) => D[k][c]?.[y];
  const med = a => { a = a.filter(x => x != null && isFinite(x)).sort((p, q) => p - q); const n = a.length; return n ? (n % 2 ? a[(n - 1) / 2] : (a[n / 2 - 1] + a[n / 2]) / 2) : null; };
  const near = (k, c, y, back = 5) => { for (let i = 0; i < back; i++) { const x = v(k, c, y - i); if (x != null) return x; } return null; };
  const avg = (k, c, y) => { const a = [0, 1, 2].map(i => v(k, c, y - i)).filter(x => x != null); return a.length ? a.reduce((s, z) => s + z, 0) / a.length : near(k, c, y); };
  // normal growth: the median of the eight years before the event (at least five known)
  const trend = (c, y) => { const a = []; for (let i = 1; i <= 8; i++) { const x = v('g', c, y - i); if (x != null) a.push(x); } return a.length >= 5 ? med(a) : null; };
  const planned = new Set('ALB ARM AZE BGR BIH BLR CZE EST GEO HRV HUN KAZ KGZ LTU LVA MDA MKD MNE MNG POL ROU RUS SRB SVK SVN TJK TKM UKR UZB CUB'.split(' '));
  // people, income, growth data, and no collapse of a planned economy going on
  const base = (c, y, least = 2500) => near('pop', c, y - 1) >= 1e6 && near('pc', c, y - 1) >= least && trend(c, y) != null && v('g', c, y) != null
    && v('g', c, y + 1) != null && v('g', c, y - 1) != null && !(planned.has(c) && y >= 1989 && y <= 1995);
  const netFuel = (c, y) => { const [a, b, m, x, g] = ['mf', 'xf', 'mm', 'xm', 'gdp'].map(k => near(k, c, y)); return a != null && b != null && m && x && g ? (a * m - b * x) / g : null; };
  const oil = (y, ref) => 100 * (D.oil[y] / ((D.oil[ref - 1] + D.oil[ref - 2]) / 2) - 1);
  const deaths = (c, y) => v('war', c, y) == null ? null : 1e5 * v('war', c, y) / near('pop', c, y);
  const yieldGap = (c, y, ref) => { const a = [1, 2, 3, 4, 5].map(i => v('yld', c, ref - i)).filter(z => z != null), x = v('yld', c, y); return a.length === 5 && x != null ? 100 * (x / (a.reduce((s, z) => s + z, 0) / 5) - 1) : null; };

  const cand = {war: [], bank: [], disaster: [], harvest: [], energy: [], export: [], pandemic: []};
  for (const c of Object.keys(C)) for (let y = 1970; y <= 2024; y++) {
    if (!base(c, y)) continue;
    if (y === 2020 && D.s20[c] != null && near('tour', c, 2019) != null) cand.pandemic.push([c, y, D.s20[c], D.s21[c]]);
    if ([2009, 2020, 2021].includes(y)) continue;  // world recession, pandemic and its rebound swamp everything else
    const w = deaths(c, y), before = [1, 2, 3].map(i => deaths(c, y - i)).filter(x => x != null);
    if (w >= 5 && before.length && Math.max(...before) < w / 4) cand.war.push([c, y, w, deaths(c, y + 1)]);
    if (v('bank', c, y) === 1 && v('bank', c, y - 1) === 0) { const p = near('cr', c, y - 1, 2), q = near('cr', c, y - 6, 2); cand.bank.push([c, y, p != null && q != null ? p - q : null, null]); }
    if (v('dis', c, y) >= 2) cand.disaster.push([c, y, v('dis', c, y), null]);
    const h = yieldGap(c, y, y); if (h <= -20 && near('agr', c, y - 1) >= 5) cand.harvest.push([c, y, h, yieldGap(c, y + 1, y)]);
    if (y >= 1974 && oil(y, y) >= 40 && !(oil(y - 1, y - 1) >= 40) && y !== 2008 && netFuel(c, y - 1) >= 2) cand.energy.push([c, y, oil(y, y), oil(y + 1, y)]);
    if (v('xg', c, y) <= -8 && near('xs', c, y - 1) >= 15) cand.export.push([c, y, v('xg', c, y), null]);
  }
  // an event that falls within a year of a "bigger" kind in the same country is dropped; so is a repeat within three years
  const taken = {}, out = [], counts = {};
  let s = seed; const rnd = () => { s |= 0; s = s + 0x6D2B79F5 | 0; let t = Math.imul(s ^ s >>> 15, 1 | s); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };
  for (const [k, all] of Object.entries(cand)) {
    const last = {}, ok = all.filter(([c, y]) => { if ((taken[c] || []).some(z => Math.abs(z - y) <= 1)) return false; if (last[c] != null && y - last[c] < 3) return false; last[c] = y; return true; });
    all.forEach(([c, y]) => (taken[c] ??= []).push(y));
    for (let i = ok.length - 1; i > 0; i--) { const j = Math.floor(rnd() * (i + 1)); [ok[i], ok[j]] = [ok[j], ok[i]]; }
    counts[k] = [all.length, ok.length]; (part === 'first' ? ok.slice(0, perClass) : ok.slice(perClass)).forEach(e => out.push([k, ...e]));
  }
  if (part === 'rest') {  // round one used up every war above the income limit, so go down to $1,000 a head for wars only
    const last = {}; counts.poorer_wars = 0;
    for (const c of Object.keys(C)) for (let y = 1970; y <= 2024; y++) {
      if (base(c, y) || !base(c, y, 1000) || [2009, 2020, 2021].includes(y)) continue;
      const w = deaths(c, y), before = [1, 2, 3].map(i => deaths(c, y - i)).filter(x => x != null);
      if (!(w >= 5 && before.length && Math.max(...before) < w / 4)) continue;
      if ((taken[c] || []).some(z => Math.abs(z - y) <= 1) || (last[c] != null && y - last[c] < 3)) continue;
      last[c] = y; counts.poorer_wars++; out.push(['war', c, y, w, deaths(c, y + 1)]);
    }
  }
  const f = (x, d = 1) => x == null || !isFinite(x) ? '' : String(+x.toFixed(d));
  const rows = out.map(([k, c, y, d0, d1]) => {
    const tr = trend(c, y), g0 = v('g', c, y) - tr, bad = k !== 'bank' && k !== 'pandemic' && [2009, 2020].includes(y + 1);
    const g1 = bad ? null : g0 + v('g', c, y + 1) - tr, u0 = v('un', c, y - 1), u1 = bad ? null : v('un', c, y + 1);
    const p0 = med([1, 2, 3].map(i => v('pi', c, y - i))), p = [v('pi', c, y), v('pi', c, y + 1)];
    return [k, c, y, f(d0), f(d1), f(avg('un', c, y - 1)), f(avg('ms', c, y - 1), 0), f(avg('xs', c, y - 1), 0), f(netFuel(c, y - 1)), f(avg('agr', c, y - 1)),
      f(near('cr', c, y - 1), 0), f(near('debt', c, y - 1), 0), f(near('tour', c, y - 1), 0), f(near('pc', c, y - 1) / 1000), f(tr), f(p0),
      f(g0), f(g1), f(u0 != null && u1 != null ? u1 - u0 : null), f(p0 != null && p0 <= 20 && p.every(z => z != null) && !bad ? (p[0] + p[1]) / 2 - p0 : null)].join(',');
  });
  // how far growth strays from its trend in years with no event at all: the part nobody could predict from the shock
  const quiet = [[], []], calm = [];
  for (const c of Object.keys(C)) for (let y = 1974; y <= 2023; y++) {
    if (!base(c, y) || [2008, 2009, 2019, 2020, 2021].includes(y) || (taken[c] || []).some(z => Math.abs(z - y) <= 1)) continue;
    const tr = trend(c, y); quiet[0].push(Math.abs(v('g', c, y) - tr)); quiet[1].push(Math.abs(v('g', c, y) + v('g', c, y + 1) - 2 * tr));
    // the same outcomes as for events, to measure how countries drift back to usual growth, unemployment and inflation
    const u0 = v('un', c, y - 1), u1 = v('un', c, y + 1), p0 = med([1, 2, 3].map(i => v('pi', c, y - i))), p = [v('pi', c, y), v('pi', c, y + 1)];
    calm.push([c, y, f(avg('un', c, y - 1)), f(near('pc', c, y - 1) / 1000), f(tr), f(p0), f(v('g', c, y) - tr), f(v('g', c, y) + v('g', c, y + 1) - 2 * tr),
      f(u0 != null && u1 != null ? u1 - u0 : null), f(p0 != null && p0 <= 20 && p.every(z => z != null) ? (p[0] + p[1]) / 2 - p0 : null)].join(','));
  }
  const mean = a => a.reduce((s2, z) => s2 + z, 0) / a.length;
  return {counts, quiet: {n: quiet[0].length, gdp0: +mean(quiet[0]).toFixed(2), gdp1: +mean(quiet[1]).toFixed(2), med0: +med(quiet[0]).toFixed(2), med1: +med(quiet[1]).toFixed(2)},
    header: 'kind,country,year,d0,d1,unemp,imports,exports,net_fuel,farm,credit,debt,tourism,income,trend,infl,gdp0,gdp1,du,dpi', rows: rows.join('\n'),
    calm: ['country,year,unemp,income,trend,infl,gdp0,gdp1,du,dpi', ...calm].join('\n') + '\n',
    // round two saves these two instead: what the model may know, and what happened
    inputs: ['kind,country,year,d0,d1,unemp,imports,exports,net_fuel,farm,credit,debt,tourism,income,trend,infl', ...rows.map(r => r.split(',').slice(0, 16).join(','))].join('\n') + '\n',
    outcomes: ['kind,country,year,gdp0,gdp1,du,dpi', ...rows.map(r => { const x = r.split(','); return [...x.slice(0, 3), ...x.slice(16)].join(','); })].join('\n') + '\n'};
}
