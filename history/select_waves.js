// How the automation waves were picked (round two of the history test, rules in history/PROTOCOL.md). Paste it into the
// developer console of https://api.worldbank.org/v2/country/FIN after select_events.js, then run:
//   await load(); await loadWaves(); console.log(waves().counts)
//
// Sources: World Bank World Development Indicators (jobs by sector and unemployment are the ILO's modelled estimates; output
// per worker by sector); Our World in Data (farm machinery per hectare, from the US Department of Agriculture).

const WAVE_IND = {ja: 'SL.AGR.EMPL.ZS', ji: 'SL.IND.EMPL.ZS', va: 'NV.AGR.EMPL.KD', vi: 'NV.IND.EMPL.KD', vs: 'NV.SRV.EMPL.KD',
  ur: 'SL.UEM.TOTL.ZS', er: 'SL.EMP.TOTL.SP.ZS'};

async function loadWaves() {
  const W = window;
  for (const [k, id] of Object.entries(WAVE_IND)) {
    const m = W.D[k] = {};
    (await (await fetch(`${API}/v2/country/all/indicator/${id}?format=json&per_page=20000&date=1991:2025`)).json())[1]
      .forEach(o => { if (o.value != null && W.C[o.countryiso3code]) (m[o.countryiso3code] ??= {})[+o.date] = o.value; });
  }
  W.D.mach = {};
  csv(await (await fetch('https://ourworldindata.org/grapher/machinery-per-agricultural-land.csv')).text()).slice(1)
    .forEach(x => { if (x[1] && x[3] !== '') (W.D.mach[x[1]] ??= {})[+x[2]] = +x[3]; });
}

function waves(seed = 20261222, INCOME = 4000, FARM = 25, FACTORY = 20, MACHINES = 10, PEER = 10) {
  const D = window.D, C = window.C, SPAN = 10;
  const med = a => { a = [...a].sort((p, q) => p - q); const n = a.length; return n % 2 ? a[(n - 1) / 2] : (a[n / 2 - 1] + a[n / 2]) / 2; };
  const at = (k, c, y) => { const a = [y - 1, y, y + 1].map(z => D[k][c]?.[z]).filter(x => x != null); return a.length >= 2 ? a.reduce((s, z) => s + z, 0) / a.length : null; };
  const grow = (k, c, y) => { const a = at(k, c, y), b = at(k, c, y + SPAN); return a > 0 && b > 0 ? 100 * Math.log(b / a) : null; };
  const diff = (k, c, y) => { const a = at(k, c, y), b = at(k, c, y + SPAN); return a != null && b != null ? b - a : null; };
  const near = (k, c, y) => { for (let i = 0; i < 5; i++) { const x = D[k][c]?.[y - i]; if (x != null) return x; } return null; };
  const planned = new Set('ALB ARM AZE BGR BIH BLR CZE EST GEO HRV HUN KAZ KGZ LTU LVA MDA MKD MNE MNG POL ROU RUS SRB SVK SVN TJK TKM UKR UZB CUB'.split(' '));
  const base = (c, y) => near('pop', c, y) >= 1e6 && near('pc', c, y) >= INCOME && !(planned.has(c) && y < 1996);
  const fuel = (c, y) => { const [a, b, m, x, g] = ['mf', 'xf', 'mm', 'xm', 'gdp'].map(k => near(k, c, y)); return a != null && b != null && m && x && g ? (a * m - b * x) / g : null; };
  const KIND = {farm: {v: 'va', j: 'ja', least: FARM, jobs: 4}, factory: {v: 'vi', j: 'ji', least: FACTORY, jobs: 15}};
  // how much faster output per worker rose in the sector than in services
  const lead = (k, c, y) => { const a = grow(KIND[k].v, c, y), b = grow('vs', c, y); return a != null && b != null ? a - b : null; };
  const result = (k, c, y) => [grow(KIND[k].j, c, y), diff('ur', c, y), diff('er', c, y)];
  const out = [], counts = {};
  for (const k of Object.keys(KIND)) {
    let n = 0, lonely = 0; const last = {};
    for (const c of Object.keys(C)) for (let y = 1992; y <= 2008; y++) {
      if (!base(c, y) || (last[c] != null && y - last[c] < SPAN)) continue;
      const g = lead(k, c, y); if (!(g >= KIND[k].least) || !(at(KIND[k].j, c, y) >= KIND[k].jobs)) continue;
      const mach = grow('mach', c, y);
      if (k === 'farm' && !(mach >= MACHINES)) continue;  // more machines on the land, not only better seeds
      if (k === 'factory' && !(fuel(c, y) > -5)) continue;  // output per worker in oil countries follows the oil price
      const res = result(k, c, y); if (res.some(x => x == null)) continue;
      // what the same ten years brought in similar countries where the sector did not race ahead
      const peers = Object.keys(C).filter(o => o !== c && base(o, y) && Math.abs(lead(k, o, y) ?? 99) <= PEER).map(o => result(k, o, y)).filter(r => r.every(x => x != null));
      if (peers.length < 8) { lonely++; continue; }
      last[c] = y; n++;
      out.push({k, c, y, x: [g, k === 'farm' ? mach : null, at(KIND[k].j, c, y), at('ur', c, y), near('pc', c, y) / 1000, peers.length], r: res.map((v, i) => v - med(peers.map(p => p[i])))});
    }
    counts[k] = {waves: n, without_peers: lonely};
  }
  // half of the countries for tuning, half held back; both waves of a country stay together
  let s = seed; const rnd = () => { s |= 0; s = s + 0x6D2B79F5 | 0; let t = Math.imul(s ^ s >>> 15, 1 | s); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };
  const names = [...new Set(out.map(e => e.c))].sort(); for (let i = names.length - 1; i > 0; i--) { const j = Math.floor(rnd() * (i + 1)); [names[i], names[j]] = [names[j], names[i]]; }
  const half = Object.fromEntries(names.map((c, i) => [c, i % 2 ? 'held' : 'tune']));
  const f = v => v == null || !isFinite(v) ? '' : String(+v.toFixed(2));
  // ordinary drift: how far countries whose sector did not race ahead stray from the middle of their own group
  const drift = {}; for (const k of Object.keys(KIND)) { const a = [[], [], []];
    for (let y = 1992; y <= 2008; y++) { const p = Object.keys(C).filter(o => base(o, y) && Math.abs(lead(k, o, y) ?? 99) <= PEER).map(o => result(k, o, y)).filter(r => r.every(x => x != null)); if (p.length < 9) continue;
      const m = [0, 1, 2].map(i => med(p.map(r => r[i]))); p.forEach(r => r.forEach((v, i) => a[i].push(Math.abs(v - m[i])))); }
    drift[k] = a.map(v => +(v.reduce((q, z) => q + z, 0) / v.length).toFixed(2)); }
  const id = e => `${e.k},${e.c},${e.y},${half[e.c]}`;
  const table = (head, rows) => [head, ...rows].join('\n') + '\n';
  const H = 'kind,country,year,half,';
  for (const k of Object.keys(KIND)) counts[k].halves = ['tune', 'held'].map(h => out.filter(e => e.k === k && half[e.c] === h).length);
  return {counts, drift, inputs: table(H + 'lead,machines,jobs,unemp,income,peers', out.map(e => [id(e), ...e.x.map(f)].join(','))),
    tune: table(H + 'dj,du,de', out.filter(e => half[e.c] === 'tune').map(e => [id(e), ...e.r.map(f)].join(','))),
    held: table(H + 'dj,du,de', out.filter(e => half[e.c] === 'held').map(e => [id(e), ...e.r.map(f)].join(',')))};
}
