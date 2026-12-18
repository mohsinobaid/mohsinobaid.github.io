// PoE2 Trade Tracker. Sessions live in Supabase when the page has a
// project URL and key, otherwise in this browser's localStorage.

const SUPABASE = 'https://cdn.jsdelivr.net/npm/@supabase/supabase-js@2.120.1/+esm';
// [id, name, picture, tier]. The game reuses one picture for every tier of
// Exalted and Chaos Orbs, so those show their tier number too.
const ORBS = [
  ['exalted', 'Exalted Orb', 'exalted', 1],
  ['exalted-2', 'Greater Exalted Orb', 'exalted', 2],
  ['exalted-3', 'Perfect Exalted Orb', 'exalted', 3],
  ['chaos', 'Chaos Orb', 'chaos', 1],
  ['chaos-2', 'Greater Chaos Orb', 'chaos', 2],
  ['chaos-3', 'Perfect Chaos Orb', 'chaos', 3],
  ['divine', 'Divine Orb', 'divine'],
  ['fracturing', 'Fracturing Orb', 'fracturing'],
  ['annulment', 'Orb of Annulment', 'annulment'],
  ['chance', 'Orb of Chance', 'chance'],
  ['greater-jewellers', "Greater Jeweller's Orb", 'greater-jewellers'],
  ['perfect-jewellers', "Perfect Jeweller's Orb", 'perfect-jewellers'],
];
const ORB_NAME = Object.fromEntries(ORBS);
const ALPHABET = 'ABCDEFGHJKLMNPQRSTUVWXYZ23456789'; // no I, O, 0 or 1
const CODE_RE = /^[A-HJ-NP-Z2-9]{6}$/;
const LOG_LIMIT = 50;
const LAST_KEY = 'poe2tracker:last';

const $ = (id) => document.getElementById('poe-' + id);
const root = document.getElementById('poe');

// ---------- helpers ----------

function randomInt(n) {
  // Rejection sampling, so every player has exactly the same chance.
  const limit = Math.floor(2 ** 32 / n) * n;
  const buf = new Uint32Array(1);
  do crypto.getRandomValues(buf); while (buf[0] >= limit);
  return buf[0] % n;
}
const randomId = (len) => Array.from({ length: len }, () => ALPHABET[randomInt(32)]).join('');

function h(tag, props, ...children) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(props || {})) {
    if (k in el) el[k] = v; else el.setAttribute(k, v);
  }
  el.append(...children.filter((c) => c != null));
  return el;
}

function showError(message) {
  $('error').textContent = message || '';
  $('error').hidden = !message;
}

// ---------- session rules (each takes the session and edits it) ----------

const playerList = (s) => Object.entries(s.players || {})
  .map(([id, p]) => ({ id, ...p }))
  .sort((a, b) => a.at - b.at || (a.id < b.id ? -1 : 1));

// Players marked away are left out of rolls and don't count towards a full round.
const activeList = (s) => playerList(s).filter((p) => !p.away);
const received = (s, orb) => (s.orbs && s.orbs[orb] && s.orbs[orb].got) || {};
const missing = (s, orb) => activeList(s).filter((p) => !received(s, orb)[p.id]);

// Splits 1-100 evenly between the players who can win the next roll. Numbers
// left over (100 with three players) belong to nobody and are rerolled.
function allocate(s, orb) {
  const left = missing(s, orb);
  const pool = left.length ? left : activeList(s);
  const size = Math.floor(100 / pool.length);
  return pool.map((p, i) => ({ id: p.id, name: p.name, from: i * size + 1, to: (i + 1) * size }));
}
const holder = (ranges, number) => ranges.find((x) => number >= x.from && number <= x.to);

function cleanName(s, raw) {
  const name = raw.trim().replace(/\s+/g, ' ').slice(0, 24);
  if (!name) throw new Error('Enter a player name.');
  if (playerList(s).some((p) => p.name.toLowerCase() === name.toLowerCase())) {
    throw new Error(`${name} is already in the list.`);
  }
  return name;
}

function addPlayer(s, raw) {
  if (playerList(s).length >= 100) throw new Error('A session can have up to 100 players.');
  const name = cleanName(s, raw);
  const newest = Math.max(0, ...playerList(s).map((p) => p.at));
  s.players = { ...s.players, [randomId(8)]: { name, at: Math.max(Date.now(), newest + 1) } };
}

function removePlayer(s, id) {
  if (playerList(s).length <= 2) throw new Error('A session needs at least two players.');
  if (!s.players[id].away && activeList(s).length <= 1) throw new Error('At least one player must be here.');
  delete s.players[id];
  if (s.counts) delete s.counts[id];
  for (const [orb] of ORBS) delete received(s, orb)[id];
}

function setAway(s, id, away) {
  const player = s.players[id];
  if (!player) throw new Error('That player is no longer in the session.');
  if (away && !player.away && activeList(s).length <= 1) throw new Error('At least one player must be here.');
  if (away) player.away = true; else delete player.away;
}

// How many of each orb every player has received this session.
function count(s, pid, orb, change) {
  const mine = { ...(s.counts && s.counts[pid]) };
  mine[orb] = (mine[orb] || 0) + change;
  if (mine[orb] <= 0) delete mine[orb];
  s.counts = { ...s.counts, [pid]: mine };
}

function award(s, orb, pid, how, rolled) {
  const player = s.players && s.players[pid];
  if (!player) throw new Error('That player is no longer in the session.');
  const prev = received(s, orb);
  const got = missing(s, orb).length ? { ...prev } : {}; // everyone has it: new round
  const at = Date.now();
  got[pid] = at;
  s.orbs = { ...s.orbs, [orb]: { got } };
  count(s, pid, orb, 1);
  s.log = [{ id: randomId(8), orb, pid, name: player.name, how, at, prev, counted: true, ...rolled }, ...(s.log || [])].slice(0, LOG_LIMIT);
}

function roll(s, orb) {
  const ranges = allocate(s, orb);
  if (ranges.length === 1) return award(s, orb, ranges[0].id, 'roll'); // only one player left
  let number;
  let won;
  do {
    number = randomInt(100) + 1;
    won = holder(ranges, number);
  } while (!won);
  award(s, orb, won.id, 'roll', { number, from: won.from, to: won.to });
}

// Once everyone has an orb, clearing it starts a new round.
function clear(s, orb) {
  const prev = received(s, orb);
  if (missing(s, orb).length) throw new Error('Someone else just changed this orb. Check it and try again.');
  s.orbs = { ...s.orbs, [orb]: { got: {} } };
  s.log = [{ id: randomId(8), orb, how: 'clear', at: Date.now(), prev }, ...(s.log || [])].slice(0, LOG_LIMIT);
}

function undo(s, expectedId) {
  const [last, ...rest] = s.log || [];
  if (!last || last.id !== expectedId) throw new Error('Someone else just changed the session. Check the history and try again.');
  const got = Object.fromEntries(Object.entries(last.prev || {}).filter(([id]) => s.players[id]));
  s.orbs = { ...s.orbs, [last.orb]: { got } };
  if (last.counted && s.players[last.pid]) count(s, last.pid, last.orb, -1);
  s.log = rest;
}

// ---------- storage: both stores offer create, update and watch ----------

function localStore() {
  const key = (code) => 'poe2tracker:session:' + code;
  const read = (code) => JSON.parse(localStorage.getItem(key(code)));
  let notify = () => {};
  return {
    live: false,
    async create(code, session) { localStorage.setItem(key(code), JSON.stringify(session)); },
    async update(code, change) {
      const s = read(code);
      if (!s) throw new Error('This session no longer exists.');
      change(s);
      localStorage.setItem(key(code), JSON.stringify(s));
      notify();
    },
    watch(code, onData, onStatus) {
      const onStorage = (e) => { if (e.key === key(code)) notify(); };
      notify = () => onData(read(code));
      addEventListener('storage', onStorage);
      onStatus(true);
      notify();
      return () => { removeEventListener('storage', onStorage); notify = () => {}; };
    },
  };
}

async function supabaseStore(url, key) {
  const { createClient } = await import(SUPABASE);
  const client = createClient(url, key, { auth: { persistSession: false, autoRefreshToken: false } });
  let publish = () => {};

  async function call(fn, args) {
    const { data, error } = await client.rpc(fn, args);
    if (error) throw new Error(error.message || 'The database could not be reached.');
    return data;
  }
  const load = (code) => call('poe2_load', { p_code: code });
  const save = (code, version, data) => call('poe2_save', { p_code: code, p_version: version, p_data: data });

  return {
    live: true,
    async create(code, session) {
      if (!await save(code, 0, session)) throw new Error('That code is taken. Try again.');
    },
    async update(code, change) {
      // Saving fails if someone else saved first, so reload and reapply.
      for (let attempt = 0; attempt < 8; attempt++) {
        const row = await load(code);
        if (!row) throw new Error('This session no longer exists.');
        change(row.data);
        if (await save(code, row.version, row.data)) {
          publish(code, { version: row.version + 1, data: row.data });
          return;
        }
      }
      throw new Error('The session is busy. Try again.');
    },
    watch(code, onData, onStatus, onError) {
      let shown = 0;
      let stopped = false;
      const show = (row) => {
        if (stopped || (row && row.version <= shown)) return; // replies can arrive out of order
        if (row) shown = row.version;
        onData(row && row.data);
      };
      const refresh = () => load(code).then(show, (e) => { if (!stopped && !shown) onError(e); });
      publish = (changed, row) => { if (changed === code) show(row); };
      const onVisible = () => { if (!document.hidden) refresh(); };
      document.addEventListener('visibilitychange', onVisible);
      const channel = client.channel('poe2:' + code)
        .on('broadcast', { event: 'changed' }, refresh)
        .subscribe((status) => {
          if (stopped) return;
          onStatus(status === 'SUBSCRIBED');
          if (status === 'SUBSCRIBED') refresh(); // catch up on anything missed
        });
      refresh();
      return () => {
        stopped = true;
        publish = () => {};
        document.removeEventListener('visibilitychange', onVisible);
        client.removeChannel(channel);
      };
    },
  };
}

// ---------- app ----------

let store;
let code = null;
let session = null;
let online = false;
let busy = false;
let stopWatching = () => {};
let incoming = []; // updates waiting for the current roll animation to finish
let rolling = null; // { orb, number } while the numbers are spinning
let drafts = { players: {} };
let armedRemoval = null;

async function act(change) {
  if (busy) return false;
  busy = true;
  showError();
  render();
  try {
    await store.update(code, change);
    return true;
  } catch (e) {
    showError(e.message);
    return false;
  } finally {
    busy = false;
    render();
  }
}

function ago(time) {
  const min = Math.floor((Date.now() - time) / 60000);
  if (min < 1) return 'just now';
  if (min < 60) return `${min} min ago`;
  if (min < 1440) return `${Math.floor(min / 60)} h ago`;
  return new Date(time).toLocaleDateString();
}

function orbCard([orb, name, picture, tier]) {
  const players = playerList(session);
  const here = activeList(session);
  const left = missing(session, orb);
  const got = received(session, orb);
  const last = (session.log || []).find((e) => e.orb === orb && e.how !== 'clear');
  const full = !left.length;
  const off = busy || !online || !!rolling;
  const ranges = allocate(session, orb);
  const top = ranges[ranges.length - 1].to;
  const spin = rolling && rolling.orb === orb ? rolling : null;
  const state = left.length === here.length ? 'No one has received this yet.'
    : left.length ? `${here.length - left.length} of ${here.length} received`
      : 'Everyone has one.';

  return h('article', { className: 'poe-card', 'data-orb': orb },
    h('div', { className: 'poe-card-head' },
      h('span', { className: 'poe-icon' },
        h('img', { src: `${root.dataset.img}${picture}.png`, alt: '' }),
        tier ? h('span', { className: 'poe-tier', 'aria-hidden': 'true' }, tier) : null),
      h('div', {},
        h('h3', {}, name),
        h('p', { className: 'poe-last' }, last ? h('span', {}, 'Last: ', h('strong', {}, last.name), `, ${ago(last.at)}`) : 'Last: nobody'))),
    h('p', { className: 'poe-state' }, state),
    h('div', { className: 'poe-picks', role: 'group', 'aria-label': `Who picked up ${name}?` },
      ...players.map((p) => {
        const range = ranges.find((x) => x.id === p.id);
        return h('button', {
        type: 'button',
        className: 'poe-pick' + (got[p.id] ? ' is-got' : '') + (p.away ? ' is-away' : ''),
        disabled: off,
        title: `Record that ${p.name} picked this up`,
        'data-key': `${orb}/${p.id}`,
        onclick: () => act((s) => award(s, orb, p.id, 'pickup')),
      }, (got[p.id] ? '✓ ' : '') + p.name,
      p.away ? h('span', { className: 'poe-range' }, 'away') : null,
      range && ranges.length > 1 && !full ? h('span', { className: 'poe-range', 'data-from': range.from, 'data-to': range.to }, `${range.from}–${range.to}`) : null);
      }),
      top < 100 && !full ? h('span', { className: 'poe-reroll' }, top === 99 ? '100 rerolls' : `${top + 1}–100 reroll`) : null),
    h('div', { className: 'poe-roll' + (spin ? ' is-rolling' : '') },
      h('span', { className: 'poe-number', 'aria-hidden': String(!!spin) }, spin ? spin.number : (last && last.number) || '–'),
      h('span', {}, spin ? 'Rolling…'
        : last && last.number ? `${last.name} won with ${last.from}–${last.to}`
          : last && last.how === 'roll' ? `${last.name} was the only one left` : 'Rolls a number from 1 to 100')),
    h('button', {
      type: 'button', className: 'poe-btn poe-primary', disabled: off, 'data-key': `${orb}/roll`,
      onclick: () => act((s) => (full ? clear(s, orb) : roll(s, orb))),
    }, full ? 'Clear' : left.length === 1 ? `Give to ${left[0].name}` : 'Pick a random player'));
}

function renderPlayers(target, players, onRemove, canRemove, onAway) {
  target.replaceChildren(...players.map((p) => {
    const armed = armedRemoval === p.id;
    return h('li', { className: p.away ? 'is-away' : '' }, p.name, p.away ? h('span', { className: 'poe-range' }, 'away') : null, onAway ? h('button', {
      type: 'button',
      className: 'poe-away',
      disabled: busy || !online || !!rolling,
      'aria-label': p.away ? `Mark ${p.name} as back` : `Mark ${p.name} as away`,
      title: p.away ? 'Include them in rolls again' : 'Leave them out of rolls',
      'data-key': `away/${p.id}`,
      onclick: () => onAway(p.id, !p.away),
    }, p.away ? 'Back' : 'Away') : null, canRemove ? h('button', {
      type: 'button',
      className: 'poe-remove',
      'aria-label': armed ? `Confirm removing ${p.name}` : `Remove ${p.name}`,
      'data-key': `remove/${p.id}`,
      onclick: () => onRemove(p.id),
    }, armed ? 'Remove?' : '×') : null);
  }));
}

function renderTotals() {
  const counts = session.counts || {};
  $('totals').replaceChildren(...playerList(session).map((p) => {
    const mine = counts[p.id] || {};
    const owned = ORBS.filter(([orb]) => mine[orb]);
    const total = owned.reduce((sum, [orb]) => sum + mine[orb], 0);
    return h('li', {},
      h('span', { className: 'poe-total-name' }, h('strong', {}, p.name), ` ${total} ${total === 1 ? 'orb' : 'orbs'}`),
      h('span', { className: 'poe-total-orbs' }, ...(owned.length ? owned.map(([orb, name, picture, tier]) => h('span', {
        className: 'poe-total', title: `${name}: ${mine[orb]}`,
      }, h('span', { className: 'poe-icon' },
        h('img', { src: `${root.dataset.img}${picture}.png`, alt: name }),
        tier ? h('span', { className: 'poe-tier', 'aria-hidden': 'true' }, tier) : null), `×${mine[orb]}`)) : [h('span', { className: 'poe-hint' }, 'Nothing yet')])));
  }));
}

function renderHome() {
  const players = playerList(drafts);
  renderPlayers($('drafts'), players, (id) => { delete drafts.players[id]; renderHome(); }, true);
  $('create-btn').disabled = busy || players.length < 2;
  const last = localStorage.getItem(LAST_KEY);
  $('resume').hidden = !last;
  $('resume').textContent = `Resume ${last}`;
}

function render() {
  $('home').hidden = !!code;
  $('session').hidden = !session;
  $('loading').hidden = !code || !!session;
  if (!code) return renderHome();
  if (!session) return;

  const focused = document.activeElement && document.activeElement.dataset.key;
  const log = session.log || [];
  $('session-code').textContent = code;
  $('status').textContent = !store.live ? 'Saved on this device only' : online ? 'Live' : 'Reconnecting…';
  $('status').className = online ? 'is-on' : 'is-off';
  $('copy').hidden = !store.live;
  renderPlayers($('players'), playerList(session), (id) => {
    if (armedRemoval !== id) { armedRemoval = id; return render(); }
    armedRemoval = null;
    act((s) => removePlayer(s, id));
  }, playerList(session).length > 2, (id, away) => act((s) => setAway(s, id, away)));
  $('grid').replaceChildren(...ORBS.map(orbCard));
  renderTotals();
  $('undo').disabled = busy || !online || !!rolling || !log.length;
  $('log').replaceChildren(...(log.length ? log.map((e) => e.how === 'clear'
    ? h('li', {}, `${ORB_NAME[e.orb]} cleared for a new round`, h('time', {}, ago(e.at)))
    : h('li', {},
    h('strong', {}, e.name), ` ${e.how === 'roll' ? 'won' : 'picked up'} ${ORB_NAME[e.orb]}${e.number ? ` (rolled ${e.number})` : ''}`,
    h('time', {}, ago(e.at)))) : [h('li', {}, 'Nothing yet. Pickups and rolls appear here.')]));
  if (rolling) paintRoll();
  if (focused) {
    const again = root.querySelector(`[data-key="${focused}"]`);
    if (again) again.focus();
  }
}

const wait = (ms) => new Promise((done) => setTimeout(done, ms));

// Updates the spinning number and highlights whoever holds it.
function paintRoll() {
  const card = root.querySelector(`[data-orb="${rolling.orb}"]`);
  card.querySelector('.poe-number').textContent = rolling.number;
  for (const el of card.querySelectorAll('.poe-range')) {
    const hit = rolling.number >= +el.dataset.from && rolling.number <= +el.dataset.to;
    el.parentElement.classList.toggle('is-hit', hit);
  }
}

async function spinTo(event, active) {
  const length = 2400;
  // With reduced motion on, the numbers still change but without rapid flicker.
  const fastest = matchMedia('(prefers-reduced-motion: reduce)').matches ? 200 : 45;
  const start = performance.now();
  for (let t = 0; t < 1 && active(); t = (performance.now() - start) / length) {
    let number;
    do number = randomInt(100) + 1; while (number === rolling.number);
    rolling.number = number;
    paintRoll();
    await wait(fastest + 260 * t ** 3); // slows down towards the end
  }
  if (!active()) return;
  rolling.number = event.number;
  paintRoll();
  await wait(900);
}

// Every device gets here for every change, so everyone sees the same roll.
async function receive(data) {
  incoming.push(data);
  if (rolling) return;
  while (incoming.length) {
    const next = incoming.shift();
    const newest = (next.log || [])[0];
    const fresh = session && newest && !(session.log || []).some((e) => e.id === newest.id);
    if (fresh && newest.number && !document.hidden && ORBS.some(([id]) => id === newest.orb)) {
      // Show the session as it was just before this roll until the number lands.
      const before = structuredClone(next);
      undo(before, newest.id);
      session = before;
      const mine = rolling = { orb: newest.orb, number: 0 };
      $('result').textContent = '';
      render();
      await spinTo(newest, () => rolling === mine);
      if (rolling !== mine) return; // left or switched session
      rolling = null;
    }
    session = next;
    render();
    $('result').textContent = !fresh ? '' : newest.how === 'clear' ? `${ORB_NAME[newest.orb]} cleared`
      : newest.number
      ? `${newest.name} wins the ${ORB_NAME[newest.orb]} with ${newest.number}`
      : `${newest.name} ${newest.how === 'roll' ? 'gets' : 'picked up'} the ${ORB_NAME[newest.orb]}`;
    const card = fresh && root.querySelector(`[data-orb="${newest.orb}"]`);
    if (card) card.classList.add('is-new');
  }
}

function open(next) {
  stopWatching();
  stopWatching = () => {};
  code = next;
  session = null;
  incoming = [];
  rolling = null;
  armedRemoval = null;
  online = false;
  $('result').textContent = '';
  if (code) {
    const opened = code;
    const fail = (message, forget) => {
      if (forget && localStorage.getItem(LAST_KEY) === opened) localStorage.removeItem(LAST_KEY);
      history.replaceState(null, '', location.pathname);
      open(null);
      showError(message);
    };
    stopWatching = store.watch(opened, (data) => {
      if (code !== opened) return;
      // Deferred so a missing session can't call open() before watch() returns.
      if (!data) return void setTimeout(() => code === opened && fail(`Session ${opened} was not found.`, true));
      localStorage.setItem(LAST_KEY, opened);
      receive(data);
    }, (on) => { online = on; render(); }, (e) => fail('Could not load the session: ' + e.message));
  }
  render();
}

function route() {
  const wanted = location.hash.slice(1).toUpperCase();
  showError();
  if (wanted && !CODE_RE.test(wanted)) {
    open(null);
    showError('That session code is not valid. Codes have six letters and numbers.');
  } else if ((wanted || null) !== code || !wanted) open(wanted || null);
}

function addDraft() {
  try {
    addPlayer(drafts, $('new-player').value);
    $('new-player').value = '';
    showError();
  } catch (e) { showError(e.message); }
  renderHome();
  $('new-player').focus();
}

$('add-draft').onclick = addDraft;
$('new-player').onkeydown = (e) => { if (e.key === 'Enter') { e.preventDefault(); addDraft(); } };

$('create').onsubmit = async (e) => {
  e.preventDefault();
  if (busy || playerList(drafts).length < 2) return;
  busy = true;
  renderHome();
  try {
    const fresh = randomId(6);
    await store.create(fresh, { created: Date.now(), players: drafts.players });
    drafts = { players: {} };
    location.hash = fresh;
  } catch (err) {
    showError('Could not create the session: ' + err.message);
  } finally {
    busy = false;
    render();
  }
};

$('join').onsubmit = (e) => {
  e.preventDefault();
  const wanted = $('code').value.trim().toUpperCase();
  if (CODE_RE.test(wanted)) location.hash = wanted;
  else showError('That session code is not valid. Codes have six letters and numbers.');
};
$('resume').onclick = () => { location.hash = localStorage.getItem(LAST_KEY); };
$('leave').onclick = () => { location.hash = ''; };
$('undo').onclick = () => {
  const id = session.log[0].id;
  act((s) => undo(s, id));
};
$('copy').onclick = async () => {
  try {
    await navigator.clipboard.writeText(location.href);
    $('copy').textContent = 'Link copied';
  } catch { $('copy').textContent = 'Copy the address bar'; }
  setTimeout(() => { $('copy').textContent = 'Copy invite link'; }, 2000);
};
$('add').onsubmit = async (e) => {
  e.preventDefault();
  const name = $('add-name').value;
  if (await act((s) => addPlayer(s, name))) $('add-name').value = '';
};

try {
  const { url, key } = root.dataset;
  store = url && key ? await supabaseStore(url, key) : localStore();
  $('lede').textContent = store.live
    ? 'Create a session, then share the link so everyone sees the same tracker.'
    : 'Create a session to start tracking. It is saved in this browser.';
  addEventListener('hashchange', route);
  setInterval(() => { if (session && !busy && !rolling) render(); }, 60000); // keep "min ago" current
  route();
} catch (e) {
  $('loading').hidden = true;
  showError('The tracker could not load. Check your connection and refresh.');
  console.error(e);
}
