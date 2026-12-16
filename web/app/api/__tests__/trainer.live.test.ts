// @vitest-environment node
import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';

// ---------------------------------------------------------------------------
// In-memory stand-in for the challenge, entry and presence tables, driven by
// the SQL text the data layer sends (same approach as trainer.challenges).
// Time comes from Date.now(), which the tests set.
// ---------------------------------------------------------------------------
type Row = Record<string, any>; // eslint-disable-line @typescript-eslint/no-explicit-any
const db = { challenges: [] as Row[], entries: [] as Row[], presence: [] as Row[] };
const clone = <T,>(x: T): T => structuredClone(x);

function fake(strings: TemplateStringsArray, ...v: any[]) { // eslint-disable-line @typescript-eslint/no-explicit-any
  const sql = strings.join('?').replace(/\s+/g, ' ').trim();
  const ok = (rows: unknown[] = []) => Promise.resolve(rows);
  const now = Date.now();
  const challenge = (code: string) => db.challenges.find((c) => c.code === code);
  if (/^(CREATE|ALTER)/.test(sql)) return ok();
  if (sql.includes('count(*)::int AS n FROM trainer_challenges')) return ok([{ n: 0 }]);
  if (sql.includes('INSERT INTO trainer_challenges')) {
    const [code, mode, game, ids, name, id, ip, days] = v;
    db.challenges.push({
      code, mode, game, question_ids: JSON.parse(ids), creator_name: name, creator_id: id, creator_ip: ip, duel: null,
      created_at: new Date(now).toISOString(), expires_at: new Date(now + days * 864e5).toISOString(),
    });
    return ok([{ code }]);
  }
  if (sql.startsWith('WITH up AS ( INSERT INTO trainer_presence')) {
    const [code, pid, name, solo, , , secs] = v;
    const p = db.presence.find((x) => x.code === code && x.player_id === pid);
    if (p) Object.assign(p, { name, solo, seen: now });
    else db.presence.push({ code, player_id: pid, name, solo, seen: now });
    return ok(
      db.presence
        .filter((x) => x.code === code && x.player_id !== pid && now - x.seen < secs * 1000)
        .sort((a, b) => a.name.localeCompare(b.name))
        .map((x) => ({ player_id: x.player_id, name: x.name, solo: x.solo, age_ms: now - x.seen })),
    );
  }
  if (sql.startsWith('SELECT player_id FROM trainer_presence')) {
    const [code, secs] = v;
    return ok(db.presence.filter((x) => x.code === code && now - x.seen < secs * 1000).map((x) => ({ player_id: x.player_id })));
  }
  if (sql.includes("SET duel = jsonb_set(duel, ARRAY['ends'")) {
    const [round, at, code, id] = v;
    const c = challenge(code);
    if (!c?.duel || c.duel.id !== id || c.duel.ends[round] !== undefined) return ok([]);
    c.duel = { ...c.duel, ends: { ...c.duel.ends, [round]: Number(at) } };
    return ok([{ code }]);
  }
  if (sql.includes("coalesce(duel->>'id', '')")) {
    const [duel, code, prev] = v;
    const c = challenge(code);
    if (!c || (c.duel?.id ?? '') !== prev) return ok([]);
    c.duel = JSON.parse(duel);
    return ok([{ code }]);
  }
  if (sql.includes("jsonb_build_object('rematch'")) {
    const [newCode, code, players] = v;
    const c = challenge(code);
    const pid = JSON.parse(players)[0].id;
    if (!c?.duel || !c.duel.players.some((p: Row) => p.id === pid)) return ok([]);
    if (!c.duel.rematch) c.duel = { ...c.duel, rematch: newCode };
    return ok([{ rematch: c.duel.rematch }]);
  }
  if (sql.includes('FROM trainer_challenges WHERE code')) return ok(clone(db.challenges.filter((c) => c.code === v[0])));
  if (sql.includes('FROM trainer_challenge_entries WHERE code')) return ok(clone(db.entries.filter((e) => e.code === v[0])));
  if (sql.includes('INSERT INTO trainer_challenge_entries')) {
    const [code, player_id, name, answers, total, ms, finished] = v;
    if (db.entries.some((e) => e.code === code && e.player_id === player_id)) return ok([]);
    const row = { code, player_id, name, answers: JSON.parse(answers), total, ms, finished, live: sql.includes(', live)'), updated_at: '' };
    db.entries.push(row);
    return ok([clone(row)]);
  }
  if (sql.includes('finished = true')) {
    const [pad, padMs, code, pid, len] = v;
    const e = db.entries.find((x) => x.code === code && x.player_id === pid);
    if (!e || e.answers.length !== len) return ok([]);
    Object.assign(e, { answers: [...e.answers, ...JSON.parse(pad)], ms: e.ms + padMs, finished: true });
    return ok([clone(e)]);
  }
  if (sql.includes('UPDATE trainer_challenge_entries')) {
    const [rec, points, ms, finished, name, code, player, index] = v;
    const e = db.entries.find((x) => x.code === code && x.player_id === player);
    if (!e || e.answers.length !== index) return ok([]);
    Object.assign(e, { answers: [...e.answers, ...JSON.parse(rec)], total: e.total + points, ms: e.ms + ms, finished, name });
    if (sql.includes('live = true')) e.live = true;
    return ok([clone(e)]);
  }
  if (sql.includes('FROM trainer_feedback')) return ok([]);
  throw new Error('unexpected SQL: ' + sql);
}
vi.mock('@neondatabase/serverless', () => ({ neon: () => fake }));

const T0 = Date.UTC(2026, 11, 17, 12);
const ORIGIN = 'https://train.magicflop.com';
const req = (body?: unknown, url = 'http://t/x') =>
  new Request(url, { method: body ? 'POST' : 'GET', headers: { 'content-type': 'application/json', origin: ORIGIN }, body: body ? JSON.stringify(body) : undefined });
const ctx = (code: string) => ({ params: Promise.resolve({ code }) });
const A = 'player-aaaa';
const B = 'player-bbbb';
const C = 'player-cccc';

async function setup() {
  const create = await import('@/app/api/trainer/challenges/route');
  const one = await import('@/app/api/trainer/challenges/[code]/route');
  const answer = await import('@/app/api/trainer/challenges/[code]/answer/route');
  const live = await import('@/app/api/trainer/challenges/[code]/live/route');
  const duel = await import('@/app/api/trainer/challenges/[code]/duel/route');
  const { bank } = await import('@/lib/trainerBank');
  const T = await import('@/lib/trainerDuel');
  const res = await create.POST(req({ mode: 'range_reads', game: 'PLO4', length: 5, name: 'Kunal', playerId: A }));
  const { code } = await res.json();
  return {
    code, T, create, one,
    truth: (i: number) => bank().byId.get(db.challenges[0].question_ids[i])!.answer!,
    checkIn: async (playerId: string, name: string, solo = false) => (await live.POST(req({ playerId, name, solo }), ctx(code))).json(),
    start: (playerId: string, name: string) => duel.POST(req({ playerId, name }), ctx(code)),
    ans: (playerId: string, name: string, index: number, guess: number) =>
      answer.POST(req({ playerId, name, index, guess, ms: 1 }), ctx(code)),
    get: async (playerId: string) => (await one.GET(req(undefined, `http://t/x?playerId=${playerId}`), ctx(code))).json(),
  };
}
const at = (ms: number) => vi.setSystemTime(ms);

describe('live presence and duels', () => {
  beforeEach(() => {
    vi.resetModules();
    db.challenges = [];
    db.entries = [];
    db.presence = [];
    vi.stubEnv('DATABASE_URL', 'postgres://test');
    vi.useFakeTimers({ toFake: ['Date'] });
    at(T0);
  });
  afterEach(() => {
    vi.unstubAllEnvs();
    vi.useRealTimers();
  });

  it('two people on the link see each other in the lobby', async () => {
    const s = await setup();
    await s.checkIn(A, 'Kunal');
    const live = await s.checkIn(B, 'Ravi');
    expect(live.here.map((h: Row) => [h.name, h.status, h.you])).toEqual([['Ravi', 'lobby', true], ['Kunal', 'lobby', false]]);
    expect(live.canStartDuel).toBe(true);
    expect(live.duel).toBeNull();
  });

  it('starting needs two players, and a solo player is never pulled in', async () => {
    const s = await setup();
    await s.checkIn(A, 'Kunal');
    await s.checkIn(B, 'Ravi', true);
    const alone = await s.start(A, 'Kunal');
    expect(alone.status).toBe(409);
    expect((await alone.json()).error).toBe('Need at least 2 players in the lobby');
    await s.checkIn(C, 'Ann');
    const r = await s.start(A, 'Kunal');
    expect(r.status).toBe(201);
    const body = await r.json();
    expect(body.duel).toMatchObject({ phase: 'countdown', youPlay: true, startAt: T0 + s.T.COUNTDOWN_MS });
    expect(body.duel.players.map((p: Row) => p.name)).toEqual(['Kunal', 'Ann']);
  });

  it('only one duel at a time', async () => {
    const s = await setup();
    await s.checkIn(A, 'Kunal');
    await s.checkIn(B, 'Ravi');
    expect((await s.start(A, 'Kunal')).status).toBe(201);
    const again = await s.start(B, 'Ravi');
    expect(again.status).toBe(409);
    expect((await again.json()).error).toBe('A live duel is already running');
  });

  it('two Start presses at the same moment make exactly one duel', async () => {
    const s = await setup();
    await s.checkIn(A, 'Kunal');
    await s.checkIn(B, 'Ravi');
    const [a, b] = await Promise.all([s.start(A, 'Kunal'), s.start(B, 'Ravi')]);
    expect([a.status, b.status].sort()).toEqual([201, 409]);
    const [won, lost] = a.status === 201 ? [a, b] : [b, a];
    expect((await lost.json()).error).toBe('Someone just started a duel');
    expect((await won.json()).duel.id).toBe(db.challenges[0].duel.id);
  });

  it('a player who closes the tab mid-round is waited for about 5 s, not the full 30 s', async () => {
    const s = await setup();
    await s.checkIn(A, 'Kunal');
    await s.checkIn(B, 'Ravi');
    await s.start(A, 'Kunal');
    const q0 = T0 + s.T.COUNTDOWN_MS;
    at(q0 + 500);
    await s.checkIn(A, 'Kunal');
    await s.checkIn(B, 'Ravi'); // Ravi's last check-in: then he closes the tab
    at(q0 + 1000);
    await s.ans(A, 'Kunal', 0, 10);
    expect(db.challenges[0].duel.ends['0']).toBeUndefined(); // Ravi could still answer
    const gone = q0 + 500 + s.T.ACTIVE_MS + 100;
    at(gone);
    const kunal = await s.checkIn(A, 'Kunal');
    expect(db.challenges[0].duel.ends['0']).toBe(gone);
    expect(kunal.duel).toMatchObject({ phase: 'reveal', round: 0 });
  });

  it("an answer for the round that just ended is refused during its reveal", async () => {
    const s = await setup();
    await s.checkIn(A, 'Kunal');
    await s.checkIn(B, 'Ravi');
    await s.start(A, 'Kunal');
    const t = T0 + s.T.COUNTDOWN_MS + s.T.ACTIVE_MS + 500; // Ravi went quiet at T0
    at(t);
    await s.checkIn(A, 'Kunal');
    await s.ans(A, 'Kunal', 0, 10);
    expect(db.challenges[0].duel.ends['0']).toBe(t);
    at(t + 1000); // the reveal: Ravi is back and sees the answer
    await s.checkIn(B, 'Ravi');
    const late = await s.ans(B, 'Ravi', 0, s.truth(0));
    expect(late.status).toBe(409);
    expect((await late.json()).error).toBe("Time's up");
    expect(db.entries.some((e) => e.player_id === B)).toBe(false);
  });

  it("a solo player can't see a question's answer before the duel reveals it", async () => {
    const s = await setup();
    await s.checkIn(A, 'Kunal');
    await s.checkIn(B, 'Ravi');
    await s.start(A, 'Kunal');
    await s.checkIn(C, 'Ann', true);
    const early = await s.ans(C, 'Ann', 0, 10); // countdown
    expect(early.status).toBe(409);
    expect((await early.json()).reveal).toBeUndefined();
    const q0 = T0 + s.T.COUNTDOWN_MS + 1000;
    at(q0);
    expect((await s.ans(C, 'Ann', 0, 10)).status).toBe(409); // duel players still thinking
    await s.checkIn(A, 'Kunal');
    await s.checkIn(B, 'Ravi');
    await s.ans(A, 'Kunal', 0, 10);
    await s.ans(B, 'Ravi', 0, 10); // round 0 revealed
    const r = await s.ans(C, 'Ann', 0, 10);
    expect(r.status).toBe(200);
    expect((await r.json()).reveal.answer).toBe(s.truth(0));
  });

  it('no duel when the challenge ends within 10 minutes', async () => {
    const s = await setup();
    db.challenges[0].expires_at = new Date(T0 + 5 * 60_000).toISOString();
    await s.checkIn(A, 'Kunal');
    await s.checkIn(B, 'Ravi');
    const r = await s.start(A, 'Kunal');
    expect(r.status).toBe(409);
    expect((await r.json()).error).toBe('This challenge ends too soon for a duel');
  });

  it('plays a round in lockstep and reveals only when it ends', async () => {
    const s = await setup();
    await s.checkIn(A, 'Kunal');
    await s.checkIn(B, 'Ravi');
    await s.start(A, 'Kunal');
    expect((await s.ans(A, 'Kunal', 0, 10)).status).toBe(409); // countdown: not yet

    const q0 = T0 + s.T.COUNTDOWN_MS + 2000;
    at(q0);
    await s.checkIn(A, 'Kunal');
    await s.checkIn(B, 'Ravi');
    const r = await s.ans(A, 'Kunal', 0, s.truth(0));
    expect(r.status).toBe(200);
    const body = await r.json();
    expect(body).toEqual({ locked: true, answered: 1 });

    // While Ravi is still answering: no reveal anywhere, not even in Kunal's own GET.
    const mine = await s.get(A);
    expect(mine.me.answers).toHaveLength(0);
    expect(mine.leaderboard[0]).toMatchObject({ total: 0, grid: [] });
    const ravi = await s.checkIn(B, 'Ravi');
    expect(ravi.duel).toMatchObject({ phase: 'question', round: 0 });
    expect(ravi.duel.players.map((p: Row) => p.locked)).toEqual([true, false]);
    expect(ravi.duel.reveal).toBeUndefined();

    // Ravi answers: everyone still here has answered, so the round ends now.
    expect((await s.ans(B, 'Ravi', 0, 99)).status).toBe(200);
    expect(db.challenges[0].duel.ends['0']).toBe(q0);
    const kunal = await s.checkIn(A, 'Kunal');
    expect(kunal.duel).toMatchObject({ phase: 'reveal', round: 0 });
    expect(kunal.duel.reveal.answer).toBe(s.truth(0));
    expect(kunal.duel.reveal.guesses).toEqual([
      { name: 'Kunal', you: true, guess: s.truth(0), points: 100 },
      { name: 'Ravi', you: false, guess: 99, points: 0 },
    ]);
    const watcher = await s.checkIn(C, 'Ann');
    expect(watcher.duel.youPlay).toBe(false);
    expect(watcher.duel.reveal).toBeUndefined();

    const late = await s.ans(A, 'Kunal', 0, 5);
    expect(late.status).toBe(409);
    expect((await late.json()).error).toBe('Already answered');
  });

  it("doesn't wait for a player who left; missed rounds score 0 when they come back", async () => {
    const s = await setup();
    await s.checkIn(A, 'Kunal');
    await s.checkIn(B, 'Ravi');
    await s.start(A, 'Kunal');
    // Ravi's last check-in was at T0; by now he's no longer active.
    let t = T0 + s.T.COUNTDOWN_MS + s.T.ACTIVE_MS + 500;
    at(t);
    await s.checkIn(A, 'Kunal');
    await s.ans(A, 'Kunal', 0, 10);
    expect(db.challenges[0].duel.ends['0']).toBe(t);
    t += s.T.REVEAL_MS + 1000; // round 1
    at(t);
    await s.checkIn(A, 'Kunal');
    await s.ans(A, 'Kunal', 1, 10);
    t += s.T.REVEAL_MS + 1000; // round 2: Ravi is back
    at(t);
    await s.checkIn(B, 'Ravi');
    const late = await s.ans(B, 'Ravi', 1, 10);
    expect((await late.json()).error).toBe("Time's up");
    expect((await s.ans(B, 'Ravi', 2, 10)).status).toBe(200);
    const ravi = db.entries.find((e) => e.player_id === B)!;
    expect(ravi.answers.map((a: Row) => [a.i, a.guess, a.points, !!a.missed])).toEqual([
      [0, null, 0, true],
      [1, null, 0, true],
      [2, 10, expect.any(Number), false],
    ]);
    expect(ravi.live).toBe(true);
  });

  it('finishes everyone when the duel is over and tags the scores live', async () => {
    const s = await setup();
    await s.checkIn(A, 'Kunal');
    await s.checkIn(B, 'Ravi');
    await s.start(A, 'Kunal');
    at(T0 + s.T.COUNTDOWN_MS + 1000);
    await s.ans(A, 'Kunal', 0, s.truth(0));
    at(T0 + s.T.COUNTDOWN_MS + 5 * (s.T.QUESTION_MS + s.T.REVEAL_MS) + 1);
    const live = await s.checkIn(A, 'Kunal');
    expect(live.duel.phase).toBe('done');
    const kunal = db.entries.find((e) => e.player_id === A)!;
    expect(kunal.answers).toHaveLength(5);
    expect(kunal.finished).toBe(true);
    const d = await s.get(B);
    expect(d.leaderboard).toEqual([expect.objectContaining({ name: 'Kunal', rank: 1, total: 100, live: true, finished: true })]);
    expect(live.here.find((h: Row) => h.you).status).toBe('done');
  });

  it("after the duel, its players can't add answers for rounds they missed", async () => {
    const s = await setup();
    await s.checkIn(A, 'Kunal');
    await s.checkIn(B, 'Ravi');
    await s.start(A, 'Kunal');
    at(T0 + s.T.COUNTDOWN_MS + 1000);
    await s.ans(A, 'Kunal', 0, s.truth(0));
    at(T0 + s.T.COUNTDOWN_MS + 5 * (s.T.QUESTION_MS + s.T.REVEAL_MS) + 1); // done, nobody has polled since
    const late = await s.ans(A, 'Kunal', 1, s.truth(1));
    expect(late.status).toBe(409);
    const kunal = db.entries.find((e) => e.player_id === A)!;
    expect(kunal.total).toBe(100);
    expect(kunal.answers.slice(1).every((a: Row) => a.missed)).toBe(true);
    expect(kunal.finished).toBe(true);
    // Ravi watched every reveal without answering: no solo replay afterwards either.
    expect((await s.ans(B, 'Ravi', 0, s.truth(0))).status).toBe(409);
    expect(db.entries.some((e) => e.player_id === B)).toBe(false);
  });

  it("a duel's players aren't pulled into the next duel on the same link", async () => {
    const s = await setup();
    await s.checkIn(A, 'Kunal');
    await s.checkIn(B, 'Ravi');
    await s.start(A, 'Kunal');
    at(T0 + s.T.COUNTDOWN_MS + 5 * (s.T.QUESTION_MS + s.T.REVEAL_MS) + 1);
    await s.checkIn(B, 'Ravi');
    await s.checkIn(C, 'Ann');
    await s.checkIn('player-dddd', 'Dev');
    const again = await s.start(B, 'Ravi');
    expect((await again.json()).error).toBe("You've already played this challenge");
    const r = await s.start(C, 'Ann');
    expect(r.status).toBe(201);
    expect((await r.json()).duel.players.map((p: Row) => p.name)).toEqual(['Ann', 'Dev']);
  });

  it('two rematch taps land on the same new challenge', async () => {
    const s = await setup();
    await s.checkIn(A, 'Kunal');
    await s.checkIn(B, 'Ravi');
    await s.start(A, 'Kunal');
    at(T0 + s.T.COUNTDOWN_MS + 5 * (s.T.QUESTION_MS + s.T.REVEAL_MS) + 1);
    const body = (playerId: string, name: string) => ({ mode: 'range_reads', game: 'PLO4', length: 5, name, playerId, rematchOf: s.code });
    const first = await (await s.create.POST(req(body(A, 'Kunal')))).json();
    const second = await (await s.create.POST(req(body(B, 'Ravi')))).json();
    expect(second.code).toBe(first.code);
  });

  it('a rematch is recorded on the finished duel for the others to join', async () => {
    const s = await setup();
    await s.checkIn(A, 'Kunal');
    await s.checkIn(B, 'Ravi');
    await s.start(A, 'Kunal');
    at(T0 + s.T.COUNTDOWN_MS + 5 * (s.T.QUESTION_MS + s.T.REVEAL_MS) + 1);
    const r = await s.create.POST(req({ mode: 'range_reads', game: 'PLO4', length: 5, name: 'Kunal', playerId: A, rematchOf: s.code }));
    const { code: next } = await r.json();
    expect(next).not.toBe(s.code);
    const ravi = await s.checkIn(B, 'Ravi');
    expect(ravi.duel.rematch).toBe(next);
  });
});
