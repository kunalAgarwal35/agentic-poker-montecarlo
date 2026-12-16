// @vitest-environment node
import { describe, it, expect } from 'vitest';
import {
  duelClock, shouldEndEarly, maskOpenRound, liveState, eligible,
  COUNTDOWN_MS, QUESTION_MS, REVEAL_MS, type Duel, type Present,
} from '@/lib/trainerDuel';
import type { AnswerRecord, Challenge, Entry } from '@/lib/trainerChallenges';
import { bank } from '@/lib/trainerBank';

// Pure duel logic: the clock, when a round may end early, what each viewer sees.

const T0 = 1_000_000_000;
const Q = QUESTION_MS;
const R = REVEAL_MS;
const duel = (over: Partial<Duel> = {}): Duel => ({
  id: 'd1', startAt: T0, hostId: 'pa', ends: {},
  players: [{ id: 'pa', name: 'Kunal' }, { id: 'pb', name: 'Ravi' }],
  ...over,
});
const ids = bank().all.filter((q) => q.mode === 'range_reads' && q.game === 'PLO4').slice(0, 3).map((q) => q.id);
const challenge = (d: Duel | null, expiresAt = T0 + 7 * 864e5): Challenge => ({
  code: 'ABCDEF', mode: 'range_reads', game: 'PLO4', question_ids: ids, creator_name: 'Kunal', creator_id: 'pa',
  created_at: '', expires_at: new Date(expiresAt).toISOString(), duel: d,
});
const rec = (i: number, points = 100, at?: number): AnswerRecord => ({ i, guess: 10, points, ms: 1000, ...(at !== undefined ? { at } : {}) });
const entry = (id: string, name: string, answers: AnswerRecord[], extra: Partial<Entry> = {}): Entry => ({
  player_id: id, name, answers, total: answers.reduce((s, a) => s + a.points, 0), ms: 0, finished: false, updated_at: '', live: true,
  ...extra,
});
const here = (playerId: string, name: string, extra: Partial<Present> = {}): Present => ({ playerId, name, solo: false, ageMs: 500, ...extra });

describe('duelClock', () => {
  it('counts down before the start', () => {
    expect(duelClock(duel(), 3, T0 - 1)).toMatchObject({ phase: 'countdown', round: 0, nextAt: T0 });
    expect(COUNTDOWN_MS).toBe(4000);
  });
  it('question 0 starts at startAt with a 30 s timer', () => {
    expect(duelClock(duel(), 3, T0)).toEqual({ phase: 'question', round: 0, roundStartAt: T0, roundEndsAt: T0 + Q, nextAt: T0 + Q + R });
  });
  it('reveals at the deadline, then round 1 starts 6 s later', () => {
    expect(duelClock(duel(), 3, T0 + Q)).toMatchObject({ phase: 'reveal', round: 0 });
    expect(duelClock(duel(), 3, T0 + Q + R)).toMatchObject({ phase: 'question', round: 1, roundStartAt: T0 + Q + R });
  });
  it('an early end moves the reveal and every later round', () => {
    const d = duel({ ends: { '0': T0 + 5000 } });
    expect(duelClock(d, 3, T0 + 5000)).toMatchObject({ phase: 'reveal', round: 0, roundEndsAt: T0 + 5000 });
    expect(duelClock(d, 3, T0 + 5000 + R)).toMatchObject({ phase: 'question', round: 1, roundStartAt: T0 + 5000 + R });
  });
  it('is done after the last reveal', () => {
    const lastEnd = T0 + 2 * (Q + R) + Q;
    expect(duelClock(duel(), 3, lastEnd + R - 1)).toMatchObject({ phase: 'reveal', round: 2 });
    expect(duelClock(duel(), 3, lastEnd + R)).toMatchObject({ phase: 'done', round: 2 });
  });
});

describe('shouldEndEarly', () => {
  const d = duel();
  const q0 = duelClock(d, 3, T0 + 1000);
  const both = new Set(['pa', 'pb']);
  it('not before anyone has answered', () => {
    expect(shouldEndEarly(q0, d, [], both)).toBe(false);
  });
  it('when every active player has answered', () => {
    expect(shouldEndEarly(q0, d, [entry('pa', 'Kunal', [rec(0)]), entry('pb', 'Ravi', [rec(0)])], both)).toBe(true);
  });
  it('waits for an active player who is still thinking', () => {
    expect(shouldEndEarly(q0, d, [entry('pa', 'Kunal', [rec(0)])], both)).toBe(false);
  });
  it('does not wait for a player who left', () => {
    expect(shouldEndEarly(q0, d, [entry('pa', 'Kunal', [rec(0)])], new Set(['pa']))).toBe(true);
  });
  it('only during a question', () => {
    const reveal = duelClock(d, 3, T0 + Q + 1);
    expect(shouldEndEarly(reveal, d, [entry('pa', 'Kunal', [rec(0)]), entry('pb', 'Ravi', [rec(0)])], both)).toBe(false);
  });
});

describe('maskOpenRound', () => {
  const d = duel({ ends: { '0': T0 + 1000 } });
  const q1 = duelClock(d, 3, T0 + 1000 + R + 500);
  const entries = [entry('pa', 'Kunal', [rec(0, 100), rec(1, 50)]), entry('pc', 'Solo', [rec(0, 100), rec(1, 50)], { live: false })];
  it("hides duel players' results for the open round during its question", () => {
    const [pa, pc] = maskOpenRound(entries, d, q1);
    expect(pa.answers).toHaveLength(1);
    expect(pa.total).toBe(100);
    expect(pc.answers).toHaveLength(2); // not in the duel
  });
  it("doesn't show a player finished while their last answer is hidden", () => {
    const d2 = duel({ ends: { '0': T0 + 1000, '1': T0 + 1000 + R + 1000 } });
    const q2 = duelClock(d2, 3, T0 + 2 * (1000 + R) + 500);
    const done = entry('pa', 'Kunal', [rec(0), rec(1), rec(2)], { finished: true });
    expect(maskOpenRound([done], d2, q2)[0]).toMatchObject({ finished: false, total: 200 });
  });
  it('shows them once the round is revealed', () => {
    const [pa] = maskOpenRound(entries, d, duelClock(d, 3, T0 + 1000 + R + Q));
    expect(pa.answers).toHaveLength(2);
  });
});

describe('lobby and live state', () => {
  it('eligible: here, named, not solo, no entry', () => {
    const present = [here('pa', 'Kunal'), here('pb', 'Ravi'), here('pc', ''), here('pd', 'Solo', { solo: true }), here('pe', 'Done')];
    const got = eligible({ c: challenge(null), entries: [entry('pe', 'Done', [rec(0)])], present, now: T0 });
    expect(got.map((p) => p.playerId)).toEqual(['pa', 'pb']);
  });
  it('statuses, and who can start a duel', () => {
    const s = liveState({
      c: challenge(null), entries: [entry('pe', 'Ann', [rec(0)], { live: false })],
      present: [here('pa', 'Kunal'), here('pb', 'Ravi'), here('pe', 'Ann')], playerId: 'pa', now: T0,
    });
    expect(s.here.map((h) => [h.name, h.status, h.you])).toEqual([['Kunal', 'lobby', true], ['Ravi', 'lobby', false], ['Ann', 'playing', false]]);
    expect(s.here[2]).toMatchObject({ answered: 1, total: 100, grid: [100] });
    expect(s.canStartDuel).toBe(true);
    expect(s.duel).toBeNull();
    expect(s.now).toBe(T0);
  });
  it('no duel within 10 minutes of the challenge ending', () => {
    const s = liveState({ c: challenge(null, T0 + 9 * 60_000), entries: [], present: [here('pa', 'Kunal'), here('pb', 'Ravi')], playerId: 'pa', now: T0 });
    expect(s.canStartDuel).toBe(false);
  });
  it('during a question: who is locked in, but no points for the open round', () => {
    const s = liveState({
      c: challenge(duel()), entries: [entry('pa', 'Kunal', [rec(0, 100, T0 + 500)])],
      present: [here('pa', 'Kunal'), here('pb', 'Ravi')], playerId: 'pb', now: T0 + 1000,
    });
    expect(s.duel).toMatchObject({ youPlay: true, phase: 'question', round: 0 });
    expect(s.duel!.players.map((p) => [p.name, p.locked, p.total, p.grid])).toEqual([['Kunal', true, 0, []], ['Ravi', false, 0, []]]);
    expect(s.duel!.reveal).toBeUndefined();
    expect(s.here.map((h) => h.status)).toEqual(['duel', 'duel']);
    expect(s.canStartDuel).toBe(false);
  });
  it('players see the reveal once the round ends; spectators never do', () => {
    const c = challenge(duel({ ends: { '0': T0 + 3000 } }));
    const entries = [entry('pa', 'Kunal', [rec(0, 100, T0 + 2000)]), entry('pb', 'Ravi', [{ i: 0, guess: 40, points: 0, ms: 3000, at: T0 + 3000 }])];
    const present = [here('pa', 'Kunal'), here('pb', 'Ravi', { ageMs: 9000 }), here('px', 'Watcher')];
    const player = liveState({ c, entries, present, playerId: 'pa', now: T0 + 4000 });
    expect(player.duel).toMatchObject({ phase: 'reveal', round: 0 });
    expect(player.duel!.reveal).toMatchObject({ round: 0, answer: bank().byId.get(ids[0])!.answer });
    expect(player.duel!.reveal!.guesses).toEqual([
      { name: 'Kunal', you: true, guess: 10, points: 100 },
      { name: 'Ravi', you: false, guess: 40, points: 0 },
    ]);
    expect(player.duel!.players.map((p) => [p.name, p.here, p.total])).toEqual([['Kunal', true, 100], ['Ravi', false, 0]]);
    const watcher = liveState({ c, entries, present, playerId: 'px', now: T0 + 4000 });
    expect(watcher.duel!.youPlay).toBe(false);
    expect(watcher.duel!.reveal).toBeUndefined();
    expect(watcher.duel!.players.map((p) => p.total)).toEqual([100, 0]);
  });
});
