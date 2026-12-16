import { bank, reveal as revealOf, type Reveal } from '@/lib/trainerBank';
import type { Challenge, Entry } from '@/lib/trainerChallenges';

// Live Compete: the duel clock and what each viewer may see. Pure functions;
// the routes feed them database rows and the server's clock.

export const COUNTDOWN_MS = 4000;
export const QUESTION_MS = 30000;
export const REVEAL_MS = 6000;
/** Shown as "here" if checked in this recently. */
export const HERE_MS = 20000;
/** Waited for in a duel round if checked in this recently. */
export const ACTIVE_MS = 5000;
/** No new duel this close to the challenge ending. */
export const DUEL_MIN_LEFT_MS = 10 * 60_000;

export type Duel = {
  id: string;
  startAt: number;
  hostId: string;
  players: { id: string; name: string }[];
  /** Round -> server ms when it ended early (everyone still here had answered). */
  ends: Record<string, number>;
  /** Code of the rematch challenge, once someone starts one. */
  rematch?: string;
};

export type Phase = 'countdown' | 'question' | 'reveal' | 'done';
export type DuelClock = { phase: Phase; round: number; roundStartAt: number; roundEndsAt: number; nextAt: number };

/** Someone with the challenge page open (checked in within HERE_MS). */
export type Present = { playerId: string; name: string; solo: boolean; ageMs: number };

export type HereRow = {
  name: string;
  you: boolean;
  status: 'lobby' | 'duel' | 'playing' | 'done';
  answered: number;
  total: number;
  grid: number[];
  live: boolean;
};

export type DuelPlayer = { name: string; you: boolean; here: boolean; locked: boolean; total: number; grid: number[]; ms: number };

export type LiveDuel = DuelClock & {
  id: string;
  youPlay: boolean;
  startAt: number;
  players: DuelPlayer[];
  reveal?: Reveal & { round: number; guesses: { name: string; you: boolean; guess: number | null; points: number }[] };
  rematch?: string;
};

export type LiveState = { now: number; here: HereRow[]; canStartDuel: boolean; finishedCount: number; duel: LiveDuel | null };

/**
 * Where a duel is at `now`. Round r runs from its start until its early end
 * (if one was recorded) or its 30 s deadline, then reveals for 6 s; the next
 * round starts when the reveal ends.
 */
export function duelClock(d: Pick<Duel, 'startAt' | 'ends'>, length: number, now: number): DuelClock {
  if (now < d.startAt) {
    return { phase: 'countdown', round: 0, roundStartAt: d.startAt, roundEndsAt: d.startAt + QUESTION_MS, nextAt: d.startAt };
  }
  let start = d.startAt;
  for (let r = 0; ; r++) {
    const end = d.ends[String(r)] ?? start + QUESTION_MS;
    const next = end + REVEAL_MS;
    const at = { round: r, roundStartAt: start, roundEndsAt: end, nextAt: next };
    if (now < end) return { phase: 'question', ...at };
    if (now < next) return { phase: 'reveal', ...at };
    if (r >= length - 1) return { phase: 'done', ...at };
    start = next;
  }
}

const answeredRound = (e: Entry | undefined, round: number) => !!e?.answers.some((a) => a.i === round && !a.missed);

/**
 * End the open round now? Only once someone has answered and every duel
 * player who still has the page open has answered: players thinking are
 * waited for, players who left are not.
 */
export function shouldEndEarly(clock: DuelClock, d: Duel, entries: Entry[], activeIds: Set<string>): boolean {
  if (clock.phase !== 'question') return false;
  const byId = new Map(entries.map((e) => [e.player_id, e]));
  const done = d.players.filter((p) => answeredRound(byId.get(p.id), clock.round));
  return done.length > 0 && d.players.every((p) => done.includes(p) || !activeIds.has(p.id));
}

/** Leave duel players' results for the open round out while it is being answered. */
export function maskOpenRound(entries: Entry[], d: Duel | null | undefined, clock: DuelClock | null): Entry[] {
  if (!d || !clock || clock.phase !== 'question') return entries;
  const ids = new Set(d.players.map((p) => p.id));
  return entries.map((e) => {
    if (!ids.has(e.player_id)) return e;
    const hidden = e.answers.filter((a) => a.i === clock.round);
    if (!hidden.length) return e;
    return {
      ...e,
      answers: e.answers.filter((a) => a.i !== clock.round),
      total: e.total - hidden.reduce((s, a) => s + a.points, 0),
      finished: false,
    };
  });
}

const duelRunning = (c: Challenge, now: number) =>
  !!c.duel && duelClock(c.duel, c.question_ids.length, now).phase !== 'done';

/** Who would be in a duel started now: here, named, not playing solo, hasn't played this challenge (solo or in its duel). */
export function eligible(a: { c: Challenge; entries: Entry[]; present: Present[]; now: number }): Present[] {
  const played = new Set([...a.entries.map((e) => e.player_id), ...(a.c.duel?.players.map((p) => p.id) ?? [])]);
  return a.present.filter((p) => p.name.trim() && !p.solo && !played.has(p.playerId));
}

export function canStart(c: Challenge, elig: Present[], playerId: string, now: number): boolean {
  return (
    !duelRunning(c, now) &&
    new Date(c.expires_at).getTime() - now >= DUEL_MIN_LEFT_MS &&
    elig.length >= 2 &&
    elig.some((p) => p.playerId === playerId)
  );
}

const summary = (e: Entry | undefined) => ({
  answered: e?.answers.length ?? 0,
  total: e?.total ?? 0,
  grid: e?.answers.map((a) => a.points) ?? [],
});

/** Everything one viewer sees on the live channel. `present` includes the viewer. */
export function liveState(a: { c: Challenge; entries: Entry[]; present: Present[]; playerId: string; now: number }): LiveState {
  const { c, entries, present, playerId, now } = a;
  const d = c.duel ?? null;
  const clock = d ? duelClock(d, c.question_ids.length, now) : null;
  const shown = new Map(maskOpenRound(entries, d, clock).map((e) => [e.player_id, e]));
  const raw = new Map(entries.map((e) => [e.player_id, e]));
  const inDuel = new Set(d && clock!.phase !== 'done' ? d.players.map((p) => p.id) : []);
  const duelled = new Set(d?.players.map((p) => p.id) ?? []);

  const here: HereRow[] = present.map((p) => {
    const e = shown.get(p.playerId);
    const status = inDuel.has(p.playerId) ? 'duel' : e?.finished || duelled.has(p.playerId) ? 'done' : e || p.solo ? 'playing' : 'lobby';
    return { name: p.name, you: p.playerId === playerId, status, ...summary(e), live: !!e?.live };
  });

  let duel: LiveDuel | null = null;
  if (d && clock) {
    const youPlay = d.players.some((p) => p.id === playerId);
    duel = {
      id: d.id,
      youPlay,
      ...clock,
      startAt: d.startAt,
      players: d.players.map((p) => {
        const e = shown.get(p.id);
        const age = present.find((x) => x.playerId === p.id)?.ageMs;
        return {
          name: p.name,
          you: p.id === playerId,
          here: age !== undefined && age < ACTIVE_MS,
          locked: clock.phase === 'question' && answeredRound(raw.get(p.id), clock.round),
          total: e?.total ?? 0,
          grid: e?.answers.map((x) => x.points) ?? [],
          ms: Number(e?.ms ?? 0),
        };
      }),
      ...(d.rematch ? { rematch: d.rematch } : {}),
    };
    const q = bank().byId.get(c.question_ids[clock.round]);
    if (youPlay && q && (clock.phase === 'reveal' || clock.phase === 'done')) {
      duel.reveal = {
        round: clock.round,
        ...revealOf(q),
        guesses: d.players.map((p) => {
          const rec = raw.get(p.id)?.answers.find((x) => x.i === clock.round);
          return { name: p.name, you: p.id === playerId, guess: rec && !rec.missed ? rec.guess : null, points: rec?.points ?? 0 };
        }),
      };
    }
  }

  const elig = eligible({ c, entries, present, now });
  return { now, here, canStartDuel: canStart(c, elig, playerId, now), finishedCount: entries.filter((e) => e.finished).length, duel };
}
