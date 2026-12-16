import { getSql } from '@/lib/db';
import { bank, score } from '@/lib/trainerBank';
import {
  getChallenge, getEntries, type AnswerInput, type AnswerRecord, type Challenge, type Entry,
} from '@/lib/trainerChallenges';
import {
  ACTIVE_MS, HERE_MS, QUESTION_MS, duelClock, liveState, shouldEndEarly, type Duel, type LiveState, type Present,
} from '@/lib/trainerDuel';

// Live Compete: database side. Presence check-ins, the duel row on the
// challenge, and duel answers. Every write is guarded so concurrent players
// can't double-apply it.

/** Record that `playerId` has the page open; returns everyone here, the caller first. */
export async function checkIn(code: string, playerId: string, name: string, solo: boolean): Promise<Present[]> {
  const db = getSql();
  // The CTE's write isn't visible to the SELECT, so the caller is added back below.
  const rows = (await db`
    WITH up AS (
      INSERT INTO trainer_presence (code, player_id, name, solo, seen_at)
      VALUES (${code}, ${playerId}, ${name}, ${solo}, now())
      ON CONFLICT (code, player_id) DO UPDATE SET name = EXCLUDED.name, solo = EXCLUDED.solo, seen_at = now()
    )
    SELECT player_id, name, solo, (extract(epoch FROM now() - seen_at) * 1000)::int AS age_ms
    FROM trainer_presence
    WHERE code = ${code} AND player_id <> ${playerId} AND seen_at > now() - make_interval(secs => ${HERE_MS / 1000})
    ORDER BY name
  `) as { player_id: string; name: string; solo: boolean; age_ms: number }[];
  return [
    { playerId, name, solo, ageMs: 0 },
    ...rows.map((r) => ({ playerId: r.player_id, name: r.name, solo: r.solo, ageMs: r.age_ms })),
  ];
}

async function activeIds(code: string): Promise<Set<string>> {
  const db = getSql();
  const rows = (await db`
    SELECT player_id FROM trainer_presence
    WHERE code = ${code} AND seen_at > now() - make_interval(secs => ${ACTIVE_MS / 1000})
  `) as { player_id: string }[];
  return new Set(rows.map((r) => r.player_id));
}

/** End round `round` of duel `duelId` at `at`, unless it already ended. */
async function endRound(code: string, duelId: string, round: number, at: number) {
  const db = getSql();
  const r = String(round);
  await db`
    UPDATE trainer_challenges SET duel = jsonb_set(duel, ARRAY['ends', ${r}::text], to_jsonb(${at}::bigint))
    WHERE code = ${code} AND duel->>'id' = ${duelId} AND duel->'ends'->${r}::text IS NULL
  `;
}

const missed = (from: number, to: number): AnswerRecord[] =>
  Array.from({ length: to - from }, (_, k) => ({ i: from + k, guess: null, points: 0, ms: QUESTION_MS, missed: true }));

/** Once a duel is over, fill in the rounds its players missed and mark them finished. True if anything changed. */
async function finishDuel(c: Challenge, entries: Entry[]): Promise<boolean> {
  const db = getSql();
  const length = c.question_ids.length;
  let wrote = false;
  for (const p of c.duel!.players) {
    const e = entries.find((x) => x.player_id === p.id);
    if (!e || e.answers.length >= length) continue;
    const pad = missed(e.answers.length, length);
    await db`
      UPDATE trainer_challenge_entries
      SET answers = answers || ${JSON.stringify(pad)}::jsonb, ms = ms + ${pad.length * QUESTION_MS}, finished = true, updated_at = now()
      WHERE code = ${c.code} AND player_id = ${p.id} AND jsonb_array_length(answers) = ${e.answers.length}
    `;
    wrote = true;
  }
  return wrote;
}

/**
 * Bring the duel up to date (end the open round once everyone still here has
 * answered; finish everyone once it's over) and build this viewer's live state.
 */
export async function settle(c: Challenge, present: Present[], playerId: string): Promise<LiveState> {
  const now = Date.now();
  let entries = await getEntries(c.code);
  const d = c.duel;
  if (d) {
    const clock = duelClock(d, c.question_ids.length, now);
    const active = new Set(present.filter((p) => p.ageMs < ACTIVE_MS).map((p) => p.playerId));
    if (shouldEndEarly(clock, d, entries, active)) {
      await endRound(c.code, d.id, clock.round, now);
      c = (await getChallenge(c.code)) ?? c;
    }
    if (clock.phase === 'done' && (await finishDuel(c, entries))) entries = await getEntries(c.code);
  }
  return liveState({ c, entries, present, playerId, now });
}

/** Replace the duel on this challenge, only if it is still `prevId` (or none). */
export async function startDuel(code: string, prevId: string, duel: Duel): Promise<boolean> {
  const db = getSql();
  const rows = await db`
    UPDATE trainer_challenges SET duel = ${JSON.stringify(duel)}::jsonb
    WHERE code = ${code} AND coalesce(duel->>'id', '') = ${prevId}
    RETURNING code
  `;
  return rows.length > 0;
}

/** Point the duel's players at the rematch challenge. The first one wins; returns the winner's code. */
export async function setRematch(code: string, playerId: string, newCode: string): Promise<string | null> {
  const db = getSql();
  const rows = (await db`
    UPDATE trainer_challenges
    SET duel = CASE WHEN duel->>'rematch' IS NULL THEN duel || jsonb_build_object('rematch', ${newCode}::text) ELSE duel END
    WHERE code = ${code} AND duel->'players' @> ${JSON.stringify([{ id: playerId }])}::jsonb
    RETURNING duel->>'rematch' AS rematch
  `) as { rematch: string }[];
  return rows[0]?.rematch ?? null;
}

/**
 * A duel player's answer: only for the open round, scored by the server's
 * clock, rounds they missed filled in as 0. No reveal until the round ends.
 * Returns null when the player isn't in the duel (the solo path applies). Once
 * the duel is over its players can't answer more: they've seen the reveals.
 */
export async function recordDuelAnswer(
  c: Challenge,
  input: AnswerInput,
  now: number,
): Promise<null | { error: string; status: number } | { locked: true; answered: number }> {
  const d = c.duel;
  if (!d?.players.some((p) => p.id === input.playerId)) return null;
  const clock = duelClock(d, c.question_ids.length, now);
  if (clock.phase === 'done') {
    await finishDuel(c, await getEntries(c.code));
    return { error: 'You played this challenge in the live duel', status: 409 };
  }
  if (clock.phase === 'countdown' || input.index > clock.round) return { error: 'Not yet', status: 409 };
  const entries = await getEntries(c.code);
  const have = entries.find((e) => e.player_id === input.playerId)?.answers.length ?? 0;
  if (input.index < have) return { error: 'Already answered', status: 409 };
  if (input.index < clock.round || clock.phase !== 'question') return { error: "Time's up", status: 409 };

  const q = bank().byId.get(c.question_ids[input.index])!;
  const points = score(q, q.kind === 'choice' ? Math.round(input.guess) : input.guess);
  const recs = [...missed(have, input.index), { i: input.index, guess: input.guess, points, ms: now - clock.roundStartAt, at: now }];
  const ms = recs.reduce((s, r) => s + r.ms, 0);
  const finished = input.index === c.question_ids.length - 1;
  const db = getSql();
  const rows = (have === 0
    ? await db`
        INSERT INTO trainer_challenge_entries (code, player_id, name, answers, total, ms, finished, live)
        VALUES (${c.code}, ${input.playerId}, ${input.name}, ${JSON.stringify(recs)}, ${points}, ${ms}, ${finished}, true)
        ON CONFLICT (code, player_id) DO NOTHING
        RETURNING player_id, name, answers, total, ms, finished, updated_at, live
      `
    : await db`
        UPDATE trainer_challenge_entries
        SET answers = answers || ${JSON.stringify(recs)}::jsonb, total = total + ${points}, ms = ms + ${ms},
            finished = ${finished}, name = ${input.name}, live = true, updated_at = now()
        WHERE code = ${c.code} AND player_id = ${input.playerId} AND jsonb_array_length(answers) = ${have}
        RETURNING player_id, name, answers, total, ms, finished, updated_at, live
      `) as Entry[];
  if (!rows.length) return { error: 'Already answered', status: 409 };

  const after = [...entries.filter((e) => e.player_id !== input.playerId), rows[0]];
  if (shouldEndEarly(clock, d, after, await activeIds(c.code))) await endRound(c.code, d.id, clock.round, now);
  return { locked: true, answered: rows[0].answers.length };
}
