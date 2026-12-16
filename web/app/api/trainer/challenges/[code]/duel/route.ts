import { dbConfigured } from '@/lib/db';
import { CODE_RE, PLAYER_RE, cleanName, ensureChallengeSchema, getChallenge, getEntries } from '@/lib/trainerChallenges';
import { corsHeaders } from '@/lib/trainerCors';
import { COUNTDOWN_MS, DUEL_MIN_LEFT_MS, duelClock, eligible, liveState, type Duel } from '@/lib/trainerDuel';
import { checkIn, startDuel } from '@/lib/trainerLive';

// POST /api/trainer/challenges/:code/duel { playerId, name } -> 201 live state, or 409 { error }
// Starts a live duel with everyone in the lobby (here, named, not playing solo, not played yet).
export const runtime = 'nodejs';

export async function OPTIONS(req: Request) {
  return new Response(null, { status: 204, headers: corsHeaders(req) });
}

export async function POST(req: Request, { params }: { params: Promise<{ code: string }> }) {
  const headers = { ...corsHeaders(req), 'Cache-Control': 'no-store' };
  const code = (await params).code.toUpperCase();
  if (!CODE_RE.test(code)) return Response.json({ error: 'not found' }, { status: 404, headers });
  const b = ((await req.json().catch(() => null)) ?? {}) as Record<string, unknown>;
  const name = cleanName(b.name);
  if (typeof b.playerId !== 'string' || !PLAYER_RE.test(b.playerId)) {
    return Response.json({ error: 'invalid playerId' }, { status: 400, headers });
  }
  if (!name) return Response.json({ error: 'name is required' }, { status: 400, headers });
  if (!dbConfigured()) return Response.json({ error: 'Challenges are unavailable right now.' }, { status: 503, headers });
  const playerId = b.playerId;
  const no = (error: string) => Response.json({ error }, { status: 409, headers });
  try {
    await ensureChallengeSchema();
    const c = await getChallenge(code);
    if (!c) return Response.json({ error: 'not found' }, { status: 404, headers });
    const present = await checkIn(code, playerId, name, false);
    const entries = await getEntries(code);
    const now = Date.now();
    if (c.duel && duelClock(c.duel, c.question_ids.length, now).phase !== 'done') return no('A live duel is already running');
    if (entries.some((e) => e.player_id === playerId) || c.duel?.players.some((p) => p.id === playerId)) {
      return no("You've already played this challenge");
    }
    if (new Date(c.expires_at).getTime() - now < DUEL_MIN_LEFT_MS) return no('This challenge ends too soon for a duel');
    const players = eligible({ c, entries, present, now });
    if (players.length < 2) return no('Need at least 2 players in the lobby');
    const duel: Duel = {
      id: crypto.randomUUID(),
      startAt: now + COUNTDOWN_MS,
      hostId: playerId,
      players: players.map((p) => ({ id: p.playerId, name: p.name })),
      ends: {},
    };
    if (!(await startDuel(code, c.duel?.id ?? '', duel))) return no('Someone just started a duel');
    return Response.json(liveState({ c: { ...c, duel }, entries, present, playerId, now }), { status: 201, headers });
  } catch (e) {
    console.error('start duel failed', e);
    return Response.json({ error: 'Could not start the duel. Try again.' }, { status: 500, headers });
  }
}
