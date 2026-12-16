import { dbConfigured } from '@/lib/db';
import { CODE_RE, PLAYER_RE, cleanName, ensureChallengeSchema, getChallenge } from '@/lib/trainerChallenges';
import { corsHeaders } from '@/lib/trainerCors';
import { checkIn, settle } from '@/lib/trainerLive';

// POST /api/trainer/challenges/:code/live { playerId, name?, solo? } -> live state
// Polled while the challenge page is open: who's here, how they're doing, and the duel.
export const runtime = 'nodejs';

export async function OPTIONS(req: Request) {
  return new Response(null, { status: 204, headers: corsHeaders(req) });
}

export async function POST(req: Request, { params }: { params: Promise<{ code: string }> }) {
  const headers = { ...corsHeaders(req), 'Cache-Control': 'no-store' };
  const code = (await params).code.toUpperCase();
  if (!CODE_RE.test(code)) return Response.json({ error: 'not found' }, { status: 404, headers });
  const b = ((await req.json().catch(() => null)) ?? {}) as Record<string, unknown>;
  if (typeof b.playerId !== 'string' || !PLAYER_RE.test(b.playerId)) {
    return Response.json({ error: 'invalid playerId' }, { status: 400, headers });
  }
  if (!dbConfigured()) return Response.json({ error: 'Challenges are unavailable right now.' }, { status: 503, headers });
  try {
    await ensureChallengeSchema();
    const c = await getChallenge(code);
    if (!c) return Response.json({ error: 'not found' }, { status: 404, headers });
    const present = await checkIn(code, b.playerId, cleanName(b.name) ?? '', b.solo === true);
    return Response.json(await settle(c, present, b.playerId), { headers });
  } catch (e) {
    console.error('live check-in failed', e);
    return Response.json({ error: 'Could not reach the live table.' }, { status: 500, headers });
  }
}
