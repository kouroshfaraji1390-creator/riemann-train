// run_research.mjs — GitHub Actions long-runner for Riemann research mode.
//
// One invocation = one job (up to ~5 h of wall clock, paced to the daily
// free-minutes budget). It calls the live Worker POST /api/chat once per
// round (each call stays inside the Worker's 150 s deadline), saves the
// full checkpoint after every round, and pushes it to the repo so the
// frontend can poll research/<id>/result.json. A scheduled trigger
// (every 4 h) starts the next job, which resumes from the checkpoint —
// the chain can run across days/weeks with zero user intervention.
//
//   Dispatch (one research):  node research/run_research.mjs --id rXXX
//       --question "..." --daily-budget-min 60 --max-rounds 100
//   Schedule (resume all):   node research/run_research.mjs --scan
//
// Env: WORKER_URL (default the live Worker), GITHUB_TOKEN is NOT needed
// here — the job commits with the checkout's git identity.
//
// Quota honesty: on Groq 429 / Workers AI 4006 the worker reports
// research.stop === 'quota_exhausted' with the provider + reset time.
// The runner then STOPS the job (no retries) and records it; the next
// scheduled job resumes after the reset. Daily quotas reset at 00:00 UTC,
// so spreading across days HELPS — the daily budget paces the spend.
//
// Lean: v2.2.0 does NOT compile Lean locally in the job. The worker's
// in-loop gate handles it (Godbolt core Lean, sync; Mathlib via the
// worker's own lean-check.yml dispatch, async). This runner polls
// /api/lean-status for pending Mathlib checks and feeds a failure back
// as prior.leanFlaw on the next round. A local lean-action compile is a
// future upgrade (Mathlib's first build takes hours — see DEPLOY-v2.2.md).
// NOTE: the leanprover/lean4 Docker image does NOT exist (verified
// 2026-12-09 against Docker Hub) — do not add it to the workflow.
//
// Usage: node 20, no dependencies. Exit 0 = job finished cleanly
// (verified, quota-stopped, budget spent, or stalled — all are honest
// terminal states for THIS job; the schedule resumes running chains).

import { execSync } from 'node:child_process';
import { readFileSync, writeFileSync, existsSync, mkdirSync, readdirSync } from 'node:fs';
import { join, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';

const ROOT = join(dirname(fileURLToPath(import.meta.url)), '..');
const RESEARCH_DIR = join(ROOT, 'research');
const WORKER_URL = (process.env.WORKER_URL || 'https://riemann-solver.kourosh-faraji-1390.workers.dev').replace(/\/$/, '');
const JOB_WALL_CAP_MIN = Number(process.env.JOB_WALL_CAP_MIN || 300); // stop this job after ~5 h
const ROUND_TIMEOUT_MS = 170_000; // Worker deadline 150 s + margin
const SLEEP_BETWEEN_ROUNDS_MS = 10_000;
const LEAN_POLL_MS = 5 * 60_000; // how long to wait for a pending Mathlib check per round
const LEAN_POLL_STEP_MS = 30_000;

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const nowIso = () => new Date().toISOString();
const todayStr = () => new Date().toISOString().slice(0, 10);

function log(...args) { console.log('[research]', ...args); }

function git(...args) {
  return execSync('git ' + args.join(' '), { cwd: ROOT, encoding: 'utf8', stdio: ['ignore', 'pipe', 'pipe'] }).trim();
}
function commitAndPush(dir, message) {
  try {
    git('add', JSON.stringify(dir));
    const status = git('status', '--porcelain', '--', JSON.stringify(dir));
    if (!status) { log('nothing to commit for', dir); return true; }
    git('commit', '-m', JSON.stringify(message));
    try { git('push'); }
    catch {
      log('push failed — pulling --rebase and retrying once');
      git('pull', '--rebase');
      git('push');
    }
    return true;
  } catch (e) {
    log('commit/push FAILED:', String((e && e.message) || e).slice(0, 300));
    return false;
  }
}

// ── Checkpoint / result files ─────────────────────────────────────────────
function paths(id) {
  const dir = join(RESEARCH_DIR, id);
  return { dir, checkpoint: join(dir, 'checkpoint.json'), result: join(dir, 'result.json'), progress: join(dir, 'progress.md'), steer: join(dir, 'steer.json') };
}
function loadCheckpoint(id) {
  const p = paths(id);
  if (!existsSync(p.checkpoint)) return null;
  try { return JSON.parse(readFileSync(p.checkpoint, 'utf8')); } catch { return null; }
}
function newCheckpoint(id, question, dailyBudgetMin, maxRounds) {
  return {
    id, question, dailyBudgetMin, maxRounds,
    rounds: 0, totalAttempts: 0,
    attempts: [], excludePairs: [], priorFlaw: null, leanFlaw: null,
    best: null, pendingLean: null, usage: { prompt: 0, completion: 0, byProvider: {} },
    quota: null, status: 'running',
    daily: { date: todayStr(), minutesUsed: 0 },
    started_at: nowIso(), updated_at: nowIso(),
  };
}
function saveCheckpoint(cp) {
  const p = paths(cp.id);
  mkdirSync(p.dir, { recursive: true });
  cp.updated_at = nowIso();
  writeFileSync(p.checkpoint, JSON.stringify(cp, null, 2));
  // result.json is the PUBLIC file the frontend polls: best answer +
  // badges only, never the full trail (the trail lives in checkpoint.json
  // and in the training log).
  const result = {
    id: cp.id,
    question: cp.question,
    status: cp.status,
    started_at: cp.started_at,
    updated_at: cp.updated_at,
    rounds: cp.rounds,
    totalAttempts: cp.totalAttempts,
    best: cp.best ? { ...cp.best, status: cp.status === 'verified' ? 'verified' : 'unverified' } : null,
    verification: cp.verification || null,
    lean: cp.lean || null,
    quota: cp.quota,
    usage: cp.usage,
    progressUrl: `research/${cp.id}/progress.md`,
  };
  writeFileSync(p.result, JSON.stringify(result, null, 2));
  return result;
}
function appendProgress(cp, lines) {
  const p = paths(cp.id);
  mkdirSync(p.dir, { recursive: true });
  const entry = `## ${nowIso().slice(0, 16).replace('T', ' ')} UTC — round ${cp.rounds} (${cp.totalAttempts} attempts)\n${lines.map((l) => '- ' + l).join('\n')}\n\n`;
  let cur = existsSync(p.progress) ? readFileSync(p.progress, 'utf8') : `# Research ${cp.id}\n\nQuestion: ${cp.question}\n\nStarted: ${cp.started_at}\n\n`;
  cur += entry;
  // Keep the log bounded: last ~100 entries.
  const parts = cur.split(/^## /m);
  if (parts.length > 101) cur = parts[0] + '## ' + parts.slice(-100).join('## ');
  writeFileSync(p.progress, cur);
}

// ── Worker calls ──────────────────────────────────────────────────────────
async function workerHealth() {
  try {
    const r = await fetch(WORKER_URL + '/', { signal: AbortSignal.timeout(15000) });
    const d = await r.json().catch(() => null);
    return { version: (d && d.version) || 'unknown', ok: r.ok };
  } catch { return { version: 'unknown', ok: false }; }
}
async function callRound(question, prior) {
  const body = { question, mode: 'research' };
  if (prior) body.prior = prior;
  const ctrl = new AbortController();
  const t = setTimeout(() => ctrl.abort(), ROUND_TIMEOUT_MS);
  try {
    const r = await fetch(WORKER_URL + '/api/chat', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', 'User-Agent': 'Riemann-Research-Runner/2.2' },
      body: JSON.stringify(body),
      signal: ctrl.signal,
    });
    const d = await r.json().catch(() => null);
    return { http: r.status, data: d };
  } finally { clearTimeout(t); }
}
async function pollLeanStatus(checkId, budgetMs) {
  const end = Date.now() + budgetMs;
  while (Date.now() < end) {
    try {
      const r = await fetch(`${WORKER_URL}/api/lean-status?id=${encodeURIComponent(checkId)}`, { signal: AbortSignal.timeout(15000) });
      const d = await r.json().catch(() => null);
      if (d && d.status === 'proved') return { status: 'proved' };
      if (d && d.status === 'failed') return { status: 'failed', detail: d.detail || '' };
      if (d && d.status && d.status !== 'pending' && d.status !== 'pending_actions') return { status: d.status, detail: d.detail || '' };
    } catch { /* transient — keep polling */ }
    await sleep(LEAN_POLL_STEP_MS);
  }
  return { status: 'pending' };
}

// ── One research run ──────────────────────────────────────────────────────
async function runOne(id, question, dailyBudgetMin, maxRounds) {
  const jobStart = Date.now();
  let cp = loadCheckpoint(id);
  if (!cp) {
    cp = newCheckpoint(id, question, dailyBudgetMin, maxRounds);
    log('new research', id);
  } else {
    log('resuming research', id, 'at round', cp.rounds, 'attempts', cp.totalAttempts, 'status', cp.status);
    if (cp.status === 'verified') { log('already verified — nothing to do'); return cp; }
    cp.dailyBudgetMin = dailyBudgetMin || cp.dailyBudgetMin;
    cp.maxRounds = maxRounds || cp.maxRounds;
  }
  if (cp.daily.date !== todayStr()) { cp.daily = { date: todayStr(), minutesUsed: 0 }; } // new day, new budget
  cp.status = 'running';

  const health = await workerHealth();
  const workerIsV22 = typeof health.version === 'string' && health.version >= '2.2.0';
  log('worker version:', health.version, workerIsV22 ? '(resume path available)' : '(compat path: rounds repeat without prior)');

  // Steering: the user (or Mozi) wrote research/<id>/steer.json via
  // POST /api/research-steer. It applies to this job's first round, then
  // the file is deleted (the commit below removes it from the repo).
  let steer = null;
  const p = paths(id);
  if (existsSync(p.steer)) {
    try { steer = JSON.parse(readFileSync(p.steer, 'utf8')).steer || null; } catch { steer = null; }
    if (steer) log('steer for this job:', steer.slice(0, 120));
    try { execSync(`rm -f ${JSON.stringify(p.steer)}`); } catch { /* ignore */ }
  }

  while (true) {
    // ── Budget checks ──
    const jobMin = (Date.now() - jobStart) / 60000;
    if (jobMin > JOB_WALL_CAP_MIN) { log('job wall-clock cap reached'); break; }
    if (cp.daily.minutesUsed >= cp.dailyBudgetMin) { log('daily budget spent:', cp.daily.minutesUsed.toFixed(1), 'min'); break; }
    if (cp.rounds >= cp.maxRounds) { cp.status = 'stalled'; appendProgress(cp, [`حداکثر دور (${cp.maxRounds}) رسید؛ بدون تأیید متوقف شد.`]); break; }

    // ── Pending Lean check from an earlier round ──
    if (cp.pendingLean) {
      const pl = await pollLeanStatus(cp.pendingLean.check_id, LEAN_POLL_MS);
      if (pl.status === 'proved') {
        cp.lean = { status: 'proved', note: 'Lean (Mathlib) proved the best answer.' };
        cp.status = 'verified';
        cp.verification = cp.verification || { status: 'verified', attempts: cp.totalAttempts, note: 'Critic-verified and Lean-proved.' };
        appendProgress(cp, ['Lean (Mathlib) اثبات را تأیید کرد — پژوهش با موفقیت تمام شد.']);
        saveCheckpoint(cp); commitAndPush(p.dir, `Research ${id}: verified (Lean proved)`);
        return cp;
      }
      if (pl.status === 'failed') {
        cp.leanFlaw = 'Lean (Mathlib) اثبات را رد کرد: ' + (pl.detail || 'خطای کامپایلر') + ' — از اول با روشی متفاوت حل کن.';
        cp.lean = { status: 'failed', detail: pl.detail || '' };
        cp.pendingLean = null;
        appendProgress(cp, ['Lean (Mathlib) اثباتِ دورِ قبل را رد کرد؛ دورِ بعد با این خطا دوباره حل می‌کند.']);
        // The previously "verified" answer is demoted: it was never
        // Lean-proved, so the run is NOT done. The next round re-solves
        // with the Lean error attached.
        if (cp.status === 'verified') { cp.status = 'running'; cp.verification = null; }
      }
      // still pending: keep going; the check keeps running in Actions.
    }

    // ── One round ──
    const roundStart = Date.now();
    const prior = {
      attempts: cp.attempts,
      priorFlaw: cp.priorFlaw,
      leanFlaw: cp.leanFlaw,
      excludePairs: cp.excludePairs,
      best: cp.best,
      totalAttempts: cp.totalAttempts,
      round: cp.rounds,
      steer: cp.rounds === 0 || steer ? steer : null,
    };
    let resp;
    try {
      resp = await callRound(cp.question, prior);
    } catch (e) {
      log('round call failed:', String((e && e.message) || e).slice(0, 200));
      appendProgress(cp, ['تماس با موتور ناموفق بود (شبکه/تایم‌اوت)؛ دورِ بعد دوباره تلاش می‌کند.']);
      break;
    }
    const roundMin = (Date.now() - roundStart) / 60000;
    cp.daily.minutesUsed += roundMin + SLEEP_BETWEEN_ROUNDS_MS / 60000;
    cp.rounds += 1;

    if (!resp.data || typeof resp.data !== 'object') {
      appendProgress(cp, [`دور ${cp.rounds}: پاسخِ موتور خوانا نبود (HTTP ${resp.http})؛ دورِ بعد دوباره تلاش می‌کند.`]);
      break;
    }
    const d = resp.data;
    const lines = [];
    const isV22 = !!d.research;

    if (isV22) {
      // v2.2.0 resume path: the worker returns the full trail + resume.
      cp.attempts = d.self_correction ? d.self_correction.attempts || [] : cp.attempts;
      cp.totalAttempts = d.research.totalAttempts ?? cp.attempts.length;
      const res = d.research.resume;
      if (res) {
        cp.priorFlaw = res.priorFlaw ?? null;
        cp.leanFlaw = res.leanFlaw ?? null;
        cp.excludePairs = res.excludePairs || [];
        if (res.best) cp.best = { ...res.best };
      }
      if (d.research.usage) {
        cp.usage.prompt += d.research.usage.prompt || 0;
        cp.usage.completion += d.research.usage.completion || 0;
        for (const k of Object.keys(d.research.usage.byProvider || {})) {
          const b = cp.usage.byProvider[k] || { prompt: 0, completion: 0 };
          b.prompt += d.research.usage.byProvider[k].prompt || 0;
          b.completion += d.research.usage.byProvider[k].completion || 0;
          cp.usage.byProvider[k] = b;
        }
      }
      cp.lean = d.lean || null;
      if (d.quota) cp.quota = d.quota;
      if (d.ok && d.verification && d.verification.status === 'verified') cp.verification = d.verification;
      if (d.ok && d.boxed != null && d.answer_markdown) {
        cp.best = { text: d.answer_markdown, boxed: d.boxed, sympy: d.sympy_check || null, agreeing: d.verification?.agreeing || 0, total: d.verification?.total || 0, attempt: cp.totalAttempts };
      }
    } else {
      // v2.1.0 compat: the worker ignores prior and runs a fresh batch.
      // Append its attempts (renumbered) and rebuild the resume state
      // ourselves so the next round still carries the flaw forward.
      const newAttempts = (d.self_correction && d.self_correction.attempts) || [];
      for (const a of newAttempts) {
        cp.attempts.push({ ...a, n: cp.attempts.length + 1 });
      }
      cp.totalAttempts = cp.attempts.length;
      const last = newAttempts[newAttempts.length - 1];
      if (last) {
        cp.priorFlaw = last.flaw || cp.priorFlaw;
        for (const s of last.solvers || []) if (!cp.excludePairs.includes(s)) cp.excludePairs.push(s);
      }
      if (d.ok && d.boxed != null && d.answer_markdown) {
        cp.best = { text: d.answer_markdown, boxed: d.boxed, sympy: d.sympy_check || null, agreeing: d.verification?.agreeing || 0, total: d.verification?.total || 0, attempt: cp.totalAttempts };
      }
      if (d.quota) cp.quota = d.quota;
      cp.lean = d.lean || null;
      if (d.ok && d.verification && d.verification.status === 'verified') cp.verification = d.verification;
    }

    const stop = isV22 ? d.research.stop : (d.ok && d.verification?.status === 'verified' ? 'verified' : 'round_complete');
    lines.push(`تلاش‌ها: ${cp.totalAttempts} | بهترین جواب: ${cp.best ? '\\boxed{' + cp.best.boxed + '}' : '—'} | توقفِ دور: ${stop}`);
    if (d.lean && d.lean.status) lines.push(`Lean: ${d.lean.status}`);
    if (d.quota) lines.push(`سهمیه: ${(d.quota.providers || []).join(', ')} — بازگشت ${d.quota.resets_at_utc || '؟'}`);

    // ── Round outcome ──
    if (stop === 'verified') {
      // Research-grade strictness: if Lean is still checking this
      // answer (pending_actions), do NOT stop yet — wait for the
      // compiler. Otherwise the critic verification stands.
      if (d.lean && d.lean.status === 'pending_actions' && d.lean.check_id) {
        cp.pendingLean = { check_id: d.lean.check_id, attempt: cp.totalAttempts };
        cp.status = 'awaiting_lean';
        lines.push('جواب از نقد گذشت ولی Lean (Mathlib) هنوز در حال بررسی است — منتظر نتیجهٔ کامپایلر می‌مانیم.');
        appendProgress(cp, lines);
        saveCheckpoint(cp); commitAndPush(p.dir, `Research ${id}: round ${cp.rounds}, awaiting Lean`);
        await sleep(SLEEP_BETWEEN_ROUNDS_MS);
        continue; // next loop iteration polls the pending Lean check
      }
      cp.status = 'verified';
      appendProgress(cp, [...lines, 'پژوهش با موفقیت تمام شد — جواب تأیید شد.']);
      saveCheckpoint(cp); commitAndPush(p.dir, `Research ${id}: verified after ${cp.totalAttempts} attempts`);
      return cp;
    }
    if (stop === 'quota_exhausted') {
      cp.status = 'quota_stopped';
      appendProgress(cp, [...lines, 'سهمیهٔ روزانه تمام شد؛ تا بازگشتِ سهمیه صبر می‌کنیم (دورِ بعدی بعد از نیمه‌شب UTC).']);
      saveCheckpoint(cp); commitAndPush(p.dir, `Research ${id}: quota stopped at round ${cp.rounds}`);
      return cp;
    }
    if (stop === 'no_solver' || stop === 'no_critic') {
      cp.status = 'stalled';
      appendProgress(cp, [...lines, 'موتور نتوانست جوابی بسازد؛ دورِ بعدی (زمان‌بندی‌شده) دوباره تلاش می‌کند.']);
      saveCheckpoint(cp); commitAndPush(p.dir, `Research ${id}: stalled at round ${cp.rounds}`);
      return cp;
    }
    // round_complete / out_of_time: keep going (budget permitting).
    cp.status = 'running';
    appendProgress(cp, lines);
    saveCheckpoint(cp); commitAndPush(p.dir, `Research ${id}: round ${cp.rounds} (${cp.totalAttempts} attempts)`);
    await sleep(SLEEP_BETWEEN_ROUNDS_MS);
  }

  // Job ended without a terminal state (budget / wall clock): the chain
  // resumes on the next scheduled run. The checkpoint is already saved.
  if (cp.status === 'running') appendProgress(cp, ['بودجهٔ امروز / زمانِ این اجرا تمام شد؛ زنجیره در اجرای بعدی ادامه می‌دهد.']);
  saveCheckpoint(cp);
  commitAndPush(p.dir, `Research ${id}: checkpoint at round ${cp.rounds}`);
  return cp;
}

// ── Scan mode (scheduled trigger): resume every running research ────────
async function scan() {
  if (!existsSync(RESEARCH_DIR)) { log('no research directory — nothing to resume'); return; }
  const ids = readdirSync(RESEARCH_DIR, { withFileTypes: true })
    .filter((e) => e.isDirectory())
    .map((e) => e.name);
  let ran = 0;
  for (const id of ids) {
    if (ran >= 2) { log('concurrency cap reached (2) — remaining chains wait for the next schedule'); break; }
    const cp = loadCheckpoint(id);
    if (!cp || cp.status === 'verified') continue;
    if (cp.status === 'quota_stopped' && cp.quota && cp.quota.resets_at_utc && Date.parse(cp.quota.resets_at_utc) > Date.now()) {
      log(id, 'quota stopped until', cp.quota.resets_at_utc, '— skipping this schedule');
      continue;
    }
    log('scheduled resume:', id);
    await runOne(id, cp.question, cp.dailyBudgetMin, cp.maxRounds);
    ran += 1;
  }
  if (ran === 0) log('nothing to resume');
}

// ── CLI ───────────────────────────────────────────────────────────────────
function arg(name) {
  const i = process.argv.indexOf(name);
  return i >= 0 && i + 1 < process.argv.length ? process.argv[i + 1] : null;
}
const mode = process.argv.includes('--scan') ? 'scan' : 'one';
if (mode === 'scan') {
  await scan();
} else {
  const id = arg('--id');
  const question = arg('--question');
  if (!id || !question) {
    console.error('usage: node research/run_research.mjs --id <id> --question "..." [--daily-budget-min 60] [--max-rounds 100]\n   or: node research/run_research.mjs --scan');
    process.exit(2);
  }
  if (!/^[a-z0-9-]+$/.test(id)) { console.error('bad id (use [a-z0-9-])'); process.exit(2); }
  const dailyBudgetMin = Number(arg('--daily-budget-min') || 60);
  const maxRounds = Number(arg('--max-rounds') || 100);
  await runOne(id, question, dailyBudgetMin, maxRounds);
}
