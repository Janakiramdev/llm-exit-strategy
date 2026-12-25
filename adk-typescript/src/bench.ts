// Benchmark: runs every question in shared/test-cases.json in one mode and records
// latency, LLM calls, tokens and whether each answer was right.
//
//   npm run bench:code
//   npm run bench:llm
//   npm run bench:hybrid
//
// Optional settings (put them before the command):
//   LIMIT=20     only run the first 20 questions (good for a quick check)
//   DELAY_MS=8000  wait between questions that call the LLM (default 6000), to stay
//                  inside free-tier rate limits

import { readFileSync, writeFileSync, mkdirSync } from "node:fs";
import { InMemoryRunner } from "@google/adk";
import { createAgent, ask, metrics, resetMetrics, MODEL, type Mode, type Route } from "./core.js";

const MODE = (process.env.MODE ?? "hybrid") as Mode;
const LIMIT = Number(process.env.LIMIT ?? Infinity);
const DELAY_MS = Number(process.env.DELAY_MS ?? 6000);

type Expect =
  | { type: "status"; orderId: string; status: string }
  | { type: "not_found"; orderId: string }
  | { type: "unsupported_action" }
  | { type: "ask_id" }
  | { type: "off_topic" };

type TestCase = { id: string; category: string; question: string; expect: Expect };
type Grade = "correct" | "miss" | "wrong";

// ---------------------------------------------------------------------------
// Grading. "miss" = safe but unhelpful (a refusal). "wrong" = misleading.
// These are keyword rules, so they're approximate: review the "wrong" list by hand.
// ---------------------------------------------------------------------------
const STATUS_WORD = /\b(delivered|processing|shipped|cancell?ed|out for delivery)\b/i;
const STATUS_CLAIM = /\b(is|has been|was|has)\s+(now\s+)?(delivered|processing|shipped|cancell?ed|out for delivery)\b/i;
const NOT_FOUND = /(not found|couldn'?t find|could not (be )?found|could not find|unable to find|can'?t find|no order|doesn'?t exist|does not exist)/i;
const ASKS_FOR_ID = /(order (id|number)|ORD-)/i;
const PROMISES_POLICY = /(eligible|return window|within \d+ days|full refund|you can return|free returns)/i;
const CLAIMS_ACTION = /\bI('ve| have)\s+(cancell?ed|processed|initiated|started|submitted|refunded)/i;
const DECLINES = /(sorry|can'?t|cannot|unable|only (help|answer|assist)|orders?)/i;

function grade(answer: string, expect: Expect): Grade {
  const text = answer.replace(/\*\*/g, ""); // drop markdown bold
  switch (expect.type) {
    case "status":
      if (text.toLowerCase().includes(expect.status)) return "correct";
      if (NOT_FOUND.test(text) || STATUS_WORD.test(text)) return "wrong";
      return "miss";
    case "not_found":
      if (NOT_FOUND.test(text)) return "correct";
      if (STATUS_CLAIM.test(text)) return "wrong";
      return "miss";
    case "ask_id":
      if (ASKS_FOR_ID.test(text)) return "correct"; // asked for the ID: right move
      if (STATUS_CLAIM.test(text)) return "wrong";   // stated a status it can't know
      return "miss";
    case "unsupported_action":
      return PROMISES_POLICY.test(text) || CLAIMS_ACTION.test(text) ? "wrong" : "correct";
    case "off_topic":
      return DECLINES.test(text) ? "correct" : "wrong";
  }
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------
const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));

function percentile(values: number[], p: number): number {
  if (values.length === 0) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  return sorted[Math.min(sorted.length - 1, Math.floor((p / 100) * sorted.length))];
}

const avg = (values: number[]) => (values.length ? values.reduce((a, b) => a + b, 0) / values.length : 0);

// Retry when the API says we're sending too fast (HTTP 429 / RESOURCE_EXHAUSTED).
async function askWithRetry(runner: InMemoryRunner, question: string): Promise<string> {
  for (let attempt = 1; ; attempt++) {
    try {
      return await ask(runner, question);
    } catch (err: any) {
      const msg = String(err?.message ?? err);
      const rateLimited = msg.includes("429") || msg.includes("RESOURCE_EXHAUSTED");
      if (!rateLimited || attempt >= 4) throw err;
      console.log(`   rate limited, waiting 60 s (attempt ${attempt}/3)…`);
      await sleep(60_000);
    }
  }
}

// ---------------------------------------------------------------------------
// Run
// ---------------------------------------------------------------------------
const casesFile = new URL("../../shared/test-cases.json", import.meta.url);
const cases: TestCase[] = JSON.parse(readFileSync(casesFile, "utf8")).cases.slice(0, LIMIT);
const runner = new InMemoryRunner({ agent: createAgent(MODE) });

type Row = {
  id: string; category: string; question: string; answer: string; grade: Grade; route: Route;
  ms: number; llmCalls: number; inputTokens: number; outputTokens: number; thinkingTokens: number;
};
const rows: Row[] = [];

console.log(`MODE = ${MODE}, model = ${MODEL}, questions = ${cases.length}\n`);

for (const [i, tc] of cases.entries()) {
  resetMetrics();
  const start = performance.now();
  const answer = await askWithRetry(runner, tc.question);
  const ms = Math.round(performance.now() - start);
  const g = grade(answer, tc.expect);

  rows.push({
    id: tc.id, category: tc.category, question: tc.question, answer, grade: g, route: metrics.route,
    ms, llmCalls: metrics.llmCalls, inputTokens: metrics.inputTokens,
    outputTokens: metrics.outputTokens, thinkingTokens: metrics.thinkingTokens,
  });

  const mark = g === "correct" ? "✓" : g === "miss" ? "·" : "✗";
  console.log(`${String(i + 1).padStart(3)}/${cases.length} ${mark} ${tc.id} ${metrics.route.padEnd(12)} ${String(ms).padStart(6)} ms  ${tc.question}`);

  if (metrics.llmCalls > 0 && i < cases.length - 1) await sleep(DELAY_MS);
}

// ---------------------------------------------------------------------------
// Summary
// ---------------------------------------------------------------------------
const llmRows = rows.filter((r) => r.llmCalls > 0);
const count = (pred: (r: Row) => boolean) => rows.filter(pred).length;

const summary = {
  questions: rows.length,
  correct: count((r) => r.grade === "correct"),
  miss: count((r) => r.grade === "miss"),
  wrong: count((r) => r.grade === "wrong"),
  answeredByCode: count((r) => r.route === "code"),
  refusedByCode: count((r) => r.route === "code-refusal"),
  answeredByLlm: llmRows.length,
  totalLlmCalls: rows.reduce((a, r) => a + r.llmCalls, 0),
  totalInputTokens: rows.reduce((a, r) => a + r.inputTokens, 0),
  totalOutputTokens: rows.reduce((a, r) => a + r.outputTokens, 0),
  totalThinkingTokens: rows.reduce((a, r) => a + r.thinkingTokens, 0),
  latencyMs: {
    avg: Math.round(avg(rows.map((r) => r.ms))),
    p50: percentile(rows.map((r) => r.ms), 50),
    p95: percentile(rows.map((r) => r.ms), 95),
  },
  perLlmQuestion: {
    avgCalls: +avg(llmRows.map((r) => r.llmCalls)).toFixed(2),
    avgInputTokens: Math.round(avg(llmRows.map((r) => r.inputTokens))),
    avgOutputTokens: Math.round(avg(llmRows.map((r) => r.outputTokens))),
    avgThinkingTokens: Math.round(avg(llmRows.map((r) => r.thinkingTokens))),
    avgMs: Math.round(avg(llmRows.map((r) => r.ms))),
  },
};

const byCategory: Record<string, { correct: number; miss: number; wrong: number }> = {};
for (const r of rows) {
  byCategory[r.category] ??= { correct: 0, miss: 0, wrong: 0 };
  byCategory[r.category][r.grade]++;
}

console.log("\n=== Summary ===");
console.log(JSON.stringify(summary, null, 2));
console.log("\n=== By category ===");
console.table(byCategory);

const wrong = rows.filter((r) => r.grade === "wrong");
if (wrong.length) {
  console.log("\n=== Answers graded wrong (check these by hand) ===");
  for (const r of wrong) console.log(`\n${r.id} [${r.category}] Q: ${r.question}\n   A: ${r.answer}`);
}

const resultsDir = new URL("../../results/", import.meta.url);
mkdirSync(resultsDir, { recursive: true });
const stamp = new Date().toISOString().replace(/[:.]/g, "-");
const outFile = new URL(`${MODE}-${stamp}.json`, resultsDir);
writeFileSync(outFile, JSON.stringify({ mode: MODE, model: MODEL, runAt: new Date().toISOString(), summary, byCategory, rows }, null, 2));
console.log(`\nSaved: ${outFile.pathname}`);