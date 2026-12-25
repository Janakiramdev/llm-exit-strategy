
import { InMemoryRunner } from "@google/adk";
import { createAgent, ask, metrics, resetMetrics, type Mode } from "./core.js";

const MODE = (process.env.MODE ?? "hybrid") as Mode;
const runner = new InMemoryRunner({ agent: createAgent(MODE) });

//Let's run same question in each mode
const questions = [
  "Where is order ORD-001?",                                 // clean, structured
  "what's the status of ord-002",                            // lowercase, no punctuation
  "Track ORD-999",                                           // order doesn't exist
  "Can I return ORD-001?",                                   // has an ID, different intent
  "My order from last week hasn't arrived. It was $129.99.", // no ID at all
];
console.log(`MODE = ${MODE}`);

for (const question of questions) {
  resetMetrics();
  const start = performance.now();
  const answer = await ask(runner, question);
  const ms = Math.round(performance.now() - start);

  console.log(`\nQ: ${question}`);
  console.log(`A: ${answer}`);
  console.log(`   ${ms} ms, ${metrics.llmCalls} LLM call(s), route: ${metrics.route}`);
}
