import {  FunctionTool, InMemoryRunner, isFinalResponse, LlmAgent } from "@google/adk";
import { Content} from "@google/genai";
import z from "zod";

export type Mode = "llm" | "code" | "hybrid";
export type Route = "code" | "code-refusal" | "llm";
export const MODEL = "gemini-flash-latest";

type Order = { status: string; total: number };

// data
export const orders: Record<string, Order> = {
   "ORD-001": { status: "delivered", total: 139.97 },
  "ORD-002": { status: "processing", total: 129.99 },
  "ORD-003": { status: "shipped", total: 89.5 },
  "ORD-004": { status: "cancelled", total: 45.0 },
  "ORD-005": { status: "out for delivery", total: 210.25 },
}
// Common function
export function lookupOrder(orderId: string){
    const id = orderId.trim().toUpperCase();
    return orders[id]?? {error: `Order ${id} not found`};
}


// Start: Plain code
const ORDER_ID = /\bORD-\d{3}\b/i;
const STATUS_INTENT = /\b(where|status|track|tracking)\b/i;
export function codeAnswer(question: string):string | null {
    const idMatch = question.match(ORDER_ID);
    if (!idMatch || !STATUS_INTENT.test(question) ) return null;
    const orderId = idMatch[0];
    const result = lookupOrder(orderId);
    if ("error" in result) return `I couldn't find order ${orderId.toUpperCase()}. Please check the order ID.`;
    return `Order ${orderId} is ${result.status}. Order total: $${result.total.toFixed(2)}.`;
}
// End: Plain code

// Helper method: Returns the most recent text the user typed, skipping tool results.
export function getUserQuestion(contents: Content[]): string {
  for (let i = contents.length - 1; i >= 0; i--) {
    const message = contents[i];
    if (message.role !== "user") continue;

    const text = (message.parts ?? [])
      .map((part) => part.text ?? "")
      .join("")
      .trim();

    if (text) return text;   // found the user's question
  }
  return "";
}
// End: Helper method

// ---------------------------------------------------------------------------
// Measurements for the current question. The caller resets them each time.
// ---------------------------------------------------------------------------
export const metrics = {
  llmCalls: 0,
  inputTokens: 0,
  outputTokens: 0,
  thinkingTokens: 0,
  route: "llm" as Route,
};

export function resetMetrics() {
  metrics.llmCalls = 0;
  metrics.inputTokens = 0;
  metrics.outputTokens = 0;
  metrics.thinkingTokens = 0;
  metrics.route = "llm";
}

const REFUSAL = "Sorry, I can only answer order status questions that include an order ID like ORD-001.";

function reply(text: string) {
  return { content: { role: "model", parts: [{ text }] } };
}

export function createAgent(mode: Mode) {
  // Start: A tool with plain function. It doesn't know an LLM exists
  const getOrder = new FunctionTool({
      name: "get_order",
      description: "Get the status and total of an order by its ID, e.g. ORD-001",
      parameters:z.object({orderId: z.string()}),
      execute: ({orderId}) => lookupOrder(orderId),
  })
  // End: A tool with plain function. It doesn't know an LLM exists

  // Start: The agent
 return new LlmAgent({
      name: "order_support",
      model: "gemini-flash-latest",
      instruction: "You are a customer support agent. Only answer questions about orders.",
      tools: [getOrder],
      beforeModelCallback: ({ request }: { request: any }) => {
      if (mode !== "llm") {
        const answer = codeAnswer(getUserQuestion(request.contents ?? []));
        if (answer) {
          metrics.route = "code";
          return reply(answer);
        }
        if (mode === "code") {
          metrics.route = "code-refusal";
          return reply(REFUSAL);
        }
      }
      metrics.route = "llm";
      metrics.llmCalls++;
      return undefined; // let the LLM handle it
    },
    afterModelCallback: ({ response }: { response: any }) => {
      const usage = response?.usageMetadata;
      if (usage) {
        metrics.inputTokens += usage.promptTokenCount ?? 0;
        metrics.outputTokens += usage.candidatesTokenCount ?? 0;
        metrics.thinkingTokens += usage.thoughtsTokenCount ?? 0;
      }
      return undefined; // keep the model's response unchanged
    },
  });
  // End: The agent
}

// One helper: ask a question, get the final answer text back.
export async function ask(runner: InMemoryRunner, question: string): Promise<string> {
  let answer = "";
  for await (const event of runner.runEphemeral({
    userId: "user1",
    newMessage: { role: "user", parts: [{ text: question }] },
  })) {
    if (isFinalResponse(event)) {
      answer = event.content?.parts?.map((p: any) => p.text ?? "").join("") ?? "";
    }
  }
  return answer;
}
// End of ask a question