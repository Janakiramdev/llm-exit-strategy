import {  FunctionTool, InMemoryRunner, isFinalResponse, LlmAgent } from "@google/adk";
import { Content} from "@google/genai";
import z from "zod";

type Mode = "llm" | "code" | "hybrid";
const MODE = (process.env.MODE?? "hybrid") as Mode;

// data
const orders: Record<string, {status: string; total: number}> = {
    "ORD-001": { status: "delivered", total: 139.97 },
    "ORD-002": { status: "processing", total: 129.99 },
}
// Common function
function lookupOrder(orderId: string){
    const id = orderId.trim().toUpperCase();
    return orders[id]?? {error: `Order ${id} not found`};
}

// Start: A tool with plain function. It doesn"t know an LLM exists
const getOrder = new FunctionTool({
    name: "get_order",
    description: "Get the status and total of an order by its ID, e.g. ORD-001",
    parameters:z.object({orderId: z.string()}),
    execute: ({orderId}) => lookupOrder(orderId),
})
// End: A tool with plain function. It doesn"t know an LLM exists

// Start: Plain code
const ORDER_ID = /\bORD-\d{3}\b/i;
const STATUS_INTENT = /\b(where|status|track|tracking)\b/i;
function codeAnswer(question: string):string | null {
    const idMatch = question.match(ORDER_ID);
    if (!idMatch || !STATUS_INTENT.test(question) ) return null;
    const orderId = idMatch[0];
    const result = lookupOrder(orderId);
    if ("error" in result) return `I couldn't find order ${orderId.toUpperCase()}. Please check the order ID.`;
    return `Order ${orderId} is ${result.status}. Order total: $${result.total.toFixed(2)}.`;
}
// End: Plain code

// Helper method: Returns the most recent text the user typed, skipping tool results.
function getUserQuestion(contents: Content[]): string {
  for (let i = contents.length - 1; i >= 0; i--) {
    const message = contents[i];
    if (message.role !== "user") continue;

    const text = (message.parts ?? [])
      .map((part) => part.text ?? "")
      .join("")
      .trim();

    if (text) return text;   // found the user"s question
  }
  return "";
}

// Start: The switch: runs before every LLM call
let llmCalls = 0

function codeFirst({request}:{request: any}){
    const question = getUserQuestion(request.contents??[]);
    if(MODE !== "llm") {
        const answer = codeAnswer(question);
        if(answer) return { content: { role: "model", parts: [{ text: answer }] } };
        //If mode is code and no answer found then return custom response
        if (MODE == "code") {
            return { content: { role: "model", parts: [{ text: "Sorry, I can only answer order status questions that include an order ID like ORD-001." }] } };
        }
    }
    llmCalls++;
    return undefined; // let the LLM handle it
}
// End: The switch: runs before every LLM call

// Start: The agent
const agent = new LlmAgent({
    name: "order_support",
    model: "gemini-flash-latest",
    instruction: "You are a customer support agent. Only answer questions about orders.",
    tools: [getOrder],
    beforeModelCallback: codeFirst,
})
// End: The agent

//Let's run same question in each mode
const runner = new InMemoryRunner({ agent });
const questions = [
  "Where is order ORD-001?",                                 // clean, structured
  "what's the status of ord-002",                            // lowercase, no punctuation
  "Track ORD-999",                                           // order doesn't exist
  "Can I return ORD-001?",                                   // has an ID, different intent
  "My order from last week hasn't arrived. It was $129.99.", // no ID at all
];
console.log(`MODE = ${MODE}`);
// One helper: ask a question, get the final answer text back.
async function ask(question: string): Promise<string> {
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

for (const question of questions) {
  llmCalls = 0;
  const start = performance.now();
  const answer = await ask(question);
  const ms = Math.round(performance.now() - start);

  console.log(`\nQ: ${question}`);
  console.log(`A: ${answer}`);
  console.log(`   ${ms} ms, ${llmCalls} LLM call(s)`);
}
