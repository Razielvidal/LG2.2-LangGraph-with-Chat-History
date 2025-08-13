// src/chat_graph.js
import { config } from "dotenv";
config({ override: true });

import { v4 as uuidv4 } from "uuid";
import { ChatGroq } from "@langchain/groq";
import {
  MessagesAnnotation,
  StateGraph,
  START,
  END,
  MemorySaver,
  ToolNode,
} from "@langchain/langgraph";
import { AIMessage, HumanMessage, SystemMessage } from "@langchain/core/messages";
import { retrieveDocsTool } from "./tools/retriever.js";

// LLM with tool binding
const llm = new ChatGroq({
  model: "llama-3.1-8b-instant",
  temperature: 0.2,
}).bindTools([retrieveDocsTool]);

// ------------- Utilities for conditionals -------------
function needsTools(lastAi) {
  // If the model responded with tool_calls, we should execute tools next
  return Array.isArray(lastAi?.tool_calls) && lastAi.tool_calls.length > 0;
}

// ------------- Nodes -------------
// 1) queryOrRespond: add system prompt + let model decide to call tools or answer
async function queryOrRespond(state) {
  const history = state.messages ?? [];
  const sys = new SystemMessage(
    "You are a helpful RAG assistant with memory. " +
    "Use tools when retrieval is needed; otherwise answer briefly. " +
    "If you use retrieved context, cite sources inline like [doc N]."
  );
  const ai = await llm.invoke([sys, ...history]);
  return { messages: [ai] }; // append model output (may contain tool_calls)
}

// 2) tools: execute any pending tool calls (as a ToolNode)
const toolNode = new ToolNode([retrieveDocsTool]);

// 3) generate: after tools run, the LLM sees tool outputs in history and produces final answer
async function generate(state) {
  const sys = new SystemMessage(
    "Given the conversation and any tool outputs, produce a final answer. " +
    "Ground answers in retrieved snippets and cite them like [doc N]. If unknown, say you don't know."
  );
  const history = state.messages ?? [];
  const ai = await llm.invoke([sys, ...history]);
  return { messages: [ai] };
}

// ------------- Graph wiring -------------
const graph = new StateGraph(MessagesAnnotation)
  .addNode("queryOrRespond", queryOrRespond)
  .addNode("tools", toolNode)
  .addNode("generate", generate)
  // START -> queryOrRespond
  .addEdge(START, "queryOrRespond")
  // Conditional: if LLM asked for tools, go to tools; else short-circuit to END
  .addConditionalEdges("queryOrRespond", (state) => {
    const last = [...state.messages].reverse().find(m => m._getType?.() === "ai");
    return needsTools(last) ? "tools" : END;
  }, { tools: "tools", [END]: END })
  // After tools, go to generate
  .addEdge("tools", "generate")
  // Then END
  .addEdge("generate", END);

const app = graph.compile({ checkpointer: new MemorySaver() });

// ------------- Demo runner with chat history -------------
async function run() {
  const thread = process.env.THREAD_ID || `lg22-${uuidv4()}`;

  // Turn 1: ask something open-ended (should trigger retrieval)
  let result = await app.invoke(
    { messages: [new HumanMessage("What is task decomposition in this context?")] },
    { configurable: { thread_id: thread } }
  );
  let last = result.messages.at(-1);
  console.log("\n--- Turn 1 ---\n", last?.content, "\n");

  // Turn 2: follow-up that relies on prior context (memory should help)
  result = await app.invoke(
    { messages: [new HumanMessage("And how does it help in a RAG system? Please cite.")] },
    { configurable: { thread_id: thread } }
  );
  last = result.messages.at(-1);
  console.log("\n--- Turn 2 ---\n", last?.content, "\n");

  // Turn 3: query that may not need tools (tests short-circuit path)
  result = await app.invoke(
    { messages: [new HumanMessage("Summarize your previous two answers in one paragraph.")] },
    { configurable: { thread_id: thread } }
  );
  last = result.messages.at(-1);
  console.log("\n--- Turn 3 ---\n", last?.content, "\n");
}

run().catch(e => {
  console.error("LG2.2 graph error:", e);
  process.exit(1);
});
