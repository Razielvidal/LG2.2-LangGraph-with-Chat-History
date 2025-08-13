// src/agent_chat.js
import { config } from "dotenv";
config({ override: true });

import { v4 as uuidv4 } from "uuid";
import { ChatGroq } from "@langchain/groq";
import { createReactAgent } from "@langchain/langgraph/prebuilt";
import { retrieveDocsTool } from "./tools/retriever.js";
import { HumanMessage } from "@langchain/core/messages";

// LLM
const llm = new ChatGroq({
  model: "llama-3.1-8b-instant",
  temperature: 0.2,
});

const agent = createReactAgent({
  llm,
  tools: [retrieveDocsTool],
  // optional: step limit to demonstrate multi-step behavior safely
  maxIterations: 5,
});

async function run() {
  const thread = process.env.THREAD_ID || `agent-${uuidv4()}`;

  // A prompt that likely needs multiple tool uses (e.g., refine, then ask again)
  const question = "Find what the tutorial says about RAG retrieval and then give a short example with citations.";
  const result = await agent.invoke(
    { messages: [new HumanMessage(question)] },
    { configurable: { thread_id: thread } }
  );

  const final = result.messages.at(-1)?.content;
  console.log("\n=== AGENT FINAL ANSWER ===\n");
  console.log(final || "(no answer)");
}

run().catch(e => {
  console.error("LG2.2 agent error:", e);
  process.exit(1);
});
