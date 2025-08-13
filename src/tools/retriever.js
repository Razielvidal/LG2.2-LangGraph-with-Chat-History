// src/tools/retriever.js
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { z } from "zod";
import { HuggingFaceTransformersEmbeddings } from "@langchain/community/embeddings/hf_transformers";
import { tool } from "@langchain/core/tools";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const indexPath = path.join(__dirname, "..", "data", "index.json");

// cosine helpers
function dot(a, b) { let s = 0; const n = Math.min(a.length, b.length); for (let i=0;i<n;i++) s += a[i]*b[i]; return s; }
function norm(a) { return Math.sqrt(dot(a, a)); }
function cosine(a, b) { const na = norm(a), nb = norm(b); if (!na || !nb) return 0; return dot(a,b)/(na*nb); }

function loadIndex() {
  if (!fs.existsSync(indexPath)) throw new Error(`Missing index at ${indexPath}. Run: npm run rag:index`);
  return JSON.parse(fs.readFileSync(indexPath, "utf8"));
}

// Local embeddings
const embeddings = new HuggingFaceTransformersEmbeddings({
  modelName: "Xenova/all-MiniLM-L6-v2",
});

// Zod schema for the tool
const RetrieverSchema = z.object({
  q: z.string().describe("User question or compact search query."),
  k: z.number().int().min(1).max(10).optional().default(5),
  section: z.enum(["task-decomposition", "retrieval", "prompting", "general"])
    .optional()
    .describe("Optional section filter aligned with metadata.section.")
});

export const retrieveDocsTool = tool(
  async ({ q, k, section }) => {
    const idx = loadIndex();
    const [qvec] = await embeddings.embedDocuments([q]);

    let pool = idx;
    if (section) pool = pool.filter(r => r.metadata?.section === section);

    const scored = pool.map(r => ({
      ...r,
      score: cosine(qvec, r.embedding),
    })).sort((a,b) => b.score - a.score).slice(0, k);

    // Return compact JSON that LLM can read
    return JSON.stringify(scored.map((r, i) => ({
      doc: i + 1,
      score: Number(r.score.toFixed(3)),
      section: r.metadata?.section,
      snippet: r.text.slice(0, 500),
      source: `${r.metadata?.source_url}#chunk-${r.metadata?.chunk_id}`
    })), null, 2);
  },
  {
    name: "retrieve_docs",
    description: "Retrieve top-k relevant context snippets from the local RAG index with optional section filter.",
    schema: RetrieverSchema
  }
);
