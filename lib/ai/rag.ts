/**
 * MyHealthID RAG Retriever (lib/ai/rag.ts)
 * ─────────────────────────────────────────────────────────────────────────────
 * Retrieves grounded, cited medical/pharmacy textbook excerpts from MongoDB
 * Atlas Vector Search (`knowledge_chunks` collection) using Gemini embeddings.
 *
 * Designed for clinical safety:
 * - Returns book title, edition, section, page range, and similarity score.
 * - Filters out low-relevance matches below RAG_MIN_SCORE (default 0.65).
 * - Never throws if MongoDB Vector Search or GEMINI_API_KEY is not configured;
 *   returns an empty list so callers can degrade safely and transparently.
 */

import prisma from "@/lib/prisma";

export interface RetrievedChunk {
  chunkKey: string;
  bookTitle: string;
  sourceFile: string;
  category: string;
  edition?: string | null;
  page?: number | null;
  pageEnd?: number | null;
  section?: string | null;
  language?: string;
  content: string;
  score: number;
}

export interface RetrieveOptions {
  topK?: number;
  minScore?: number;
  categories?: string[];
}

const EMBEDDING_MODEL = process.env.GEMINI_EMBEDDING_MODEL?.trim() || "gemini-embedding-001";
const EMBEDDING_DIM = Number(process.env.GEMINI_EMBEDDING_DIM || 768);
const VECTOR_INDEX = process.env.RAG_VECTOR_INDEX?.trim() || "knowledge_vector_index";
const DEFAULT_TOP_K = Number(process.env.RAG_TOP_K || 5);
const DEFAULT_MIN_SCORE = Number(process.env.RAG_MIN_SCORE || 0.65);

/**
 * Generates a query embedding via Gemini (`RETRIEVAL_QUERY` task type).
 */
async function embedQuery(query: string, apiKey: string): Promise<number[]> {
  const endpoint = `https://generativelanguage.googleapis.com/v1beta/models/${encodeURIComponent(
    EMBEDDING_MODEL
  )}:embedContent?key=${encodeURIComponent(apiKey)}`;

  const res = await fetch(endpoint, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      model: `models/${EMBEDDING_MODEL}`,
      content: { parts: [{ text: query }] },
      taskType: "RETRIEVAL_QUERY",
      outputDimensionality: EMBEDDING_DIM,
    }),
  });

  if (!res.ok) {
    const errText = await res.text();
    throw new Error(`Gemini query embedding failed (${res.status}): ${errText}`);
  }

  const data = (await res.json()) as { embedding?: { values?: number[] } };
  const values = data.embedding?.values;
  if (!values || values.length === 0) {
    throw new Error("Empty embedding vector returned by Gemini.");
  }
  return values;
}

/**
 * Removes obvious personal identifiers (long numeric IDs, phone numbers)
 * before sending a question to the embedding API.
 */
export function sanitizeRagQuery(raw: string): string {
  return raw
    .replace(/\b\d{6,}\b/g, "")
    .replace(/\s{2,}/g, " ")
    .trim()
    .slice(0, 1200);
}

/**
 * Retrieves top-K grounded textbook chunks from MongoDB Atlas Vector Search.
 */
export async function retrieveRelevantChunks(
  rawQuery: string,
  options: RetrieveOptions = {}
): Promise<RetrievedChunk[]> {
  const apiKey = process.env.GEMINI_API_KEY?.trim() || "";
  const isPlaceholder =
    !apiKey ||
    apiKey.includes("YourActualGeminiStudioAPIKey") ||
    apiKey.includes("your-gemini-api-key") ||
    apiKey.startsWith("AIzaSy_placeholder");

  const query = sanitizeRagQuery(rawQuery);
  if (isPlaceholder || query.length < 3) {
    return [];
  }

  const topK = options.topK ?? DEFAULT_TOP_K;
  const minScore = options.minScore ?? DEFAULT_MIN_SCORE;

  try {
    const queryVector = await embedQuery(query, apiKey);

    const vectorSearchStage: Record<string, unknown> = {
      index: VECTOR_INDEX,
      path: "embedding",
      queryVector,
      numCandidates: Math.max(50, topK * 15),
      limit: topK,
    };

    if (options.categories && options.categories.length > 0) {
      vectorSearchStage.filter = {
        category: { $in: options.categories },
      };
    }

    const rawResult = (await prisma.$runCommandRaw({
      aggregate: "knowledge_chunks",
      pipeline: [
        { $vectorSearch: vectorSearchStage },
        {
          $project: {
            _id: 0,
            chunkKey: "$chunk_key",
            bookTitle: "$book_title",
            sourceFile: "$source_file",
            category: 1,
            edition: 1,
            page: 1,
            pageEnd: "$page_end",
            section: 1,
            language: 1,
            content: 1,
            score: { $meta: "vectorSearchScore" },
          },
        },
      ],
      cursor: {},
    })) as { cursor?: { firstBatch?: RetrievedChunk[] } };

    const docs = rawResult?.cursor?.firstBatch ?? [];
    return docs.filter((d) => typeof d.score === "number" && d.score >= minScore);
  } catch (err) {
    console.warn("[RAG] Vector search unavailable or failed:", err);
    return [];
  }
}

/**
 * Formats retrieved chunks into a citation-friendly block for LLM system prompts.
 */
export function formatRetrievedContext(chunks: RetrievedChunk[]): string {
  if (!chunks || chunks.length === 0) {
    return "No relevant passages were retrieved from the medical reference library for this query.";
  }

  return chunks
    .map((c, idx) => {
      const pageLabel =
        c.page == null
          ? "p. N/A"
          : !c.pageEnd || c.pageEnd === c.page
          ? `p. ${c.page}`
          : `pp. ${c.page}-${c.pageEnd}`;
      const sectionPart = c.section ? ` | Section: ${c.section}` : "";
      const editionPart = c.edition ? ` [${c.edition}]` : "";
      return [
        `[SOURCE ${idx + 1}] ${c.bookTitle}${editionPart} (${c.category}) — ${pageLabel}${sectionPart} | relevance=${c.score.toFixed(2)}`,
        c.content,
      ].join("\n");
    })
    .join("\n\n---\n\n");
}
