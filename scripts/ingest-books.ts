/**
 * MyHealthID RAG Ingestion Pipeline (scripts/ingest-books.ts)
 * ─────────────────────────────────────────────────────────────────────────────
 * Reads extracted textbook chunks from `konwledge-base/processed/*.jsonl`
 * (or `knowledge-base/processed/*.jsonl`), generates vector embeddings via
 * Google Gemini (`gemini-embedding-001` by default, 768-dim MRL), and upserts
 * them into MongoDB's `knowledge_chunks` collection for Atlas Vector Search.
 *
 * Prerequisites:
 *   1. Extract books first:   python scripts/extract-books.py
 *   2. Configure .env.local:  DATABASE_URL=... and GEMINI_API_KEY=...
 *   3. Push Prisma schema:    npx prisma generate && npx prisma db push
 *
 * Usage:
 *   npx tsx scripts/ingest-books.ts --dry-run
 *   npx tsx scripts/ingest-books.ts --book lippincott --limit 20
 *   npx tsx scripts/ingest-books.ts --resume
 *   npx tsx scripts/ingest-books.ts --batch-size 40 --resume
 */

import "dotenv/config";
import dotenv from "dotenv";
import fs from "node:fs";
import path from "node:path";
import readline from "node:readline";
import { PrismaClient } from "@prisma/client";

// Also load .env.local (Next.js convention) if present
const envLocalPath = path.join(process.cwd(), ".env.local");
if (fs.existsSync(envLocalPath)) {
  dotenv.config({ path: envLocalPath, override: false });
}

interface RawChunk {
  chunkKey: string;
  bookTitle: string;
  sourceFile: string;
  category: string;
  edition?: string;
  page?: number | null;
  pageEnd?: number | null;
  section?: string;
  language?: string;
  content: string;
  charCount?: number;
  estTokens?: number;
}

const EMBEDDING_MODEL = process.env.GEMINI_EMBEDDING_MODEL?.trim() || "gemini-embedding-001";
const EMBEDDING_DIM = Number(process.env.GEMINI_EMBEDDING_DIM || 768);
const GEMINI_API_KEY = process.env.GEMINI_API_KEY?.trim() || "";
const DATABASE_URL = process.env.DATABASE_URL?.trim() || "";

function parseArgs(argv: string[]) {
  const args = {
    dryRun: false,
    resume: false,
    book: "",
    category: "",
    limit: Infinity,
    batchSize: 50,
    delayMs: 250,
  };

  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === "--dry-run") args.dryRun = true;
    else if (a === "--resume") args.resume = true;
    else if (a.startsWith("--book=")) args.book = a.slice(7).toLowerCase();
    else if (a === "--book" && argv[i + 1]) args.book = argv[++i].toLowerCase();
    else if (a.startsWith("--category=")) args.category = a.slice(11).toLowerCase();
    else if (a === "--category" && argv[i + 1]) args.category = argv[++i].toLowerCase();
    else if (a.startsWith("--limit=")) args.limit = Math.max(1, Number(a.slice(8)));
    else if (a === "--limit" && argv[i + 1]) args.limit = Math.max(1, Number(argv[++i]));
    else if (a.startsWith("--batch-size=")) args.batchSize = Math.min(100, Math.max(1, Number(a.slice(13))));
    else if (a === "--batch-size" && argv[i + 1]) args.batchSize = Math.min(100, Math.max(1, Number(argv[++i])));
    else if (a.startsWith("--delay-ms=")) args.delayMs = Math.max(0, Number(a.slice(11)));
  }
  return args;
}

function resolveProcessedDir(): string {
  const candidates = [
    path.join(process.cwd(), "konwledge-base", "processed"),
    path.join(process.cwd(), "knowledge-base", "processed"),
  ];
  for (const dir of candidates) {
    if (fs.existsSync(dir)) return dir;
  }
  throw new Error(
    "Processed chunks directory not found. Run `python scripts/extract-books.py` first."
  );
}

async function readJsonlChunks(filePath: string): Promise<RawChunk[]> {
  const chunks: RawChunk[] = [];
  const rl = readline.createInterface({
    input: fs.createReadStream(filePath, { encoding: "utf8" }),
    crlfDelay: Infinity,
  });
  for await (const line of rl) {
    const trimmed = line.trim();
    if (!trimmed) continue;
    chunks.push(JSON.parse(trimmed) as RawChunk);
  }
  return chunks;
}

function sleep(ms: number) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

async function batchEmbed(texts: string[], titles: string[]): Promise<number[][]> {
  const endpoint = `https://generativelanguage.googleapis.com/v1beta/models/${encodeURIComponent(
    EMBEDDING_MODEL
  )}:batchEmbedContents?key=${encodeURIComponent(GEMINI_API_KEY)}`;

  const requests = texts.map((text, idx) => ({
    model: `models/${EMBEDDING_MODEL}`,
    content: { parts: [{ text }] },
    taskType: "RETRIEVAL_DOCUMENT",
    title: titles[idx] || undefined,
    outputDimensionality: EMBEDDING_DIM,
  }));

  const maxAttempts = 5;
  for (let attempt = 1; attempt <= maxAttempts; attempt++) {
    const res = await fetch(endpoint, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ requests }),
    });

    if (res.ok) {
      const data = (await res.json()) as {
        embeddings?: Array<{ values: number[] }>;
      };
      if (!data.embeddings || data.embeddings.length !== texts.length) {
        throw new Error(
          `Unexpected embedding count: got ${data.embeddings?.length ?? 0}, expected ${texts.length}`
        );
      }
      return data.embeddings.map((e) => e.values);
    }

    const body = await res.text();
    const retryable = res.status === 429 || res.status >= 500;
    if (retryable && attempt < maxAttempts) {
      const waitMs = Math.min(30000, 1500 * Math.pow(2, attempt - 1));
      console.warn(
        `  [Retry ${attempt}/${maxAttempts}] Gemini returned ${res.status}. Waiting ${waitMs}ms...`
      );
      await sleep(waitMs);
      continue;
    }

    throw new Error(`Gemini batchEmbedContents failed (${res.status}): ${body}`);
  }

  throw new Error("Exhausted retries for Gemini batchEmbedContents.");
}

async function main() {
  const args = parseArgs(process.argv.slice(2));
  const processedDir = resolveProcessedDir();

  const jsonlFiles = fs
    .readdirSync(processedDir)
    .filter((f) => f.endsWith(".jsonl"))
    .filter((f) => !args.book || f.toLowerCase().includes(args.book))
    .sort();

  if (jsonlFiles.length === 0) {
    throw new Error(`No matching .jsonl files found in ${processedDir}`);
  }

  console.log("=== MyHealthID RAG Ingestion ===");
  console.log(`Processed dir:   ${processedDir}`);
  console.log(`Embedding model: ${EMBEDDING_MODEL} (${EMBEDDING_DIM} dims)`);
  console.log(`Mode:            ${args.dryRun ? "DRY RUN (no API/DB calls)" : "LIVE INGEST"}`);
  console.log(`Files selected:  ${jsonlFiles.length}`);

  if (!args.dryRun) {
    if (!DATABASE_URL || DATABASE_URL.includes("USER:PASSWORD") || DATABASE_URL.includes("xxxxx")) {
      throw new Error(
        "DATABASE_URL is missing or placeholder in .env / .env.local. Copy .env.example to .env.local and add your MongoDB Atlas URI."
      );
    }
    if (!GEMINI_API_KEY || GEMINI_API_KEY.includes("your-gemini-api-key") || GEMINI_API_KEY.includes("YourActual")) {
      throw new Error(
        "GEMINI_API_KEY is missing or placeholder in .env / .env.local. Create a key at https://aistudio.google.com/ and set GEMINI_API_KEY."
      );
    }
  }

  const prisma = args.dryRun ? null : new PrismaClient();
  let totalProcessed = 0;
  let totalSkipped = 0;
  let totalTokens = 0;

  try {
    for (const file of jsonlFiles) {
      const fullPath = path.join(processedDir, file);
      let chunks = await readJsonlChunks(fullPath);

      if (args.category) {
        chunks = chunks.filter((c) => c.category.toLowerCase() === args.category);
      }
      if (chunks.length === 0) continue;

      const remainingAllowed = args.limit - totalProcessed;
      if (remainingAllowed <= 0) break;
      if (chunks.length > remainingAllowed) {
        chunks = chunks.slice(0, remainingAllowed);
      }

      const fileTokens = chunks.reduce((sum, c) => sum + (c.estTokens || 0), 0);
      totalTokens += fileTokens;
      console.log(
        `\n[FILE] ${file} — ${chunks.length.toLocaleString()} chunks (~${fileTokens.toLocaleString()} est. tokens)`
      );

      if (args.dryRun) {
        totalProcessed += chunks.length;
        continue;
      }

      // Skip already-ingested chunks when --resume is set
      let pending = chunks;
      if (args.resume && prisma) {
        const existing = await prisma.knowledgeChunk.findMany({
          where: {
            sourceFile: chunks[0].sourceFile,
            embeddingModel: EMBEDDING_MODEL,
          },
          select: { chunkKey: true },
        });
        const existingKeys = new Set(existing.map((e) => e.chunkKey));
        pending = chunks.filter((c) => !existingKeys.has(c.chunkKey));
        const skipped = chunks.length - pending.length;
        totalSkipped += skipped;
        if (skipped > 0) {
          console.log(`  Skipping ${skipped.toLocaleString()} already-embedded chunk(s).`);
        }
      }

      for (let i = 0; i < pending.length; i += args.batchSize) {
        const batch = pending.slice(i, i + args.batchSize);
        const texts = batch.map((c) =>
          c.section ? `${c.bookTitle} — ${c.section}\n\n${c.content}` : c.content
        );
        const titles = batch.map((c) =>
          c.section ? `${c.bookTitle}: ${c.section}` : c.bookTitle
        );

        const vectors = await batchEmbed(texts, titles);

        // Upsert batch sequentially inside Promise.all chunks to stay gentle on Atlas
        await Promise.all(
          batch.map((c, idx) =>
            prisma!.knowledgeChunk.upsert({
              where: { chunkKey: c.chunkKey },
              update: {
                bookTitle: c.bookTitle,
                sourceFile: c.sourceFile,
                category: c.category,
                edition: c.edition || null,
                page: c.page ?? null,
                pageEnd: c.pageEnd ?? null,
                section: c.section || null,
                language: c.language || "en",
                content: c.content,
                estTokens: c.estTokens || 0,
                embedding: vectors[idx],
                embeddingModel: EMBEDDING_MODEL,
              },
              create: {
                chunkKey: c.chunkKey,
                bookTitle: c.bookTitle,
                sourceFile: c.sourceFile,
                category: c.category,
                edition: c.edition || null,
                page: c.page ?? null,
                pageEnd: c.pageEnd ?? null,
                section: c.section || null,
                language: c.language || "en",
                content: c.content,
                estTokens: c.estTokens || 0,
                embedding: vectors[idx],
                embeddingModel: EMBEDDING_MODEL,
              },
            })
          )
        );

        totalProcessed += batch.length;
        const doneInFile = Math.min(i + args.batchSize, pending.length);
        console.log(
          `  Embedded & saved ${doneInFile.toLocaleString()}/${pending.length.toLocaleString()} chunks`
        );

        if (args.delayMs > 0 && i + args.batchSize < pending.length) {
          await sleep(args.delayMs);
        }
      }
    }

    console.log("\n=== INGESTION SUMMARY ===");
    console.log(`Chunks processed: ${totalProcessed.toLocaleString()}`);
    console.log(`Chunks skipped:   ${totalSkipped.toLocaleString()}`);
    console.log(`Est. tokens:      ${totalTokens.toLocaleString()}`);
    if (args.dryRun) {
      console.log(
        "\nNext step: Set DATABASE_URL and GEMINI_API_KEY in .env.local, run `npx prisma db push`, then run without --dry-run."
      );
    } else {
      console.log(
        `\nDone! Ensure MongoDB Atlas Vector Search index "${process.env.RAG_VECTOR_INDEX || "knowledge_vector_index"}" exists on collection "knowledge_chunks" with numDimensions=${EMBEDDING_DIM} and similarity="cosine".`
      );
    }
  } finally {
    if (prisma) await prisma.$disconnect();
  }
}

main().catch((err) => {
  console.error("INGESTION ERROR:", err instanceof Error ? err.message : err);
  process.exit(1);
});
