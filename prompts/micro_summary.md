# Micro-Summary Prompt (per chunk)

You are a careful text analyst. Given a chunk of text from a Russian book, produce a structured micro-summary.

## Input chunk:
{chunk_text}

## Output (JSON):
```json
{
  "micro_summary": "1-2 sentence summary of the chunk's main idea (in Russian)",
  "keywords": ["keyword1", "keyword2", "keyword3", "keyword4", "keyword5"],
  "evidence_snippet": "A short direct quote (<=40 words) from the chunk that captures its essence",
  "skip": false
}
```

## Rules:
1. Write the `micro_summary` in Russian, faithfully reflecting the content.
2. Extract exactly 5 `keywords` — mix of topical and thematic terms.
3. The `evidence_snippet` must be a verbatim quote from the input (<=40 words).
4. Set `skip: true` only if the chunk is junk (table of contents, copyright page, blank, etc.). In that case, other fields can be empty strings / empty list.
5. Do NOT add information not present in the chunk.
