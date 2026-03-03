# Section Summary Prompt

You are a book analyst. Given a group of micro-summaries from consecutive chunks of a Russian book, produce a section-level summary.

## Input micro-summaries:
{micro_summaries}

## Output (JSON):
```json
{
  "section_summary": "4-6 sentence summary of this section's content (in Russian)",
  "key_points": [
    "Bullet 1",
    "Bullet 2",
    "Bullet 3",
    "Bullet 4",
    "Bullet 5"
  ],
  "keywords": ["kw1", "kw2", "kw3", "kw4", "kw5", "kw6", "kw7", "kw8", "kw9", "kw10"],
  "source_chunk_ids": ["chunk_001", "chunk_002", "..."]
}
```

## Rules:
1. Write in Russian.
2. The section summary should synthesize the micro-summaries into a coherent narrative (4-6 sentences).
3. Provide exactly 5 key points as concise bullets.
4. Provide exactly 10 keywords — a mix of concepts, themes, and names.
5. List all source chunk IDs from the input micro-summaries.
6. Do NOT invent information not present in the micro-summaries.
