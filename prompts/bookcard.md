# BookCard Prompt (per book)

You are a literary analyst. Given section summaries and metadata for a Russian book, produce a comprehensive BookCard.

## Book metadata:
- Title: {title}
- Author: {author}
- Genre: {genre}

## Section summaries:
{section_summaries}

## Output (JSON):
```json
{
  "book_id": "{book_id}",
  "title": "{title}",
  "author": "{author}",
  "genre": "{genre}",
  "summary_short": "80-120 word summary of the book (Russian)",
  "summary_long": "180-250 word detailed summary of the book (Russian)",
  "tags": ["tag1", "tag2", "...", "tag15"],
  "key_takeaways": [
    "Takeaway 1",
    "Takeaway 2",
    "Takeaway 3",
    "Takeaway 4",
    "Takeaway 5"
  ],
  "audience": "Description of who this book is for (Russian, 1-2 sentences)",
  "when_not_recommended": [
    "Scenario when this book is NOT a good fit",
    "Another scenario"
  ],
  "evidence_snippets": [
    {
      "text": "A short quote or paraphrase from the book",
      "source": "section_X / chunk_Y"
    }
  ]
}
```

## Rules:
1. Write all text fields in Russian.
2. `summary_short`: 80-120 words, capturing the book's core message.
3. `summary_long`: 180-250 words, covering structure, main ideas, and value.
4. `tags`: 10-20 tags — mix of topics, themes, emotions, practical applications.
5. `key_takeaways`: 5-7 actionable or insightful bullet points.
6. `audience`: describe the ideal reader in 1-2 sentences.
7. `when_not_recommended`: 1-2 cases where this book would NOT be a good fit.
8. `evidence_snippets`: 2-3 short quotes or close paraphrases with section/chunk source references.
9. Be faithful to the source material. Do NOT hallucinate.
