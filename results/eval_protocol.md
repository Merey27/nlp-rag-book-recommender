# Evaluation Protocol
## Book RAG Assistant — NLP Project 2026

---

## 1. Назначение документа

Этот файл фиксирует все параметры оценки retrieval-компонента системы.
Цель — обеспечить воспроизводимость и корректность сравнения конфигураций (A/B тест, Top-K vs MMR).

---

## 2. Набор данных для оценки

| Параметр | Значение |
|----------|----------|
| Файл | `eval/queries.csv` (version: commit hash) |
| Число запросов | **40** |
| Число книг в библиотеке | **25** |
| Разметка | Ручная: `relevant_book_ids` — список ID книг, которые считаются релевантным ответом |
| Формат gold | Строка вида `"1"` или `"22,23,24"` (несколько релевантных книг) |
| Категории | biography, business, communication, finance, habits, influence, lifestyle, management, marketing, meaning, mixed, motivation, philosophy, productivity, psychology, sales, self-help, social, spirituality |
| Сложность | easy / medium / hard |

**Важно:** набор запросов и gold-разметка **идентичны** для всех сравниваемых конфигураций.
Никакие запросы не удалялись и не добавлялись между экспериментами.

---

## 3. Retrieval — параметры

### 3.1 Top-K

| Параметр | Значение |
|----------|----------|
| `k` | **10** |
| Метод | Cosine similarity (inner product на нормализованных векторах) |
| FAISS index | `IndexFlatIP` (точный поиск, без approximation) |
| Нормализация | `normalize_embeddings=True` (L2-нормализация перед индексированием) |

### 3.2 MMR (Maximal Marginal Relevance)

| Параметр | Значение |
|----------|----------|
| `k` (финальный результат) | **10** |
| `fetch_k` (кандидаты) | **30** |
| `λ (lambda_mult)` | **0.7** |
| Формула | `MMR_score = λ · Relevance − (1−λ) · max_sim_to_selected` |

### 3.3 Embedding text (одинаково для всех конфигов)

Текст, который кладётся в индекс, строится функцией `build_embedding_text()` в `pipeline/index.py`:

```
Книга: {title}. Автор: {author}. Жанр: {genre}.
{summary_short}
Теги: {tags}
Ключевые идеи: {key_takeaways}
Для кого: {audience}
Не подойдёт если: {when_not_recommended}
```

> **Примечание:** summary_long и evidence_snippets исключены — эксперименты показали, что они добавляют шум и снижают MRR.

---

## 4. Модели эмбеддингов (A/B)

| Конфиг | Модель | Query prefix | Passage prefix | dim |
|--------|--------|-------------|----------------|-----|
| Baseline | `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` | `` | `` | 384 |
| **Новый** | `intfloat/multilingual-e5-large` | `query: ` | `passage: ` | 1024 |

> ⚠️ **CRITICAL — Asymmetric Encoding:**
> `intfloat/multilingual-e5-large` **требует** разных префиксов для запросов и документов.
> Без префиксов модель деградирует (авторы сообщают о падении метрик ~5–15%).
> Реализовано: документы индексируются с `"passage: "`, запросы кодируются с `"query: "`.
> Источник: [intfloat/multilingual-e5-large model card](https://huggingface.co/intfloat/multilingual-e5-large)
> Константы: `E5_QUERY_PREFIX`, `E5_PASSAGE_PREFIX` в `pipeline/config.py`.

---

## 5. Метрики

### 5.1 Формулы

**Recall@K:**
```
Recall@K(q) = |retrieved_K(q) ∩ gold(q)| / |gold(q)|
avg_Recall@K = mean over all queries
```

**MRR (Mean Reciprocal Rank):**
```
MRR(q) = 1 / rank_of_first_relevant_book
       = 0 if no relevant book in retrieved list
avg_MRR = mean over all queries
```

> **Примечание:** MRR здесь не ограничен по K — учитывается весь список из 10 результатов.
> Если нужен MRR@K (например MRR@5), это эквивалентно MRR с retrieval списком длиной K.

### 5.2 Что считается "релевантным"

- Если `gold = ["22", "23", "24"]` (несколько книг), то любая из них в топ-K засчитывается как hit
- Recall считается как доля найденных из gold-множества: частичное совпадение учитывается
- MRR берётся по первой найденной релевантной книге

---

## 6. Детерминированность и необходимость повторных прогонов

| Компонент | Детерминирован? | Обоснование |
|-----------|-----------------|-------------|
| Embedding inference (E5-large/MiniLM) | ✅ Да | Нет dropout/sampling на inference; одинаковый input → одинаковый output |
| FAISS `IndexFlatIP` | ✅ Да | **Точный** (exhaustive) поиск, нет approximation (не HNSW/IVF) |
| Recall@K / MRR | ✅ Да | Детерминированные функции от детерминированного retrieval |
| MMR выбор | ✅ Да | Greedy детерминированный алгоритм |
| LLM генерация (Gemini 2.0 Flash) | ❌ Нет | temperature > 0, внешний API |

**Вывод о повторных прогонах:**

> Retrieval метрики (Recall@K, MRR) — **не требуют** повторных запусков.
> Одинаковый запрос + одинаковый индекс → идентичные результаты при каждом прогоне.
> Вариативность отсутствует: нет randomness ни в encoding, ни в FAISS.
> Запуск 3–5 раз дал бы одни и те же числа до последнего знака.

**Где повторные прогоны нужны:**
LLM-генерация (quality of answer text) не входит в автоматические метрики.
Если бы generation оценивалась автоматически (LLM-as-judge) — нужно было бы:
- 3–5 запусков с разными seeds
- Предоставить mean ± std по каждому запросу

**Вместо повторных прогонов используем paired bootstrap** (раздел 7):
Bootstrap CI даёт оценку неопределённости, возникающей из **конечного размера eval-сета**
(40 запросов), а не из стохастичности модели.

---

## 7. Статистическая значимость (Bootstrap CI)

Для A/B теста (MiniLM vs E5-large) применён **paired bootstrap** (10 000 итераций):

```
Results saved in: results/bootstrap_ci.json
```

| Метрика | MiniLM | E5-large | Δ | 95% CI (Δ) | p-value | Значимо? |
|---------|--------|----------|---|------------|---------|---------|
| **Recall@5**  | 0.758 | 0.875 | +0.117 | [+0.004, +0.233] | 0.022 | ✅ p < 0.05 |
| Recall@10 | 0.921 | 0.942 | +0.021 | [−0.025, +0.067] | 0.223 | ❌ не значимо |
| **MRR**       | 0.726 | 0.846 | +0.120 | [+0.026, +0.219] | 0.006 | ✅ p < 0.01 |

Bootstrap: n=10 000, seed=42, paired resampling по запросам.

Запустить:
```bash
python -m eval.bootstrap_test
```

---

## 8. Ограничения

1. **Малый корпус (25 книг):** статистическая мощность ограничена — даже при значимом разрыве CI будут широкими
2. **Ручная gold-разметка:** 1 аннотатор, possible bias для похожих книг (например, 3 части Атланта)
3. **Категория "mixed":** запросы с несколькими gold-книгами из разных жанров — retrieval объективно сложнее
4. **Нет оценки generation:** LLM-ответы оцениваются только вручную (~10 запросов), не автоматически

---

## 9. Воспроизводимость

```bash
# Полный eval с текущими параметрами
python -m eval.evaluate

# A/B test
python -m eval.ab_embeddings

# Bootstrap CI
python -m eval.bootstrap_test

# Графики
python -m eval.plot_results
```

Все параметры retrieval централизованы в `pipeline/config.py`.
Версия модели зафиксирована строкой `EMBEDDING_MODEL_NAME = "intfloat/multilingual-e5-large"`.
