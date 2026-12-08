# Research note: HR handbook assistant

## 1. Chunking

| Option | How it works | Good for | Problem |
|---|---|---|---|
| By heading/section | Keep each numbered policy as a parent record. | Preserves citations, conditions, and policy ownership. | Large sections can rank poorly as a single unit. |
| Fixed-size with overlap | Split every N words and repeat some words between adjacent chunks. | Simple and limits the size of retrieved text. | Can split a table from its header or separate a rule from its exception; overlap also duplicates evidence. |
| Paragraph children within section | Keep the numbered section as parent; split its body at paragraph boundaries, retaining tables as a single block. | Combines precise section citations with focused retrieval. | A paragraph can still contain several related rules; answer selection must use the question context. |

**Choice:** paragraph children under numbered-section parents. Every child keeps the parent ID/title; table blocks remain intact. This supports a precise citation while avoiding fixed-size cuts through table rows.

## 2. Retrieval

| Option | How it works | Good for | Problem |
|---|---|---|---|
| BM25 keyword search | Scores term frequency, document frequency, and document length. | Exact policy terms, grades, amounts, and section numbers. | A paraphrase or synonym may not share terms with the handbook. |
| Dense embedding search | Embeds question and handbook text in a shared semantic vector space, then ranks by similarity. | Paraphrases and semantically related wording. | Exact grades and numbers can be confused; model setup/download adds cost and offline-test complexity. |
| Hybrid | Combines keyword and vector rankings. | Balances exact matches with broader similarity. | Needs a measured fusion and evidence gate; ranking alone does not establish that a policy answers the question. |

**Choice:** a small local hybrid: BM25 plus cosine similarity over sparse TF-IDF vectors, fused by reciprocal-rank fusion. This is deterministic and needs no model download or extra package. The vector branch helps weight shared vocabulary but is **not** a neural semantic embedding; synonym and highly novel paraphrase coverage remains limited. The handbook is small enough for exact in-memory scoring, so FAISS and a persisted vector index would add dependencies without a demonstrated performance benefit.

## 3. Refusing unsupported questions

The assistant indexes current numbered policy chunks and excludes superseded policies and glossary references. Chunks label policy statements separately from examples and procedures; policy answers do not select example scenarios or unrelated numeric values. Candidate selection checks the requested topic, number conditions, and time units. Table answers select a matching condition row (for example a grade) and requested column, rather than combining values across rows. Ambiguous, unsupported, contradictory, or unrelated evidence returns exactly `{"answer": "The handbook does not cover this. Please ask HR.", "section": None}`. Each multipart component is answered independently; its section is cited inline, while `section` retains the first part's section. Instruction-only prompts that request fabricated policy are refused; an instruction fragment cannot replace a supported policy question.

The lexical evidence checks are deterministic rules, not a calibrated probability. The evaluation includes specific benefit eligibility and amount questions, similar-word section collisions, ambiguous allowances, instruction-only attacks, and legitimate policy questions prefixed by an instruction-like fragment. A correct result on the local evaluation does not guarantee coverage of unseen paraphrases or handbooks.

## 4. Test set and measured accuracy

The 58-question set, expected answers, sections, required facts, citations, and refusal labels are in [`tests/evaluation_questions.json`](./tests/evaluation_questions.json). It includes paraphrases, table/grade lookups, same- and cross-section multipart questions, a superseded-policy trap, prompt injection, mismatched units, ambiguous topics, private contact requests, contradictory-policy handling, and unsupported requests. The evaluation checks expected numeric facts with units, specified conditions, correct sections, forbidden claims, and exact unsupported fallbacks. Tests also switch `HANDBOOK_PATH` between distinct handbook files with changed policy values and section numbers.

| Measure | Result |
|---|---:|
| Questions | 58 |
| Supported questions with all required facts | 44 / 44 |
| Supported questions with the right section | 44 / 44 |
| Unsupported questions returning the exact safe fallback | 14 / 14 |
| Supported questions incorrectly refused | 0 / 44 |
| Answers containing a forbidden claim | 0 |
| Multipart cases with all required inline citations | 2 / 2 |

The full `python -m pytest -v` run passed 96 tests against the generated handbook. These are results on the local evaluation set, not a claim about the hidden test set. Dense embeddings, more varied employee phrasing, and larger multipart questions remain possible future evaluation areas; no LLM endpoint is used.

## Sources consulted

- [Elastic: Similarity settings and BM25](https://www.elastic.co/docs/reference/elasticsearch/index-settings/similarity)
- [Sentence Transformers: Semantic search](https://www.sbert.net/examples/sentence_transformer/applications/semantic-search/README.html)
- [FAISS: similarity search and vector indexes](https://github.com/facebookresearch/faiss/wiki)
