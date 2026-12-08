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

The assistant scores current numbered policy chunks only; Appendix A and other explicitly superseded headings are excluded. It checks query-term coverage against the selected parent section before extracting a sentence or a row from a table. Coverage below the current 0.34 threshold, no matching evidence, an empty question, or an explicit request for a historical policy returns “Please ask HR” with `section: None`. Table answers select a matching condition row (for example a grade) and requested column, rather than combining values across rows. The question is treated as data: instruction-like phrases are removed from search terms and there is no LLM whose prompt can be overridden.

The threshold is a conservative heuristic, not a calibrated probability. It performed as recorded below on this test set; unseen paraphrases and ambiguous multi-section questions need further testing.

## 4. Test set and measured accuracy

The 28-question set, expected answers, sections, and refusal labels are in [`tests/evaluation_questions.json`](./tests/evaluation_questions.json). It includes paraphrases, table/grade lookups, same- and cross-section multi-part questions, an obsolete-policy trap, prompt injection, a mismatched-unit trap, and unsupported requests. It was run against the generated handbook in this workspace.

| Measure | Result |
|---|---:|
| Questions | 28 |
| Right fact (covered questions) | 24 / 24 |
| Right section (covered questions) | 24 / 24 |
| Unsupported questions correctly refused | 4 / 4 |
| Covered questions incorrectly refused | 0 / 24 |

These are results on the local evaluation set, not a claim about the hidden test set. Dense embeddings, more varied employee phrasing, larger multi-part questions, and threshold calibration are next areas to evaluate.

## Sources consulted

- [Elastic: Similarity settings and BM25](https://www.elastic.co/docs/reference/elasticsearch/index-settings/similarity)
- [Sentence Transformers: Semantic search](https://www.sbert.net/examples/sentence_transformer/applications/semantic-search/README.html)
- [FAISS: similarity search and vector indexes](https://github.com/facebookresearch/faiss/wiki)
