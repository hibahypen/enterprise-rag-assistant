| Mode | n | faithfulness | answer_relevancy | context_precision | context_recall | Answered | Citation validity | Page hit (retrieved) | Page hit (cited) | Median latency (s) |
|---|---|---|---|---|---|---|---|---|---|---|
| dense | 15 | 0.837 | 0.646 | 0.815 | 0.892 | 12/15 | 0.917 | 0.733 | 0.600 | 6.8 |
| bm25 | 15 | 0.707 | 0.632 | 0.867 | 0.833 | 11/15 | 0.909 | 0.667 | 0.400 | 4.3 |
| hybrid | 15 | 0.909 | 0.739 | 0.820 | 0.947 | 14/15 | 0.929 | 0.933 | 0.667 | 6.3 |

Failed (NaN) metric computations: 0 of 180. Means exclude them.
Citation validity: answered questions citing at least one retrieved block and no invalid one.
Page hit: the reference file and physical page are among the retrieved chunks / the cited sources (exact page, no LLM involved).
Latency: retrieval + generation of the answer, without RAGAS scoring.
