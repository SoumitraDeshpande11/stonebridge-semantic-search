# Case Study #85 · Retrieval report

The test used 60 synthetic research records across five departments. Students could see 55 open records. The test set contains 25 natural-language queries, with 20 answerable queries, 10 that depend on metadata filters, and five with no relevant open record. Relevance labels apply to the user's intended filters in every scoring mode.

## Ranking performance

Mean scores over the 20 answerable queries. Precision is the relevant count divided by requested k, so returning fewer than k results still leaves unused slots in the denominator. Recall is the fraction of labelled relevant documents retrieved. MRR averages the reciprocal rank of the first relevant result within k, using zero if none was retrieved. The cutoff was off for these comparisons.

| k | Unfiltered P / R / MRR | Pre-filtered P / R / MRR | Post-filtered P / R / MRR |
| ---: | --- | --- | --- |
| 3 | 0.400 / 0.950 / 0.950 | 0.433 / 0.983 / 1.000 | 0.400 / 0.950 / 1.000 |
| 5 | 0.260 / 0.983 / 0.950 | 0.270 / 1.000 / 1.000 | 0.260 / 0.983 / 1.000 |
| 10 | 0.135 / 1.000 / 0.950 | 0.135 / 1.000 / 1.000 | 0.135 / 1.000 / 1.000 |
| 20 | 0.068 / 1.000 / 0.950 | 0.068 / 1.000 / 1.000 | 0.068 / 1.000 / 1.000 |

Use **k = 5 with pre-filtering** for this sample. It recovered every labelled relevant item. Top 3 had higher precision and missed one relevant item. Increasing k to 10 or 20 added results without increasing measured recall. [Full results](metrics.csv)

## Filter timing

For Q01, “Earlier work on solar pumps for farms,” an unfiltered top three returned E03, M02, and E01. Applying the Mechanical filter after ranking retained only M02. Applying the filter before ranking returned M02, M03, and M01 because all Mechanical candidates were eligible to occupy those three slots. Across the 10 filter-dependent queries at k = 3, pre-filtering raised recall from 0.933 to 1.000 and precision from 0.400 to 0.467. [Per-query results](results_by_query.csv)

## Similarity cutoff

The evaluation selected a cosine cutoff of 0.4556 on a separate set of 10 calibration queries. At k = 5 it suppressed all results for four of the five no-answer test queries, up from zero. The query about end-of-life recycling of EV batteries still returned a battery ageing paper. The cutoff also removed every result for two answerable queries, about handbook citations and radio duty cycling. It is an optional control because this trade-off depends on the query and the sample. [Cutoff results](threshold.csv)

## Student access

Five probes each ranked a restricted record first in the local evaluation control. The student search excluded restricted records before scoring for both filter strategies. Across 80 checks covering both strategies, four k values, and ordinary or explicitly restricted requests, no restricted record appeared. This is a local student-facing demo. A shared deployment would need real identity and access management and would keep the raw corpus server-side.

The results describe a small English-language sample. Applying the same k or cutoff to a larger or different repository would require fresh labels and evaluation.
