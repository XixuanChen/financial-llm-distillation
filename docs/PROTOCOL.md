# Frozen benchmark and analysis plan

This synthetic experiment tests numerical option valuation. It compares the same questions across a frozen teacher, an untouched student, a separately initialized teacher-only adapter and a second adapter trained on teacher and solver answers. It cannot establish performance on traded contracts or financial reasoning in general.

## Split audit

Seed 42 produces **4,284 distinct prompts in 714 disjoint families**. Every default split is evenly divided between calls and puts and across the three valuation methods. These are assigned questions before filtering malformed training responses. Smoke is an offline fixture. Pilot and full results are separate.

| Profile | Split | Questions | Families | Each method | Each option type | Unseen volatility |
|---|---|---:|---:|---:|---:|---:|
| Smoke | Train | 12 | 2 | 4 | 6 | 0 |
| Smoke | Validation | 6 | 1 | 2 | 3 | 0 |
| Smoke | Test | 6 | 1 | 2 | 3 | 6 |
| Pilot | Train | 120 | 20 | 40 | 60 | 0 |
| Pilot | Validation | 30 | 5 | 10 | 15 | 0 |
| Pilot | Test | 60 | 10 | 20 | 30 | 12 |
| Full | Train | 3,000 | 500 | 1,000 | 1,500 | 0 |
| Full | Validation | 450 | 75 | 150 | 225 | 0 |
| Full | Test | 600 | 100 | 200 | 300 | 120 |

### Question file SHA-256 fingerprints

Hashes cover the ordered question records including exact wording, rounded observations, metadata and IDs. The private manifest also fingerprints the reference files and the combined split audit. The pilot can select a common format reminder before the full run. That setting is recorded separately from the fixed question bodies.

| Profile | Split | SHA-256 |
|---|---|---|
| Smoke | Train | `6b91d1fefa12cf97f9267b88a9882cedb16c36939e90d82314436cb7bd122444` |
| Smoke | Validation | `390395ddacf3d45cf100842a6afa9044aff0237989d81138224872b46ff6abd3` |
| Smoke | Test | `f280e938b8fb8a00613dea10fac83440920cd0dcddfa20387764f63f4586a951` |
| Pilot | Train | `ec29aad171e8402606b2e40f68bdef925b6fec167aadaa605d962ea4e56d6765` |
| Pilot | Validation | `c59102e0ecd0017d142fd1b3ebb98e689b448a30ff9a07e511264112714f3b96` |
| Pilot | Test | `e7f04a3d734483fe7a157dc3c4db2333e4d1ce491ba2458c16b94ba615e3d227` |
| Full | Train | `b6f3a825290d8cb1b50533e88e647735917cf5caabf6fbf1441cdd3b10904e49` |
| Full | Validation | `fee13af3da7613d0275f3b118c138d9274aba1f728051e4d7f856545afc318bb` |
| Full | Test | `7d9915d255be9d3ab7e0ee2a8a6a93b3ee8dbb3cc5f54fc4d5a171f21e2b6002` |

## Generation and leakage checks

1. Form the Cartesian grid of strike/spot ratios from 0.70 through 1.30 in increments of 0.03, 13 maturities from 0.04 through 2 years, and annual volatilities from 0.10 through 0.40 in increments of 0.02. Shuffle once with NumPy PCG64. Partition the shuffled positions modulo 18 into mutually exclusive profile and split slots before rendering. The code lists the exact slots and maturities. A custom count uses a prefix of its own allocation. Choose multiples of six for exact balance. Excess requests fail instead of recycling contracts.
2. Use every fifth test family, starting at the first, for unseen volatility. Pilot uses 0.42, 0.44, 0.46 or 0.48. Full uses 0.50, 0.55, 0.60 or 0.65. Smoke uses a separate higher range. No training or validation family draws from these ranges. The `ood` flag is for analysis only.
3. Draw spot from 50 to 200 by 5, continuously compounded annual rate from −0.005 to 0.055 by 0.005 and continuous yield from 0 to 0.03 by 0.005. Hash the sorted contract parameters with SHA-256. Also reject reuse of a ratio, maturity and volatility triple even if spot, rates or yields differ. The minimum grid spacings for distinct coordinates are 0.03, 0.04 and 0.02 respectively.
4. Generate all six method and option-type combinations for each family. Keep the same terminal observations for both sample-based legs. Rotate CRR depths of 1, 2, 3 and 5 steps and alternate European and American exercise across blocks so both occur at each depth. Rotate sample counts of 4, 8 and 16. Select one of three phrasings from the family seed. Reject duplicate question IDs and texts. Tests check disjointness across all nine splits.
5. Compute references with [the independent engines](EXAMPLES.md) using only the displayed decimals. A CRR target is the selected finite tree price. Sample-based questions use the discounted mean payoff for exactly the terminal prices printed to four decimals. The separate large simulation only tests convergence. Store labels apart from questions. The training loader rejects any split except train and opens only a manifest and training questions. Separate code joins permitted labels for hybrid training and validation.

## Supervision and evaluation

Pass only the prompt to each model's native template. Require a single JSON object with a numeric price in dollars per share. Accept one finite unquoted number under the sole key `price`. Reject duplicate keys, booleans, missing or extra fields, code fences and commentary. Format both kinds of training target to four decimal places, for example `{"price": 10.4506}`. A finite teacher price remains eligible irrespective of its sign or accuracy. Allow one format-only retry on malformed training outputs. Both arms use the same eligible training IDs. Scaling requires at least 90% valid teacher training answers per pilot method, with up to two pilot format revisions.

Apply answer-only mean token cross-entropy. Pure uses the teacher answer. Hybrid weights the teacher answer and the independent answer equally after normalizing each sequence separately. Fit both arms for the same scheduled duration chosen in the pilot. Use validation for diagnostics and the final scheduled checkpoints for the primary comparison.

Keep test scores sealed until the settings and both checkpoints are frozen. Use one cached answer per model per question with a shared generation budget and no test repairs. A hit requires a valid price within the greater of $0.05 and 1% of the absolute independent reference, including endpoints. All assigned questions count in hit rates and coverage. Invalid or absent predictions miss. Report MAE, RMSE, median and 95th percentile absolute errors in dollars per share on valid predictions, with denominators. Repeat on the common valid subset.

Report overall results and breakdowns by method, exercise style for trees, unseen volatility, moneyness and maturity. Within 5% of unity in spot/strike counts as at the money. Above this band calls are in the money and puts are out of the money, with the reverse below the band. Maturity bins are under 0.25 years, 0.25 through 1 year, and over 1 year.

Use paired differences in hit rates with 95% percentile intervals from 5,000 resamples of scenario families with replacement. Each selected family retains all its questions and all four predictions. This quantifies sampling variation across contracts. It does not model teacher judgments. Count wins in both directions and flag intervals containing zero as inconclusive. Treat slices as exploratory. Report batch-one inference timing after warm-up, separate solver timing and incremental generation and training costs before estimating any break-even point.
