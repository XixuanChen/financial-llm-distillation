# Local distillation for synthetic option pricing

Can a small model learn to price options by copying a larger model? Does equal supervision from an independent solver help? This controlled study compares a frozen teacher, an unmodified student and two separately trained LoRA adapters on identical contracts.

**Status** · Infrastructure checks are in progress. No model accuracy results are available yet. See [progress](PROGRESS.md).

The study uses synthetic calls and puts, with prices in dollars per share. It covers Black–Scholes, finite European and American CRR trees, and discounted payoffs on explicit terminal samples. It does not assess live trading or general financial reasoning.

The experiment runs locally. Only reviewed source, documentation, synthetic examples and aggregate results are eligible for publication. The default Git ignore rule excludes all other paths. The publisher independently checks the path list, file contents, author, account, repository identity and remote history.
