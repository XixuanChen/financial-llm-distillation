# Local distillation for synthetic option pricing

Can a small model learn to price options by copying a larger model? Does equal supervision from an independent solver help? This controlled study compares a frozen teacher, an unmodified student and two separately trained LoRA adapters on identical contracts.

**Status** · Numerical engines verified. See [progress](PROGRESS.md).

<!-- measured -->
No model accuracy results are available yet.
<!-- end measured -->

The study uses synthetic calls and puts, with prices in dollars per share. It covers Black–Scholes, finite European and American CRR trees, and discounted payoffs on explicit terminal samples. It does not assess live trading or general financial reasoning.

The [worked examples](docs/EXAMPLES.md) show why a theoretical price, a specified tree and a sample estimate can give different answers for a vanilla option.

The experiment runs locally. Only reviewed source, documentation, synthetic examples and aggregate results are eligible for publication. The default Git ignore rule excludes all other paths. The publisher independently checks the path list, file contents, author, account, repository identity and remote history.

The tested environment uses Python 3.12.14 and PyTorch 2.10.0 with CUDA 12.8 on an RTX 5080 Laptop GPU. Install the CUDA build first using [PyTorch's wheel instructions](https://pytorch.org/get-started/previous-versions/), then use [the pinned dependencies](requirements.txt).
