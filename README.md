# Local distillation for synthetic option pricing

Can a small model learn to price options by copying a larger model? Does equal supervision from an independent solver help? This controlled study compares a frozen teacher, an unmodified student and two separately trained LoRA adapters on identical contracts.

**Status** · Full teacher labels verified. Student evaluation is pending.

<!-- measured -->
## Technical pilot

Pure distillation matched the original student on hit rate. Hybrid training matched pure distillation on hit rate. Neither comparison establishes a clear advantage. This pilot checks the pipeline. Full-run findings are pending.

60 questions in 10 scenario families. A hit falls within the larger of $0.05 per share and 1% of the reference price. Missing and invalid responses count as misses. MAE uses valid outputs.

| System | Hits | Hit rate | Valid | MAE (USD/share) | Mean ms/question |
|---|---:|---:|---:|---:|---:|
| Teacher | 1 | 1.7% | 60 | 10.533 | 1,476.277 |
| Original | 0 | 0.0% | 0 | — | 1,098.220 |
| Pure | 0 | 0.0% | 60 | 12.539 | 512.784 |
| Hybrid | 0 | 0.0% | 60 | 14.638 | 521.740 |

Paired hit-rate differences in percentage points with 95% family bootstrap intervals

- Pure minus Original 0.00 (0.00 to 0.00)
- Hybrid minus Original 0.00 (0.00 to 0.00)
- Hybrid minus Pure 0.00 (0.00 to 0.00)
- Pure minus Teacher -1.67 (-5.00 to 0.00)
- Hybrid minus Teacher -1.67 (-5.00 to 0.00)

These synthetic tasks measure numerical accuracy on fixed inputs. They cannot establish market prices or general financial reasoning.
<!-- end measured -->

The study uses synthetic calls and puts, with prices in dollars per share. It covers Black–Scholes, finite European and American CRR trees, and discounted payoffs on explicit terminal samples. It does not assess live trading or general financial reasoning.

The [worked examples](docs/EXAMPLES.md) show why a theoretical price, a specified tree and a sample estimate can give different answers for a vanilla option.

The [protocol and split audit](docs/PROTOCOL.md) fix the 3,000 training, 450 validation and 600 test questions for the full run. A disjoint technical pilot uses 120, 30 and 60 questions respectively.

## Run on Windows

Follow the [setup and recovery guide](docs/RUNBOOK.md) to prepare the virtual environment. Then run each command from the repository root.

```powershell
.\run.ps1 doctor
.\run.ps1 smoke
.\run.ps1 start
.\run.ps1 status
```

Use `.\run.ps1 pause` at any time and `.\run.ps1 resume` to continue from the latest safe checkpoint. After completion, `.\run.ps1 verify` checks the frozen results and publication status without starting a second experiment.

The [methods note](docs/METHODS.md) explains the comparisons, costs, model selection and licenses. The [training note](docs/TRAINING.md) details the answer-only losses, adapter settings, format checks and recovery tests.

The experiment runs locally. Only reviewed source, documentation, synthetic examples and aggregate results are eligible for publication. The default Git ignore rule excludes all other paths. The publisher independently checks the path list, file contents, author, account, repository identity and remote history.

The tested environment uses Python 3.12.14 and PyTorch 2.10.0 with CUDA 12.8 on an RTX 5080 Laptop GPU. Install the CUDA build first using [PyTorch's wheel instructions](https://pytorch.org/get-started/previous-versions/), then use [the pinned dependencies](requirements.txt).
