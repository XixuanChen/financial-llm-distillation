# What the comparison measures

Can a small language model price synthetic options more accurately after learning from a larger model? The experiment uses four systems on the same unseen questions. Each comparison answers a different question.

| Comparison | What to look for |
|---|---|
| Pure distillation vs. original student | Does learning from the teacher’s final answers improve accuracy? |
| Hybrid vs. pure distillation | Does giving independent prices half the loss weight help on the same training questions? |
| Each student vs. teacher | Where does a student succeed when the teacher misses, and how often does the reverse occur? |

The [pricing engines](EXAMPLES.md) define correctness. For example, a model can give the theoretical European price and still miss a question about four displayed terminal prices. The target there is the discounted payoff averaged over those four observations. When the contract and method are known, use the corresponding numerical solver directly for a reproducible price.

## Reading the evidence

Start with the [prespecified hit rate and paired intervals](PROTOCOL.md). A model can gain hits simply by formatting more answers correctly. Compare valid coverage and dollar errors on questions all systems answered successfully to assess that possibility. This subset can favor easier questions.

Six questions share each contract family. The 600 full test questions therefore supply 100 families for resampling. The intervals reflect variation across those families at one training seed. They cannot quantify training instability or guarantee performance under a different prompt, model revision or market regime. Treat subgroup comparisons as exploratory. The synthetic tasks support no conclusions about tradable prices or general financial reasoning.

## Time and resource costs

The [training design](TRAINING.md) matches question exposure and optimizer steps. Hybrid training processes two answer sequences per question, so the recipes can differ in compute cost. Compare synchronized, warmed batch-one latency on the same hardware and question mix. Report solver time separately.

For each faster adapter, add teacher labeling time once to its training time, including validation. Divide by the mean seconds saved per question relative to the teacher and round up. This estimates uses needed to recover elapsed time. It excludes setup, model loading outside those stages and final evaluation. If the student saves no time per question, there is no break-even point. This calculation assigns no dollar value to accuracy or electricity.

## Models and attribution

The selected student is Qwen2.5 because local authentication for the gated Llama checkpoint was unavailable. All three student conditions share one base revision. A comparison uses one teacher throughout.

| Role | Upstream model card | License |
|---|---|---|
| Preferred teacher | [Qwen Team · Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) | [Apache 2.0](https://huggingface.co/Qwen/Qwen3-8B/blob/main/LICENSE) |
| Teacher fallback | [Qwen Team · Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B) | [Apache 2.0](https://huggingface.co/Qwen/Qwen3-4B/blob/main/LICENSE) |
| Selected student | [Qwen Team · Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) | [Apache 2.0](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/blob/main/LICENSE) |
| Originally preferred student | [Meta · Llama 3.2 1B Instruct](https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct) | [Llama 3.2 Community License](https://github.com/meta-llama/llama-models/blob/main/models/llama3_2/LICENSE) |

The implementation uses NumPy, PyTorch, Hugging Face Transformers, Accelerate, PEFT and bitsandbytes. Public materials are limited to reviewed source, documentation, synthetic examples and aggregate findings. Model weights, adapters, bulk questions, individual outputs, checkpoints and logs stay local.
