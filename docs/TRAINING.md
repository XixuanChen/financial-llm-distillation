# Generation and adapter training

## Local generation

Each child process loads one pinned local checkpoint using Transformers with
remote code disabled. Real runs require CUDA for every model parameter. The
preferred teacher uses bitsandbytes NF4 with double quantization. The unmodified
and trained students use the same precision and inference budget.

Use one user message with the model's native generation template. Qwen3 receives
`enable_thinking=False`. The date argument is fixed to 01 Jan 2025 so a template
that renders today's date remains reproducible. Greedy decoding uses one beam,
the model's end tokens and the configured maximum generation length. The
experiment measures batch-one text-to-text time after one unscored warm-up.
Timing includes tokenization, device transfer, generation and decoding, with
CUDA synchronization at both ends. Peak memory is the maximum allocation
reported by PyTorch in MiB. Driver and external process allocations are separate.

The parser requires a single JSON object containing exactly one `price` key
and a finite numeric value. It accepts a number of either sign. It rejects
quoted numbers, duplicate keys, booleans, Markdown fences and additional text.
Whitespace around the object is allowed. Parseable values remain eligible
regardless of the numerical reference.

The initial protocol uses the original question. Two pilot-only alternatives
are available if teacher coverage falls below the required threshold. Each
adds one line to the original question.

1. `Return only one JSON object. Use the key "price" and an unquoted number.`
2. `Start with {"price": and end with }. No prose or code fences.`

The chosen protocol applies to every system. For a malformed training response,
the only permitted retry adds the line
`Respond again in valid JSON only, with one numeric price and no other fields.`
Test responses never receive a second attempt.

## Training objective

All training targets use fixed four-decimal serialization, for example
`{"price": 10.4506}`. The model conditions on the same native template used
during generation. Prompt labels are masked. Each microbatch contains one
unpadded sequence. The last prompt token predicts the first answer token.
Loss covers the answer plus the tokenizer's end token. The model computes
logits only for those positions. Any context overflow stops the run.

For each question, pure training minimizes the mean token cross-entropy of the
teacher answer. Pure rows contain only an ID, a prompt and a teacher value.
Hybrid training computes the mean for each of two separate sequences and
backpropagates half of each mean. This gives the two answers equal influence
even when their lengths differ. Both models see the same question order.

| Parameter | Setting |
| --- | --- |
| Base | Frozen, reloaded for each arm |
| LoRA projections | Query and value |
| Rank, alpha, dropout | 16, 32, 0.05 |
| Optimizer | AdamW, constant learning rate 0.0002, weight decay 0.01 |
| Gradient norm limit | 1 |
| Accumulation | 16 distinct questions, or the remaining questions at epoch end |
| Epoch order | Shuffle with the run seed plus the zero-based epoch index |
| Diagnostics | Mean training loss, validation hit rate and valid fraction per epoch |
| Primary checkpoint | End of the final scheduled epoch |

The code checks finite loss and finite nonzero gradient norms. It hashes all
frozen tensors before and after fitting, compares fresh and final adapter
weights, and verifies the reloaded base and trained weights. Reported training
seconds include optimizer work and validation and exclude initial model loading.
The first validation question serves as a non-test probe after reloading.

## Recovery and tests

Each arm writes `latest.pt` at least every 25 optimizer steps, at each epoch
boundary and on a requested pause at a batch boundary. The checkpoint includes
the adapter weights, optimizer, scheduler, precision scaler, Python and PyTorch
random states, epoch, shuffled data position and accumulated diagnostics.
Pausing during validation also preserves the next question index, hits and
validity count, so resume can continue the same validation pass.
Recovery checks the input fingerprint before loading those states. The
highest validation hit rate is retained separately in `best.pt` for diagnostics.
The final inference weights are written to `final/adapter.pt` independently.
All three files remain local.

The offline fixture constructs a tiny random Llama on CPU and a byte tokenizer.
It fits real query and value adapters. Synthetic fixture outputs use the sum
of generated token IDs divided by 100 for the student and a deterministic prompt
hash for the teacher. These values serve only to test the pipeline. Unit tests
compare the masked loss against full causal loss, check learning on a repeated
example at a test-only learning rate, and compare interrupted and uninterrupted
training including exact final adapter hashes.

Model behavior and implementation references include the
[Qwen3 model card](https://huggingface.co/Qwen/Qwen3-8B),
[Transformers Llama interface](https://huggingface.co/docs/transformers/v4.57.3/en/model_doc/llama)
and [PEFT adapter documentation](https://huggingface.co/docs/peft/en/developer_guides/checkpoint).
