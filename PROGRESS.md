# Experiment progress

The project follows eight milestones in order. Each milestone requires its own checks before release.

1. Establish a private local runtime and restrict publication to reviewed files.
2. Verify analytic, finite tree and sampled pricing references.
3. Audit disjoint scenario families and freeze the benchmark.
4. Exercise recovery offline and pass a real four-system pilot.
5. Cache teacher labels and audit coverage.
6. Lock the baseline and train two fresh adapters.
7. Evaluate the four frozen systems on common held-out questions.
8. Rebuild and verify the aggregate report and public delivery.

## Verified work

- Established an empty project history and a restricted publication manifest. Disposable remote tests passed for incremental pushes, private-file exclusion, worker path restrictions and divergence detection.
- Milestone 1 passed. The Windows virtual environment passed dependency checks, CUDA matrix multiplication and a real NF4 layer on the RTX 5080 Laptop GPU. The authenticated owner, public repository and branch tip were verified.
- Milestone 2 passed. Eight reference tests cover option bounds, parity, expiry, zero volatility, finite trees, early exercise, displayed samples and ten seeded 200,000-path comparisons.
- Milestone 3 passed. The frozen design contains 714 disjoint scenario families across all profiles. The full test set reserves 120 of 600 questions for unseen volatility ranges. The split hashes, exact displayed inputs and loader boundaries passed five audit tests.
- Milestone 4 offline checks passed. All 34 tests and 11 isolated stages succeeded, including tiny-model gradient updates, interruption and recovery, adapter reload and cached report reconstruction. The fixture supplies no evidence about real-model accuracy.
- The pilot fixed the full training schedule at one epoch for both arms.
- Milestone 4 passed. The pilot recorded 120 eligible teacher labels, 30 validation questions and 60 held-out questions per system. Both final adapters reproduced their validation probes after reload. The [pilot format audit](docs/METHODS.md#pilot-format-audit) records why the original student had zero valid answers.
- Full teacher coverage verified. 3000 of 3000 training answers eligible.
- Original student revision and local validation probe locked.
- Pure adapter verified after 188 optimizer steps, including probe reload.
