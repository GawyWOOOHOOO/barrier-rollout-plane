# Third-party attribution

No upstream trainer, scheduler or engine implementation is vendored here.
The minimal REINFORCE objective is implemented using PyTorch autograd. PEFT
provides LoRA; Transformers provides the pretrained causal model and tokenizer.
Weights are downloaded separately and excluded from Git.

| Component | Source | License |
| --- | --- | --- |
| PyTorch | https://github.com/pytorch/pytorch/tree/v2.6.0 | BSD-3-Clause and bundled third-party notices |
| Transformers | https://github.com/huggingface/transformers/tree/v4.51.3 | Apache-2.0 |
| PEFT | https://github.com/huggingface/peft/tree/v0.15.2 | Apache-2.0 |
| SmolLM2-135M-Instruct | https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/tree/12fd25f77366fa6b3b4b768ec3050bf629380bac | Apache-2.0, publisher model card applies |
| SQLite | https://sqlite.org/copyright.html | Public domain |

Engineering references, linked for attribution rather than copied code:

- [verl V1 Async Trainer](https://verl.readthedocs.io/en/latest/advance/v1_async_trainer.html), checked December 5, 2026. Its asynchronous modes motivate explicit version/staleness semantics; this project does not reuse its PPO trainer or support mixed-version trajectories.
- [Miles: True On-Policy RL](https://miles.radixark.com/blogs/true-on-policy-rl-bit-exact-rollout-and-training-with-sglang-and-miles), November 23, 2026. Motivates checking rollout/trainer probability parity rather than assuming weight equality suffices. This experiment does not reproduce Miles's distributed results.
- [Williams, 1992](https://doi.org/10.1007/BF00992696), REINFORCE estimator.

Installing dependencies retains their original distribution licenses. No model
weights, external datasets, private lab artifacts or employer code are included.
