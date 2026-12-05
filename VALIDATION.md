# Validation status

The code has been checked with Python syntax and shell syntax checks, configuration parsing, and five training primitive unit tests. One-step SFT and GRPO functional tests were performed on a GPU with Qwen3.5-9B and private data. A full-parameter SFT candidate generated a valid prediction on one 71-image case, and a single-case downstream evaluation produced finite metrics. These checks do not establish model quality or reproduce the paper.

The full training budget, paper metrics, a clean dependency installation, and dashboard operation remain unverified. Training data and model checkpoints are not included in this repository. The historical 8200-step SFT adapter contains text-model LoRA parameters; the distributed merged model uses the unchanged base vision encoder. Its relationship to the paper results remains unverified.

## Repository checks

- Python AST parsing passed for all 56 Python files.
- `python -m unittest discover -s tests -p test_training_primitives.py -v`: 5 tests passed.
- `find . -name '*.sh' -type f -print0 | xargs -0 -n1 bash -n`: all shell scripts passed syntax checking.
- Relative links in Markdown files were checked.

These checks do not exercise external model services or a complete training run.
