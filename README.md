# Abductive Commonsense Reasoning (ART): NLP Course Project HS26

Course project for the NLP course at HSLU (Information Technology), HS26, lecturer: Andreas Marfurt.
The task is **Abductive Reasoning in Narrative Text (ART)**: given two observations O₁ and O₂, select the more plausible of two hypotheses that explains what happened in between.

## Disclaimer: AI-assisted code

> **Most of the code in this repository was written with agentic AI support** (coding agents). I have reviewed it and am responsible for it, but it may contain errors, inefficiencies or questionable design choices.
>
> Progress and known weak spots of the AI-generated code are documented in each model's `README.md` under `models/project_2/<model>/`

The tools used are listed under [Tools and attribution](#tools-and-attribution).

## Project links

| Field | Value |
|---|---|
| Author | `Cédric Müller` |
| GitHub repository | <https://github.com/cmedi32/nlp-project-02-abductive-reasoning> |
| Weights & Biases profile | <https://forge.coreweave.com/profile/cmedi32> |
| Weights & Biases project | <https://forge.coreweave.com/wandb/cmedi32-hochschule-luzern/nlp-project-02-abductive-reasoning> |

## Projects

| Project | Methods | Submission |
|---|---|---|
| 1 | Word embeddings, word embeddings with RNN | Week 8 (Ilias) |
| 2 | Transformers: randomly initialized, pretrained, LLM | Week 14 (Ilias) |

## Repository structure

```
.
├── EXPECTATIONS.md                        # Expectations before and during Project 2
├── requirements.txt
├── class_solution/                        # Course solutions (HSLU), reference for the coding agents only
├── modules/                               # Shared stages imported by every notebook: data, text, labels, tokenization, training, evaluation, tracking
├── sweep/sweep_run.py                     # Started by the W&B agent, runs a notebook with the values of one sweep run
├── sweep/run_sweep.sh                     # Creates a sweep for one model and starts its agent in the background
└── models/project_2/
    ├── random/                            # Randomly initialized Transformer
    ├── pretrained/                        # Pretrained Transformer
    └── llm/                               # LLM
        ├── <model>.ipynb                  # Setup, W&B, parameters, optimizer, training
        ├── sweep.yaml                     # random, pretrained: W&B sweep over the notebook config
        ├── README.md                      # Model card: setup, method, W&B logging
        └── weights/                       # Downloads + one folder per run, <run name>-<timestamp> (not tracked in git)
```

## Data

- Source dataset:
[`allenai/art`](https://huggingface.co/datasets/allenai/art) (Bhagavatula et al., 2020), based on ROCStories.
- Course version (duplicates removed, own splits):
 [`amarfurt/art-nlp-hs26`](https://huggingface.co/datasets/amarfurt/art-nlp-hs26)


Each example has two observations, two hypotheses and a label (1 or 2) for the more plausible hypothesis.

## Setup

```bash
git clone https://github.com/cmedi32/nlp-project-02-abductive-reasoning.git
cd nlp-project-02-abductive-reasoning
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
echo "WANDB_API_KEY=<your key>" > .env
jupyter lab
```

### Environment variables

Credentials and host settings are read from `.env` in the project root. The file is ignored by git.

| Variable | Default | Purpose |
|---|---|---|
| `WANDB_API_KEY` | – | W&B API key, see <https://wandb.ai/authorize> (or the `/authorize` page of your host). The only value without a default. |
| `WANDB_BASE_URL` | `https://api.wandb.ai` | W&B host. Change it when logging to a self-hosted / CoreWeave instance. |
| `WANDB_ENTITY` | `cmedi32-hochschule-luzern` | W&B user or team the runs belong to. |
| `HF_TOKEN` | – | Optional, only for higher Hugging Face rate limits or private datasets. |

Variables that are already set in the shell take precedence over `.env`, so a machine
where `wandb login` was already run works without one.

## Reproducing results

1. Open the notebook of the model you want in `models/project_2/<model>/`.
2. Run all cells. Metrics are logged to the W&B project `nlp-project-02-abductive-reasoning` linked above. The best checkpoint stays local in `models/project_2/<model>/weights/<run name>-<timestamp>/`, W&B only stores a reference to it.
3. Random and pretrained runs are reproducible: same notebook, config and seed, same result, see [Reproducibility](#reproducibility).

### Reproducibility

Random and pretrained Transformer. Two settings together make a run repeatable: the seed fixes the random numbers, the
deterministic kernels fix the order of the GPU computations.

| What | Where | Effect |
|---|---|---|
| Seed value | `config["seed"] = 42` in the notebook section "Parameters", also in the run name (`-seed42`) | One number for the whole run. Not swept: sweep runs keep 42 |
| Seed applied | `L.seed_everything(config["seed"], workers=True)`, first line of the notebook section "Model", before the model is built | Seeds Python `random`, NumPy and PyTorch on CPU and GPU: initial weights (random model, new head of the pretrained model), dropout masks, batch order. `workers=True` also seeds DataLoader worker processes (none at the moment) |
| Deterministic kernels | `deterministic=True` in `L.Trainer`, function `fit()` in [`modules/training.py`](modules/training.py) | Lightning sets `torch.use_deterministic_algorithms(True)`, deterministic cuDNN without benchmark and `CUBLAS_WORKSPACE_CONFIG=:4096:8` |

Why both: the seed alone fixes the random numbers, but some CUDA kernels add up in a different order from run to run.
Floating-point sums depend on that order, and the small differences grow during training.

Checked on 2026-12-12: the pretrained hypothesis-only run, repeated with the same seed, gave identical probabilities on
valid and test.

Not covered by the seed: `load_dataset` and `snapshot_download` are not pinned to a revision, and other library versions
or another GPU can give other results with the same seed.

LLM: not seeded, it is not trained and scores without sampling. `SEED = 42` (section "Parameters") only draws the
few-shot demonstrations, with `np.random.default_rng(SEED)` in the section "Few-shot demonstrations".

### Hypothesis-only baseline

Set `"input": "hypothesis_only"` in the notebook config (LLM: `INPUT = "hypothesis_only"` next to `APPROACH`) and run all
cells. The model then sees the two hypotheses without the observations. Results: section "Results" of each model card.

### Hyperparameter sweep (random and pretrained)

```bash
bash sweep/run_sweep.sh pretrained   # or: random; agent log in models/project_2/<model>/agent.log (ignored by git)
```

By hand: `cd models/project_2/<model>`, `wandb sweep sweep.yaml`, `wandb agent <sweep path>`. Run one sweep at a time:
two trainings at once do not fit on an 8 GB GPU.

The sweep maximizes `accuracy/valid`. Choose the best run by it and report its `accuracy/test`: picking by test would make
the reported test accuracy optimistic.

## Tools and attribution

- **Tools used:** `Claude Code - Libraries Referenced in Course Slides`
- **Prior work and external code/models:** ``

## References

- Everything under class_solution belongs to hslu and the lecturer and is only present in this repo to guide coding agents NLP Class ref: https://elearning.hslu.ch/ilias/ilias.php?baseClass=ilrepositorygui&cmdNode=yb:n6&cmdClass=ilobjcoursegui&ref_id=7206312&item_ref_id=0
