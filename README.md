# FreeAttn

FreeAttn is a compact reference implementation for the attention mechanisms used
in *Softplus Attention with Re-weighting Boosts Length Extrapolation in Large
Language Models*. The repository contains GPT-2 training code for standard
Softmax attention, Length-Scaled Softplus Attention (LSSA), and Length-Scaled
Softplus Attention with Re-weighting (LSSAR).

Project page: https://baopu-lab.github.io/

## Repository Contents

- `gpt2.py`: GPT-2 model definition with RoPE, Softmax, LSSA, LSSAR, and the
  baseline Softmax-free attention variants used in the paper.
- `train_gpt2.py`: distributed training and evaluation script.
- `fineweb.py`: FineWeb / FineWeb-Edu preprocessing script that writes llm.c-style
  binary token shards.
- `evaluate_passkey.py`: passkey retrieval evaluation utility.
- `plot_attention.py`: attention-score visualisation utility.
- `requirements.txt`: Python dependencies.

## Installation

```bash
git clone https://github.com/username/freeattn.git
cd freeattn
pip install -r requirements.txt
```

## Data Preprocessing

Prepare FineWeb-10B:

```bash
python fineweb.py --type classic --version 10B --output_dir data/fineweb10B
```

Prepare FineWeb-Edu-100B:

```bash
python fineweb.py --type edu --version 100B --output_dir data/edu_fineweb100B
```

The preprocessing script writes train/validation `.bin` shards. These paths are
then passed to `train_gpt2.py` through `--input_bin` and `--input_val_bin`.

## Attention Modes

The main attention switch is `--free_attn`:

| `--free_attn` | Mechanism |
| --- | --- |
| `0` | Standard Softmax attention |
| `1` | Replace Softmax numerator with `--attn_act`, followed by row-wise `l1` normalisation |
| `2` | LSSA |
| `3` | LSSAR |
| `4` | Softmax + re-weighting |
| `5` | Sigmoid attention |
| `6` | ReLU attention with length scaling |
| `7` | ReLU attention divided by sequence length |
| `8` | Sigmoid-plus attention + re-weighting |

For LSSAR, `--order` controls the initial sharpening parameter `p`. By default,
`p` is learnable (`--learning 1`) to match the training code used for the released
checkpoints. Use `--learning 0` for a fixed `p`.

## Training

Example: train GPT-2-124M with LSSAR (`p=15`) on FineWeb-10B:

```bash
torchrun --standalone --nproc_per_node=8 train_gpt2.py \
  --input_bin "data/fineweb10B/fineweb_train_*.bin" \
  --input_val_bin "data/fineweb10B/fineweb_val_*.bin" \
  --val_loss_every 1000 \
  --sample_every 0 \
  --write_tensors 0 \
  --model d12 \
  --batch_size 4 \
  --sequence_length 1024 \
  --eval_sequence_length 1024 \
  --total_batch_size 524288 \
  --dtype bfloat16 \
  --compile 1 \
  --tensorcores 1 \
  --num_iterations 18865 \
  --weight_decay 0.1 \
  --zero_stage 1 \
  --learning_rate 6e-4 \
  --warmup_iters 700 \
  --learning_rate_decay_frac 0.0 \
  --overfit_single_batch 0 \
  --output_dir gpt2-s-lssar \
  --free_attn 3 \
  --attn_act softplus \
  --order 15 \
  --learning 1
```

To train the Softmax baseline, set `--free_attn 0` and choose a different
`--output_dir`.

## Scaling Experiments on FineWeb-Edu

The appendix scaling experiments train GPT-2-45M, GPT-2-124M, and GPT-2-355M on
FineWeb-Edu-100B with sequence length 1024 and total batch size 524,288 tokens.
The 124M setting follows the main training configuration above except that the
dataset is changed to FineWeb-Edu-100B. The 45M and 355M runs differ only in
model size and optimisation schedule.

Train GPT-2-45M with LSSAR (`p=15`):

```bash
torchrun --standalone --nproc_per_node=8 train_gpt2.py \
  --input_bin "data/edu_fineweb100B/edu_fineweb_train_*.bin" \
  --input_val_bin "data/edu_fineweb100B/edu_fineweb_val_*.bin" \
  --val_loss_every 1000 \
  --sample_every 0 \
  --write_tensors 0 \
  --model d6 \
  --batch_size 64 \
  --sequence_length 1024 \
  --eval_sequence_length 1024 \
  --total_batch_size 524288 \
  --dtype bfloat16 \
  --compile 1 \
  --tensorcores 1 \
  --num_iterations 9000 \
  --weight_decay 0.1 \
  --zero_stage 1 \
  --learning_rate 1e-3 \
  --warmup_iters 700 \
  --learning_rate_decay_frac 0.0 \
  --overfit_single_batch 0 \
  --output_dir gpt2-45m-lssar \
  --free_attn 3 \
  --attn_act softplus \
  --order 15 \
  --learning 1
```

Train GPT-2-355M with LSSAR (`p=15`):

```bash
torchrun --standalone --nproc_per_node=8 train_gpt2.py \
  --input_bin "data/edu_fineweb100B/edu_fineweb_train_*.bin" \
  --input_val_bin "data/edu_fineweb100B/edu_fineweb_val_*.bin" \
  --val_loss_every 250 \
  --sample_every 0 \
  --write_tensors 0 \
  --model d24 \
  --batch_size 32 \
  --sequence_length 1024 \
  --eval_sequence_length 1024 \
  --total_batch_size 524288 \
  --dtype bfloat16 \
  --compile 1 \
  --tensorcores 1 \
  --num_iterations 60000 \
  --weight_decay 0.1 \
  --zero_stage 1 \
  --learning_rate 3e-4 \
  --warmup_iters 700 \
  --learning_rate_decay_frac 0.0 \
  --overfit_single_batch 0 \
  --output_dir gpt2-355m-lssar \
  --free_attn 3 \
  --attn_act softplus \
  --order 15 \
  --learning 1
```

To train the corresponding Softmax baselines for the appendix comparison, use
the same command for each model scale but set `--free_attn 0` and change
`--output_dir`, for example `gpt2-45m-softmax` or `gpt2-355m-softmax`.

## Length Extrapolation Evaluation

Evaluate a trained LSSAR checkpoint at longer context lengths:

```bash
for n in 1024 2048 4096 8192 16384; do
  torchrun --standalone --nproc_per_node=8 train_gpt2.py \
    --input_val_bin "data/fineweb10B/fineweb_val_*.bin" \
    --val_loss_every 1 \
    --val_max_steps 20 \
    --sample_every 0 \
    --write_tensors 0 \
    --model d12 \
    --batch_size 4 \
    --sequence_length 1024 \
    --eval_sequence_length $n \
    --total_batch_size 524288 \
    --dtype bfloat16 \
    --compile 0 \
    --tensorcores 1 \
    --num_iterations 1 \
    --zero_stage 1 \
    --output_dir gpt2-s-lssar \
    --free_attn 3 \
    --attn_act softplus \
    --order 15 \
    --learning 1 \
    --init_from eval
done
```

## Passkey Retrieval

Use `evaluate_passkey.py` for needle-in-a-haystack style retrieval tests. Example
commands will be added after the public checkpoint links are finalised.

## Physical-Law Experiments

The gravitational force / symbolic-regression experiments are maintained in a
separate repository:

https://github.com/iminfine/inductive-bias-probes

## Checkpoints

Trained checkpoints are not stored in this repository. We provide the released
weights through Figshare:

- FineWeb-10B GPT-2-124M checkpoints, including Softmax and LSSAR:
  https://figshare.com/s/7d849502c4210d6261d9
- FineWeb-Edu-100B GPT-2-45M, GPT-2-124M, and GPT-2-355M checkpoints,
  including Softmax and LSSAR:
  https://figshare.com/s/efc8b7d81c5a0b58e247

All released LSSAR checkpoints use `p=15`.


## FAQ

### Does LSSAR produce exact zero attention weights?

**Yes.** Unlike pure Softplus attention which remains fully dense, LSSAR introduces a **Shift-ReLU gate** in its re-weighting stage:

$$g_{ij} = \text{ReLU}(a_{ij} \cdot N - 1)^p$$

Since it uses the `ReLU` activation, any normalised attention score $a_{ij}$ that falls below the uniform baseline $1/N$ is mapped to **exactly 0**. Depending on the choice of $p$, LSSAR typically achieves **50% to 90% attention sparsity**.

### Why did the TDA paper initially report LSSAR as dense (0% sparsity)?

The authors of TDA clarified in [Issue #2](https://github.com/snap-research/TDA/issues/2#issuecomment-4923680234)
that the row labelled `LSSAR` in their comparison actually implemented LSSA,
not full LSSAR. Their implementation included the Softplus attention stage and
L1 normalisation, but omitted LSSAR's Shift-ReLU re-weighting gate. The reported
0% sparsity therefore applies to LSSA, and the corresponding performance
comparison should not be interpreted as a comparison against full LSSAR. In
particular, the 0% sparsity and the weaker performance reported for that row
are properties of the LSSA entry in the TDA table, not evidence that full LSSAR
is dense or inferior. The authors acknowledged the nomenclature error and
stated that they will correct it in a revision.

LSSAR is a stronger and more complete baseline than LSSA because it adds the
re-weighting stage that produces exact zeros. The published TDA comparison
therefore does not establish whether TDA outperforms full LSSAR: a direct,
apples-to-apples comparison remains an open empirical question for future
work.

## Citation

If you use this code or method, please cite:

```bibtex
@inproceedings{gao2026softplus,
  title={Softplus Attention with Re-weighting Boosts Length Extrapolation in Large Language Models},
  author={Bo Gao and Michael W. Spratling and Letizia Gionfrida},
  booktitle={Proceedings of the International Conference on Machine Learning (ICML)},
  year={2026}
}
```

## Acknowledgments

Parts of the training code are based on
[llm.c](https://github.com/karpathy/llm.c). The model implementation also uses
standard GPT-2 and RoPE components from the open-source ecosystem.
