# LASAR

Code for the LASAR paper.

## 1. Installation

```bash
pip install -r requirements.txt
```

Base models: `Qwen/Qwen3-0.6B` (training / evaluation), `BAAI/bge-small-en-v1.5` (segmentation).

## 2. Data preparation

### 2.0 Download the prepared data

> **Link:** https://pan.baidu.com/s/19ahi13evN0M5_0AJsQ4amQ?pwd=a238
> **Extraction code:** `a238`

The examples below use Sports. To use another dataset, change the dataset name and the corresponding paths.

Place the contents under `data/Amazon/`, then generate the hidden-state parquet
with `cot_semantic_segmentation.py` (§2.3).

### 2.1 Raw data

For raw data compatible with the included preprocessing script, arrange `<raw>/` with
`Ratings/`, `Review/`, and `Metadata/`, then adapt the following template to your paths:

```bash
# 1) 5-core filtering + train/valid/test split
cd data_processing/preprocess
python amazon18_data_process.py --dataset Sports --user_k 5 --item_k 5 \
    --input_path <raw> --output_path data

# 2) item text embeddings
python text_emb.py --dataset Sports --root data \
    --plm_checkpoint Qwen/Qwen3-4B-Instruct-2507 --max_sent_len 2048

# 3) constrained residual k-means -> semantic IDs
python rkmeans_constrained.py --root data --dataset Sports --k 256 --l 4 --max_iter 100

# 4) convert to the CSV / info layout used by training
cd ../..
python convert_dataset.py --data_dir data/Amazon/Sports --dataset_name Sports \
    --output_dir data/Amazon/Sports --category Sports
```

### 2.2 Teacher CoT

Generated through an OpenAI-compatible endpoint; the prompt is in `data_processing/prompt.py`.
Writes `data/Amazon/Sports/result_<model>.jsonl`.

```bash
cd data_processing
python construct_cot.py --root ../data/Amazon --dataset Sports \
    --model_name <model> --api_key <key> --base_url <url> --ports <port ...>
```

### 2.3 CoT association and hidden-state extraction

Set `ANCHOR_MODEL_PATH` to the model/checkpoint used to encode the CoT anchors.
Pass it explicitly rather than relying on the extraction script's default model.

```bash
export ANCHOR_MODEL_PATH="/path/to/anchor_encoder_checkpoint"
python complete_cot_association.py \
    --csv_path data/Amazon/Sports/train/Sports_5_2016-10-2018-11.csv \
    --jsonl_path data/Amazon/Sports/result_<model>.jsonl \
    --inter_json_path data/Amazon/Sports/Sports.inter.json \
    --output_dir data/Amazon/Sports/cot_associated

python cot_semantic_segmentation.py \
    --cot_csv_path data/Amazon/Sports/cot_associated/enhanced_cot_sports_training_data.csv \
    --model_name "$ANCHOR_MODEL_PATH" --embed_model_name bge-small-en-v1.5 \
    --output_path data/Amazon/Sports/cot_split_hidden_states_qwen3_0.6b/cot_split_hidden_states_fixed
```

The output name must match the path used by the SFT and RL launchers.


## 3. Two-stage SFT

```bash
python scripts/train.py sft --dataset Sports --data_dir data/Amazon/Sports
```

Stage 1 trains the recommendation task; stage 2 adds latent reasoning with the alignment loss.
The SFT launcher runs both stages. Pass `--reuse_stage1_checkpoint <path>` to reuse a Stage 1 checkpoint (see `sft_two_stage.py` for its expected value).

## 4. RL

```bash
python scripts/train.py rl --dataset Sports --data_dir data/Amazon/Sports
```

Starts from the stage-2 SFT checkpoint.

## 5. Checkpoint conversion

RL mid-training checkpoints need conversion before evaluation:

```bash
python scripts/convert_rl_checkpoint.py \
    --run_dir output_dir_sports_laser_rl_alignment_v2 --step 1284 \
    --sft_dir output_dir_sports_two_stage_kl/final_checkpoint
```

Writes `<run_dir>/ckpt1284_eval/`; `--sft_dir` must be the SFT checkpoint the RL run started from.

## 6. Evaluation

```bash
bash scripts/eval.sh <checkpoint_dir> <category> <sft|nosft> [policy_strategy] [gpus]
```

Splits the test set across the given GPUs, runs `evaluate.py` per GPU, then merges and calls
`calc.py` (HR / NDCG at k = 1, 3, 5, 10, 20, 50). `policy_strategy` defaults to `argmax`.

## 7. Hardware

8× L40


## License

Apache-2.0. See `LICENSE`.
