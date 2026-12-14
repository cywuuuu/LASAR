#!/bin/bash
set -uo pipefail

if [[ $# -lt 3 ]]; then
    echo "Usage: $0 <model_path> <category> <sft|nosft> [policy_strategy] [gpus]"
    echo "Example: $0 ./output_dir_sports_two_stage_kl/final_checkpoint Sports nosft"
    exit 1
fi

exp_name="$1"
category="$2"
prompt_mode="$3"
policy_strategy="${4:-argmax}"
gpus="${5:-0,1,2,3,4,5,6,7}"

cd "$(dirname "$0")/.." || exit 1
PY=${PYTHON:-python}

if [[ ! -d "$exp_name" ]]; then
    echo "Error: model path does not exist: $exp_name"; exit 1
fi
# Auto-enter final_checkpoint
if [[ -d "$exp_name/final_checkpoint" ]] && [[ ! -f "$exp_name/config.json" ]]; then
    echo "Detected final_checkpoint subdirectory, using: $exp_name/final_checkpoint"
    exp_name="$exp_name/final_checkpoint"
fi

case "$prompt_mode" in
    sft)   PROMPT_ARGS=(--use_sft_prompt) ;;
    nosft) PROMPT_ARGS=() ;;
    *) echo "Error: the 3rd argument must be sft or nosft (got: $prompt_mode)"; exit 1 ;;
esac

exp_name_clean=$(basename "$exp_name")
if [[ "$exp_name_clean" == "final_checkpoint" ]]; then
    exp_name_clean="$(basename "$(dirname "$exp_name")")_final"
fi

DATA_PREFIX="${DATA_PREFIX:-Amazon}"
test_file=$(ls ./data/${DATA_PREFIX}/${category}/test/${category}*.csv 2>/dev/null | head -1)
info_file=$(ls ./data/${DATA_PREFIX}/${category}/info/${category}*.txt 2>/dev/null | head -1)
if [[ ! -f "$test_file" ]]; then
    echo "Error: test file not found: ./data/${DATA_PREFIX}/${category}/test/${category}*.csv"; exit 1
fi
if [[ ! -f "$info_file" ]]; then
    echo "Error: info file not found: ./data/${DATA_PREFIX}/${category}/info/${category}*.txt"; exit 1
fi

suffix="_${prompt_mode}_${policy_strategy}"
temp_dir="./temp/${category}-${exp_name_clean}${suffix}"
output_dir="./results/${exp_name_clean}${suffix}"

if [[ -f "$output_dir/final_result_${category}.json" ]]; then
    echo "[skip] $output_dir already has results, not overwriting"; exit 0
fi

rm -rf "$temp_dir"; mkdir -p "$temp_dir" "$output_dir"

echo "Processing: category=$category model=$exp_name_clean prompt=$prompt_mode policy=$policy_strategy"
echo "Splitting test data onto GPUs: $gpus"
$PY ./split.py --input_path "$test_file" --output_path "$temp_dir" --cuda_list "$gpus" || exit 1

# Expand $gpus into an array; split.py names its output files after the GPU ids
IFS=',' read -ra GPU_ARR <<< "$gpus"
for g in "${GPU_ARR[@]}"; do
    [[ -f "$temp_dir/${g}.csv" ]] || { echo "Warning: $temp_dir/${g}.csv missing, skipping GPU $g"; continue; }
    echo "Starting evaluation on GPU $g"
    CUDA_VISIBLE_DEVICES=$g $PY -u ./evaluate.py \
        --base_model "$exp_name" \
        --info_file "$info_file" \
        --category "$category" \
        --test_data_path "$temp_dir/${g}.csv" \
        --result_json_data "$temp_dir/${g}.json" \
        --batch_size 1 \
        --num_beams 50 \
        --max_new_tokens 128 \
        --length_penalty 0.0 \
        --use_latent \
        --start_latent_token "<start_of_thought>" \
        --latent_token "<thought>" \
        --end_latent_token "<end_of_thought>" \
        --n_latent_tokens 2 \
        --use_policy True \
        --policy_strategy "$policy_strategy" \
        "${PROMPT_ARGS[@]}" &
done
echo "Waiting for all evaluation processes to complete..."
wait

if [[ $(ls "$temp_dir"/*.json 2>/dev/null | grep -vc "_nsteps") -eq 0 ]]; then
    echo "Error: no result files produced"; exit 1
fi

actual_cuda_list=$(ls "$temp_dir"/*.json 2>/dev/null | grep -v "_nsteps" \
    | sed 's/.*\///g' | sed 's/\.json//g' | sort -n | tr '\n' ',' | sed 's/,$//')
echo "Merging results from GPUs: $actual_cuda_list"

$PY ./merge.py \
    --input_path "$temp_dir" \
    --output_path "$output_dir/final_result_${category}.json" \
    --cuda_list "$actual_cuda_list" || exit 1

if [[ -f "$output_dir/final_result_${category}.json" ]]; then
    echo "Merging n_steps data..."
    $PY scripts/merge_nsteps.py "$temp_dir" "$output_dir" "$category"
fi

echo "Calculating metrics..."
$PY ./calc.py --path "$output_dir/final_result_${category}.json" --item_path "$info_file"

rm -rf "$temp_dir"
echo "Results saved to: $output_dir/final_result_${category}.json"
