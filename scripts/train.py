#!/usr/bin/env python3
"""Shared SFT/RL launcher. Unknown options override training defaults."""
import argparse
import os
from pathlib import Path
import shlex
import subprocess


# Shared defaults for every dataset; override any training option on the command line.
DEFAULTS = {'sft': {'--base_model': 'Qwen3-0.6B',
         '--sample': '-1',
         '--seed': '42',
         '--batch_size': '1024',
         '--micro_batch_size': '8',
         '--stage1_epochs': '10',
         '--stage2_epochs': '20',
         '--stage1_early_stopping_patience': '3',
         '--stage2_early_stopping_patience': '2',
         '--learning_rate': '0.004',
         '--stage1_lr': '0.0005',
         '--stage2_lr': '5e-5',
         '--stage1_eval_steps': '0.02',
         '--stage2_eval_steps': '0.02',
         '--warmup_ratio': '0.08',
         '--lr_scheduler_type': 'cosine',
         '--cutoff_len': '512',
         '--max_grad_norm': '1.0',
         '--group_by_length': 'False',
         '--freeze_LLM': 'False',
         '--use_flash_attention': 'True',
         '--use_torch_compile': 'False',
         '--use_gradient_checkpointing': 'False',
         '--wandb_project': 'MiniOneRec-main',
         '--train_from_scratch': 'False',
         '--two_stage_training': 'True',
         '--use_latent': 'True',
         '--n_latent_tokens': '2',
         '--use_cot': 'True',
         '--align_weight': '0.1',
         '--policy_weight': '0.1',
         '--use_alignment_loss': 'True'},
 'rl': {'--train_batch_size': '8',
        '--eval_batch_size': '8',
        '--num_train_epochs': '1',
        '--gradient_accumulation_steps': '8',
        '--max_completion_length': '128',
        '--max_prompt_length': '512',
        '--eval_step': '0.5',
        '--num_generations': '8',
        '--temperature': '0.6',
        '--learning_rate': '1e-5',
        '--beta': '1e-3',
        '--beam_search': 'True',
        '--test_during_training': 'False',
        '--dynamic_sampling': 'False',
        '--sync_ref_model': 'True',
        '--add_gt': 'False',
        '--reward_type': 'ranking',
        '--use_laser': 'True',
        '--use_policy': 'True',
        '--n_latent_tokens': '2',
        '--use_alignment_projector': 'False',
        '--lambda_penalty': '0.01',
        '--gamma': '0.1',
        '--sigmoid_k': '0.1',
        '--sigmoid_t0': '500',
        '--use_reinforce': 'True',
        '--reinforce_coef': '0.01',
        '--entropy_coef': '0.00001',
        '--reinforce_n_penalty': '0.0005',
        '--use_terminal_kl': 'True',
        '--terminal_kl_weight': '1e-5',
        '--warmup_ratio': '0.03',
        '--max_grad_norm': '0.3'}}

def main():
    parser = argparse.ArgumentParser(description=__doc__, epilog='Training overrides: --stage2_lr 5e-5 --batch_size 512 (SFT), --learning_rate 1e-5 (RL). Paths are relative to the repository root.')
    parser.add_argument('phase', choices=['sft', 'rl'])
    parser.add_argument('--dataset', required=True, help='Dataset/category name, e.g. Beauty, Instruments, Sports')
    parser.add_argument('--data_dir', help='Dataset directory; default: data/Amazon/<dataset>')
    parser.add_argument('--num_processes', type=int, default=8)
    parser.add_argument('--main_process_port', type=int, default=29500)
    parser.add_argument('--accelerate_config', default='config/zero0_opt.yaml')
    parser.add_argument('--dry_run', action='store_true', help='Print the command without launching or requiring data')
    args, extra = parser.parse_known_args()
    if args.num_processes < 1:
        parser.error('--num_processes must be positive')
    root = Path(__file__).resolve().parents[1]
    dataset = {'beauty': 'Beauty', 'instruments': 'Instruments', 'sports': 'Sports'}.get(args.dataset.lower(), args.dataset)
    tag = dataset.lower()
    data = Path(args.data_dir) if args.data_dir else Path('data/Amazon') / dataset
    opts = dict(DEFAULTS[args.phase])
    opts.update({
        '--category': dataset,
        '--train_file': str(data / 'train' / f'{dataset}_5_2016-10-2018-11.csv'),
        '--eval_file': str(data / 'valid' / f'{dataset}_5_2016-10-2018-11.csv'),
        '--sid_index_path': str(data / f'{dataset}.index.json'),
        '--item_meta_path': str(data / f'{dataset}.item.json'),
    })
    cot = str(data / 'cot_split_hidden_states_qwen3_0.6b/cot_split_hidden_states_fixed.parquet')
    if args.phase == 'sft':
        opts.update({'--output_dir': f'output_dir_{tag}_two_stage_kl', '--wandb_run_name': f'sft_{tag}_two_stage_kl', '--cot_hidden_states_file': cot})
        command = ['torchrun', f'--nproc_per_node={args.num_processes}', f'--master_port={args.main_process_port}', 'sft_two_stage.py']
    else:
        opts.update({'--model_path': f'output_dir_{tag}_two_stage_kl/final_checkpoint', '--output_dir': f'output_dir_{tag}_laser_rl_alignment_v2', '--wandb_run_name': f'laser_rl_{tag}_alignment_v2', '--info_file': str(data / 'info' / f'{dataset}_5_2016-10-2018-11.txt'), '--cot_embeddings_path': cot})
        command = ['accelerate', 'launch', '--config_file', args.accelerate_config, '--num_processes', str(args.num_processes), '--main_process_port', str(args.main_process_port), 'rl_laser.py']
    # Replace defaults rather than passing duplicate keyword arguments to Fire.
    i = 0
    while i < len(extra):
        token = extra[i]
        if not token.startswith('--'):
            parser.error(f'Expected a training option, got {token!r}')
        key, equal, value = token.partition('=')
        if not equal:
            if i + 1 < len(extra) and not extra[i + 1].startswith('--'):
                i += 1
                value = extra[i]
            else:
                value = 'True'
        opts[key] = value
        i += 1
    command += [part for pair in opts.items() for part in pair]
    print(shlex.join(command), flush=True)
    if args.dry_run:
        return
    required = ['--train_file', '--eval_file', '--sid_index_path', '--item_meta_path']
    if args.phase == 'sft' and opts.get('--use_cot', 'True').lower() == 'true':
        required.append('--cot_hidden_states_file')
    if args.phase == 'rl':
        required += ['--model_path', '--info_file']
        if opts.get('--use_terminal_kl', 'True').lower() == 'true':
            required.append('--cot_embeddings_path')
    for key in required:
        path = Path(opts[key])
        if not (path if path.is_absolute() else root / path).exists():
            parser.error(f'Missing {key}: {path}. Override this path explicitly if needed.')
    env = os.environ.copy()
    if args.phase == 'rl':
        env.setdefault('NCCL_IB_DISABLE', '1')
        env.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
    subprocess.run(command, cwd=root, env=env, check=True)


if __name__ == '__main__':
    main()
