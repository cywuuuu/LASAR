"""
LASAR RL Training Script - Stage 2: GRPO with Latent Reasoning

Based on rl_new.py, modified to:
1. Load SFT checkpoint with LaserCausalLMWrapper
2. Load CoT hidden states for terminal semantic alignment reward
3. Use LaserGRPOTrainer with LASAR reward functions
4. Support dynamic sigmoid step penalty and terminal semantic alignment

Key design: RL stage only does TERMINAL alignment (cos_sim of the last
latent hidden state vs teacher's final hidden state). No intermediate
step alignment because Policy Head predicts variable N per sample.
"""

from datasets import Dataset
from trl import GRPOConfig
import random
import numpy as np
import torch
import torch.nn.functional as F
from data import D3Dataset, SidDataset, RLTitle2SidDataset, RLSeqTitle2SidDataset
from torch.utils.data import ConcatDataset
from transformers import AutoModelForCausalLM, AutoTokenizer
import os
import sys
from laser_grpo_trainer import LaserGRPOTrainer
from fire import Fire
import pickle
import math
import json
import pandas as pd
from laser_model_simplified import LaserCausalLMWrapperSimplified

try:
    from peft import LoraConfig, get_peft_model, TaskType, PeftModel
    PEFT_AVAILABLE = True
except ImportError:
    PEFT_AVAILABLE = False

os.environ['WANDB_MODE'] = 'disabled'


def set_seed(seed):
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_cot_embeddings(cot_path):
    """
    Load CoT hidden states from parquet file.
    Only the LAST segment (terminal state) is stored for each sample,
    since RL stage only does terminal semantic alignment.

    Returns:
        dict: {csv_index: tensor of shape [hidden_size]}  (terminal state only)
    """
    if not os.path.exists(cot_path):
        print(f"[WARNING] CoT hidden states file not found: {cot_path}")
        return None

    print(f"Loading CoT terminal hidden states from {cot_path}")
    cot_df = pd.read_parquet(cot_path)

    cot_embeddings = {}
    for _, row in cot_df.iterrows():
        csv_index = row['csv_index']
        hidden_state = row['hidden_state']
        if csv_index not in cot_embeddings:
            cot_embeddings[csv_index] = []
        cot_embeddings[csv_index].append(hidden_state)

    # Only keep the LAST hidden state per sample (terminal state)
    terminal_embeddings = {}
    for k, states_list in cot_embeddings.items():
        tensor = torch.tensor(states_list, dtype=torch.float32)
        # Take the last segment's hidden state as the terminal state
        terminal_embeddings[k] = tensor[-1]  # shape: [hidden_size]

    print(f"Loaded {len(terminal_embeddings)} terminal CoT hidden states")
    return terminal_embeddings


def train(
    # model/data params
    model_path: str = "",
    seed: int = 42,
    train_file: str = "",
    eval_file: str = "",
    info_file: str = "",
    category: str = "",

    # wandb params
    wandb_project: str = "",
    wandb_run_name: str = "",

    # training hyperparams
    output_dir: str = "",
    train_batch_size: int = 32,
    eval_batch_size: int = 32,
    gradient_accumulation_steps: int = 1,
    temperature: float = 1.0,
    add_gt: bool = False,
    eval_step: float = 0.199,
    eval_strategy: str = "steps",
    num_generations: int = 16,
    num_train_epochs: int = 1,
    learning_rate: float = 1e-6,
    beta: float = 0.04,
    beam_search: bool = False,
    test_during_training: bool = True,
    dynamic_sampling: bool = False,
    sync_ref_model: bool = False,
    test_beam: int = 20,
    reward_type: str = "rule",
    max_completion_length: int = 128,
    sid_index_path: str = "",
    item_meta_path: str = "",

    # Laser (Progressive Reasoning Layer) hyperparams
    use_laser: bool = True,
    laser_temperature: float = 0.07,
    start_latent_token: str = "<start_of_thought>",
    latent_token: str = "<thought>",
    end_latent_token: str = "<end_of_thought>",
    n_latent_tokens: int = 2,
    use_alignment_projector: bool = False,
    use_policy: bool = True,

    # LASAR RL-specific hyperparams
    lambda_penalty: float = 0.01,
    gamma: float = 0.1,
    sigmoid_k: float = 0.1,
    sigmoid_t0: float = 500,
    cot_embeddings_path: str = "",

    # REINFORCE hyperparams
    use_reinforce: bool = False,
    reinforce_coef: float = 0.01,
    entropy_coef: float = 0.05,
    reinforce_n_penalty: float = 0.0,

    # Terminal KL alignment hyperparams
    use_terminal_kl: bool = False,
    terminal_kl_weight: float = 0.1,

    # LR schedule / grad clipping
    warmup_ratio: float = 0.05,
    max_grad_norm: float = 0.1,

    # LoRA hyperparams
    use_lora: bool = False,
    lora_r: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.05,
    lora_target_modules: list = None,
):
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    set_seed(seed)

    category_dict = {
        "Industrial_and_Scientific": "industrial and scientific items",
        "Office_Products": "office products",
        "Toys_and_Games": "toys and games",
        "Sports": "sports and outdoors",
        "Books": "books",
        "Instruments": "instruments",
    }
    print(f"Category: {category}")

    with open(info_file, 'r') as f:
        info = f.readlines()
        item_name = [_.split('\t')[0].strip() for _ in info]
        item2id = {name: i for i, name in enumerate(item_name)}

    sample = -1

    max_prompt_length = 512
    if '--max_prompt_length' in sys.argv:
        idx = sys.argv.index('--max_prompt_length')
        if idx + 1 < len(sys.argv):
            max_prompt_length = int(sys.argv[idx + 1])
            del sys.argv[idx:idx + 2]

    # Load tokenizer early (needed by RLSeqTitle2SidDataset for dynamic title truncation)
    tokenizer_path = model_path if os.path.isdir(model_path) else os.path.dirname(model_path)
    print(f"Loading tokenizer from: {tokenizer_path}")
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
    print(f"Tokenizer vocab size: {len(tokenizer)}")

    train_datasets = []
    train_data1 = SidDataset(train_file, category=category_dict.get(category, category), sample=sample)
    train_datasets.append(train_data1)
    train_data2 = RLTitle2SidDataset(item_file=item_meta_path, index_file=sid_index_path,
                                      category=category_dict.get(category, category), sample=sample)
    train_datasets.append(train_data2)
    train_data3 = RLSeqTitle2SidDataset(train_file, category=category_dict.get(category, category), sample=10000,
                                          tokenizer=tokenizer, max_prompt_length=max_prompt_length)
    train_datasets.append(train_data3)
    train_data = ConcatDataset(train_datasets)
    eval_data = SidDataset(eval_file, category=category_dict.get(category, category), sample=sample)

    train_dataset = Dataset.from_dict({k: [elm[k] for elm in train_data] for k in train_data[0].keys()})
    train_dataset = train_dataset.shuffle(seed=seed)
    eval_dataset = Dataset.from_dict({k: [elm[k] for elm in eval_data] for k in eval_data[0].keys()})
    eval_dataset = eval_dataset.shuffle(seed=seed)

    prompt2history = {}
    history2target = {}
    for dataset in train_datasets:
        if hasattr(dataset, 'prompt2history'):
            prompt2history.update(dataset.prompt2history)
        if hasattr(dataset, 'history2target'):
            history2target.update(dataset.history2target)
    if hasattr(eval_data, 'prompt2history'):
        prompt2history.update(eval_data.prompt2history)
    if hasattr(eval_data, 'history2target'):
        history2target.update(eval_data.history2target)

    print(f"train_dataset: {train_dataset}")
    print(f"eval_dataset: {eval_dataset}")

    # Load base model
    if use_lora:
        if not PEFT_AVAILABLE:
            raise ImportError("PEFT library not installed. Install with: pip install peft")
        adapter_cfg_path = os.path.join(model_path, "adapter_config.json")
        if os.path.exists(adapter_cfg_path):
            print(f"Loading LoRA checkpoint from {model_path}")
            with open(adapter_cfg_path, 'r') as f:
                adapter_cfg = json.load(f)
            base_name = adapter_cfg.get("base_model_name_or_path", "Qwen3-4B")
            print(f"LoRA base model: {base_name}")
            llm_model = AutoModelForCausalLM.from_pretrained(base_name, torch_dtype=torch.bfloat16)
            if len(tokenizer) > llm_model.config.vocab_size:
                llm_model.resize_token_embeddings(len(tokenizer))
            llm_model = PeftModel.from_pretrained(llm_model, model_path, is_trainable=True)
            llm_model.train()
            print(f"LoRA adapter loaded successfully (is_trainable=True)")
        else:
            print(f"Loading non-LoRA checkpoint and applying new LoRA adapter")
            llm_model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.bfloat16)
            if lora_target_modules is None:
                lora_target_modules = ["q_proj", "k_proj", "v_proj", "o_proj",
                                       "gate_proj", "up_proj", "down_proj"]
            lora_config = LoraConfig(
                task_type=TaskType.CAUSAL_LM,
                r=lora_r,
                lora_alpha=lora_alpha,
                lora_dropout=lora_dropout,
                target_modules=lora_target_modules,
                bias="none",
            )
            llm_model = get_peft_model(llm_model, lora_config)
            llm_model.print_trainable_parameters()
    else:
        llm_model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.bfloat16, device_map="auto")
    device = llm_model.device

    start_latent_id = None
    latent_token_id = None
    end_latent_id = None

    if use_laser:
        print("Using LASAR with latent reasoning tokens for RL")

        # Auto-load latent configuration
        latent_config_path = os.path.join(model_path, "latent_config.json") if os.path.isdir(model_path) \
            else os.path.join(os.path.dirname(model_path), "latent_config.json")
        latent_config = None
        if os.path.exists(latent_config_path):
            print(f"Loading latent configuration from {latent_config_path}")
            with open(latent_config_path, 'r') as f:
                latent_config = json.load(f)
            print(f"Loaded latent configuration: {latent_config}")

        # Check if latent tokens exist in tokenizer
        has_latent_tokens = all([
            tokenizer.convert_tokens_to_ids(t) in tokenizer.get_vocab().values()
            for t in [start_latent_token, latent_token, end_latent_token]
            if t
        ])

        if has_latent_tokens:
            print("Latent tokens already in tokenizer")
            start_latent_id = tokenizer.convert_tokens_to_ids(start_latent_token)
            latent_token_id = tokenizer.convert_tokens_to_ids(latent_token)
            end_latent_id = tokenizer.convert_tokens_to_ids(end_latent_token)
        else:
            print("Adding latent tokens to tokenizer")
            new_tokens = [start_latent_token, latent_token, end_latent_token]
            tokenizer.add_tokens(new_tokens)
            llm_model.resize_token_embeddings(len(tokenizer))
            start_latent_id = tokenizer.convert_tokens_to_ids(start_latent_token)
            latent_token_id = tokenizer.convert_tokens_to_ids(latent_token)
            end_latent_id = tokenizer.convert_tokens_to_ids(end_latent_token)

        # Use loaded config or default values
        laser_temperature = latent_config.get('temperature', laser_temperature) if latent_config else laser_temperature
        use_alignment_projector = latent_config.get('use_alignment_projector', use_alignment_projector) \
            if latent_config else use_alignment_projector
        n_latent_tokens = latent_config.get('n_latent_tokens', n_latent_tokens) if latent_config else n_latent_tokens

        print(f"Latent params: temperature={laser_temperature}, "
              f"use_alignment_projector={use_alignment_projector}, n_latent_tokens={n_latent_tokens}")

        # Wrap with LaserCausalLMWrapperSimplified
        llm_model = LaserCausalLMWrapperSimplified(
            base_model=llm_model,
            tokenizer=tokenizer,
            temperature=laser_temperature,
            policy_weight=1.0,
            start_latent_id=start_latent_id,
            latent_token_id=latent_token_id,
            end_latent_id=end_latent_id,
            use_alignment_projector=use_alignment_projector,
            n_latent_tokens=n_latent_tokens,
        )

        # Load wrapper components (policy_head, alignment_projector)
        wrapper_dir = model_path if os.path.isdir(model_path) else os.path.dirname(model_path)
        loaded = llm_model.load_wrapper_components(wrapper_dir, strict=False)
        if not loaded:
            print(f"WARNING: laser_wrapper.pt not found under {wrapper_dir}")

    len_seq = 10
    item_num = len(item_name)
    print(f"item_num: {item_num}")

    # Load CoT terminal embeddings for semantic alignment reward
    cot_embeddings = None
    if cot_embeddings_path and os.path.exists(cot_embeddings_path):
        cot_embeddings = load_cot_embeddings(cot_embeddings_path)

    ndcg_rewards = [-1.0 / math.log2(i + 2) for i in range(num_generations)]
    ndcg_rewards = [-elm / sum(ndcg_rewards) for elm in ndcg_rewards]

    # ==================== Reward Functions ====================

    def rule_reward(prompts, completions, **kwargs):
        """Binary 0/1 reward based on exact match."""
        # DEBUG
        history = [prompt2history[prompt] for prompt in prompts]
        targets = [history2target[elm] for elm in history]
        rewards = []
        for i, completion in enumerate(completions):
            if completion.strip("\n\" ") == targets[i].strip("\n\" "):
                rewards.append(1.0)
            else:
                rewards.append(0.0)
        return rewards

    def ndcg_rule_reward(prompts, completions, **kwargs):
        """NDCG-based ranking reward."""
        history = [prompt2history[prompt] for prompt in prompts]
        targets = [history2target[elm] for elm in history]
        repeat = num_generations
        rewards = []
        flag = False
        lis = []
        for i, completion in enumerate(completions):
            if completion.strip("\n\"") == targets[i].strip("\n\""):
                flag = True
                lis.append(0.0)
            else:
                lis.append(ndcg_rewards[i % num_generations])
            if (i + 1) % num_generations == 0:
                if flag:
                    rewards.extend(lis)
                else:
                    rewards.extend([0.0] * repeat)
                flag = False
                lis = []
        return rewards

    def lasar_semantic_reward(prompts, completions, **kwargs):
        """
        LASAR terminal semantic alignment reward.

        R_semantic = gamma * cos_sim(h_last_latent, h_teacher_terminal)

        Only uses the LAST latent hidden state (terminal) vs the teacher's
        final hidden state.  No intermediate alignment because Policy Head
        predicts variable N.

        The terminal hidden states are extracted during _prepare_inputs and
        stored in trainer._last_terminal_hidden.
        """
        if cot_embeddings is None or gamma <= 0:
            return [0.0] * len(completions)

        rewards = []
        history = [prompt2history[prompt] for prompt in prompts]
        targets = [history2target[elm] for elm in history]

        for i in range(len(completions)):
            target_clean = targets[i].strip("\"\n ")
            if target_clean in item2id:
                target_idx = item2id[target_clean]
                if target_idx in cot_embeddings:
                    # Get terminal hidden state from trainer state
                    if hasattr(train, '_trainer_ref') and train._trainer_ref._last_terminal_hidden is not None:
                        terminal_hidden = train._trainer_ref._last_terminal_hidden[i].to(device)
                        teacher_terminal = cot_embeddings[target_idx].to(device)
                        cos_sim = F.cosine_similarity(terminal_hidden.unsqueeze(0),
                                                       teacher_terminal.unsqueeze(0), dim=-1)
                        rewards.append(gamma * cos_sim.item())
                    else:
                        rewards.append(0.0)
                else:
                    rewards.append(0.0)
            else:
                rewards.append(0.0)

        return rewards

    # Select reward function
    if reward_type == "rule":
        reward_fun = rule_reward
    elif reward_type == "ranking":
        reward_fun = [rule_reward, ndcg_rule_reward]
    elif reward_type == "ranking_only":
        reward_fun = ndcg_rule_reward
    elif reward_type == "lasar":
        # Combined: accuracy + ranking + terminal semantic alignment
        reward_fun = [rule_reward, ndcg_rule_reward]
    else:
        reward_fun = rule_reward

    os.environ['WANDB_PROJECT'] = wandb_project
    os.environ["WANDB_MODE"] = "offline"

    training_args = GRPOConfig(
        output_dir=output_dir,
        save_steps=0.25,
        save_total_limit=5,
        eval_strategy=eval_strategy,
        max_completion_length=max_completion_length,
        num_generations=num_generations,
        temperature=temperature,
        sync_ref_model=sync_ref_model,
        per_device_eval_batch_size=eval_batch_size,
        per_device_train_batch_size=train_batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        eval_steps=eval_step,
        logging_steps=1,
        learning_rate=learning_rate,
        beta=beta,
        warmup_ratio=warmup_ratio,
        max_grad_norm=max_grad_norm,
        num_train_epochs=num_train_epochs,
        bf16=True,
        optim="paged_adamw_32bit",
        lr_scheduler_type="cosine",
        save_strategy="steps",
        report_to="wandb",
        run_name=wandb_run_name,
    )

    trainer = LaserGRPOTrainer(
        model=llm_model if use_laser else model_path,
        base_model=model_path,
        add_gt=add_gt,
        dynamic_sampling=dynamic_sampling,
        beam_search=beam_search,
        test_during_training=test_during_training,
        test_beam=test_beam,
        info_file=info_file,
        prompt2history=prompt2history,
        history2target=history2target,
        reward_funcs=reward_fun,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        args=training_args,

        # LASAR-specific parameters
        lambda_penalty=lambda_penalty,
        gamma=gamma,
        sigmoid_k=sigmoid_k,
        sigmoid_t0=sigmoid_t0,
        cot_embeddings=cot_embeddings,

        # REINFORCE parameters
        use_reinforce=use_reinforce,
        reinforce_coef=reinforce_coef,
        entropy_coef=entropy_coef,
        reinforce_n_penalty=reinforce_n_penalty,

        # Terminal KL alignment parameters
        use_terminal_kl=use_terminal_kl,
        terminal_kl_weight=terminal_kl_weight,
    )

    # Store trainer reference for reward function access to terminal hidden states
    train._trainer_ref = trainer

    trainer.train()

    trainer.save_model(output_dir)

    output_dir = os.path.join(output_dir, "final_checkpoint")

    # Save model with Laser compatibility
    if use_laser and hasattr(trainer.model, "save_pretrained"):
        trainer.model.save_pretrained(output_dir)
    else:
        trainer.model.save_pretrained(output_dir)

    tokenizer.save_pretrained(output_dir)


if __name__ == "__main__":
    Fire(train)
