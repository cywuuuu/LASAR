import os
import sys
from typing import List
import numpy as np 
import fire
import torch
import transformers
from datasets import load_dataset, concatenate_datasets
from transformers import EarlyStoppingCallback, AutoConfig
from typing import TYPE_CHECKING, Any, Dict, List, NamedTuple, Optional, Sequence, Tuple, Union
from dataclasses import dataclass
import torch.nn as nn
import math
import warnings
import numpy as np 
import fire
import transformers
from tqdm import tqdm
# Set default tqdm refresh interval
tqdm.default_mininterval = 1
import json
import torch.nn as nn
import bitsandbytes as bnb
from transformers import AutoModelForCausalLM, AutoTokenizer
from data import D3Dataset, SFTData, SidSFTDataset, SidItemFeatDataset, FusionSeqRecDataset, PreferenceSFTDataset, UserPreference2sidSFTDataset, TitleHistory2SidSFTDataset, MyCollator, ExplicitCoTSFTDataset
import random
from datasets import Dataset as HFDataset
from torch.utils.data import ConcatDataset
from laser_model import LaserCausalLMWrapper, LaserTrainer
from laser_model_simplified import LaserCausalLMWrapperSimplified, LaserTrainer as LaserTrainerSimplified
import pandas as pd

# LoRA imports
try:
    from peft import LoraConfig, get_peft_model, TaskType, prepare_model_for_kbit_training
    PEFT_AVAILABLE = True
except ImportError:
    PEFT_AVAILABLE = False
    print("Warning: PEFT not installed. Install with: pip install peft")

class TokenExtender:
    def __init__(self, data_path, dataset, index_file=".index.json"):
        self.data_path = data_path
        self.dataset = dataset
        self.index_file = index_file
        self.indices = None
        self.new_tokens = None
        
    def _load_data(self):
        with open(os.path.join(self.data_path, self.dataset + self.index_file), 'r') as f:
            self.indices = json.load(f)
    
    def get_new_tokens(self):
        if self.new_tokens is not None:
            return self.new_tokens
            
        if self.indices is None:
            self._load_data()
        
        self.new_tokens = set()
        for index in self.indices.values():
            for token in index:
                self.new_tokens.add(token)
        self.new_tokens = sorted(list(self.new_tokens))
        
        return self.new_tokens

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)  # if you are using multi-GPU.
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def train(
    # model/data params
    base_model: str = "",  # the only required argument
    train_file: str="",
    eval_file: str="",
    output_dir: str = "",
    sample: int = -1,
    seed: int = 42,
    debug: bool = False,  # debug mode with small data size for fast iteration
    
    # training hyperparams
    batch_size: int = 128,
    micro_batch_size: int = 4,
    num_epochs: int = 10,
    learning_rate: float = 3e-4,
    stage1_lr: float = None,  
    stage2_lr: float = None,  
    cutoff_len: int = 512,
    warmup_ratio: float = 0.0,  
    warmup_steps: int = 20,      
    max_grad_norm: float = None, 
    lr_scheduler_type: str = "linear",  # lr scheduler type: linear, cosine, polynomial, constant
    min_lr: float = 0.0,         
    eval_steps: float = 0.05,    
    # llm hyperparams
    group_by_length: bool = False,  # faster, but produces an odd training loss curve
    freeze_LLM: bool = False,  # freeze LLM parameters, only train new token embeddings
    # speed optimization params
    use_flash_attention: bool = False,  # whether to use Flash Attention 2 for faster training
    use_torch_compile: bool = False,  # whether to use torch.compile for optimization
    use_gradient_checkpointing: bool = False,  # whether to use gradient checkpointing (slower but saves memory)
    # wandb params
    wandb_project: str = "",
    wandb_run_name: str = "",
    resume_from_checkpoint: str = None,  # either training checkpoint or final adapter
    category: str="",
    train_from_scratch: bool = False, 
    sid_index_path: str = "",
    item_meta_path: str = "",
    
    # Laser (Progressive Reasoning Layer) hyperparams
    align_weight: float = 1.0,  # alignment loss weight
    policy_weight: float = 1.0,  # policy head regression loss weight
    max_policy_n: int = 32,  # max policy prediction steps
    temperature: float = 0.07,  # temperature for Laser
    use_alignment_loss: bool = True,  # whether to use alignment loss
    use_alignment_projector: bool = False,  # whether to use a projection layer for alignment
    
    # Latent reasoning token parameters
    use_latent: bool = False,  
    start_latent_token: str = "<start_of_thought>",  
    latent_token: str = "<thought>",  
    end_latent_token: str = "<end_of_thought>",  
    n_latent_tokens: int = 2,  
    
    # CoT hidden states parameters
    cot_hidden_states_file: str = "",  # Path to cot_split_hidden_states.parquet file for dynamic latent token count
    use_cot: bool = False,  # Whether to use CoT (Chain of Thought) hidden states for dynamic latent token count

    # Explicit CoT parameters
    explicit_cot: bool = False,  
    cot_train_file: str = "",  
    max_cot_length: int = 1024,  

    # LoRA hyperparams
    use_lora: bool = False,
    lora_r: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.05,
    lora_target_modules: List[str] = None,
    
    # deepspeed
    deepspeed: str = "",

    # Two-stage training parameters
    two_stage_training: bool = False,  
    stage1_epochs: int = 3,            
    stage2_epochs: int = 5,            
    stage1_eval_steps: float = 0.05,   
    stage2_eval_steps: float = 0.05,   
    stage1_early_stopping_patience: int = 3,  
    stage2_early_stopping_patience: int = 5,  
    reuse_stage1_checkpoint: str = "",
):
    set_seed(seed)
    os.environ['WANDB_PROJECT'] = wandb_project
    category_dict = {"Industrial_and_Scientific": "industrial and scientific items", "Office_Products": "office products", "Toys_and_Games": "toys and games", "Sports": "sports and outdoors", "Books": "books", "Beauty": "beauty products"}
    print(category)

    def _to_float(val, default):
        if val is None or val == '':
            return default
        if isinstance(val, str):
            try:
                return float(val)
            except (ValueError, TypeError):
                return default
        return val if isinstance(val, (int, float)) else default

    def _to_int(val, default):
        if val is None or val == '':
            return default
        if isinstance(val, str):
            try:
                return int(val)
            except (ValueError, TypeError):
                return default
        return val if isinstance(val, int) else default

    warmup_ratio = _to_float(warmup_ratio, 0.0)
    warmup_steps = _to_int(warmup_steps, 20)
    batch_size = _to_int(batch_size, 128)
    micro_batch_size = _to_int(micro_batch_size, 4)
    num_epochs = _to_int(num_epochs, 10)
    learning_rate = _to_float(learning_rate, 3e-4)
    stage1_lr = _to_float(stage1_lr, learning_rate) if stage1_lr is not None else learning_rate
    stage2_lr = _to_float(stage2_lr, learning_rate) if stage2_lr is not None else learning_rate
    cutoff_len = _to_int(cutoff_len, 512)
    sample = _to_int(sample, -1)
    seed = _to_int(seed, 42)
    max_cot_length = _to_int(max_cot_length, 1024)

    if lr_scheduler_type == '' or lr_scheduler_type is None:
        lr_scheduler_type = "linear"
    if wandb_project == '' or wandb_project is None:
        wandb_project = ""
    if resume_from_checkpoint == '' or resume_from_checkpoint is None:
        resume_from_checkpoint = None
    if deepspeed == '' or deepspeed is None:
        deepspeed = None
    if max_grad_norm == '' or max_grad_norm is None:
        max_grad_norm = None
    if sid_index_path == '' or sid_index_path is None:
        sid_index_path = None
    if item_meta_path == '' or item_meta_path is None:
        item_meta_path = None

    if explicit_cot:
        print("=" * 60)
        print("")
        print("=" * 60)
        use_latent = False  
        use_cot = False     

    use_cot = use_cot & use_latent  

    print("=== RUNNING CONFIG ===")
    config_items = [
        ("Model / Data", [
            ("base_model", base_model),
            ("train_file", train_file),
            ("eval_file", eval_file),
            ("output_dir", output_dir),
            ("sample", sample),
            ("seed", seed),
            ("debug", debug),
        ]),
        ("Training", [
            ("batch_size", batch_size),
            ("micro_batch_size", micro_batch_size),
            ("num_epochs", num_epochs),
            ("learning_rate", learning_rate),
            ("stage1_lr", stage1_lr),
            ("stage2_lr", stage2_lr),
            ("cutoff_len", cutoff_len),
            ("warmup_ratio", warmup_ratio),
            ("warmup_steps", warmup_steps),
            ("max_grad_norm", max_grad_norm),
            ("group_by_length", group_by_length),
            ("freeze_LLM", freeze_LLM),
        ]),
        ("Optimization", [
            ("use_flash_attention", use_flash_attention),
            ("use_torch_compile", use_torch_compile),
            ("use_gradient_checkpointing", use_gradient_checkpointing),
        ]),
        ("Wandb", [
            ("wandb_project", wandb_project),
            ("wandb_run_name", wandb_run_name),
            ("resume_from_checkpoint", resume_from_checkpoint),
        ]),
        ("Dataset", [
            ("category", category),
            ("train_from_scratch", train_from_scratch),
            ("sid_index_path", sid_index_path),
            ("item_meta_path", item_meta_path),
        ]),
        ("CoT Mode", [
            ("explicit_cot", explicit_cot),
            ("cot_train_file", cot_train_file),
            ("max_cot_length", max_cot_length),
            ("use_latent", use_latent),
            ("use_cot", use_cot),
        ]),
        ("Laser (only for latent mode)", [
            ("align_weight", align_weight),
            ("policy_weight", policy_weight),
            ("max_policy_n", max_policy_n),
            ("temperature", temperature),
            ("use_alignment_loss", use_alignment_loss),
            ("use_alignment_projector", use_alignment_projector),
        ]),
        ("Latent Tokens (only for latent mode)", [
            ("start_latent_token", start_latent_token),
            ("latent_token", latent_token),
            ("end_latent_token", end_latent_token),
            ("n_latent_tokens", n_latent_tokens),
            ("cot_hidden_states_file", cot_hidden_states_file),
        ]),
        ("LoRA / DeepSpeed", [
            ("use_lora", use_lora),
            ("lora_r", lora_r),
            ("lora_alpha", lora_alpha),
            ("lora_dropout", lora_dropout),
            ("lora_target_modules", lora_target_modules),
            ("deepspeed", deepspeed),
        ]),
    ]
    
    for section, items in config_items:
        print(f"\n{section}:")
        for key, val in items:
            print(f"  {key:<30} {val}")

    
    assert (
        base_model
    ), "Please specify a --base_model, e.g. --base_model='decapoda-research/llama-7b-hf'"
    model_path = base_model
    gradient_accumulation_steps = batch_size // micro_batch_size
    
    
    # Load CoT hidden states file if provided
    cot_csv_index_to_segments = None
    cot_csv_index_to_hidden_states = None
    
    def generate_cot_hidden_states_path(base_model, train_file, category):
        """
        Dynamically generate the path for CoT hidden states file based on model name and dataset information.
        
        Args:
            base_model (str): The base model name (e.g., "Qwen2.5-1.5B-Instruct")
            train_file (str): Path to the training file
            category (str): Category name (e.g., "Beauty")
            category_dict (dict): Mapping of category keys to values
            
        Returns:
            str: The generated path for CoT hidden states file
            
        Example:
            "data/Amazon/Beauty/cot_split_hidden_states_qwen2.5_1.5b/cot_split_hidden_states.parquet"
        """
        try:
            # Extract category name
            if category:
                category_name = category
            else:
                # Try to extract category from train_file path
                train_file_parts = train_file.split(os.sep)
                if "Amazon" in train_file_parts:
                    amazon_idx = train_file_parts.index("Amazon")
                    if amazon_idx + 1 < len(train_file_parts):
                        category_name = train_file_parts[amazon_idx + 1]
                    else:
                        raise ValueError("Could not extract category from train_file path")
                else:
                    raise ValueError("Could not find Amazon in train_file path")
            
            # Extract and format model name from base_model
            # Example: "Qwen2.5-1.5B-Instruct" -> "qwen2.5_1.5b"
            model_path = base_model
            # Extract the model name part from the path (after the last /)
            model_name = model_path.split("/")[-1] if "/" in model_path else model_path
            # Convert to lowercase
            model_name = model_name.lower()
            # Replace hyphens with underscores
            model_name = model_name.replace("-", "_")
            # Keep full model name including suffixes (instruct, chat, base)
            # No need to remove any suffixes - keep them all
            # The model name will be in format like "qwen2.5_1.5b_instruct"
            # Keep dots in the model name (important for version like "2.5")
            
            # Construct the path with model name
            cot_path = os.path.join(
                "data",
                "Amazon",
                category_name,
                f"cot_split_hidden_states_{model_name}",
                "cot_split_hidden_states_simple.parquet"
            )
            
            return cot_path
        except Exception as e:
            print(f"Could not dynamically generate cot_hidden_states_file: {e}")
            return ""
    
    # Dynamically determine cot_hidden_states_file if not provided and use_cot is True
    if use_cot and not cot_hidden_states_file:
        cot_hidden_states_file = generate_cot_hidden_states_path(base_model, train_file, category)
        if cot_hidden_states_file:
            print(f"Dynamically generated cot_hidden_states_file path: {cot_hidden_states_file}")
    
    # Load CoT hidden states file only if use_cot is True and the file exists
    if use_cot and cot_hidden_states_file and os.path.exists(cot_hidden_states_file):
        print(f"Loading CoT hidden states from {cot_hidden_states_file}")
        cot_df = pd.read_parquet(cot_hidden_states_file)
        
        # Create mapping from csv_index to num_segments
        cot_csv_index_to_segments = {}
        # Create mapping from csv_index to list of hidden states
        cot_csv_index_to_hidden_states = {}
        
        for _, row in cot_df.iterrows():
            csv_index = row['csv_index']
            hidden_state = row['hidden_state']

            # Update hidden states mapping
            if csv_index not in cot_csv_index_to_hidden_states:
                cot_csv_index_to_hidden_states[csv_index] = []
            cot_csv_index_to_hidden_states[csv_index].append(hidden_state)

            # Update segments mapping to actual hidden_states count
            cot_csv_index_to_segments[csv_index] = len(cot_csv_index_to_hidden_states[csv_index])
        
        print(f"Loaded {len(cot_csv_index_to_segments)} segment mappings and {len(cot_csv_index_to_hidden_states)} hidden state mappings from CoT hidden states file")
        
        # Create shared memory storage for CoT hidden states (zero-copy transfer)
        print("✅ Creating shared memory storage for CoT hidden states...")
        cot_storage = {}
        for csv_index, hidden_states in cot_csv_index_to_hidden_states.items():
            # Convert to tensor and move to shared memory
            tensor = torch.tensor(hidden_states, dtype=torch.float32)
            tensor.share_memory_()  # Enable multi-process sharing
            cot_storage[csv_index] = tensor
        print(f"Created shared memory storage with {len(cot_storage)} tensors")
    else:
        if not use_cot:
            print("CoT hidden states disabled via use_cot=False, using default n_latent_tokens")
        else:
            print("No CoT hidden states file provided or file not found, using default n_latent_tokens")
            use_cot = False
            print(f"❌ set use_cot=False as no valid cot_hidden_states_file provided")
        cot_storage = None
    
    device_map = "auto"
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    ddp = world_size != 1
    if ddp:
        device_map = {"": int(os.environ.get("LOCAL_RANK") or 0)}
        gradient_accumulation_steps = gradient_accumulation_steps // world_size

    # 1. Ensure data type is specified (FA2 doesn't support fp32)
    # For Ampere or newer GPUs (A100, 3090, 4090, H100), bfloat16 is recommended
    # For older GPUs (V100, 2080Ti), use torch.float16 instead
    torch_dtype = torch.bfloat16

    if not train_from_scratch:
        model_kwargs = {
            "dtype": torch_dtype,  # Use dtype instead of torch_dtype (deprecated)
            "device_map": device_map,
        }
        
        # # Enable Flash Attention 2 if requested
        #     model_kwargs["attn_implementation"] = "flash_attention_2"
        
        # Resume training: load from resume_from_checkpoint
        if resume_from_checkpoint:
            print(f"Loading base model from resume checkpoint: {resume_from_checkpoint}")
            base_model = AutoModelForCausalLM.from_pretrained(
                resume_from_checkpoint,
                **model_kwargs
            )
        else:
            # Normal training: load from model_path
            base_model = AutoModelForCausalLM.from_pretrained(
                model_path,
                **model_kwargs
            )
    else:
        config = AutoConfig.from_pretrained(model_path)
        
        # 2. If training from scratch (from_config), need to modify config object
        if use_flash_attention:
            print("Enabling Flash Attention 2 for faster training")
            config._attn_implementation = "flash_attention_2"
        
        # Must pass torch_dtype when initializing, otherwise default is float32 which will cause errors
        base_model = AutoModelForCausalLM.from_config(
            config,
            torch_dtype=torch_dtype
        )
        print("Training from scratch!" + (" with Flash Attention 2!" if use_flash_attention else ""))
    hidden_size = base_model.get_input_embeddings().weight.shape[1]
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True, fix_mistral_regex=True)
    tokenizer.pad_token = tokenizer.eos_token  
    tokenizer.pad_token_id = tokenizer.eos_token_id  
    if use_latent:
        tokenizer.padding_side = "right"  
    else:
        tokenizer.padding_side = "left"
    if debug:
        sample_frac = 0.01  # Only use 1% of training data
        max_val_samples = 2000  # Limit validation data to 100 samples
        sample = max_val_samples
        num_epochs = 1  # Only train for 1 epoch

        max_steps = 1  # Limit total training steps
    else:
        sample_frac = 1
        max_val_samples = None
    # Add latent reasoning tokens if enabled
    start_latent_id = None
    latent_token_id = None
    end_latent_id = None
    
    if use_latent:
        print(f"Adding latent tokens to tokenizer: {start_latent_token}, {latent_token}, {end_latent_token}")
        # Add latent tokens to tokenizer
        new_tokens = [start_latent_token, latent_token, end_latent_token]
        tokenizer.add_tokens(new_tokens)
        
        # Resize model embeddings to accommodate new tokens
        if not train_from_scratch:
            base_model.resize_token_embeddings(len(tokenizer))
        
        # Get token ids
        start_latent_id = tokenizer.convert_tokens_to_ids(start_latent_token)
        latent_token_id = tokenizer.convert_tokens_to_ids(latent_token)
        end_latent_id = tokenizer.convert_tokens_to_ids(end_latent_token)
        
        print(f"Latent token ids: start={start_latent_id}, latent={latent_token_id}, end={end_latent_id}")
    
    if sid_index_path and os.path.exists(sid_index_path):
        print(f"Loading index from {sid_index_path}")
        token_extender = TokenExtender(
            data_path=os.path.dirname(sid_index_path),
            dataset=os.path.basename(sid_index_path).split('.')[0]
        )
        new_tokens = token_extender.get_new_tokens()
        if new_tokens:
            print(f"Adding {len(new_tokens)} new tokens to tokenizer")
            tokenizer.add_tokens(new_tokens)
            base_model.resize_token_embeddings(len(tokenizer))

    # Apply LoRA if enabled
    if use_lora:
        if not PEFT_AVAILABLE:
            raise ImportError("PEFT library not installed. Install with: pip install peft")
        
        print("=" * 60)
        print("Using LoRA for parameter-efficient fine-tuning")
        print("=" * 60)
        
        # Default LoRA target modules for Qwen
        if lora_target_modules is None:
            lora_target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
        
        lora_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            target_modules=lora_target_modules,
            bias="none",
        )
        
        # Prepare model for LoRA
        base_model = prepare_model_for_kbit_training(base_model)
        base_model = get_peft_model(base_model, lora_config)
        
        # Make sure new token embeddings are trainable
        if sid_index_path and os.path.exists(sid_index_path) and new_tokens:
            # Unfreeze the embedding layer for new tokens
            if hasattr(base_model, 'base_model'):
                inner_model = base_model.base_model.model if hasattr(base_model.base_model, 'model') else base_model.base_model
            else:
                inner_model = base_model
            
            if hasattr(inner_model, 'model'):
                embed_layer = inner_model.model.get_input_embeddings()
            else:
                embed_layer = inner_model.get_input_embeddings()
            
            # Enable gradient for embedding layer
            embed_layer.weight.requires_grad = True
            print(f"Unfrozen embedding layer for {len(new_tokens)} new tokens")
        
        base_model.print_trainable_parameters()
        print("=" * 60)

    # Wrap model with Laser if enabled
    if use_latent:
        print(f"Using Laser with latent reasoning tokens")
        model = LaserCausalLMWrapper(
            base_model=base_model,
            tokenizer=tokenizer,
            align_weight=align_weight,
            policy_weight=policy_weight,
            max_policy_n=max_policy_n,
            temperature=temperature,
            use_alignment_projector=use_alignment_projector,
            start_latent_id=start_latent_id,
            latent_token_id=latent_token_id,
            end_latent_id=end_latent_id,
            n_latent_tokens=n_latent_tokens
        )
        
        if resume_from_checkpoint:
            print(f"Loading Laser wrapper components from {resume_from_checkpoint}")
            loaded = model.load_wrapper_components(resume_from_checkpoint)
            if loaded:
                print("✅ Successfully loaded Laser wrapper components (policy_head, alignment_projector)")
            else:
                print("⚠️  Warning: Failed to load Laser wrapper components, they will be randomly initialized")
    else:
        model = base_model
    
    # Apply gradient checkpointing if enabled
    if use_gradient_checkpointing:
        print("Enabling gradient checkpointing (slower but saves memory)")
        if hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable()
        elif hasattr(model, "model") and hasattr(model.model, "gradient_checkpointing_enable"):
            model.model.gradient_checkpointing_enable()
    
    # Apply torch.compile if enabled
    if use_torch_compile:
        print("Enabling torch.compile for optimization")
        model = torch.compile(model)

    # Freeze LLM parameters if required
    if freeze_LLM:
        print("Freezing LLM parameters, only training new token embeddings")
        for param in model.parameters():
            param.requires_grad = False

        if sid_index_path and os.path.exists(sid_index_path) and new_tokens:
            embedding_layer = model.get_input_embeddings()
            if embedding_layer.weight.shape[0] > original_vocab_size:
                embedding_layer.weight.requires_grad = True

                def mask_grad(grad):
                    # grad shape: [vocab_size, hidden_dim]
                    grad[:original_vocab_size].zero_()
                    return grad
                
                embedding_layer.weight.register_hook(mask_grad)

                print(f"Unfrozen {len(new_tokens)} new token embeddings "
                    f"(indices {original_vocab_size} to {len(tokenizer)-1})")

        else:
            print("Warning: freeze_LLM=True but no new tokens added. All parameters are frozen!")

        # Print the number of trainable parameters (it will still report the size of the entire embedding matrix, but only the newly added rows will have non-zero gradients).
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total_params     = sum(p.numel() for p in model.parameters())
        print(f"Trainable parameters (with grad-mask): {trainable_params:,} / "
            f"{total_params:,} ({100*trainable_params/total_params:.2f}%)")

    train_datasets = []

    if explicit_cot:
        print("Using Explicit CoT mode")
        print(f"  train_file: {train_file}")
        print(f"  cot_train_file: {cot_train_file}")

        train_data1 = ExplicitCoTSFTDataset(
            train_file=train_file,  
            cot_file=cot_train_file,  
            tokenizer=tokenizer,
            max_len=cutoff_len,
            sample=sample,
            seed=seed,
            category=category,
            max_cot_length=max_cot_length,
        )
        train_datasets.append(train_data1)

        if sid_index_path and item_meta_path and os.path.exists(sid_index_path) and os.path.exists(item_meta_path):
            train_data2 = SidItemFeatDataset(item_file=item_meta_path, index_file=sid_index_path, tokenizer=tokenizer, max_len=cutoff_len, sample=sample, seed=seed, category=category, use_latent=False)
            train_datasets.append(train_data2)
            train_data3 = FusionSeqRecDataset(train_file=train_file, item_file=item_meta_path, index_file=sid_index_path, tokenizer=tokenizer, max_len=cutoff_len, sample=sample, seed=seed, category=category, use_latent=False)
            train_datasets.append(train_data3)

        train_data = ConcatDataset(train_datasets)
        if eval_file and os.path.exists(eval_file):
            val_data = ExplicitCoTSFTDataset(
                train_file=eval_file,
                cot_file=cot_train_file,
                tokenizer=tokenizer,
                max_len=cutoff_len,
                sample=sample,
                seed=seed,
                category=category,
                max_cot_length=max_cot_length,
            )
        else:
            val_data = None
            print("[INFO] No validation file provided, skipping validation during training")
    else:
        train_data1 = SidSFTDataset(train_file=train_file, tokenizer=tokenizer, max_len=cutoff_len,  sample=sample, seed=seed, category=category,
                                   use_latent=use_latent, start_latent_id=start_latent_id, latent_token_id=latent_token_id, end_latent_id=end_latent_id, n_latent_tokens=n_latent_tokens,
                                   cot_index_to_segments=cot_csv_index_to_segments if use_cot else None, cot_index_to_hidden_states=cot_csv_index_to_hidden_states if use_cot else None)
        train_datasets.append(train_data1)
        train_data2 = SidItemFeatDataset(item_file=item_meta_path, index_file=sid_index_path, tokenizer=tokenizer, max_len=cutoff_len,  sample=sample, seed=seed, category=category, use_latent=use_latent)
        train_datasets.append(train_data2)
        train_data3 = FusionSeqRecDataset(train_file=train_file, item_file=item_meta_path, index_file=sid_index_path, tokenizer=tokenizer, max_len=cutoff_len, sample=sample, seed=seed, category=category, use_latent=use_latent)
        train_datasets.append(train_data3)

        train_data = ConcatDataset(train_datasets)
        if eval_file and os.path.exists(eval_file):
            val_data = SidSFTDataset(train_file=eval_file, tokenizer=tokenizer, max_len=cutoff_len,  sample=sample, seed=seed, category=category,
                                    use_latent=use_latent, start_latent_id=start_latent_id, latent_token_id=latent_token_id, end_latent_id=end_latent_id, n_latent_tokens=n_latent_tokens,
                                    cot_index_to_segments=cot_csv_index_to_segments if use_cot else None, cot_index_to_hidden_states=None)  
        else:
            val_data = None
            print("[INFO] No validation file provided, skipping validation during training")

    print("LOAD DATA FINISHED")

    if two_stage_training:
        print("\n" + "=" * 60)
        print("TWO-STAGE TRAINING MODE")
        print(f"Stage 1: {stage1_epochs} epochs (SFT Recommendation)")
        print(f"Stage 2: {stage2_epochs} epochs (Latent Reasoning)")
        print("=" * 60 + "\n")

        print("\n" + "#" * 60)
        print("# STAGE 1: SFT Recommendation Pre-training")
        print("#" * 60 + "\n")

        stage1_datasets = []
        if sid_index_path and item_meta_path and os.path.exists(sid_index_path) and os.path.exists(item_meta_path):
            stage1_data1 = SidItemFeatDataset(
                item_file=item_meta_path, index_file=sid_index_path,
                tokenizer=tokenizer, max_len=cutoff_len, sample=sample, seed=seed, category=category,
                use_latent=False
            )
            stage1_datasets.append(stage1_data1)

            stage1_data2 = FusionSeqRecDataset(
                train_file=train_file, item_file=item_meta_path, index_file=sid_index_path,
                tokenizer=tokenizer, max_len=cutoff_len, sample=sample, seed=seed, category=category,
                use_latent=False
            )
            stage1_datasets.append(stage1_data2)

        stage1_checkpoint = None

        if reuse_stage1_checkpoint and os.path.exists(reuse_stage1_checkpoint):
            print(f"\n[REUSE] Using existing stage1 checkpoint: {reuse_stage1_checkpoint}")
            stage1_checkpoint = reuse_stage1_checkpoint
            print("[REUSE] Skipping stage1 training, will directly use the checkpoint for stage2")
        elif reuse_stage1_checkpoint:
            print(f"Warning: reuse_stage1_checkpoint path not found: {reuse_stage1_checkpoint}")
            print("Falling back to normal stage1 training...")

        if not stage1_checkpoint:  
            if not stage1_datasets:
                print("Warning: No stage1 datasets available, skipping stage1")
            else:
                stage1_train_data = ConcatDataset(stage1_datasets)

                # Create HFDataset for stage1 (no position_ids since use_latent=False)
                hf_stage1_train = HFDataset.from_dict({
                    k: [v[k] for v in stage1_train_data]
                    for k in stage1_train_data[0].keys()
                }).shuffle(seed=42)

                # Validation data for stage1 (use FusionSeqRecDataset with eval_file, no latent)
                has_stage1_val = eval_file and os.path.exists(eval_file)
                if has_stage1_val:
                    stage1_val_data = FusionSeqRecDataset(
                        train_file=eval_file, item_file=item_meta_path, index_file=sid_index_path,
                        tokenizer=tokenizer, max_len=cutoff_len, sample=sample, seed=seed, category=category,
                        use_latent=False
                    )
                    hf_stage1_val = HFDataset.from_dict({
                        k: [v[k] for v in stage1_val_data]
                        for k in stage1_val_data[0].keys()
                    }).shuffle(seed=42)
                    if debug and max_val_samples is not None:
                        hf_stage1_val = hf_stage1_val.select(range(min(max_val_samples, len(hf_stage1_val))))
                    print(f"Stage1 train: {len(hf_stage1_train)}, val: {len(hf_stage1_val)}")
                else:
                    hf_stage1_val = None
                    print(f"Stage1 train: {len(hf_stage1_train)}, val: None (no eval_file)")
                    print("[INFO] No validation file for Stage 1, training without validation")

                # Stage1: Use base model directly (no Laser wrapper)
                stage1_output_dir = os.path.join(output_dir, "stage1_sft")

                class Stage1Trainer(transformers.Trainer):
                    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
                        loss, outputs = super().compute_loss(model, inputs, return_outputs=True, num_items_in_batch=num_items_in_batch)
                        prefix = 'stage1_train/' if model.training else 'stage1_eval/'
                        logs = {f'{prefix}main_loss': loss.detach().item()}
                        if model.training and hasattr(self.optimizer, 'param_groups'):
                            logs[f'{prefix}learning_rate'] = self.optimizer.param_groups[0]['lr']
                        if model.training and self.args.logging_steps > 0 and self.state.global_step % self.args.logging_steps == 0:
                            self.log(logs)
                        return (loss, outputs) if return_outputs else loss

                stage1_trainer = Stage1Trainer(
                    model=base_model,  # Use base model directly
                    train_dataset=hf_stage1_train,
                    eval_dataset=hf_stage1_val if has_stage1_val else None,
                    tokenizer=tokenizer,
                    args=transformers.TrainingArguments(
                        run_name=f"{wandb_run_name}_stage1",
                        per_device_train_batch_size=micro_batch_size,
                        per_device_eval_batch_size=micro_batch_size,
                        gradient_accumulation_steps=gradient_accumulation_steps,
                        warmup_ratio=warmup_ratio if (warmup_ratio and warmup_ratio > 0) else 0.05,
                        num_train_epochs=stage1_epochs,
                        learning_rate=stage1_lr,
                        bf16=True,
                        logging_steps=1,
                        optim="adamw_torch",
                        eval_strategy="steps" if has_stage1_val else "no",
                        eval_steps=stage1_eval_steps if has_stage1_val else None,
                        save_strategy="steps",
                        save_steps=stage1_eval_steps,
                        output_dir=stage1_output_dir,
                        save_total_limit=1,
                        load_best_model_at_end=has_stage1_val,
                        report_to="wandb" if wandb_project else "none",
                        max_steps=max_steps if debug else -1,
                        gradient_checkpointing=use_gradient_checkpointing,
                        max_grad_norm=max_grad_norm,
                        dataloader_num_workers=16,
                        dataloader_pin_memory=True,
                        lr_scheduler_type=lr_scheduler_type,
                        deepspeed=deepspeed if deepspeed and os.path.exists(deepspeed) else None,
                    ),
                    data_collator=transformers.DataCollatorForSeq2Seq(
                        tokenizer, pad_to_multiple_of=8, return_tensors="pt", padding=True
                    ),
                    callbacks=[EarlyStoppingCallback(early_stopping_patience=stage1_early_stopping_patience)] if has_stage1_val else [],
                )

                stage1_trainer.train()

                # Save stage1 checkpoint
                stage1_checkpoint = os.path.join(stage1_output_dir, "final_checkpoint")
                stage1_trainer.save_model(stage1_checkpoint)
                tokenizer.save_pretrained(stage1_checkpoint)
                print(f"Stage 1 model saved to {stage1_checkpoint}")

        if ddp and torch.distributed.is_initialized():
            torch.distributed.barrier()

        # Load stage1 checkpoint for stage2
        if stage1_checkpoint and os.path.exists(stage1_checkpoint):
            print(f"Loading stage1 checkpoint: {stage1_checkpoint}")
            if use_lora:
                adapter_cfg_path = os.path.join(stage1_checkpoint, "adapter_config.json")
                if os.path.exists(adapter_cfg_path):
                    print(f"Detected LoRA adapter at {adapter_cfg_path}")
                    from peft import PeftModel
                    with open(adapter_cfg_path, 'r') as f:
                        adapter_cfg = json.load(f)
                    lora_base_name = adapter_cfg.get("base_model_name_or_path", base_model)
                    print(f"Loading LoRA base model: {lora_base_name}")
                    base_model = AutoModelForCausalLM.from_pretrained(
                        lora_base_name,
                        dtype=torch_dtype,
                        device_map=device_map,
                    )
                    # Resize to match checkpoint's embedding size (handles vocab mismatch
                    # e.g. Stage1 trained with latent tokens but Stage2 doesn't use them)
                    ckpt_st_path = os.path.join(stage1_checkpoint, "adapter_model.safetensors")
                    ckpt_pt_path = os.path.join(stage1_checkpoint, "adapter_model.bin")
                    ckpt_vocab_size = None
                    if os.path.exists(ckpt_st_path):
                        from safetensors import safe_open
                        with safe_open(ckpt_st_path, framework="pt") as f:
                            for key in f.keys():
                                if "embed_tokens" in key:
                                    ckpt_vocab_size = f.get_tensor(key).shape[0]
                                    break
                    elif os.path.exists(ckpt_pt_path):
                        ckpt_sd = torch.load(ckpt_pt_path, map_location="cpu", weights_only=True)
                        for key in ckpt_sd:
                            if "embed_tokens" in key:
                                ckpt_vocab_size = ckpt_sd[key].shape[0]
                                break

                    target_vocab = ckpt_vocab_size if ckpt_vocab_size is not None else len(tokenizer)
                    if target_vocab > base_model.config.vocab_size:
                        print(f"Resizing embeddings from {base_model.config.vocab_size} to {target_vocab} to match checkpoint")
                        base_model.resize_token_embeddings(target_vocab)
                        # Keep tokenizer in sync by adding placeholder tokens
                        while len(tokenizer) < target_vocab:
                            tokenizer.add_tokens(f"<unused_{len(tokenizer)}>")

                    base_model = PeftModel.from_pretrained(base_model, stage1_checkpoint, is_trainable=True)
                    base_model.train()

                    # Unfreeze embedding layer for new tokens
                    if sid_index_path and os.path.exists(sid_index_path) and new_tokens:
                        if hasattr(base_model, 'base_model'):
                            inner_model = base_model.base_model.model if hasattr(base_model.base_model, 'model') else base_model.base_model
                        else:
                            inner_model = base_model
                        if hasattr(inner_model, 'model'):
                            embed_layer = inner_model.model.get_input_embeddings()
                        else:
                            embed_layer = inner_model.get_input_embeddings()
                        embed_layer.weight.requires_grad = True
                        print(f"Unfrozen embedding layer for {len(new_tokens)} new tokens")

                    base_model.print_trainable_parameters()
                    print(f"LoRA adapter loaded from {stage1_checkpoint} (is_trainable=True)")
                else:
                    base_model = AutoModelForCausalLM.from_pretrained(
                        stage1_checkpoint,
                        dtype=torch_dtype,
                        device_map=device_map,
                    )
            else:
                base_model = AutoModelForCausalLM.from_pretrained(
                    stage1_checkpoint,
                    dtype=torch_dtype,
                    device_map=device_map,
                )
        else:
            print("No stage1 checkpoint found, using base_model directly")

        if explicit_cot:
            print("\n" + "#" * 60)
            print("# STAGE 2: Explicit CoT Training")
            print("#" * 60 + "\n")

            stage2_train_data = ExplicitCoTSFTDataset(
                train_file=train_file,
                cot_file=cot_train_file,
                tokenizer=tokenizer,
                max_len=cutoff_len,
                sample=sample,
                seed=seed,
                category=category,
                max_cot_length=max_cot_length,
            )

            model = base_model

            hf_stage2_train = HFDataset.from_dict({
                k: [v[k] for v in stage2_train_data]
                for k in stage2_train_data[0].keys()
            }).shuffle(seed=42)

            if eval_file and os.path.exists(eval_file):
                stage2_val_data = ExplicitCoTSFTDataset(
                    train_file=eval_file,
                    cot_file=cot_train_file,
                    tokenizer=tokenizer,
                    max_len=cutoff_len,
                    sample=sample,
                    seed=seed,
                    category=category,
                    max_cot_length=max_cot_length,
                )
                hf_stage2_val = HFDataset.from_dict({
                    k: [v[k] for v in stage2_val_data]
                    for k in stage2_val_data[0].keys()
                }).shuffle(seed=42)
                if debug and max_val_samples is not None:
                    hf_stage2_val = hf_stage2_val.select(range(min(max_val_samples, len(hf_stage2_val))))
                print(f"Stage2 train: {len(hf_stage2_train)}, val: {len(hf_stage2_val)}")
            else:
                hf_stage2_val = None
                print(f"Stage2 train: {len(hf_stage2_train)}, val: None (no eval_file)")
                print("[INFO] No validation file for Stage 2, training without validation")

            class Stage2ExplicitCoTTrainer(transformers.Trainer):
                def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
                    loss, outputs = super().compute_loss(model, inputs, return_outputs=True, num_items_in_batch=num_items_in_batch)
                    prefix = 'stage2_train/' if model.training else 'stage2_eval/'
                    logs = {f'{prefix}main_loss': loss.detach().item()}
                    if model.training and hasattr(self.optimizer, 'param_groups'):
                        logs[f'{prefix}learning_rate'] = self.optimizer.param_groups[0]['lr']
                    if model.training and self.args.logging_steps > 0 and self.state.global_step % self.args.logging_steps == 0:
                        self.log(logs)
                    return (loss, outputs) if return_outputs else loss

            has_val_data = hf_stage2_val is not None

            stage2_trainer = Stage2ExplicitCoTTrainer(
                model=model,
                train_dataset=hf_stage2_train,
                eval_dataset=hf_stage2_val if has_val_data else None,
                tokenizer=tokenizer,
                args=transformers.TrainingArguments(
                    run_name=f"{wandb_run_name}_stage2_explicit_cot",
                    per_device_train_batch_size=micro_batch_size,
                    per_device_eval_batch_size=micro_batch_size,
                    gradient_accumulation_steps=gradient_accumulation_steps,
                    warmup_ratio=warmup_ratio if (warmup_ratio and warmup_ratio > 0) else 0.05,
                    num_train_epochs=stage2_epochs,
                    learning_rate=stage2_lr,
                    bf16=True,
                    logging_steps=1,
                    optim="adamw_torch",
                    eval_strategy="steps" if has_val_data else "no",
                    eval_steps=stage2_eval_steps if has_val_data else None,
                    save_strategy="steps",
                    save_steps=stage2_eval_steps,
                    output_dir=output_dir,
                    save_total_limit=1,
                    load_best_model_at_end=has_val_data,
                    report_to="wandb" if wandb_project else "none",
                    max_steps=max_steps if debug else -1,
                    gradient_checkpointing=use_gradient_checkpointing,
                    max_grad_norm=max_grad_norm,
                    dataloader_num_workers=16,
                    dataloader_pin_memory=True,
                    lr_scheduler_type=lr_scheduler_type,
                    deepspeed=deepspeed if deepspeed and os.path.exists(deepspeed) else None,
                ),
                data_collator=transformers.DataCollatorForSeq2Seq(
                    tokenizer, pad_to_multiple_of=8, return_tensors="pt", padding=True
                ),
                callbacks=[EarlyStoppingCallback(early_stopping_patience=stage2_early_stopping_patience)] if has_val_data else [],
            )

            model.config.use_cache = False

            if has_val_data and not (use_lora and deepspeed):
                print("\n" + "="*50)
                print("[Stage 2 Explicit CoT] Initial evaluation before training...")
                print("="*50)
                initial_metrics = stage2_trainer.evaluate()
                print(f"[Stage 2 Explicit CoT] Initial eval loss: {initial_metrics.get('eval_loss', 'N/A')}")
                print("="*50 + "\n")
            elif has_val_data and use_lora and deepspeed:
                print("[Stage 2 Explicit CoT] Skipping initial evaluation (LoRA + DeepSpeed ZeRO-2 incompatible with standalone eval)")

            stage2_trainer.train()

            # Save final model
            final_output_dir = os.path.join(output_dir, "final_checkpoint")
            stage2_trainer.save_model(final_output_dir)
            tokenizer.save_pretrained(final_output_dir)
            print(f"Final model saved to {final_output_dir}")
            return

        elif use_latent:
            print("\n" + "#" * 60)
            print("# STAGE 2: Latent Reasoning Training (Main Task)")
            print("#" * 60 + "\n")

            # Stage2: Only SidSFTDataset (with latent)
            stage2_train_data = SidSFTDataset(
                train_file=train_file, tokenizer=tokenizer, max_len=cutoff_len,
                sample=sample, seed=seed, category=category,
                use_latent=True,
                start_latent_id=start_latent_id,
                latent_token_id=latent_token_id,
                end_latent_id=end_latent_id,
                n_latent_tokens=n_latent_tokens,
                cot_index_to_segments=cot_csv_index_to_segments if use_cot else None,
                cot_index_to_hidden_states=cot_csv_index_to_hidden_states if use_cot else None
            )

            # Wrap with LaserCausalLMWrapperSimplified
            model = LaserCausalLMWrapperSimplified(
                base_model=base_model,
                tokenizer=tokenizer,
                align_weight=align_weight,
                temperature=temperature,
                use_alignment_projector=use_alignment_projector,
                start_latent_id=start_latent_id,
                latent_token_id=latent_token_id,
                end_latent_id=end_latent_id,
                policy_weight=policy_weight,
                max_policy_n=max_policy_n,
                n_latent_tokens=n_latent_tokens,
            )

            # Create HFDataset for stage2
            hf_stage2_train = HFDataset.from_dict({
                k: [v[k] for v in stage2_train_data]
                for k in stage2_train_data[0].keys()
            }).shuffle(seed=42)

            has_val_data = val_data is not None
            if has_val_data:
                hf_stage2_val = HFDataset.from_dict({
                    k: [v[k] for v in val_data]
                    for k in val_data[0].keys()
                }).shuffle(seed=42)
                if debug and max_val_samples is not None:
                    hf_stage2_val = hf_stage2_val.select(range(min(max_val_samples, len(hf_stage2_val))))
                print(f"Stage2 train: {len(hf_stage2_train)}, val: {len(hf_stage2_val)}")
            else:
                hf_stage2_val = None
                print(f"Stage2 train: {len(hf_stage2_train)}, val: None (no eval_file)")
                print("[INFO] No validation file for Stage 2, training without validation")

            # Stage2 trainer
            stage2_trainer = LaserTrainerSimplified(
                model=model,
                train_dataset=hf_stage2_train,
                eval_dataset=hf_stage2_val if has_val_data else None,
                tokenizer=tokenizer,
                args=transformers.TrainingArguments(
                    run_name=f"{wandb_run_name}_stage2",
                    per_device_train_batch_size=micro_batch_size,
                    per_device_eval_batch_size=micro_batch_size,
                    gradient_accumulation_steps=gradient_accumulation_steps,
                    warmup_ratio=warmup_ratio if (warmup_ratio and warmup_ratio > 0) else 0.05,
                    num_train_epochs=stage2_epochs,
                    learning_rate=stage2_lr,
                    bf16=True,
                    logging_steps=1,
                    optim="adamw_torch",
                    eval_strategy="steps" if has_val_data else "no",
                    eval_steps=stage2_eval_steps if has_val_data else None,
                    save_strategy="steps",
                    save_steps=stage2_eval_steps,
                    output_dir=output_dir,
                    save_total_limit=1,
                    load_best_model_at_end=has_val_data,
                    report_to="wandb" if wandb_project else "none",
                    max_steps=max_steps if debug else -1,
                    gradient_checkpointing=use_gradient_checkpointing,
                    remove_unused_columns=False,
                    max_grad_norm=max_grad_norm,
                    dataloader_num_workers=16,
                    dataloader_pin_memory=True,
                    lr_scheduler_type=lr_scheduler_type,
                    deepspeed=deepspeed if deepspeed and os.path.exists(deepspeed) else None,
                ),
                data_collator=MyCollator(
                    tokenizer=tokenizer,
                    start_latent_id=start_latent_id,
                    latent_id=latent_token_id,
                    end_latent_id=end_latent_id,
                    use_cot=use_cot,
                    hidden_size=hidden_size,
                    cot_storage=cot_storage,
                ),
                callbacks=[EarlyStoppingCallback(early_stopping_patience=stage2_early_stopping_patience)] if has_val_data else [],
                align_weight=align_weight,
                policy_weight=policy_weight,
                use_alignment_loss=use_alignment_loss and use_cot,
            )

            model.config.use_cache = False

            if has_val_data and not (use_lora and deepspeed):
                print("\n" + "="*50)
                print("[Stage 2] Initial evaluation before training...")
                print("="*50)
                initial_metrics = stage2_trainer.evaluate()
                print(f"[Stage 2] Initial eval loss: {initial_metrics.get('eval/total_loss', initial_metrics.get('eval_loss', 'N/A'))}")
                print("="*50 + "\n")
            elif has_val_data and use_lora and deepspeed:
                print("[Stage 2] Skipping initial evaluation (LoRA + DeepSpeed ZeRO-2 incompatible with standalone eval)")

            stage2_trainer.train()

            # Save final model
            final_output_dir = os.path.join(output_dir, "final_checkpoint")
            model.save_pretrained(final_output_dir)
            tokenizer.save_pretrained(final_output_dir)
            print(f"Final model saved to {final_output_dir}")
            return

        else:
            print("\n" + "#" * 60)
            print("# STAGE 2: Pure SFT Training (No Latent, No CoT)")
            print("#" * 60 + "\n")

            stage2_train_data = SidSFTDataset(
                train_file=train_file,
                tokenizer=tokenizer,
                max_len=cutoff_len,
                sample=sample,
                seed=seed,
                category=category,
                use_latent=False,  
            )

            model = base_model

            # Create HFDataset for stage2 train
            hf_stage2_train = HFDataset.from_dict({
                k: [v[k] for v in stage2_train_data]
                for k in stage2_train_data[0].keys()
            }).shuffle(seed=42)

            if eval_file and os.path.exists(eval_file):
                stage2_val_data = SidSFTDataset(
                    train_file=eval_file,
                    tokenizer=tokenizer,
                    max_len=cutoff_len,
                    sample=sample,
                    seed=seed,
                    category=category,
                    use_latent=False,
                )
                hf_stage2_val = HFDataset.from_dict({
                    k: [v[k] for v in stage2_val_data]
                    for k in stage2_val_data[0].keys()
                }).shuffle(seed=42)
                if debug and max_val_samples is not None:
                    hf_stage2_val = hf_stage2_val.select(range(min(max_val_samples, len(hf_stage2_val))))
                print(f"Stage2 train: {len(hf_stage2_train)}, val: {len(hf_stage2_val)}")
            else:
                hf_stage2_val = None
                print(f"Stage2 train: {len(hf_stage2_train)}, val: None (no eval_file)")
                print("[INFO] No validation file for Stage 2, training without validation")

            class Stage2PureSFTTrainer(transformers.Trainer):
                def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
                    loss, outputs = super().compute_loss(model, inputs, return_outputs=True, num_items_in_batch=num_items_in_batch)
                    prefix = 'stage2_train/' if model.training else 'stage2_eval/'
                    logs = {f'{prefix}main_loss': loss.detach().item()}
                    if model.training and hasattr(self.optimizer, 'param_groups'):
                        logs[f'{prefix}learning_rate'] = self.optimizer.param_groups[0]['lr']
                    if model.training and self.args.logging_steps > 0 and self.state.global_step % self.args.logging_steps == 0:
                        self.log(logs)
                    return (loss, outputs) if return_outputs else loss

            has_val_data = hf_stage2_val is not None

            stage2_trainer = Stage2PureSFTTrainer(
                model=model,
                train_dataset=hf_stage2_train,
                eval_dataset=hf_stage2_val if has_val_data else None,
                tokenizer=tokenizer,
                args=transformers.TrainingArguments(
                    run_name=f"{wandb_run_name}_stage2_pure_sft",
                    per_device_train_batch_size=micro_batch_size,
                    per_device_eval_batch_size=micro_batch_size,
                    gradient_accumulation_steps=gradient_accumulation_steps,
                    warmup_ratio=warmup_ratio if (warmup_ratio and warmup_ratio > 0) else 0.05,
                    num_train_epochs=stage2_epochs,
                    learning_rate=stage2_lr,
                    bf16=True,
                    logging_steps=1,
                    optim="adamw_torch",
                    eval_strategy="steps" if has_val_data else "no",
                    eval_steps=stage2_eval_steps if has_val_data else None,
                    save_strategy="steps",
                    save_steps=stage2_eval_steps,
                    output_dir=output_dir,
                    save_total_limit=1,
                    load_best_model_at_end=has_val_data,
                    report_to="wandb" if wandb_project else "none",
                    max_steps=max_steps if debug else -1,
                    gradient_checkpointing=use_gradient_checkpointing,
                    max_grad_norm=max_grad_norm,
                    dataloader_num_workers=16,
                    dataloader_pin_memory=True,
                    lr_scheduler_type=lr_scheduler_type,
                    deepspeed=deepspeed if deepspeed and os.path.exists(deepspeed) else None,
                ),
                data_collator=transformers.DataCollatorForSeq2Seq(
                    tokenizer, pad_to_multiple_of=8, return_tensors="pt", padding=True
                ),
                callbacks=[EarlyStoppingCallback(early_stopping_patience=stage2_early_stopping_patience)] if has_val_data else [],
            )

            model.config.use_cache = False

            if has_val_data and not (use_lora and deepspeed):
                print("\n" + "="*50)
                print("[Stage 2 Pure SFT] Initial evaluation before training...")
                print("="*50)
                initial_metrics = stage2_trainer.evaluate()
                print(f"[Stage 2 Pure SFT] Initial eval loss: {initial_metrics.get('eval_loss', 'N/A')}")
                print("="*50 + "\n")
            elif has_val_data and use_lora and deepspeed:
                print("[Stage 2 Pure SFT] Skipping initial evaluation (LoRA + DeepSpeed ZeRO-2 incompatible with standalone eval)")

            stage2_trainer.train()

            # Save final model
            final_output_dir = os.path.join(output_dir, "final_checkpoint")
            stage2_trainer.save_model(final_output_dir)
            tokenizer.save_pretrained(final_output_dir)
            print(f"Final model saved to {final_output_dir}")
            return

    
    if resume_from_checkpoint:
        checkpoint_name = os.path.join(
            resume_from_checkpoint, "pytorch_model.bin"
        )  # Full checkpoint

    if not ddp and torch.cuda.device_count() > 1:
        model.is_parallelizable = True
        model.model_parallel = True
    
    # Debug mode: use smaller dataset for faster iteration

    
    # Create HFDataset - simplified to match MiniOneRec approach
    # Now that cot_index is only added when use_latent=True or use_cot=True,
    # all samples should have consistent keys
    sample_frac = 1
    hf_train_dataset = HFDataset.from_dict({k: [v[k] for v in train_data] for k in train_data[0].keys()})
    hf_train_dataset = hf_train_dataset.shuffle(seed=42).select(range(int(sample_frac * len(hf_train_dataset))))
    hf_val_dataset = HFDataset.from_dict({k: [v[k] for v in val_data] for k in val_data[0].keys()}).shuffle(seed=seed)
    hf_val_dataset = hf_val_dataset.shuffle(seed=42)
    
    # Limit validation data in debug mode
    if debug and max_val_samples is not None:
        hf_val_dataset = hf_val_dataset.select(range(min(max_val_samples, len(hf_val_dataset))))

    print(hf_train_dataset)
    print(hf_val_dataset)
    
    # Debug mode: adjust training parameters for faster iteration

    
    # Use LaserTrainer if Laser is enabled, otherwise use standard Trainer
    if use_latent:
        print("Using LaserTrainer")
        print(f"warmup_ratio: {warmup_ratio}, warmup_steps: {warmup_steps}")
        trainer = LaserTrainer(
            model=model,
            train_dataset=hf_train_dataset,
            eval_dataset=hf_val_dataset,
            tokenizer=tokenizer,
            args=transformers.TrainingArguments(
                run_name=wandb_run_name,
                per_device_train_batch_size=micro_batch_size,
                per_device_eval_batch_size=micro_batch_size,
                gradient_accumulation_steps=gradient_accumulation_steps,
                warmup_ratio=warmup_ratio if (warmup_ratio and warmup_ratio > 0) else 0.05,
                warmup_steps=warmup_steps if (warmup_ratio is not None and warmup_ratio == 0) else 20,
                num_train_epochs=num_epochs,
                learning_rate=learning_rate,
                bf16=True,
                logging_steps=1,
                optim="adamw_torch",
                eval_strategy="steps",
                eval_steps=eval_steps,
                save_strategy="steps",
                save_steps=eval_steps,
                output_dir=output_dir,
                save_total_limit=1,
                load_best_model_at_end=True,
                ddp_find_unused_parameters=False if ddp else None,
                group_by_length=group_by_length,
                report_to="wandb" if wandb_project else "none",
                max_steps=max_steps if debug else -1,  # Set max_steps in debug mode
                gradient_checkpointing=use_gradient_checkpointing,  # Add gradient checkpointing support
                remove_unused_columns=False,  
                max_grad_norm=max_grad_norm,  
                dataloader_num_workers=16,    
                dataloader_pin_memory=True,   
                dataloader_prefetch_factor=8, 
                lr_scheduler_type=lr_scheduler_type,  
                deepspeed=deepspeed if deepspeed and os.path.exists(deepspeed) else None,
            ),
            # Use MyCollator when using latent tokens to align latent positions in batch
            data_collator=MyCollator(
                tokenizer=tokenizer,
                start_latent_id=start_latent_id if use_latent else None,
                latent_id=latent_token_id if use_latent else None,
                end_latent_id=end_latent_id if use_latent else None,
                use_cot=use_cot,
                hidden_size=hidden_size,
                cot_storage=cot_storage,  # Pass shared memory storage for zero-copy transfer
            ) if use_latent else transformers.DataCollatorForSeq2Seq(
                tokenizer, pad_to_multiple_of=8, return_tensors="pt", padding=True
            ),
            callbacks=[EarlyStoppingCallback(early_stopping_patience=3)],
            align_weight=align_weight,
            policy_weight=policy_weight,
            use_alignment_loss=use_alignment_loss and use_cot,
        )
    else:
        class StandardTrainer(transformers.Trainer):
            """"""
            
            def compute_loss(self, model, inputs, return_outputs: bool = False, num_items_in_batch=None):
                """"""
                loss, outputs = super().compute_loss(
                    model,
                    inputs,
                    return_outputs=True,
                    num_items_in_batch=num_items_in_batch,
                )
                
                prefix = 'train/' if model.training else 'eval/'
                logs = {
                    f'{prefix}main_loss': loss.detach().item(),
                }
                
                if model.training and hasattr(self, "optimizer") and self.optimizer is not None:
                    if getattr(self.optimizer, "param_groups", None):
                        current_lr = self.optimizer.param_groups[0].get('lr', None)
                        if current_lr is not None:
                            logs[f'{prefix}learning_rate'] = current_lr
                
                if model.training:
                    if self.args.logging_steps > 0 and self.state.global_step % self.args.logging_steps == 0:
                        self.log(logs)
                else:
                    if not hasattr(self, "_eval_metrics"):
                        import collections
                        self._eval_metrics = collections.defaultdict(list)
                    for k, v in logs.items():
                        self._eval_metrics[k].append(v)
                
                return (loss, outputs) if return_outputs else loss
            
            def evaluate(self, eval_dataset=None, ignore_keys=None, metric_key_prefix="eval"):
                if hasattr(self, "_eval_metrics"):
                    self._eval_metrics.clear()
                
                # Call standard evaluate
                metrics = super().evaluate(eval_dataset, ignore_keys, metric_key_prefix)
                
                # Add aggregated custom metrics
                if hasattr(self, "_eval_metrics"):
                    for k, v in self._eval_metrics.items():
                        if v:
                            # k is already 'eval/main_loss', etc.
                            metrics[k] = sum(v) / len(v)
                
                return metrics
        
        trainer = StandardTrainer(
            model=model,
            train_dataset=hf_train_dataset,
            eval_dataset=hf_val_dataset,
            tokenizer=tokenizer,
            args=transformers.TrainingArguments(
                run_name=wandb_run_name,
                per_device_train_batch_size=micro_batch_size,
                per_device_eval_batch_size=micro_batch_size,
                gradient_accumulation_steps=gradient_accumulation_steps,
                warmup_ratio=warmup_ratio if warmup_ratio is not None and warmup_ratio > 0 else 0.0,
                warmup_steps=warmup_steps if (warmup_ratio is not None and warmup_ratio == 0) else 0,
                num_train_epochs=num_epochs,
                learning_rate=learning_rate,
                bf16=True,
                logging_steps=1,
                optim="adamw_torch",
                eval_strategy="steps",
                eval_steps=eval_steps,
                save_strategy="steps",
                save_steps=eval_steps,
                output_dir=output_dir,
                save_total_limit=1,
                load_best_model_at_end=True,
                ddp_find_unused_parameters=False if ddp else None,
                group_by_length=group_by_length,
                report_to="wandb" if wandb_project else "none",
                max_steps=max_steps if debug else -1,  # Set max_steps in debug mode
                gradient_checkpointing=use_gradient_checkpointing,  # Add gradient checkpointing support
                remove_unused_columns=True,  
                max_grad_norm=max_grad_norm,  
                dataloader_num_workers=16,    
                dataloader_pin_memory=True,   
                dataloader_prefetch_factor=8, 
                lr_scheduler_type=lr_scheduler_type,  
                deepspeed=deepspeed if deepspeed and os.path.exists(deepspeed) else None,
            ),
            # Use MyCollator when using latent tokens to align latent positions in batch
            data_collator=transformers.DataCollatorForSeq2Seq(
                tokenizer, pad_to_multiple_of=8, return_tensors="pt", padding=True
            ),
            callbacks=[EarlyStoppingCallback(early_stopping_patience=3)],
        )
    model.config.use_cache = False
    
    trainer.train(resume_from_checkpoint=resume_from_checkpoint)
    
    # Save model
    if use_lora:
        # Save LoRA weights
        model.save_pretrained(output_dir)
        print(f"LoRA adapter saved to {output_dir}")
    else:
        trainer.save_model(output_dir)
    
    # Save final checkpoint
    final_output_dir = os.path.join(output_dir, "final_checkpoint")

    if use_latent:
        # Save Laser model
        model.save_pretrained(final_output_dir)
    else:
        # Save standard model
        trainer.model.save_pretrained(final_output_dir)

    tokenizer.save_pretrained(final_output_dir)
    print(f"Model and tokenizer saved to {final_output_dir}")

if __name__ == "__main__":
    fire.Fire(train)
