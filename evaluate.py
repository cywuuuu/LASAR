
import pandas as pd
import fire
import torch
import json
import os
from transformers import GenerationConfig, AutoTokenizer, BitsAndBytesConfig, AutoModelForCausalLM, LogitsProcessorList, TemperatureLogitsWarper
from data import  EvalD3Dataset, EvalSidDataset, MyCollator, build_latent_tokens, EvalSidDataset_sft_prompt
from LogitProcessor import ConstrainedLogitsProcessor
from accelerate import Accelerator
import random
import bitsandbytes as bnb
from laser_model import LaserCausalLMWrapper



if torch.cuda.is_available():
    device = "cuda"
else:
    device = "cpu"
P = 998244353
MOD = int(1e9 + 9)
import numpy as np

def get_hash(x):
    x = [str(_) for _ in x]
    return '-'.join(x)

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)  # if you are using multi-GPU.
    
def main(
    base_model: str = "",
    train_file: str = "",
    info_file: str = "",
    category: str = "",
    test_data_path: str = "",
    result_json_data: str = "",
    batch_size: int = 4,
    K: int = 0,
    seed: int = 42,
    length_penalty: float=0.0,
    max_new_tokens: int = 256,
    num_beams: int = 50,
    
    # Latent reasoning parameters
    use_latent: bool = False,
    start_latent_token: str = "<start_of_thought>",
    latent_token: str = "<thought>",
    end_latent_token: str = "<end_of_thought>",
    n_latent_tokens: int = 2,
    use_policy: bool = False,
    policy_strategy: str = "argmax",  # "argmax" (greedy) or "sample" (matches RL training)
    cot_hidden_states_file: str = "",
    use_alignment_projector: bool = False,
    use_sft_prompt: bool = False,  # Use EvalSidDataset_sft_prompt for SFT-aligned prompt
):
    random.seed(seed)
    set_seed(seed)
    category_dict = {"Industrial_and_Scientific": "industrial and scientific items", "Office_Products": "office products", "Toys_and_Games": "toys and games", "Sports": "sports and outdoors", "Books": "books", "Beauty": "Beauty", "Instruments": "musical instruments"}
    category = category_dict[category]
    print(category)

    # Check if this is a LoRA adapter (has adapter_config.json)
    adapter_config_path = os.path.join(base_model, "adapter_config.json") if os.path.isdir(base_model) else None
    is_lora = adapter_config_path is not None and os.path.exists(adapter_config_path)

    if is_lora:
        # Load LoRA adapter with PEFT
        from peft import PeftModel
        print(f"Loading LoRA adapter from: {base_model}")

        # Read adapter config to get base model
        with open(adapter_config_path, 'r') as f:
            adapter_config = json.load(f)
        base_model_name = adapter_config.get("base_model_name_or_path", "Qwen/Qwen2.5-4B")

        print(f"Loading base model: {base_model_name}")
        base_model_instance = AutoModelForCausalLM.from_pretrained(
            base_model_name,
            torch_dtype=torch.bfloat16,
            device_map="auto"
        )

        # Check for tokenizer in final_checkpoint or checkpoint directories
        tokenizer_path = None
        final_checkpoint_path = os.path.join(base_model, "final_checkpoint")
        if os.path.exists(os.path.join(final_checkpoint_path, "tokenizer.json")):
            tokenizer_path = final_checkpoint_path
            print(f"Found tokenizer in final_checkpoint")
        elif os.path.exists(os.path.join(base_model, "tokenizer.json")):
            tokenizer_path = base_model
            print(f"Found tokenizer in adapter directory")

        if tokenizer_path:
            print(f"Loading tokenizer from: {tokenizer_path}")
            tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
        else:
            print(f"Loading tokenizer from base model: {base_model_name}")
            tokenizer = AutoTokenizer.from_pretrained(base_model_name)

        print(f"Tokenizer loaded, vocab size: {len(tokenizer)}")

        # Resize embeddings if tokenizer has more tokens
        if len(tokenizer) > base_model_instance.config.vocab_size:
            print(f"Resizing model embeddings from {base_model_instance.config.vocab_size} to {len(tokenizer)}")
            base_model_instance.resize_token_embeddings(len(tokenizer))

        # Load LoRA adapter
        print(f"Loading PEFT adapter...")
        model = PeftModel.from_pretrained(base_model_instance, base_model)
        model.eval()
        print("LoRA adapter loaded successfully")
    else:
        # Load base model directly
        print(f"Loading model directly from: {base_model}")
        base_model_instance = AutoModelForCausalLM.from_pretrained(base_model, torch_dtype=torch.bfloat16, device_map="auto")

        # Auto-fix checkpoint key prefix from DeepSpeed intermediate saves
        # DeepSpeed saves wrapper state_dict with extra 'model.' prefix:
        #   model.model.layers.0... -> model.layers.0...
        #   model.lm_head.weight    -> lm_head.weight
        # Also extracts policy_head.* for laser_wrapper.pt compatibility
        from safetensors import safe_open as _safe_open
        _st_path = os.path.join(base_model, "model.safetensors") if os.path.isdir(base_model) else None
        if _st_path and os.path.exists(_st_path):
            _f = _safe_open(_st_path, framework="pt")
            _keys = list(_f.keys())
            _needs_fix = any(k.startswith("model.model.") or k == "model.lm_head.weight" for k in _keys)
            if _needs_fix:
                print(f"[Auto-fix] Detected DeepSpeed wrapper prefix, fixing...")
                _policy_state = {}
                _new_state = {}
                for k in _keys:
                    if k.startswith("policy_head."):
                        _policy_state[k[len("policy_head."):]] = _f.get_tensor(k)  # strip 'policy_head.' prefix
                    elif k.startswith("model."):
                        _new_state[k[6:]] = _f.get_tensor(k)  # strip 'model.' prefix
                    else:
                        _new_state[k] = _f.get_tensor(k)
                # Load fixed weights into model
                _missing, _unexpected = base_model_instance.load_state_dict(_new_state, strict=False)
                print(f"[Auto-fix] Loaded {len(_new_state)} keys, missing={len(_missing)}, unexpected={len(_unexpected)}")
                # Write laser_wrapper.pt so load_wrapper_components can find it
                _wrapper_path = os.path.join(base_model, "laser_wrapper.pt")
                if _policy_state and not os.path.exists(_wrapper_path):
                    torch.save({"policy_head": _policy_state, "alignment_projector": None}, _wrapper_path)
                    print(f"[Auto-fix] Wrote laser_wrapper.pt ({len(_policy_state)} policy_head keys)")

        base_model_instance.eval()
        model = base_model_instance
        # Load tokenizer
        if is_lora:
            print(f"Skipping tokenizer loading - already loaded for LoRA adapter")
        else:
            tokenizer = AutoTokenizer.from_pretrained(base_model)
            print(f"Tokenizer loaded, vocab size: {len(tokenizer)}")

    # Wrap with Laser if latent reasoning is enabled
    start_latent_id = None
    latent_token_id = None
    end_latent_id = None
    loaded_wrapper = False
    
    # Auto-load latent configuration if available
    latent_config_path = os.path.join(base_model, "latent_config.json") if os.path.isdir(base_model) else os.path.join(os.path.dirname(base_model), "latent_config.json")
    
    if use_latent:
        # Try to load latent configuration from saved file
        latent_config = None
        if os.path.exists(latent_config_path):
            print(f"Loading latent configuration from {latent_config_path}")
            with open(latent_config_path, 'r') as f:
                latent_config = json.load(f)
            print(f"Loaded latent configuration: {latent_config}")
        
        # Load tokenizer first (to check if latent tokens exist)
        tokenizer_path = base_model if os.path.isdir(base_model) else os.path.dirname(base_model)
        print(f"Loading tokenizer from: {tokenizer_path}")
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
        print(f"Tokenizer loaded successfully, vocab size: {len(tokenizer)}")
        
        # Check if latent tokens are already in tokenizer
        has_latent_tokens = all([
            tokenizer.convert_tokens_to_ids(start_latent_token) in tokenizer.get_vocab().values() if start_latent_token else False,
            tokenizer.convert_tokens_to_ids(latent_token) in tokenizer.get_vocab().values() if latent_token else False,
            tokenizer.convert_tokens_to_ids(end_latent_token) in tokenizer.get_vocab().values() if end_latent_token else False,
        ])
        
        if has_latent_tokens:
            print("Latent tokens already exist in tokenizer, using existing tokens")
            # Get token IDs from existing tokenizer
            start_latent_id = tokenizer.convert_tokens_to_ids(start_latent_token) if start_latent_token else None
            latent_token_id = tokenizer.convert_tokens_to_ids(latent_token) if latent_token else None
            end_latent_id = tokenizer.convert_tokens_to_ids(end_latent_token) if end_latent_token else None
        else:
            print("Adding latent tokens to tokenizer")
            # Add latent tokens to tokenizer
            new_tokens = [start_latent_token, latent_token, end_latent_token]
            tokenizer.add_tokens(new_tokens)
            
            # Resize model embeddings
            base_model_instance.resize_token_embeddings(len(tokenizer))
            
            # Get token IDs
            start_latent_id = tokenizer.convert_tokens_to_ids(start_latent_token)
            latent_token_id = tokenizer.convert_tokens_to_ids(latent_token)
            end_latent_id = tokenizer.convert_tokens_to_ids(end_latent_token)
            
            print(f"Latent token IDs: start={start_latent_id}, latent={latent_token_id}, end={end_latent_id}")
        
        # Use loaded config or default values
        temperature = latent_config.get('temperature', 0.07) if latent_config else 0.07
        policy_weight = latent_config.get('policy_weight', 1.0) if latent_config else 1.0
        use_alignment_projector = latent_config.get('use_alignment_projector', use_alignment_projector) if latent_config else use_alignment_projector
        n_latent_tokens = latent_config.get('n_latent_tokens', n_latent_tokens) if latent_config else n_latent_tokens

        print(f"Latent parameters: temperature={temperature}, policy_weight={policy_weight}, use_alignment_projector={use_alignment_projector}, n_latent_tokens={n_latent_tokens}")

        # Wrap model with Laser
        print("Using LaserCausalLMWrapper")
        model = LaserCausalLMWrapper(
            base_model=base_model_instance,
            tokenizer=tokenizer,
            temperature=temperature,
            policy_weight=policy_weight,
            start_latent_id=start_latent_id,
            latent_token_id=latent_token_id,
            end_latent_id=end_latent_id,
            use_alignment_projector=use_alignment_projector,
        )
        model.eval()
        wrapper_dir = base_model if os.path.isdir(base_model) else os.path.dirname(base_model)
        loaded_wrapper = model.load_wrapper_components(wrapper_dir, strict=False)
        if not loaded_wrapper:
            print(f"Warning: laser_wrapper.pt not found under {wrapper_dir}, falling back to fixed n_latent_tokens")
    else:
        model = base_model_instance
        # Skip tokenizer loading if already loaded in LoRA block
        if not is_lora:
            tokenizer_path = base_model if os.path.isdir(base_model) else os.path.dirname(base_model)
            print(f"Loading tokenizer from: {tokenizer_path}")
            tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
            print(f"Tokenizer loaded successfully, vocab size: {len(tokenizer)}")
    
    # Load CoT hidden states file if provided
    cot_csv_index_to_segments = None
    if use_latent and cot_hidden_states_file and os.path.exists(cot_hidden_states_file):
        print(f"Loading CoT hidden states from {cot_hidden_states_file}")
        cot_df = pd.read_parquet(cot_hidden_states_file)
        
        # Create mapping from csv_index to num_segments
        cot_csv_index_to_segments = {}
        for _, row in cot_df.iterrows():
            csv_index = row['csv_index']
            num_segments = row['num_segments']
            cot_csv_index_to_segments[csv_index] = num_segments
        
        print(f"Loaded {len(cot_csv_index_to_segments)} segment mappings from CoT hidden states file")
    else:
        if use_latent:
            print("No CoT hidden states file provided or file not found, using default n_latent_tokens")
    
    with open(info_file, 'r') as f:
        info = f.readlines()
        # Parse new format: semantic_id \t item_title \t item_id
        semantic_ids = [line.split('\t')[0].strip() + "\n" for line in info]
        item_titles = [line.split('\t')[1].strip() + "\n" for line in info if len(line.split('\t')) >= 2]
        
        # Format for tokenization
        info_semantic = [f'''### Response:\n{_}''' for _ in semantic_ids]
        info_titles = [f'''### Response:\n{_}''' for _ in item_titles]

    prompt_str = "### Response:\n"
    if base_model.lower().find("llama") > -1:
        prompt_tokens = tokenizer.encode(prompt_str)[1:]
    else:
        prompt_tokens = tokenizer.encode(prompt_str)
        
    prefix_index = len(prompt_tokens)

    prefixID = []
    for sid in semantic_ids:
        sid_tokens = tokenizer.encode(sid, add_special_tokens=False)
        prefixID.append(prompt_tokens + sid_tokens)
        
    prefixTitleID = []
    for title in item_titles:
        title_tokens = tokenizer.encode(title, add_special_tokens=False)
        prefixTitleID.append(prompt_tokens + title_tokens)
    
    hash_dict = dict()
    for index, ID in enumerate(prefixID):
        ID.append(tokenizer.eos_token_id)
        for i in range(prefix_index, len(ID)):
            if i == prefix_index:
                hash_number = get_hash(ID[:i])
            else:
                hash_number = get_hash(ID[prefix_index:i])
            if hash_number not in hash_dict:
                hash_dict[hash_number] = set()
            hash_dict[hash_number].add(ID[i])
        hash_number = get_hash(ID[prefix_index:])

    hash_dict_title = dict()
    for index, ID in enumerate(prefixTitleID):
        ID.append(tokenizer.eos_token_id)
        for i in range(prefix_index, len(ID)):
            if i == prefix_index:
                hash_number = get_hash(ID[:i])
            else:
                hash_number = get_hash(ID[prefix_index:i])
            if hash_number not in hash_dict_title:
                hash_dict_title[hash_number] = set()
            hash_dict_title[hash_number].add(ID[i])
        hash_number = get_hash(ID[prefix_index:])

    for key in hash_dict.keys():
        hash_dict[key] = list(hash_dict[key])
    for key in hash_dict_title.keys():
        hash_dict_title[key] = list(hash_dict_title[key])

    def prefix_allowed_tokens_fn_semantic(batch_id, input_ids):
        ignored_tokens = {tokenizer.pad_token_id}
        if start_latent_id is not None: ignored_tokens.add(start_latent_id)
        if latent_token_id is not None: ignored_tokens.add(latent_token_id)
        if end_latent_id is not None: ignored_tokens.add(end_latent_id)
        
        valid_ids = [id for id in input_ids if id not in ignored_tokens]
        
        hash_number = get_hash(valid_ids)
        if hash_number in hash_dict:
            return hash_dict[hash_number]
        return []
        
    def prefix_allowed_tokens_fn_title(batch_id, input_ids):
        ignored_tokens = {tokenizer.pad_token_id}
        if start_latent_id is not None: ignored_tokens.add(start_latent_id)
        if latent_token_id is not None: ignored_tokens.add(latent_token_id)
        if end_latent_id is not None: ignored_tokens.add(end_latent_id)

        valid_ids = [id for id in input_ids if id not in ignored_tokens]
        
        hash_number = get_hash(valid_ids)
        if hash_number in hash_dict_title:
            return hash_dict_title[hash_number]
        return []

    prefix_allowed_tokens_fn = prefix_allowed_tokens_fn_semantic
    
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.padding_side = "left"
    
    
    # Choose dataset class based on use_sft_prompt flag
    DatasetClass = EvalSidDataset_sft_prompt if use_sft_prompt else EvalSidDataset
    print(f"Using dataset class: {DatasetClass.__name__} (use_sft_prompt={use_sft_prompt})")
    
    val_dataset = DatasetClass(
        train_file=test_data_path, 
        tokenizer=tokenizer, 
        max_len=2560, 
        category=category, 
        test=True, 
        K=K, 
        seed=seed,
        use_latent=False,
        start_latent_id=start_latent_id,
        latent_token_id=latent_token_id,
        end_latent_id=end_latent_id,
        n_latent_tokens=n_latent_tokens
    )
        
    encodings = [val_dataset[i] for i in range(len(val_dataset))]
    test_data = val_dataset.get_all()

    model.config.pad_token_id = model.config.eos_token_id = tokenizer.eos_token_id
    model.config.bos_token_id = tokenizer.bos_token_id
    collator = MyCollator(
        tokenizer=tokenizer,
        start_latent_id=start_latent_id,
        latent_id=latent_token_id,
        end_latent_id=end_latent_id,
        use_cot=False,
    )
    def evaluate(
            encodings,
            num_beams=10,
            max_new_tokens=64,
            length_penalty=1.0,
            **kwargs,
    ):
        if use_latent:
            prompt_ids_list = [e["input_ids"] for e in encodings]
            prompt_lens = [len(x) for x in prompt_ids_list]
            max_prompt_len = max(prompt_lens)
            pad_id = tokenizer.pad_token_id

            prompt_input_ids = torch.full((len(encodings), max_prompt_len), pad_id, dtype=torch.long, device=device)
            prompt_attention_mask = torch.zeros((len(encodings), max_prompt_len), dtype=torch.long, device=device)
            for i, ids in enumerate(prompt_ids_list):
                L = len(ids)
                prompt_input_ids[i, :L] = torch.tensor(ids, dtype=torch.long, device=device)
                prompt_attention_mask[i, :L] = 1

            if loaded_wrapper and hasattr(model, "predict_n_latents") and use_policy:
                with torch.no_grad():
                    n_pred = model.predict_n_latents(prompt_input_ids, prompt_attention_mask, strategy=policy_strategy)
                n_steps = n_pred.tolist()  # already in [1, 8]
                if not hasattr(evaluate, '_all_n_steps'):
                    evaluate._all_n_steps = []
                # n_steps may be nested lists like [[1], [2], ...] or flat like [1, 2, ...]
                flat = [x[0] if isinstance(x, list) else x for x in n_steps]
                evaluate._all_n_steps.extend(flat)
            else:
                n_steps = [n_latent_tokens for _ in encodings]

            features = []
            for encoding, n_step in zip(encodings, n_steps):
                tokens = list(encoding["input_ids"])
                tokens = tokens + build_latent_tokens(
                    start_latent_id=start_latent_id,
                    latent_token_id=latent_token_id,
                    end_latent_id=end_latent_id,
                    n_latent_tokens=int(n_step),
                )
                features.append(
                    {
                        "input_ids": tokens,
                        "attention_mask": [1] * len(tokens),
                        "position_ids": list(range(len(tokens))),
                    }
                )

            old_padding_side = tokenizer.padding_side
            tokenizer.padding_side = "right"

            batch = collator(features)
            tokenizer.padding_side = old_padding_side

            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            position_ids = batch["position_ids"].to(device) if "position_ids" in batch else None

            with torch.no_grad():
                laser_outputs = model.forward(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                )
                batched_embeds = laser_outputs["inputs_embeds"]

            prompt_len = input_ids.shape[1]
            generation_config = GenerationConfig(
                num_beams=num_beams,
                length_penalty=length_penalty,
                num_return_sequences=num_beams,
                pad_token_id=model.config.pad_token_id,
                eos_token_id=model.config.eos_token_id,
                max_new_tokens=max_new_tokens,
                top_k=None,
                top_p=None,
                **kwargs,
            )

            with torch.no_grad():
                clp = ConstrainedLogitsProcessor(
                    prefix_allowed_tokens_fn=prefix_allowed_tokens_fn,
                    num_beams=num_beams,
                    base_model=base_model,
                )
                max_latent_len = max(n_steps) + (1 if start_latent_id is not None else 0) + (1 if end_latent_id is not None else 0)
                
                clp.prefix_index = prefix_index + max_latent_len
                
                logits_processor = LogitsProcessorList([clp])

                generation_output = model.model.generate(
                    input_ids=input_ids,
                    inputs_embeds=batched_embeds,
                    attention_mask=attention_mask,
                    generation_config=generation_config,
                    return_dict_in_generate=True,
                    output_scores=True,
                    logits_processor=logits_processor,
                )

            batched_completions = generation_output.sequences[:, prompt_len:]

            if base_model.lower().find("llama") > -1:
                output = tokenizer.batch_decode(batched_completions, skip_special_tokens=True, clean_up_tokenization_spaces=False)
            else:
                output = tokenizer.batch_decode(batched_completions, skip_special_tokens=True)

            output = [_.split("Response:\n")[-1].strip() for _ in output]
            real_outputs = [output[i * num_beams: (i + 1) * num_beams] for i in range(len(output) // num_beams)]
            return real_outputs
        else:
            # Standard evaluation without latent reasoning
            maxLen = max([len(_["input_ids"]) for _ in encodings])

            padding_encodings = {"input_ids": []}
            attention_mask = []

            for  _ in encodings:
                L = len(_["input_ids"])
                padding_encodings["input_ids"].append([tokenizer.pad_token_id] * (maxLen - L) + _["input_ids"])
                attention_mask.append([0] * (maxLen - L) + [1] * L) 
            
            generation_config = GenerationConfig(
                num_beams=num_beams,
                length_penalty=length_penalty,
                num_return_sequences=num_beams,
                pad_token_id=model.config.pad_token_id,
                eos_token_id=model.config.eos_token_id,
                max_new_tokens=max_new_tokens,
                top_k=None,
                top_p=None,
                **kwargs
            )
            
            with torch.no_grad():
                clp = ConstrainedLogitsProcessor(
                    prefix_allowed_tokens_fn=prefix_allowed_tokens_fn,
                    num_beams=num_beams,
                    base_model=base_model
                )
                clp.prefix_index = prefix_index
                logits_processor = LogitsProcessorList([clp])

                generation_output = model.generate(
                    torch.tensor(padding_encodings["input_ids"]).to(device),
                    attention_mask=torch.tensor(attention_mask).to(device),
                    generation_config=generation_config,
                    return_dict_in_generate=True,
                    output_scores=True,
                    logits_processor=logits_processor,
                )
           
            batched_completions = generation_output.sequences[:, maxLen:]
           
            
            if base_model.lower().find("llama") > -1:
                output = tokenizer.batch_decode(batched_completions, skip_special_tokens=True, clean_up_tokenization_spaces=False)
            else:
                output = tokenizer.batch_decode(batched_completions, skip_special_tokens=True)
                
            output = [_.split("Response:\n")[-1].strip() for _ in output]
            real_outputs = [output[i * num_beams: (i + 1) * num_beams] for i in range(len(output) // num_beams)]
            return real_outputs
    
    model = model.to(device)

    from tqdm import tqdm
    outputs = []
    new_encodings = []
    BLOCK = (len(encodings) + batch_size - 1) // batch_size
    for i in range(BLOCK):
        new_encodings.append(encodings[i * batch_size: (i + 1) * batch_size])

    
    for idx, encodings in enumerate(tqdm(new_encodings)):
        # Use standard evaluation
        output = evaluate(encodings, max_new_tokens=max_new_tokens, num_beams=num_beams, length_penalty=length_penalty)
        
        outputs = outputs + output
       
    for i, test in enumerate(test_data):
        test["predict"] = outputs[i]
  

    for i in range(len(test_data)):
        if 'dedup' in test_data[i]:
            test_data[i].pop('dedup')
    os.makedirs(os.path.dirname(result_json_data), exist_ok=True)
    with open(result_json_data, 'w') as f:
        json.dump(test_data, f, indent=4)

    # Save per-GPU n_steps to dedicated file (avoid overwriting eval results in temp/)
    if hasattr(evaluate, '_all_n_steps') and evaluate._all_n_steps:
        n_steps_per_gpu_file = result_json_data.replace('.json', '_nsteps.json')
        with open(n_steps_per_gpu_file, 'w') as f:
            json.dump(evaluate._all_n_steps, f)
        print(f"[N_STEPS] Per-GPU ({len(evaluate._all_n_steps)} samples) saved to: {n_steps_per_gpu_file}")

if __name__ == '__main__':
    fire.Fire(main)
