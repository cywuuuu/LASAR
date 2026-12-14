import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import Trainer, PreTrainedModel, AutoModelForCausalLM
from typing import Optional, Dict, Any, List, Tuple, Union
from collections import namedtuple
import os
import torch.distributed as dist

Outputs = namedtuple("Outputs", ["loss", "inputs_embeds", "logits"])

class LaserCausalLMWrapper(nn.Module):
    """
    Wrapper for Causal LLM with Laser mechanism, inspired by Coconut.
    Implements latent reasoning with start/end/thought tokens and segmented processing.
    """
    
    accepts_loss_kwargs = False

    def __init__(self, base_model, tokenizer,
                 align_weight=1.0, temperature=0.07,
                 use_alignment_projector=False,
                 start_latent_id=None, latent_token_id=None, end_latent_id=None,
                 policy_weight: float = 1.0, max_policy_n: int = 32,
                 n_latent_tokens: int = 2):
        super().__init__()
        self.warnings_issued = {}  # Required by ReReTrainer/GRPOTrainer
        self.gen_forward_cnt = 0
        self.model = base_model
        self.tokenizer = tokenizer
        self.align_weight = align_weight
        self.temperature = temperature
        self.policy_weight = policy_weight
        self.max_policy_n = max_policy_n
        self.n_latent_tokens = n_latent_tokens
        
        # Optional projection layer for alignment
        if use_alignment_projector:
            self.alignment_projector = nn.Linear(self.model.config.hidden_size, self.model.config.hidden_size)
        else:
            self.alignment_projector = None
        
        # Coconut-inspired latent reasoning tokens
        self.start_latent_id = start_latent_id
        self.latent_token_id = latent_token_id
        self.end_latent_id = end_latent_id
        self.eos_token_id = tokenizer.eos_token_id
        
        # Compatibility
        self.config = base_model.config
        self.hidden_size = self.model.config.hidden_size

        self._keys_to_ignore_on_save = getattr(base_model, '_keys_to_ignore_on_save', None)
        self._keys_to_ignore_on_load_missing = getattr(base_model, '_keys_to_ignore_on_load_missing', None)
        self._keys_to_ignore_on_load_unexpected = getattr(base_model, '_keys_to_ignore_on_load_unexpected', None)

        # Get embedding layer - handle different model types like GPT2 and Llama3
        from transformers import GPT2LMHeadModel
        if isinstance(self.model, GPT2LMHeadModel):
            self._embedding_getter = lambda: self.model.transformer.get_input_embeddings()
        else:
            self._embedding_getter = lambda: self.model.get_input_embeddings()

        target_dtype = self.model.dtype
        
        target_device = next(self.model.parameters()).device

        self.device = target_device

        print(f"[Laser Init] Base Model Device: {target_device}, Dtype: {target_dtype}")
        print(f"[Laser Init] Using latent tokens - start: {start_latent_id}, latent: {latent_token_id}, end: {end_latent_id}")

        self.policy_head = nn.Sequential(
            nn.Linear(self.hidden_size, self.hidden_size, bias=True),
            nn.Tanh(),
            nn.Linear(self.hidden_size, self.max_policy_n, bias=True)
        ).to(device=target_device, dtype=target_dtype)

    def __getattr__(self, name):
        """Delegate unknown attributes to the base model (self.model).
        First try nn.Module's native __getattr__ (handles _parameters, _buffers, _modules),
        then fall back to delegating to self.model.
        """
        try:
            return super().__getattr__(name)
        except AttributeError:
            pass
        # Delegate to the wrapped base model
        try:
            model = object.__getattribute__(self, '_modules')['model']
            return getattr(model, name)
        except (KeyError, AttributeError):
            raise AttributeError(f"'{type(self).__name__}' has no attribute '{name}'")

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        cot_hidden_states: Optional[torch.Tensor] = None,
        cot_valid_mask: Optional[torch.Tensor] = None,
        logits_to_keep: Optional[int] = None,
        return_dict: bool = True,
        **kwargs
    ) -> Union[Dict[str, Any], Outputs]:
        """"""
        logits = []
        policy_n_pred = None
        policy_loss = None

        latent_indices = (input_ids == self.latent_token_id).nonzero()

        latent_lists = [
            [idx[1].item() for idx in latent_indices if idx[0] == i]
            for i in range(input_ids.shape[0])
        ]

        max_n_latents = max([len(l) for l in latent_lists]) if latent_lists else 0

        next_compute_range = (0, input_ids.shape[1])
        inputs_embeds = self.embedding(input_ids)

        if max_n_latents > 0:
            next_compute_range = (0, latent_indices[:, 1].min().item())

        kv_cache = None

        for pass_idx in range(max_n_latents):
            if kv_cache is None:
                outputs = self.model(
                    inputs_embeds=inputs_embeds[:, next_compute_range[0]:next_compute_range[1], :],
                    attention_mask=attention_mask[:, next_compute_range[0]:next_compute_range[1]],
                    position_ids=position_ids[:, next_compute_range[0]:next_compute_range[1]] if position_ids is not None else None,
                    output_hidden_states=True,
                    past_key_values=None,
                    use_cache=True,
                    return_dict=True
                )
                hidden_states_offset = 0

                if self.policy_head is not None and cot_hidden_states is not None:
                    prompt_last_hidden = outputs.hidden_states[-1][:, -1, :]
                    policy_logits = self.policy_head(prompt_last_hidden)
                    policy_n_pred = torch.argmax(policy_logits, dim=-1)
                    if labels is not None and self.latent_token_id is not None:
                        has_latent = (input_ids == self.latent_token_id).any(dim=1)  # [batch_size]
                        # Apply cot_valid_mask if provided
                        if cot_valid_mask is not None:
                            has_valid_cot = cot_valid_mask
                            valid_samples = has_latent & has_valid_cot
                        else:
                            valid_samples = has_latent
                        
                        if valid_samples.any():
                            n_target = (input_ids == self.latent_token_id).sum(dim=1).to(dtype=torch.long)
                            # Clamp target to ensure it's within range [0, max_policy_n - 1]
                            n_target = torch.clamp(n_target, max=self.max_policy_n - 1)
                            policy_loss = F.cross_entropy(policy_logits[valid_samples], n_target[valid_samples])
                        else:
                            policy_loss = None

            else:
                past_key_values = type(kv_cache)(
                    (
                        k[:, :, :next_compute_range[0], :],  
                        v[:, :, :next_compute_range[0], :],  
                    )
                    for k, v in kv_cache
                )

                outputs = self.model(
                    inputs_embeds=inputs_embeds[:, next_compute_range[0]:next_compute_range[1], :],
                    attention_mask=attention_mask[:, :next_compute_range[1]],
                    position_ids=position_ids[:, next_compute_range[0]:next_compute_range[1]] if position_ids is not None else None,
                    past_key_values=past_key_values,
                    output_hidden_states=True,
                    use_cache=True,
                    return_dict=True
                )

                hidden_states_offset = next_compute_range[0]

            logits.append(outputs.logits)

            next_compute_range = (
                next_compute_range[1],  
                (input_ids.shape[1] if pass_idx + 1 >= max_n_latents else next_compute_range[1] + 1)
            )

            hidden_states = outputs.hidden_states[-1]
            kv_cache = outputs.past_key_values

            filling_indices = [
                (instance_idx, mask_list[pass_idx])
                for instance_idx, mask_list in enumerate(latent_lists)
                if len(mask_list) > pass_idx  
            ]

            # 
            # 
            #     [inputs_embeds[batch_idx, pos, :] for pos in range(inputs_embeds.shape[1])]
            #     for batch_idx in range(inputs_embeds.shape[0])
            # ]

            # 
            #     batch_idx, token_idx = idx_pair
            #     
            #     
            #     tensor_list[batch_idx][token_idx] = hidden_states[batch_idx, token_idx - 1 - hidden_states_offset, :]

            # 
            #     torch.stack(tensor_list[batch_idx])
            #     for batch_idx in range(inputs_embeds.shape[0])
            # ])
            if filling_indices:
                next_inputs_embeds = inputs_embeds.clone()
                
                b_indices = [idx[0] for idx in filling_indices]  
                t_indices = [idx[1] for idx in filling_indices]  
                h_indices = [t - 1 - hidden_states_offset for t in t_indices] 
                
                next_inputs_embeds[b_indices, t_indices] = hidden_states[b_indices, h_indices]
                
                inputs_embeds = next_inputs_embeds
            
        past_key_values = type(kv_cache)(
            (
                k[:, :, :next_compute_range[0], :],
                v[:, :, :next_compute_range[0], :],
            )
            for k, v in kv_cache
        ) if kv_cache else None

        outputs = self.model(
            inputs_embeds=inputs_embeds[:, next_compute_range[0]:next_compute_range[1], :],
            attention_mask=attention_mask[:, :next_compute_range[1]],
            position_ids=position_ids[:, next_compute_range[0]:next_compute_range[1]] if position_ids is not None else None,
            past_key_values=past_key_values,
            output_hidden_states=True
        )

        logits.append(outputs.logits)

        self.gen_forward_cnt += max_n_latents + 1

        logits = torch.cat(logits, dim=-2)

        # GRPO compatibility: if logits_to_keep is specified, only return the last N logits
        # This avoids computing unnecessary logits during GRPO training
        if logits_to_keep is not None:
            logits = logits[:, -logits_to_keep:, :]
            return Outputs(loss=None, inputs_embeds=inputs_embeds, logits=logits)

        loss = None
        if labels is not None:
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            
            loss_fct = nn.CrossEntropyLoss()
            loss = loss_fct(
                shift_logits.view(-1, shift_logits.size(-1)),  # [batch_size*(seq_length-1), vocab_size]
                shift_labels.view(-1)  # [batch_size*(seq_length-1)]
            )
        
        alignment_loss = None
        if cot_hidden_states is not None and self.latent_token_id is not None:
            latent_mask = (input_ids == self.latent_token_id)  # [batch, seq]
            latent_positions = latent_mask.nonzero()  # [num_latents, 2]
            
            if latent_positions.numel() > 0:
                latent_mask_cumsum = latent_mask.cumsum(dim=1)  # [batch, seq]
                batch_indices = latent_positions[:, 0]
                seq_indices = latent_positions[:, 1]
                latent_indices = latent_mask_cumsum[batch_indices, seq_indices] - 1  # [num_latents]
                
                if cot_valid_mask is not None:
                    valid_mask = cot_valid_mask[batch_indices]
                    valid_mask = valid_mask & (batch_indices < cot_hidden_states.shape[0])
                    valid_mask = valid_mask & (latent_indices < cot_hidden_states.shape[1])
                else:
                    valid_mask = (batch_indices < cot_hidden_states.shape[0]) & (latent_indices < cot_hidden_states.shape[1])
                
                if valid_mask.any():
                    valid_batch_indices = batch_indices[valid_mask]
                    valid_seq_indices = seq_indices[valid_mask]
                    valid_latent_indices = latent_indices[valid_mask]
                    
                    latent_embeddings = inputs_embeds[valid_batch_indices, valid_seq_indices]
                    cot_hidden_states_stack = cot_hidden_states[valid_batch_indices, valid_latent_indices]
                    
                    # Ensure device consistency
                    target_embeddings = cot_hidden_states_stack.to(latent_embeddings.device, dtype=latent_embeddings.dtype)
                    
                    # Apply projection layer if enabled
                    if self.alignment_projector is not None:
                        latent_embeddings = self.alignment_projector(latent_embeddings)
                    
                    # Bidirectional KL divergence alignment: KL(P||Q) + KL(Q||P)
                    embs_log = F.log_softmax(latent_embeddings, dim=-1)
                    targets_log = F.log_softmax(target_embeddings, dim=-1)
                    embs_prob = embs_log.exp()
                    targets_prob = targets_log.exp()

                    kl_pq = (embs_prob * (embs_log - targets_log)).sum(dim=-1).mean()
                    kl_qp = (targets_prob * (targets_log - embs_log)).sum(dim=-1).mean()
                    alignment_loss = (kl_pq + kl_qp) / 2
        
        return {
            'loss': loss,
            'alignment_loss': alignment_loss,
            'policy_loss': policy_loss,
            'policy_n_pred': policy_n_pred,
            'logits': logits,
            'inputs_embeds': inputs_embeds,
            'base_batch_size': input_ids.shape[0]
        }

    @torch.no_grad()
    def predict_n_latents(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        position_ids: Optional[torch.Tensor] = None,
        strategy: str = "argmax",
    ) -> torch.Tensor:
        """Predict number of latent tokens per sample.

        Args:
            strategy: "argmax" (greedy, default) or "sample" (Categorical sampling, matches RL training).
        """
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            output_hidden_states=True,
            use_cache=False,
            return_dict=True,
        )
        last_indices = attention_mask.to(dtype=torch.long).sum(dim=1) - 1
        batch_indices = torch.arange(input_ids.shape[0], device=input_ids.device)
        last_hidden = outputs.hidden_states[-1][batch_indices, last_indices]
        policy_logits = self.policy_head(last_hidden)
        # Same range as RL training: logits[:, 1:9] → n=1..8
        valid_logits = policy_logits[:, 1:9]
        if strategy == "sample":
            dist = torch.distributions.Categorical(logits=valid_logits)
            return dist.sample() + 1  # n in [1, 8]
        else:
            return torch.argmax(valid_logits, dim=-1) + 1  # n in [1, 8]

    def save_wrapper_components(self, save_directory: str):
        os.makedirs(save_directory, exist_ok=True)
        payload = {
            "policy_head": self.policy_head.state_dict() if self.policy_head is not None else None,
            "alignment_projector": self.alignment_projector.state_dict() if self.alignment_projector is not None else None,
        }
        torch.save(payload, os.path.join(save_directory, "laser_wrapper.pt"))

    def load_wrapper_components(self, load_directory: str, strict: bool = False):
        """
        Load Laser wrapper components (policy_head, alignment_projector) from checkpoint.
        
        Args:
            load_directory: Directory containing the checkpoint
            strict: Whether to use strict loading (raise error on mismatched keys)
            
        Returns:
            bool: True if components were loaded successfully, False otherwise
        """
        # Try multiple possible paths for laser_wrapper.pt
        possible_paths = [
            os.path.join(load_directory, "laser_wrapper.pt"),
            os.path.join(load_directory, "final_checkpoint", "laser_wrapper.pt"),
        ]
        
        # If load_directory is a checkpoint subdirectory (e.g., checkpoint-1234), also try parent
        parent_dir = os.path.dirname(load_directory)
        if parent_dir and parent_dir != load_directory:
            possible_paths.append(os.path.join(parent_dir, "laser_wrapper.pt"))
            possible_paths.append(os.path.join(parent_dir, "final_checkpoint", "laser_wrapper.pt"))
        
        path = None
        for possible_path in possible_paths:
            if os.path.exists(possible_path):
                path = possible_path
                break
        
        if path is None:
            print(f"[Laser Wrapper] Could not find laser_wrapper.pt in any of these locations:")
            for p in possible_paths:
                print(f"  - {p} (exists: {os.path.exists(p)})")
            return False
        
        print(f"[Laser Wrapper] Loading wrapper components from: {path}")
        try:
            payload = torch.load(path, map_location="cpu")
            loaded_count = 0
            
            if self.policy_head is not None and payload.get("policy_head") is not None:
                self.policy_head.load_state_dict(payload["policy_head"], strict=strict)
                print(f"[Laser Wrapper] ✅ Loaded policy_head")
                loaded_count += 1
            else:
                if self.policy_head is None:
                    print(f"[Laser Wrapper] ⚠️  policy_head is None in model, skipping")
                elif payload.get("policy_head") is None:
                    print(f"[Laser Wrapper] ⚠️  policy_head not found in checkpoint, skipping")
            
            if self.alignment_projector is not None and payload.get("alignment_projector") is not None:
                self.alignment_projector.load_state_dict(payload["alignment_projector"], strict=strict)
                print(f"[Laser Wrapper] ✅ Loaded alignment_projector")
                loaded_count += 1
            else:
                if self.alignment_projector is None:
                    print(f"[Laser Wrapper] ⚠️  alignment_projector is None in model, skipping")
                elif payload.get("alignment_projector") is None:
                    print(f"[Laser Wrapper] ⚠️  alignment_projector not found in checkpoint, skipping")
            
            print(f"[Laser Wrapper] Successfully loaded {loaded_count} wrapper component(s)")
            return True
        except Exception as e:
            print(f"[Laser Wrapper] ❌ Error loading wrapper components: {e}")
            return False

    def forward_with_reasoning(
        self, 
        input_ids: torch.Tensor, 
        attention_mask: torch.Tensor, 
        labels: Optional[torch.Tensor] = None,
        return_dict: bool = True,
        epoch: int = 0,
        stage: str = "train",
        noise_factor: float = 0.0,
        cot_hidden_states: Optional[torch.Tensor] = None,
        cot_valid_mask: Optional[torch.Tensor] = None,
        **kwargs
    ) -> Dict[str, Any]:
        """"""
        return self.forward(input_ids, attention_mask, labels, position_ids=kwargs.get('position_ids'), cot_hidden_states=cot_hidden_states, cot_valid_mask=cot_valid_mask, **kwargs)

    def compute_progressive_loss(
        self, 
        model_output: torch.Tensor,
        labels: torch.Tensor,
        use_augmentation: bool,
        base_batch_size: int
    ) -> torch.Tensor:
        """"""
        device = model_output.device
        
        # model_output: [2*base_batch_size, steps+1, hidden_size]
        thinking_embs = model_output[:base_batch_size, :-1, :]
        
        target_token = labels[:, -1]
        
        T = thinking_embs.shape[1]
        
        lm_head = self.model.get_output_embeddings()
        
        flat_thinking = thinking_embs.reshape(-1, self.hidden_size)
        flat_logits = lm_head(flat_thinking)
        
        all_logits = flat_logits.view(base_batch_size, T, -1)
        
        scales = self.temp_scale ** torch.arange(T, 0, -1, device=device)
        scales = scales.view(1, T, 1) * self.temperature
        
        scaled_logits = all_logits / scales
        
        target_repeated = target_token.unsqueeze(1).repeat(1, T).view(-1)
        
        pl_loss = F.cross_entropy(
            scaled_logits.reshape(-1, scaled_logits.size(-1)),  # [base_batch_size * T, vocab_size]
            target_repeated  # [base_batch_size * T]
        )
        
        return pl_loss

    def compute_contrastive_loss(
        self,
        model_output: torch.Tensor,
        use_augmentation: bool,
        base_batch_size: int
    ) -> torch.Tensor:
        """"""
        if not use_augmentation:
            return torch.tensor(0.0, device=model_output.device)

        view1 = model_output[:base_batch_size, 1:, :]
        view2 = model_output[base_batch_size:, 1:, :]
        
        T = view1.shape[1]
        
        sim_matrix = torch.einsum("btd,ktd->btk", view2, view1) / self.temperature
        
        labels = torch.arange(base_batch_size, device=model_output.device)
        labels = labels.unsqueeze(1).expand(-1, T)
        
        
        sim_matrix = sim_matrix.permute(0, 2, 1)
        
        sim_flat = sim_matrix.reshape(-1, base_batch_size)
        target_flat = labels.reshape(-1)
        
        cl_loss = F.cross_entropy(sim_flat, target_flat)
        
        return cl_loss

    

    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None):
        """
        Enable gradient checkpointing for the base model.
        """
        self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs=gradient_checkpointing_kwargs)

    def gradient_checkpointing_disable(self):
        """
        Disable gradient checkpointing for the base model.
        """        
        self.model.gradient_checkpointing_disable()

    def save_pretrained(self, save_directory, **kwargs):
        """
        Custom save_pretrained method to handle the shared tensor issue.
        Saves both base model and wrapper configuration.
        """
        # Save base model
        self.model.save_pretrained(save_directory, **kwargs)
        
        # Save wrapper configuration as JSON
        import json
        config = {
            "temperature": self.temperature,
            "start_latent_id": self.start_latent_id,
            "latent_token_id": self.latent_token_id,
            "end_latent_id": self.end_latent_id,
            "policy_weight": self.policy_weight,
            "n_latent_tokens": self.n_latent_tokens,
        }
        config_path = os.path.join(save_directory, "latent_config.json")
        with open(config_path, 'w') as f:
            json.dump(config, f, indent=4)

        self.save_wrapper_components(save_directory)
        
        print(f"Latent model and configuration saved to {save_directory}")
        print(f"Latent configuration: {config}")

    @property
    def embedding(self):
        """
        Property to get the embedding layer dynamically to avoid shared tensor references.
        """
        return self._embedding_getter()

    def generate(self, input_ids, attention_mask=None, generation_config=None,
                 logits_processor=None, max_new_tokens=50, output_embedding=False,
                 synced_gpus=False, use_policy=True, **kwargs):
        """"""
        # GRPO mode: delegate to base model's generate with constrained decoding
        if generation_config is not None or logits_processor is not None:
            return self._generate_grpo(
                input_ids=input_ids,
                attention_mask=attention_mask,
                generation_config=generation_config,
                logits_processor=logits_processor,
                use_policy=use_policy,
                **kwargs
            )

        # Single-sample inference mode (original behavior)
        return self._generate_single(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            output_embedding=output_embedding,
            synced_gpus=synced_gpus,
        )

    def _generate_grpo(self, input_ids, attention_mask, generation_config,
                        logits_processor=None, use_policy=True, **kwargs):
        """
        GRPO-compatible batch generation:
        1. (Optional) Use Policy Head to predict N latent steps for each sample
        2. Insert N latent tokens into prompts
        3. Run forward to process latent reasoning
        4. Use base model generate for completion with constrained decoding
        """
        self.eval()
        device = input_ids.device
        batch_size = input_ids.shape[0]

        # Predict N latent steps if use_policy is True
        if use_policy and self.policy_head is not None:
            with torch.no_grad():
                n_latents = self.predict_n_latents(input_ids, attention_mask)
                n_latents = n_latents.cpu().tolist()
            # Ensure at least 1 latent step
            n_latents = [max(1, n) for n in n_latents]
        else:
            n_latents = [self.n_latent_tokens] * batch_size

        # Build input with latent tokens inserted after prompt
        # Left-pad prompts to same length so latent tokens start at the same position
        valid_lens = []
        if attention_mask is not None:
            valid_lens = [int(attention_mask[i].sum().item()) for i in range(batch_size)]
        else:
            valid_lens = [input_ids.shape[1]] * batch_size
        max_prompt_len = max(valid_lens) if valid_lens else input_ids.shape[1]
        pad_token_id = self.tokenizer.pad_token_id

        augmented_ids = []
        augmented_masks = []
        for i in range(batch_size):
            prompt_ids_i = input_ids[i]
            prompt_mask_i = attention_mask[i] if attention_mask is not None else torch.ones_like(prompt_ids_i)

            # Extract actual prompt tokens (right side of left-padded input)
            valid_len = valid_lens[i]
            prompt = prompt_ids_i[-valid_len:]

            # Left-pad to max_prompt_len so latent tokens start at the same position
            pad_len = max_prompt_len - valid_len
            if pad_len > 0:
                padded_prompt = torch.cat([
                    torch.full((pad_len,), pad_token_id, device=device, dtype=prompt.dtype),
                    prompt
                ])
            else:
                padded_prompt = prompt

            # Construct: [padded_prompt] + [start_latent] + [latent * N] + [end_latent]
            latent_tokens = [self.start_latent_id] + [self.latent_token_id] * n_latents[i] + [self.end_latent_id]
            augmented = torch.cat([
                padded_prompt,
                torch.tensor(latent_tokens, device=device, dtype=prompt.dtype)
            ])

            # Attention mask: 0 for left padding, 1 for actual content + latent tokens
            mask = torch.cat([
                torch.zeros(pad_len, device=device, dtype=prompt_mask_i.dtype),
                torch.ones(valid_len + len(latent_tokens), device=device, dtype=prompt_mask_i.dtype)
            ])

            augmented_ids.append(augmented)
            augmented_masks.append(mask)

        # Right-pad to same total length
        from torch.nn.utils.rnn import pad_sequence
        augmented_ids = pad_sequence(augmented_ids, batch_first=True, padding_value=pad_token_id)
        augmented_masks = pad_sequence(augmented_masks, batch_first=True, padding_value=0)

        # Run latent reasoning forward pass
        with torch.no_grad():
            forward_out = self.forward(
                input_ids=augmented_ids,
                attention_mask=augmented_masks,
                labels=None,
            )
            inputs_embeds = forward_out['inputs_embeds']
            last_logits = forward_out['logits'][:, -1:, :]

        # Use base model's generate with the embeddings from latent reasoning
        # We need to generate completions using the base model
        gen_kwargs = {}
        if generation_config is not None:
            gen_kwargs['generation_config'] = generation_config
        if logits_processor is not None:
            gen_kwargs['logits_processor'] = logits_processor

        # For GRPO, we use the base model's generate with inputs_embeds
        # But since the base model's generate doesn't easily work with inputs_embeds in all cases,
        # we use a simpler approach: generate from augmented_ids directly
        try:
            output_ids = self.model.generate(
                input_ids=augmented_ids,
                attention_mask=augmented_masks,
                **gen_kwargs,
                **kwargs,
            )
        except Exception:
            # Fallback: generate without constrained decoding
            output_ids = self.model.generate(
                input_ids=augmented_ids,
                attention_mask=augmented_masks,
                max_new_tokens=generation_config.max_new_tokens if generation_config else 128,
                do_sample=True,
                temperature=generation_config.temperature if generation_config else 1.0,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )

        return output_ids

    def _generate_single(self, input_ids, attention_mask, max_new_tokens=50,
                         output_embedding=False, synced_gpus=False):
        """"""
        self.eval()
        self.gen_forward_cnt = 0

        assert input_ids.shape[0] == 1, "Only support batch_size == 1 now"

        tokens = input_ids[0].detach().tolist()

        labels = input_ids.clone()

        position_ids = torch.arange(0, input_ids.shape[1], dtype=torch.long, device=input_ids.device).reshape(1, -1)

        outputs = self.forward(
            input_ids=input_ids,
            attention_mask=torch.ones_like(input_ids, device=input_ids.device),  
            labels=labels,
            position_ids=position_ids
        )

        inputs_embeds = outputs['inputs_embeds']

        next_token = torch.argmax(outputs['logits'][0, -1]).item()
        tokens.append(next_token)

        new_token_embed = self.embedding(torch.tensor(next_token, device=input_ids.device)).view(1, 1, -1)
        new_inputs_embeds = torch.cat((inputs_embeds, new_token_embed), dim=1)

        for _ in range(max_new_tokens - 1):
            with torch.no_grad():
                next_outputs = self.model(
                    inputs_embeds=new_inputs_embeds,
                    return_dict=True
                )

                self.gen_forward_cnt += 1

                next_token = torch.argmax(next_outputs.logits[0, -1]).item()

                if next_token == self.eos_token_id:
                    break

                tokens.append(next_token)

                new_token_embed = self.embedding(torch.tensor(next_token, device=input_ids.device)).view(1, 1, -1)
                new_inputs_embeds = torch.cat((new_inputs_embeds, new_token_embed), dim=1)

        if synced_gpus:
            MAX_N_LATENT = 8
            while self.gen_forward_cnt < max_new_tokens + MAX_N_LATENT:  
                self.gen_forward_cnt += 1
                _ = self.model(inputs_embeds=new_inputs_embeds)

        if output_embedding:
            return torch.tensor(tokens).view(1, -1), new_inputs_embeds
        else:
            return torch.tensor(tokens).view(1, -1)

from transformers import Trainer

class LaserTrainer(Trainer):
    """
    Fixed Trainer ensuring Main Loss (Final Step) + PL Loss (Intermediate Steps).
    Aligns with the logic of original Laser.py.
    """
    
    def __init__(
        self,
        *args,
        align_weight: float = 1.0,
        policy_weight: float = 1.0,
        use_alignment_loss: bool = True,
        use_policy_loss: bool = True,
        noise_factor: float = 0.01,
        warmup_epoch: int = 2,
        **kwargs
    ):
        super().__init__(*args, **kwargs)
        self.align_weight = align_weight
        self.policy_weight = policy_weight
        self.use_alignment_loss = use_alignment_loss
        self.use_policy_loss = use_policy_loss
        self.noise_factor = noise_factor
        self.warmup_epoch = warmup_epoch
        
        # Import safetensors here for better dependency management
        import safetensors.torch
        self.safetensors = safetensors.torch
    
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        current_epoch = self.state.epoch if self.state.epoch is not None else 0
        
        # Handle DDP wrapped model: access forward_with_reasoning from model.module
        actual_model = model.module if hasattr(model, 'module') else model
        
        stage = 'train' if actual_model.training else 'eval'
        outputs = actual_model.forward_with_reasoning(
            input_ids=inputs['input_ids'],
            attention_mask=inputs['attention_mask'],
            labels=inputs.get('labels'), 
            cot_hidden_states=inputs.get('cot_hidden_states'), 
            cot_valid_mask=inputs.get('cot_valid_mask'), 
            return_dict=True,
            epoch=int(current_epoch),
            stage=stage,
            noise_factor=self.noise_factor
        )
        
        # Get the main loss from the forward pass
        main_loss = outputs['loss']
        total_loss = main_loss.clone()
        
        # Prepare logs dictionary with correct prefix
        prefix = 'train/' if actual_model.training else 'eval/'
        logs = {
            f'{prefix}main_loss': main_loss.detach().item(),
            f'{prefix}total_loss': total_loss.detach().item(),
        }
        
        # Get current learning rate (only for training)
        if actual_model.training and hasattr(self.optimizer, 'param_groups'):
            current_lr = self.optimizer.param_groups[0]['lr']
            logs[f'{prefix}learning_rate'] = current_lr
        
        # Get and log alignment loss if it exists and enabled
        if 'alignment_loss' in outputs and outputs['alignment_loss'] is not None and self.use_alignment_loss:
            alignment_loss = outputs['alignment_loss']
            logs[f'{prefix}align_loss_unweighted'] = alignment_loss.detach().item()
            # Add weighted alignment loss to total loss for backpropagation
            weighted_alignment_loss = alignment_loss * self.align_weight
            total_loss += weighted_alignment_loss
            logs[f'{prefix}align_loss'] = weighted_alignment_loss.detach().item()
            logs[f'{prefix}total_loss'] = total_loss.detach().item()

        if 'policy_loss' in outputs and outputs['policy_loss'] is not None and self.use_policy_loss:
            policy_loss = outputs['policy_loss']
            logs[f'{prefix}policy_loss_unweighted'] = policy_loss.detach().item()
            weighted_policy_loss = policy_loss * self.policy_weight
            total_loss += weighted_policy_loss
            logs[f'{prefix}policy_loss'] = weighted_policy_loss.detach().item()
            logs[f'{prefix}total_loss'] = total_loss.detach().item()
        
        if 'policy_n_pred' in outputs and outputs['policy_n_pred'] is not None:
            # Log average predicted steps
            avg_n_pred = outputs['policy_n_pred'].float().mean().item()
            logs[f'{prefix}avg_n_pred'] = avg_n_pred
        
        # Log all metrics to wandb
        # For training: controlled by logging_steps
        # For evaluation: aggregate metrics to be reported in evaluate()
        if actual_model.training:
            if self.args.logging_steps > 0 and self.state.global_step % self.args.logging_steps == 0:
                self.log(logs)
        else:
            if not hasattr(self, "_eval_metrics"):
                import collections
                self._eval_metrics = collections.defaultdict(list)
            for k, v in logs.items():
                self._eval_metrics[k].append(v)
        
        # Ensure early stopping tracks main_loss during evaluation
        # While maintaining total_loss for training optimization
        loss_to_return = total_loss if actual_model.training else main_loss
            
        return (loss_to_return, outputs) if return_outputs else loss_to_return

    def evaluate(self, eval_dataset=None, ignore_keys=None, metric_key_prefix="eval"):
        # Ensure model is in eval mode
        self.model.eval()
        
        if hasattr(self, "_eval_metrics"):
            self._eval_metrics.clear()
        
        # Call standard evaluate
        metrics = super().evaluate(eval_dataset, ignore_keys, metric_key_prefix)
        
        # Add aggregated custom metrics
        if hasattr(self, "_eval_metrics"):
            for k, v in self._eval_metrics.items():
                if v:
                    # Calculate local sum and count
                    # In DDP, this will log the metrics from rank 0 only, which is a good approximation
                    metrics[k] = sum(v) / len(v)
            
            # Clear metrics to free memory
            self._eval_metrics.clear()
            
            # Log the merged metrics
            self.log(metrics) 
        return metrics

    def _save(self, output_dir, state_dict=None):
        """
        Custom save method to handle shared tensors correctly using safetensors.save_model.
        """
        # Try to import from transformers.utils first (newer versions)
        try:
            from transformers.utils import WEIGHTS_NAME, SAFE_WEIGHTS_NAME
        except ImportError:
            # Fall back to trainer_utils for older versions
            from transformers.trainer_utils import WEIGHTS_NAME, SAFE_WEIGHTS_NAME
        import os
        import safetensors.torch
        
        # Create output directory if it doesn't exist
        os.makedirs(output_dir, exist_ok=True)
        
        # Handle LaserCausalLMWrapper case
        if hasattr(self.model, 'model'):
            # For LaserCausalLMWrapper, save the underlying model
            save_model = self.model.model
            
            # Use save_pretrained with safe_serialization=True to ensure proper metadata
            try:
                print(f"Saving model to {output_dir} using save_pretrained with safe_serialization=True")
                save_model.save_pretrained(output_dir, safe_serialization=True)
                print(f"Successfully saved model to {output_dir}/model.safetensors")
                
                # Also save the config and other necessary files
                save_model.config.save_pretrained(output_dir)
                try:
                    import json
                    wrapper_config = {
                        "temperature": getattr(self.model, "temperature", 0.07),
                        "start_latent_id": getattr(self.model, "start_latent_id", None),
                        "latent_token_id": getattr(self.model, "latent_token_id", None),
                        "end_latent_id": getattr(self.model, "end_latent_id", None),
                        "policy_weight": getattr(self.model, "policy_weight", 1.0),
                        "n_latent_tokens": getattr(self.model, "n_latent_tokens", 2),
                    }
                    with open(os.path.join(output_dir, "latent_config.json"), "w") as f:
                        json.dump(wrapper_config, f, indent=4)
                except Exception:
                    pass
                if hasattr(self.model, "save_wrapper_components"):
                    self.model.save_wrapper_components(output_dir)
                
                # Save tokenizer to checkpoint directory
                if hasattr(self, 'tokenizer') and self.tokenizer is not None:
                    try:
                        self.tokenizer.save_pretrained(output_dir)
                        print(f"Successfully saved tokenizer to {output_dir}")
                    except Exception as e:
                        print(f"Warning: Failed to save tokenizer to {output_dir}: {e}")
                
                return
            except Exception as e:
                print(f"Error saving with save_pretrained: {e}")
                raise
        
        # For other model types, fall back to original method
        super()._save(output_dir, state_dict)
