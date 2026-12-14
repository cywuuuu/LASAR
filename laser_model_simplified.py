""""""

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import Trainer, AutoModelForCausalLM
from typing import Optional, Dict, Any
from collections import namedtuple
import os

Outputs = namedtuple("Outputs", ["loss", "inputs_embeds", "logits", "latent_embs"])

class LaserCausalLMWrapperSimplified(nn.Module):
    """"""

    accepts_loss_kwargs = False

    def __init__(
        self,
        base_model,
        tokenizer,
        align_weight=1.0,
        temperature=0.07,
        use_alignment_projector=False,
        start_latent_id=None,
        latent_token_id=None,
        end_latent_id=None,
        policy_weight: float = 1.0,
        max_policy_n: int = 32,
        n_latent_tokens: int = 2,
    ):
        super().__init__()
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
            self.alignment_projector = nn.Linear(
                self.model.config.hidden_size, self.model.config.hidden_size
            )
        else:
            self.alignment_projector = None

        # Latent reasoning tokens
        self.start_latent_id = start_latent_id
        self.latent_token_id = latent_token_id
        self.end_latent_id = end_latent_id
        self.eos_token_id = tokenizer.eos_token_id

        # Compatibility
        self.config = base_model.config
        self.hidden_size = self.model.config.hidden_size
        self.warnings_issued = {}

        # Trainer expected attributes
        self._keys_to_ignore_on_save = getattr(base_model, "_keys_to_ignore_on_save", None)
        self._keys_to_ignore_on_load_missing = getattr(base_model, "_keys_to_ignore_on_load_missing", None)
        self._keys_to_ignore_on_load_unexpected = getattr(base_model, "_keys_to_ignore_on_load_unexpected", None)

        # Get embedding layer
        from transformers import GPT2LMHeadModel

        if isinstance(self.model, GPT2LMHeadModel):
            self._embedding_getter = lambda: self.model.transformer.get_input_embeddings()
        else:
            self._embedding_getter = lambda: self.model.get_input_embeddings()

        # Align device and dtype
        target_dtype = self.model.dtype
        target_device = next(self.model.parameters()).device
        self.device = target_device

        print(f"[Laser Simplified] Device: {target_device}, Dtype: {target_dtype}")
        print(
            f"[Laser Simplified] Latent tokens - start: {start_latent_id}, latent: {latent_token_id}, end: {end_latent_id}"
        )

        # Policy head
        self.policy_head = nn.Sequential(
            nn.Linear(self.hidden_size, self.hidden_size, bias=True),
            nn.Tanh(),
            nn.Linear(self.hidden_size, self.max_policy_n, bias=True),
        ).to(device=target_device, dtype=target_dtype)

    def add_model_tags(self, tags):
        """No-op for compatibility with HuggingFace Trainer."""
        pass

    @property
    def embedding(self):
        return self._embedding_getter()

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        cot_hidden_states: Optional[torch.Tensor] = None,
        cot_valid_mask: Optional[torch.Tensor] = None,
        logits_to_keep: Optional[int] = None,
        **kwargs
    ) -> Dict[str, Any]:
        """"""
        B, seq_len = input_ids.shape
        position_ids = kwargs.get('position_ids', None)

        all_logits = []

        latent_mask = input_ids == self.latent_token_id  # [B, seq_len]
        n_latents = latent_mask.sum(dim=1).max().item()  
        first_latent_pos = latent_mask[0].nonzero()[0].item()  

        inputs_embeds = self.embedding(input_ids)

        outputs = self.model(
            inputs_embeds=inputs_embeds[:, :first_latent_pos, :],
            attention_mask=attention_mask[:, :first_latent_pos],
            position_ids=position_ids[:, :first_latent_pos] if position_ids is not None else None,
            use_cache=True,
            return_dict=True,
            output_hidden_states=True,
        )

        past_key_values = outputs.past_key_values
        current_hidden = outputs.hidden_states[-1][:, -1:, :]  # [B, 1, D]
        all_logits.append(outputs.logits)

        policy_logits = self.policy_head(outputs.hidden_states[-1][:, -1, :])  # [B, max_policy_n]
        policy_n_pred = torch.argmax(policy_logits, dim=-1)

        latent_embs = []

        for step in range(n_latents):
            pos_idx = first_latent_pos + step
            outputs = self.model(
                inputs_embeds=current_hidden,  
                attention_mask=attention_mask[:, :pos_idx + 1],
                position_ids=position_ids[:, pos_idx:pos_idx + 1] if position_ids is not None else None,
                past_key_values=past_key_values,
                use_cache=True,
                return_dict=True,
                output_hidden_states=True,
            )

            past_key_values = outputs.past_key_values
            current_hidden = outputs.hidden_states[-1]  
            all_logits.append(outputs.logits)

            cur_hidden = current_hidden.squeeze(1)  # [B, D]
            latent_embs.append(cur_hidden)

        answer_start = first_latent_pos + n_latents
        answer_embeds = inputs_embeds[:, answer_start:, :]
        answer_len = seq_len - answer_start

        outputs = self.model(
            inputs_embeds=answer_embeds,
            attention_mask=attention_mask[:, :seq_len],  
            position_ids=position_ids[:, answer_start:] if position_ids is not None else None,
            past_key_values=past_key_values,
            use_cache=False,
            return_dict=True,
        )

        # ========== Step 4: logits ==========
        all_logits.append(outputs.logits)

        logits = torch.cat(all_logits, dim=1)

        if logits_to_keep is not None:
            logits = logits[:, -logits_to_keep:, :]
            return Outputs(loss=None, inputs_embeds=inputs_embeds, logits=logits, latent_embs=latent_embs)

        logits = logits[:, answer_start:, :]  # [B, answer_len, V]

        loss_fct = nn.CrossEntropyLoss(ignore_index=-100)

        lm_loss = None
        if labels is not None:
            answer_labels = labels[:, answer_start:]  # [B, answer_len]

            shift_logits = logits[..., :-1, :].contiguous()  # [B, answer_len-1, vocab]
            shift_labels = answer_labels[..., 1:].contiguous()  # [B, answer_len-1]
            lm_loss = loss_fct(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1)
            )

        # Alignment Loss
        alignment_loss = None
        if cot_hidden_states is not None:
            # latent_embs: list of [B, D], length = n_latents
            latent_embs_stack = torch.stack(latent_embs, dim=1)  # [B, n_latents, D]

            n_valid_latents = cot_hidden_states.shape[1]

            latent_embs_stack = latent_embs_stack[:, :n_valid_latents, :]  # [B, n_valid_latents, D]

            num_latents_per_sample = latent_mask.sum(dim=1)  # [B]

            valid_mask = (
                torch.arange(n_valid_latents, device=input_ids.device).unsqueeze(0)
                < num_latents_per_sample.unsqueeze(1)
            )  # [B, n_valid_latents]

            if cot_valid_mask is not None:
                if cot_valid_mask.dim() == 1:
                    # [B] -> [B, n_valid_latents]
                    cot_valid_mask = cot_valid_mask.unsqueeze(1).expand(-1, n_valid_latents)
                valid_mask = valid_mask & cot_valid_mask

            if valid_mask.any():
                valid_embs = latent_embs_stack[valid_mask]
                valid_targets = cot_hidden_states[valid_mask]

                if self.alignment_projector is not None:
                    valid_embs = self.alignment_projector(valid_embs)

                # Bidirectional KL divergence alignment: KL(P||Q) + KL(Q||P)
                # Normalize embeddings to probability distributions
                valid_embs_log = F.log_softmax(valid_embs, dim=-1)
                valid_targets_log = F.log_softmax(valid_targets, dim=-1)
                valid_embs_prob = valid_embs_log.exp()
                valid_targets_prob = valid_targets_log.exp()

                # KL(P||Q) = sum(P * log(P/Q)) = sum(P * (log P - log Q))
                kl_pq = (valid_embs_prob * (valid_embs_log - valid_targets_log)).sum(dim=-1).mean()
                # KL(Q||P) = sum(Q * log(Q/P)) = sum(Q * (log Q - log P))
                kl_qp = (valid_targets_prob * (valid_targets_log - valid_embs_log)).sum(dim=-1).mean()
                # Bidirectional KL: average of both directions
                alignment_loss = (kl_pq + kl_qp) / 2

        # Policy Loss
        policy_loss = None
        if labels is not None and cot_valid_mask is not None:
            has_latent = latent_mask.any(dim=1)
            if cot_valid_mask.dim() == 1:
                valid_for_policy = has_latent & cot_valid_mask
            else:
                valid_for_policy = has_latent & cot_valid_mask.any(dim=1)

            if valid_for_policy.any():
                n_target = torch.clamp(
                    num_latents_per_sample[valid_for_policy], max=self.max_policy_n - 1
                )
                policy_loss = F.cross_entropy(policy_logits[valid_for_policy], n_target)

        # Total loss
        total_loss = lm_loss if lm_loss is not None else torch.tensor(0.0, device=input_ids.device)
        if alignment_loss is not None:
            total_loss = total_loss + self.align_weight * alignment_loss
        if policy_loss is not None:
            total_loss = total_loss + self.policy_weight * policy_loss

        return {
            "loss": total_loss,
            "alignment_loss": alignment_loss,
            "policy_loss": policy_loss,
            "policy_n_pred": policy_n_pred,
            "logits": logits,
            "inputs_embeds": inputs_embeds,
            "latent_embs": latent_embs,
        }

    @torch.no_grad()
    def predict_n_latents(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor, **kwargs
    ) -> torch.Tensor:
        """"""
        position_ids = kwargs.get('position_ids', None)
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
        strategy = kwargs.get('strategy', 'argmax')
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
            "alignment_projector": self.alignment_projector.state_dict()
            if self.alignment_projector is not None
            else None,
        }
        torch.save(payload, os.path.join(save_directory, "laser_wrapper.pt"))

    def load_wrapper_components(self, load_directory: str, strict: bool = False):
        """Load Laser wrapper components from checkpoint."""
        possible_paths = [
            os.path.join(load_directory, "laser_wrapper.pt"),
            os.path.join(load_directory, "final_checkpoint", "laser_wrapper.pt"),
        ]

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
            print(f"[Laser Simplified] Could not find laser_wrapper.pt")
            return False

        print(f"[Laser Simplified] Loading from: {path}")
        try:
            payload = torch.load(path, map_location="cpu")
            loaded_count = 0

            if self.policy_head is not None and payload.get("policy_head") is not None:
                self.policy_head.load_state_dict(payload["policy_head"], strict=strict)
                loaded_count += 1

            if self.alignment_projector is not None and payload.get("alignment_projector") is not None:
                self.alignment_projector.load_state_dict(payload["alignment_projector"], strict=strict)
                loaded_count += 1

            print(f"[Laser Simplified] Loaded {loaded_count} component(s)")
            return True
        except Exception as e:
            print(f"[Laser Simplified] Error loading: {e}")
            return False

    @property
    def is_gradient_checkpointing(self):
        return getattr(self.model, 'is_gradient_checkpointing', False)

    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None):
        self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs=gradient_checkpointing_kwargs)

    def gradient_checkpointing_disable(self):
        self.model.gradient_checkpointing_disable()

    def save_pretrained(self, save_directory, **kwargs):
        self.model.save_pretrained(save_directory, **kwargs)
        self.save_wrapper_components(save_directory)

        import json

        config = {
            "align_weight": self.align_weight,
            "temperature": self.temperature,
            "start_latent_id": self.start_latent_id,
            "latent_token_id": self.latent_token_id,
            "end_latent_id": self.end_latent_id,
            "policy_weight": self.policy_weight,
            "n_latent_tokens": self.n_latent_tokens,
        }
        config_path = os.path.join(save_directory, "latent_config.json")
        with open(config_path, "w") as f:
            json.dump(config, f, indent=4)

        print(f"[Laser Simplified] Saved to {save_directory}")

    @torch.no_grad()
    def prepare_latent_for_generation(self, prompt_ids, prompt_mask, n_latents_list):
        """
        Build augmented input with latent tokens, run iterative latent reasoning loop,
        replace embeddings at latent positions with hidden states.

        Args:
            prompt_ids: [batch, prompt_len]
            prompt_mask: [batch, prompt_len]
            n_latents_list: list[int], number of latent steps per sample

        Returns:
            augmented_ids: [batch, total_len]
            inputs_embeds: [batch, total_len, D] (latent positions replaced)
            augmented_masks: [batch, total_len]
            terminal_hidden: [batch, D]
        """
        device = prompt_ids.device
        batch_size = prompt_ids.shape[0]
        pad_token_id = self.tokenizer.pad_token_id

        # Compute prompt lengths
        valid_lens = [int(prompt_mask[i].sum().item()) for i in range(batch_size)]
        max_prompt_len = max(valid_lens) if valid_lens else prompt_ids.shape[1]

        # Build augmented input: [padded_prompt] + [start_latent] + [latent * N] + [end_latent]
        augmented_ids = []
        augmented_masks = []
        augmented_position_ids = []
        for i in range(batch_size):
            prompt = prompt_ids[i][-valid_lens[i]:]
            pad_len = max_prompt_len - valid_lens[i]
            if pad_len > 0:
                padded_prompt = torch.cat([
                    torch.full((pad_len,), pad_token_id, device=device, dtype=prompt.dtype),
                    prompt
                ])
            else:
                padded_prompt = prompt

            latent_tokens = [self.start_latent_id] + \
                            [self.latent_token_id] * n_latents_list[i] + \
                            [self.end_latent_id]
            augmented = torch.cat([
                padded_prompt,
                torch.tensor(latent_tokens, device=device, dtype=prompt.dtype)
            ])

            mask = torch.cat([
                torch.zeros(pad_len, device=device, dtype=prompt_mask.dtype),
                torch.ones(valid_lens[i] + len(latent_tokens), device=device, dtype=prompt_mask.dtype)
            ])

            # position_ids: padding positions = 0, valid positions = 0,1,2,...
            positions = torch.cat([
                torch.zeros(pad_len, device=device, dtype=torch.long),
                torch.arange(valid_lens[i] + len(latent_tokens), device=device, dtype=torch.long)
            ])

            augmented_ids.append(augmented)
            augmented_masks.append(mask)
            augmented_position_ids.append(positions)

        # Right-pad to same total length
        from torch.nn.utils.rnn import pad_sequence
        augmented_ids = pad_sequence(augmented_ids, batch_first=True, padding_value=pad_token_id)
        augmented_masks = pad_sequence(augmented_masks, batch_first=True, padding_value=0)
        augmented_position_ids = pad_sequence(augmented_position_ids, batch_first=True, padding_value=0)

        # Get embeddings
        inputs_embeds = self.embedding(augmented_ids)

        # Find latent token positions
        latent_mask = augmented_ids == self.latent_token_id
        n_latents_max = latent_mask.sum(dim=1).max().item()
        first_latent_pos = latent_mask[0].nonzero()[0].item()

        # Step 1: Forward prompt part
        prompt_out = self.model(
            inputs_embeds=inputs_embeds[:, :first_latent_pos, :],
            attention_mask=augmented_masks[:, :first_latent_pos],
            position_ids=augmented_position_ids[:, :first_latent_pos],
            use_cache=True,
            return_dict=True,
            output_hidden_states=True,
        )
        current_hidden = prompt_out.hidden_states[-1][:, -1:, :]  # [B, 1, D]
        past_kv = prompt_out.past_key_values

        # Step 2: Iterative latent reasoning loop
        latent_hidden = [current_hidden.squeeze(1)]  # [B, D]
        for step in range(n_latents_max):
            pos_idx = first_latent_pos + step
            step_out = self.model(
                inputs_embeds=current_hidden,
                attention_mask=augmented_masks[:, :pos_idx + 1],
                position_ids=augmented_position_ids[:, pos_idx:pos_idx + 1],
                past_key_values=past_kv,
                use_cache=True,
                return_dict=True,
                output_hidden_states=True,
            )
            past_kv = step_out.past_key_values
            current_hidden = step_out.hidden_states[-1]  # [B, 1, D]
            latent_hidden.append(current_hidden.squeeze(1))  # [B, D]

        # Step 3: Replace embeddings at latent positions with iterative hidden states
        for step in range(n_latents_max):
            inputs_embeds[:, first_latent_pos + step, :] = latent_hidden[step]

        # Step 4: Extract terminal hidden states
        terminal_list = []
        for i in range(batch_size):
            n = min(n_latents_list[i], n_latents_max)
            terminal_list.append(latent_hidden[n][i])
        terminal_hidden = torch.stack(terminal_list, dim=0)  # [B, D]

        return augmented_ids, inputs_embeds, augmented_masks, terminal_hidden

    def generate(self, augmented_ids, inputs_embeds, augmented_masks,
                 generation_config=None, logits_processor=None, **kwargs):
        """
        Thin wrapper around base model's generate().
        Latent reasoning must be handled by the caller via prepare_latent_for_generation().
        """
        self.eval()

        gen_kwargs = {}
        if generation_config is not None:
            gen_kwargs['generation_config'] = generation_config
        if logits_processor is not None:
            gen_kwargs['logits_processor'] = logits_processor

        try:
            output_ids = self.model.generate(
                input_ids=augmented_ids,
                inputs_embeds=inputs_embeds,
                attention_mask=augmented_masks,
                **gen_kwargs,
                **kwargs,
            )
        except Exception:
            output_ids = self.model.generate(
                input_ids=augmented_ids,
                inputs_embeds=inputs_embeds,
                attention_mask=augmented_masks,
                max_new_tokens=generation_config.max_new_tokens if generation_config else 128,
                do_sample=True,
                temperature=generation_config.temperature if generation_config else 1.0,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )

        return output_ids

class LaserTrainer(Trainer):
    """Trainer for Laser model with custom loss logging"""

    def __init__(
        self,
        *args,
        align_weight: float = 1.0,
        policy_weight: float = 1.0,
        use_alignment_loss: bool = True,
        use_policy_loss: bool = True,
        **kwargs
    ):
        super().__init__(*args, **kwargs)
        self.align_weight = align_weight
        self.policy_weight = policy_weight
        self.use_alignment_loss = use_alignment_loss
        self.use_policy_loss = use_policy_loss

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        actual_model = model.module if hasattr(model, "module") else model

        outputs = actual_model(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            labels=inputs.get("labels"),
            cot_hidden_states=inputs.get("cot_hidden_states"),
            cot_valid_mask=inputs.get("cot_valid_mask"),
            position_ids=inputs.get("position_ids"),
        )

        main_loss = outputs["loss"]
        total_loss = main_loss.clone()

        prefix = "train/" if actual_model.training else "eval/"
        logs = {f"{prefix}main_loss": main_loss.detach().item()}

        if actual_model.training and hasattr(self.optimizer, "param_groups"):
            current_lr = self.optimizer.param_groups[0]["lr"]
            logs[f"{prefix}learning_rate"] = current_lr

        if outputs.get("alignment_loss") is not None and self.use_alignment_loss:
            alignment_loss = outputs["alignment_loss"]
            logs[f"{prefix}align_loss_unweighted"] = alignment_loss.detach().item()
            weighted_alignment_loss = alignment_loss * self.align_weight
            total_loss = total_loss + weighted_alignment_loss
            logs[f"{prefix}align_loss"] = weighted_alignment_loss.detach().item()

        if outputs.get("policy_loss") is not None and self.use_policy_loss:
            policy_loss = outputs["policy_loss"]
            logs[f"{prefix}policy_loss_unweighted"] = policy_loss.detach().item()
            weighted_policy_loss = policy_loss * self.policy_weight
            total_loss = total_loss + weighted_policy_loss
            logs[f"{prefix}policy_loss"] = weighted_policy_loss.detach().item()

        if outputs.get("policy_n_pred") is not None:
            avg_n_pred = outputs["policy_n_pred"].float().mean().item()
            logs[f"{prefix}avg_n_pred"] = avg_n_pred

        logs[f"{prefix}total_loss"] = total_loss.detach().item()

        if actual_model.training:
            if self.args.logging_steps > 0 and self.state.global_step % self.args.logging_steps == 0:
                self.log(logs)
        else:
            if not hasattr(self, "_eval_metrics"):
                import collections

                self._eval_metrics = collections.defaultdict(list)
            for k, v in logs.items():
                self._eval_metrics[k].append(v)

        return (total_loss, outputs) if return_outputs else total_loss

    def evaluate(self, eval_dataset=None, ignore_keys=None, metric_key_prefix="eval"):
        self.model.eval()

        if hasattr(self, "_eval_metrics"):
            self._eval_metrics.clear()

        metrics = super().evaluate(eval_dataset, ignore_keys, metric_key_prefix)

        if hasattr(self, "_eval_metrics"):
            for k, v in self._eval_metrics.items():
                if v:
                    metrics[k] = sum(v) / len(v)
            self._eval_metrics.clear()
            self.log(metrics)

        return metrics

    def _save(self, output_dir, state_dict=None):
        import safetensors.torch

        os.makedirs(output_dir, exist_ok=True)

        if hasattr(self.model, "model"):
            save_model = self.model.model
            save_model.save_pretrained(output_dir, safe_serialization=True)
            save_model.config.save_pretrained(output_dir)

            if hasattr(self.model, "save_wrapper_components"):
                self.model.save_wrapper_components(output_dir)

            if hasattr(self, "tokenizer") and self.tokenizer is not None:
                self.tokenizer.save_pretrained(output_dir)
        else:
            super()._save(output_dir, state_dict)
