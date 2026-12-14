"""
LaserGRPOTrainer - GRPO Trainer with LASAR (Latent Reasoning + RL) support.

Extends ReReTrainer to:
1. Use LaserCausalLMWrapper for generation with latent reasoning
2. Override _get_per_token_logps for LaserCausalLMWrapper compatibility
3. Add LASAR reward: R = r_accuracy - sigmoid(t)*lambda*N + gamma*R_semantic
   where R_semantic = cos_sim(h_last_latent, h_teacher_final)  (terminal alignment only)

Key design decision:
- RL stage does NOT align intermediate latent steps with CoT hidden states,
  because Policy Head predicts dynamic N, making step counts variable.
- Only the LAST latent hidden state is aligned with the teacher's final state.
"""

import math
import os
from collections import defaultdict
from typing import Any, Optional, Union
from unittest.mock import patch

import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers
from accelerate.utils import gather, gather_object, set_seed
from accelerate.utils.other import is_compiled_module
from datasets import Dataset, IterableDataset
from packaging import version
from torch.utils.data import Sampler
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    GenerationConfig,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)
from transformers.integrations.deepspeed import is_deepspeed_zero3_enabled

from minionerec_trainer import ReReTrainer, RepeatRandomSampler
from LogitProcessor import ConstrainedLogitsProcessor
from transformers import TemperatureLogitsWarper, LogitsProcessorList
from trl.models import unwrap_model_for_generation
from trl.trainer.utils import pad, selective_log_softmax
from trl import GRPOConfig
from laser_model import LaserCausalLMWrapper
from laser_model_simplified import LaserCausalLMWrapperSimplified


class LaserGRPOTrainer(ReReTrainer):
    """
    GRPO Trainer with LASAR support for latent reasoning optimization.

    Key additions over ReReTrainer:
    - LASAR reward: accuracy + terminal semantic alignment + sigmoid step penalty
    - Proper handling of LaserCausalLMWrapper in _get_per_token_logps
    - Policy Head N prediction tracking for reward computation
    - Terminal (final) latent state extraction for semantic alignment reward

    IMPORTANT: RL stage only does terminal alignment (cos_sim of last latent
    hidden state vs teacher's final hidden state). No intermediate alignment
    because Policy Head predicts variable N.
    """

    def __init__(
        self,
        model: Union[str, PreTrainedModel],
        base_model: str,
        reward_funcs,
        args: GRPOConfig = None,

        # LASAR-specific parameters
        lambda_penalty: float = 0.01,
        gamma: float = 0.1,
        sigmoid_k: float = 0.1,
        sigmoid_t0: float = 500,
        cot_embeddings: dict = None,  # {item_id: tensor [num_segments, hidden_size]}

        # REINFORCE parameters
        use_reinforce: bool = False,
        reinforce_coef: float = 0.01,
        entropy_coef: float = 0.05,
        reinforce_n_penalty: float = 0.0,

        # Terminal KL alignment parameters
        use_terminal_kl: bool = False,
        terminal_kl_weight: float = 0.1,

        # ReReTrainer params
        add_gt: bool = False,
        dynamic_sampling: bool = False,
        beam_search: bool = False,
        length_penalty: float = 0.0,
        test_during_training: bool = True,
        test_beam: int = 20,
        info_file: str = None,
        prompt2history: dict = None,
        history2target: dict = None,
        train_dataset: Optional[Union[Dataset, IterableDataset]] = None,
        eval_dataset: Optional[Union[Dataset, IterableDataset]] = None,
        processing_class: Optional[PreTrainedTokenizerBase] = None,
        reward_processing_classes=None,
        callbacks=None,
        optimizers=(None, None),
        peft_config=None,
    ):
        # GRPOConfig doesn't have max_prompt_length, but ReReTrainer expects it.
        # Set a default if missing.
        if args is not None and not hasattr(args, 'max_prompt_length'):
            args.max_prompt_length = None  # None = no truncation

        # Store LASAR parameters
        self.lambda_penalty = lambda_penalty
        self.gamma = gamma
        self.sigmoid_k = sigmoid_k
        self.sigmoid_t0 = sigmoid_t0
        self.cot_embeddings = cot_embeddings

        # REINFORCE state
        self.use_reinforce = use_reinforce
        self.reinforce_coef = reinforce_coef
        self.entropy_coef = entropy_coef
        self._reinforce_loss = None
        self._reinforce_log_probs = None
        self._reinforce_entropy = None
        self._reward_baseline = 0.0  # EMA baseline for REINFORCE

        # Terminal KL alignment state
        self.use_terminal_kl = use_terminal_kl
        self.terminal_kl_weight = terminal_kl_weight
        self._terminal_kl_value = None
        self.reinforce_n_penalty = reinforce_n_penalty

        # Load item2id mapping from info_file for terminal KL target lookup
        self.item2id = {}
        if info_file and os.path.exists(info_file):
            with open(info_file, 'r') as f:
                item_name = [_.split('\t')[0].strip() for _ in f.readlines()]
                self.item2id = {name: i for i, name in enumerate(item_name)}

        # Per-batch state: set during _prepare_inputs, consumed by reward funcs
        self._last_policy_n = None           # list[int] per prompt
        self._last_terminal_hidden = None     # Tensor [batch, hidden_size]
        self._last_latent_embs = None         # list[Tensor] from Phase 2 forward, for alignment loss
        self._last_dedup_targets = None       # list[str] target item names per dedup prompt
        self._last_dedup_n_list = None        # list[int] N per dedup prompt
        self._last_dedup_csv_indices = None   # list[int] per-dedup-prompt csv_index; -1 = no anchor

        super().__init__(
            model=model,
            base_model=base_model,
            reward_funcs=reward_funcs,
            args=args,
            add_gt=add_gt,
            dynamic_sampling=dynamic_sampling,
            beam_search=beam_search,
            length_penalty=length_penalty,
            test_during_training=test_during_training,
            test_beam=test_beam,
            info_file=info_file,
            prompt2history=prompt2history,
            history2target=history2target,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            processing_class=processing_class,
            reward_processing_classes=reward_processing_classes,
            callbacks=callbacks,
            optimizers=optimizers,
            peft_config=peft_config,
        )

    # ------------------------------------------------------------------
    # Override _get_per_token_logps for LaserCausalLMWrapper compatibility
    # ------------------------------------------------------------------
    def _get_per_token_logps(self, model, input_ids, attention_mask, logits_to_keep):
        """
        Handle LaserCausalLMWrapper and LaserCausalLMWrapperSimplified,
        including when wrapped by DeepSpeed/accelerate.

        Both wrappers support logits_to_keep natively:
        - LaserCausalLMWrapper: concatenates per-stage logits, slices last N
        - LaserCausalLMWrapperSimplified: delegates to base model directly
        """
        # Unwrap DeepSpeed/accelerate wrappers for isinstance check
        raw_model = model.module if hasattr(model, 'module') else model

        if isinstance(raw_model, (LaserCausalLMWrapper, LaserCausalLMWrapperSimplified)):
            # Build position_ids from attention_mask for correct RoPE with left padding
            position_ids = attention_mask.long().cumsum(dim=1) - 1
            position_ids = position_ids.clamp(min=0)

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                logits_to_keep=logits_to_keep + 1,
            )
            logits = outputs.logits
            # Save latent_embs for alignment loss in compute_loss
            if hasattr(outputs, 'latent_embs') and outputs.latent_embs is not None:
                self._last_latent_embs = outputs.latent_embs
            logits = logits[:, :-1, :]            # exclude last logit
            input_ids = input_ids[:, -logits_to_keep:]
            logits = logits[:, -logits_to_keep:]
            return selective_log_softmax(logits, input_ids)
        else:
            return super()._get_per_token_logps(model, input_ids, attention_mask, logits_to_keep)

    # ------------------------------------------------------------------
    # Helper: prepare latent + generate for Laser models
    # ------------------------------------------------------------------
    def _run_laser_generation(self, unwrapped_model, prompt_ids, prompt_mask,
                              n_latents_list, generation_config, logits_processor,
                              repeat_terminal=True):
        """
        prepare_latent_for_generation + generate, with terminal hidden state storage.
        Returns prompt_completion_ids.
        """
        with torch.no_grad():
            augmented_ids, inputs_embeds, augmented_masks, terminal_hidden = \
                unwrapped_model.prepare_latent_for_generation(
                    prompt_ids, prompt_mask, n_latents_list
                )

        if repeat_terminal:
            self._last_terminal_hidden = terminal_hidden.repeat_interleave(
                self.num_generations, dim=0
            )
        else:
            self._last_terminal_hidden = terminal_hidden

        return unwrapped_model.generate(
            augmented_ids, inputs_embeds, augmented_masks,
            generation_config=generation_config,
            logits_processor=logits_processor,
        )

    # ------------------------------------------------------------------
    # Override _prepare_inputs
    # ------------------------------------------------------------------
    def _prepare_inputs(self, inputs: dict[str, Union[torch.Tensor, Any]]) -> dict[str, Union[torch.Tensor, Any]]:
        """
        Override to handle LaserCausalLMWrapper generation and extract
        terminal hidden states for semantic alignment reward.
        """
        device = self.accelerator.device
        prompts = [x["prompt"] for x in inputs]

        if self.add_gt or self.test_during_training or self.dynamic_sampling:
            histories = [self.prompt2history[x["prompt"]] for x in inputs]
            targets = [self.history2target[x] for x in histories]
            num_categories = len(set(targets))

        prompts_text = [x["prompt"] for x in inputs]
        from trl import maybe_apply_chat_template
        prompts_text = [maybe_apply_chat_template(example, self.processing_class)["prompt"] for example in inputs]
        prompt_inputs = self.processing_class(
            prompts_text, return_tensors="pt", padding=True, padding_side="left", add_special_tokens=False
        )
        prompt_inputs = super(ReReTrainer, self)._prepare_inputs(prompt_inputs)
        prompt_ids, prompt_mask = prompt_inputs["input_ids"], prompt_inputs["attention_mask"]

        if self.max_prompt_length is not None:
            prompt_ids = prompt_ids[:, -self.max_prompt_length:]
            prompt_mask = prompt_mask[:, -self.max_prompt_length:]

        # Reset per-batch state
        self._last_policy_n = None
        self._last_terminal_hidden = None
        self._last_latent_embs = None
        self._last_dedup_targets = None
        self._last_dedup_n_list = None
        # Per-sample CoT anchor keys (training-row csv_index), one per dedup
        # prompt group; -1 for samples/aux tasks without a CoT anchor.
        sample_csv_index = [x.get("csv_index", -1) for x in inputs]
        self._last_dedup_csv_indices = sample_csv_index[::self.num_generations]

        # Generate completions
        with unwrap_model_for_generation(self.model, self.accelerator) as unwrapped_model:
            topk = [3, 5, 10, 20]
            ndcg = [0, 0, 0, 0]
            hr = [0, 0, 0, 0]

            is_laser = isinstance(unwrapped_model, (LaserCausalLMWrapper, LaserCausalLMWrapperSimplified))

            # --- Laser: fix ConstrainedLogitsProcessor for latent tokens ---
            if is_laser:
                raw_m = unwrapped_model.module if hasattr(unwrapped_model, 'module') else unwrapped_model
                _start_id = getattr(raw_m, 'start_latent_id', None)
                _latent_id = getattr(raw_m, 'latent_token_id', None)
                _end_id = getattr(raw_m, 'end_latent_id', None)
                _ignored = {self.processing_class.pad_token_id, _start_id, _latent_id, _end_id} - {None}

                _orig_prefix_fn = self.prefix_allowed_tokens_fn
                def _laser_prefix_fn(batch_id, input_ids):
                    valid = [tid for tid in input_ids if tid not in _ignored]
                    return _orig_prefix_fn(batch_id, valid)

                ccc = ConstrainedLogitsProcessor(
                    prefix_allowed_tokens_fn=_laser_prefix_fn,
                    num_beams=self.num_generations if self.beam_search else 1,
                    base_model=self.base_model
                )
            else:
                ccc = ConstrainedLogitsProcessor(
                    prefix_allowed_tokens_fn=self.prefix_allowed_tokens_fn,
                    num_beams=self.num_generations if self.beam_search else 1,
                    base_model=self.base_model
                )
            logits_processor = LogitsProcessorList([TemperatureLogitsWarper(temperature=self.temperature), ccc])


            # --- Extract policy N for LASAR reward ---
            if is_laser:
                # Predict N for each prompt (deduplicated) — compute dedup once
                dedup_indices = list(range(0, len(prompt_ids), self.num_generations))
                dedup_prompt_ids = torch.stack([prompt_ids[i] for i in dedup_indices]).to(device)
                dedup_prompt_mask = torch.stack([prompt_mask[i] for i in dedup_indices]).to(device)

                if self.use_reinforce:
                    # REINFORCE: sample n from policy_head with gradients
                    # base model forward under no_grad (no grad to base model)
                    with torch.no_grad():
                        base_outputs = unwrapped_model.model(
                            input_ids=dedup_prompt_ids,
                            attention_mask=dedup_prompt_mask,
                            output_hidden_states=True,
                            use_cache=False,
                            return_dict=True,
                        )
                        last_indices = dedup_prompt_mask.to(dtype=torch.long).sum(dim=1) - 1
                        batch_indices = torch.arange(dedup_prompt_ids.shape[0], device=device)
                        last_hidden = base_outputs.hidden_states[-1][batch_indices, last_indices]

                    # policy_head forward WITH grad (gradients only flow to policy_head params)
                    policy_logits = unwrapped_model.policy_head(last_hidden)  # [num_dedup, max_policy_n]

                    # Restrict sampling range to [1, 8]
                    valid_logits = policy_logits[:, 1:9]  # index 1..8 → n=1..8
                    dist = torch.distributions.Categorical(logits=valid_logits)
                    dedup_n = dist.sample() + 1  # [num_dedup], values in [1, 8]
                    log_probs = dist.log_prob(dedup_n - 1)  # [num_dedup]
                    entropy = dist.entropy().mean()  # scalar

                    dedup_n_list = dedup_n.cpu().tolist()
                    self._reinforce_log_probs = log_probs  # keep grad graph
                    self._reinforce_entropy = entropy
                else:
                    # Original: argmax prediction without gradients
                    with torch.no_grad():
                        dedup_n = unwrapped_model.predict_n_latents(dedup_prompt_ids, dedup_prompt_mask)
                        dedup_n_list = dedup_n.cpu().tolist()
                        dedup_n_list = [max(1, min(n, 8)) for n in dedup_n_list]
                    self._reinforce_log_probs = None
                    self._reinforce_entropy = None

                # Extend prefix_index to cover latent token span
                max_n = max(dedup_n_list)
                ccc.prefix_index = ccc.prefix_index + max_n + 2  # +2 for start_latent + end_latent

                # Repeat N for each generation in the group
                policy_n_list = []
                for n in dedup_n_list:
                    policy_n_list.extend([n] * self.num_generations)
                self._last_policy_n = policy_n_list

                # Terminal hidden state will be set by _run_laser_generation() below

            # --- Test during training ---
            if self.test_during_training:
                dedup_target = [targets[i] for i in range(0, len(targets), self.num_generations)]
                dedup_prompt_t = torch.stack([prompt_ids[i] for i in range(0, len(prompt_ids), self.num_generations)]).to(device)
                dedup_mask_t = torch.stack([prompt_mask[i] for i in range(0, len(prompt_mask), self.num_generations)]).to(device)

                with torch.no_grad():
                    test_generation_config = GenerationConfig(
                        max_new_tokens=self.max_completion_length,
                        num_beams=self.test_beam,
                        num_return_sequences=self.test_beam,
                        pad_token_id=self.processing_class.pad_token_id,
                        eos_token_id=self.processing_class.eos_token_id,
                        do_sample=False,
                    )
                    test_lp = LogitsProcessorList([ConstrainedLogitsProcessor(
                        prefix_allowed_tokens_fn=self.prefix_allowed_tokens_fn,
                        num_beams=self.test_beam,
                        base_model=self.base_model
                    )])

                    if is_laser:
                        # Use laser-aware prefix fn and adjust prefix_index for latent tokens
                        test_ccc = ConstrainedLogitsProcessor(
                            prefix_allowed_tokens_fn=_laser_prefix_fn,
                            num_beams=self.test_beam,
                            base_model=self.base_model
                        )
                        test_n = unwrapped_model.predict_n_latents(dedup_prompt_t, dedup_mask_t)
                        test_n_list = [max(1, min(n, 8)) for n in test_n.cpu().tolist()]
                        test_ccc.prefix_index = test_ccc.prefix_index + max(test_n_list) + 2
                        test_aug_ids, test_embeds, test_masks, _ = \
                            unwrapped_model.prepare_latent_for_generation(
                                dedup_prompt_t, dedup_mask_t, test_n_list
                            )
                        test_completion_ids = unwrapped_model.generate(
                            test_aug_ids, test_embeds, test_masks,
                            generation_config=test_generation_config,
                            logits_processor=LogitsProcessorList([test_ccc]),
                        )
                    else:
                        test_completion_ids = unwrapped_model.generate(
                            dedup_prompt_t,
                            attention_mask=dedup_mask_t,
                            generation_config=test_generation_config,
                            logits_processor=test_lp,
                        )

                if self.base_model.lower().find("llama") > -1:
                    test_completions = self.processing_class.batch_decode(
                        test_completion_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
                else:
                    test_completions = self.processing_class.batch_decode(
                        test_completion_ids, skip_special_tokens=True)
                test_completions = [_.split("Response:\n")[-1] for _ in test_completions]
                # --- Laser: strip latent token strings from test completions ---
                if is_laser:
                    import re
                    _test_strip = re.compile(
                        r"<start_of_thought>|<thought>|<end_of_thought>"
                    )
                    test_completions = [_test_strip.sub("", t) for t in test_completions]
                test_comp_lis = [test_completions[i:i + self.test_beam]
                                 for i in range(0, len(test_completions), self.test_beam)]
                for i, comp_lis in enumerate(test_comp_lis):
                    target = dedup_target[i]
                    for j in range(len(comp_lis)):
                        if comp_lis[j].strip("\n\"") == target.strip("\n\""):
                            for index, k in enumerate(topk):
                                if j < k:
                                    hr[index] += 1
                                    ndcg[index] += 1 / math.log2(j + 2)
                            break
                hr = [elm / len(dedup_target) for elm in hr]
                ndcg = [elm / len(dedup_target) for elm in ndcg]

            # --- Main generation for training ---
            if self.beam_search:
                if is_laser:
                    prompt_completion_ids = self._run_laser_generation(
                        unwrapped_model, dedup_prompt_ids, dedup_prompt_mask,
                        dedup_n_list, self.generation_config, logits_processor,
                        repeat_terminal=True,
                    )
                else:
                    dedup_prompt_ids = torch.stack([prompt_ids[i] for i in range(0, len(prompt_ids), self.num_generations)]).to(device)
                    dedup_prompt_mask = torch.stack([prompt_mask[i] for i in range(0, len(prompt_mask), self.num_generations)]).to(device)
                    prompt_completion_ids = unwrapped_model.generate(
                        dedup_prompt_ids,
                        attention_mask=dedup_prompt_mask,
                        generation_config=self.generation_config,
                        logits_processor=logits_processor,
                    )
            else:
                if self.dynamic_sampling:
                    lis1, lis2, extended_targets = [], [], []
                    for i in range(0, len(prompt_ids), self.num_generations):
                        lis1.extend([prompt_ids[i]] * int(1.5 * self.num_generations))
                        lis2.extend([prompt_mask[i]] * int(1.5 * self.num_generations))
                        extended_targets.extend([targets[i]] * int(1.5 * self.num_generations))
                    extended_prompt_ids = torch.stack(lis1).to(device)
                    extended_prompt_mask = torch.stack(lis2).to(device)

                    if is_laser:
                        # Build N list for extended prompts (repeat dedup N)
                        extended_n_list = []
                        for n in dedup_n_list:
                            extended_n_list.extend([n] * int(int(1.5 * self.num_generations)))
                        prompt_completion_ids = self._run_laser_generation(
                            unwrapped_model, extended_prompt_ids, extended_prompt_mask,
                            extended_n_list, self.generation_config, logits_processor,
                            repeat_terminal=False,
                        )
                    else:
                        prompt_completion_ids = unwrapped_model.generate(
                            extended_prompt_ids,
                            attention_mask=extended_prompt_mask,
                            generation_config=self.generation_config,
                            logits_processor=logits_processor,
                        )

                    prompt_length = prompt_ids.size(1)
                    extended_completion_ids = prompt_completion_ids[:, prompt_length:]
                    if self.base_model.lower().find("llama") > -1:
                        extended_completions_text = self.processing_class.batch_decode(
                            extended_completion_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
                    else:
                        extended_completions_text = self.processing_class.batch_decode(
                            extended_completion_ids, skip_special_tokens=True)

                    def select_completion(completions, target):
                        from collections import Counter
                        selected = []
                        completion_times = Counter(completions)
                        completion_times = dict(sorted(completion_times.items(), key=lambda x: x[1], reverse=True))
                        if target in completions:
                            selected.extend([target] * min(completion_times[target], self.num_generations))
                        if len(selected) == self.num_generations:
                            return selected
                        for item in completion_times:
                            if item != target and completion_times[item] > 0:
                                selected.append(item)
                                completion_times[item] -= 1
                                if len(selected) == self.num_generations:
                                    return selected
                        while len(selected) < self.num_generations:
                            for item in completion_times:
                                if item != target and completion_times[item] > 0:
                                    selected.append(item)
                                    completion_times[item] -= 1
                                    if len(selected) == self.num_generations:
                                        return selected

                    selected_completion = []
                    for i in range(0, len(extended_completions_text), int(self.num_generations * 1.5)):
                        selected_completion.extend(
                            select_completion(extended_completions_text[i:i + int(self.num_generations * 1.5)],
                                              extended_targets[i]))
                    selected_completion_ids = self.processing_class(
                        selected_completion, return_tensors="pt", padding=True, padding_side="right",
                        add_special_tokens=True)["input_ids"].to(device)
                    prompt_completion_ids = torch.cat([prompt_ids, selected_completion_ids], dim=1)

                    # Fix terminal hidden: was 96 entries (extended), need 64 (selected)
                    # Within each extended group, all terminal hiddens are identical (same prompt + N),
                    # so just pick every 1.5×num_generations entry as dedup, then repeat
                    if is_laser and self._last_terminal_hidden is not None:
                        stride = int(1.5 * self.num_generations)
                        dedup_terminal = self._last_terminal_hidden[::stride][:len(dedup_n_list)]
                        self._last_terminal_hidden = dedup_terminal.repeat_interleave(
                            self.num_generations, dim=0
                        )
                else:
                    if is_laser:
                        prompt_completion_ids = self._run_laser_generation(
                            unwrapped_model, prompt_ids, prompt_mask,
                            self._last_policy_n, self.generation_config, logits_processor,
                            repeat_terminal=False,
                        )
                    else:
                        prompt_completion_ids = unwrapped_model.generate(
                            prompt_ids,
                            attention_mask=prompt_mask,
                            generation_config=self.generation_config,
                            logits_processor=logits_processor,
                        )

            # Add ground truth
            if self.add_gt:
                repeat = len(prompts) // num_categories
                new_prompt_completions = []
                for i in range(len(prompts)):
                    if (i + 1) % repeat == 0:
                        target_ids = self.processing_class(
                            targets[i], return_tensors="pt", padding=True, padding_side="left",
                            add_special_tokens=True)["input_ids"].squeeze()
                        target_ids = target_ids.to(device)
                        added_ids = torch.cat([prompt_ids[i], target_ids], dim=0)
                        new_prompt_completions.append(added_ids)
                    else:
                        new_prompt_completions.append(prompt_completion_ids[i])
                prompt_completion_ids = pad(new_prompt_completions,
                                             padding_value=self.processing_class.pad_token_id)

            prompt_length = prompt_ids.size(1)
            prompt_ids = prompt_completion_ids[:, :prompt_length]
            completion_ids = prompt_completion_ids[:, prompt_length:]

            # Rebuild prompt_mask to match prompt_completion_ids batch dim
            # (generate may produce more sequences than original prompt batch)
            prompt_mask = (prompt_ids != self.processing_class.pad_token_id).long()

        # Mask everything after the first EOS token
        is_eos = completion_ids == self.processing_class.eos_token_id
        eos_idx = torch.full((is_eos.size(0),), is_eos.size(1), dtype=torch.long, device=device)
        eos_idx[is_eos.any(dim=1)] = is_eos.int().argmax(dim=1)[is_eos.any(dim=1)]
        sequence_indices = torch.arange(is_eos.size(1), device=device).expand(is_eos.size(0), -1)
        completion_mask = (sequence_indices <= eos_idx.unsqueeze(1)).int()

        attention_mask = torch.cat([prompt_mask, completion_mask], dim=1)

        logits_to_keep = completion_ids.size(1)
        with torch.inference_mode():
            if self.ref_model is not None:
                ref_per_token_logps = self._get_per_token_logps(
                    self.ref_model, prompt_completion_ids, attention_mask, logits_to_keep
                )
            else:
                with self.accelerator.unwrap_model(self.model).disable_adapter():
                    ref_per_token_logps = self._get_per_token_logps(
                        self.model, prompt_completion_ids, attention_mask, logits_to_keep
                    )

        # Decode completions
        if self.base_model.lower().find("llama") > -1:
            completions_text = self.processing_class.batch_decode(
                completion_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        else:
            completions_text = self.processing_class.batch_decode(completion_ids, skip_special_tokens=True)

        # --- Laser: strip latent token strings from decoded completions ---
        if is_laser:
            import re
            _latent_strip_pattern = re.compile(
                r"<start_of_thought>|<thought>|<end_of_thought>"
            )
            completions_text = [_latent_strip_pattern.sub("", t) for t in completions_text]

        from trl import is_conversational
        if is_conversational(inputs[0]):
            completions = []
            for prompt, completion in zip(prompts, completions_text):
                bootstrap = prompt.pop()["content"] if prompt[-1]["role"] == "assistant" else ""
                completions.append([{"role": "assistant", "content": bootstrap + completion}])
        else:
            completions = completions_text

        div_lis = [len(set(completions_text[i:i + self.num_generations])) / self.num_generations
                    for i in range(0, len(completions_text), self.num_generations)]
        cate_diversity = sum(div_lis) / len(div_lis)
        completion_ids_cpu = completion_ids.cpu().numpy()
        total_ids = set()
        num_tokens = 0
        for ids in completion_ids_cpu:
            ids = ids[ids != self.processing_class.pad_token_id]
            total_ids.update(set(ids))
            num_tokens += len(ids)
        num_unique_tokens = len(total_ids)
        token_diversity = num_unique_tokens / num_tokens if num_tokens > 0 else 0.0

        # Compute rewards
        rewards_per_func = torch.zeros(len(prompts), len(self.reward_funcs), device=device)
        for i, (reward_func, reward_processing_class) in enumerate(
            zip(self.reward_funcs, self.reward_processing_classes)
        ):
            if isinstance(reward_func, nn.Module):
                if is_conversational(inputs[0]):
                    from trl import apply_chat_template
                    messages = [{"messages": p + c} for p, c in zip(prompts, completions)]
                    texts = [apply_chat_template(x, reward_processing_class)["text"] for x in messages]
                else:
                    texts = [p + c for p, c in zip(prompts, completions)]
                reward_inputs = reward_processing_class(
                    texts, return_tensors="pt", padding=True, padding_side="right", add_special_tokens=False
                )
                reward_inputs = super(ReReTrainer, self)._prepare_inputs(reward_inputs)
                with torch.inference_mode():
                    rewards_per_func[:, i] = reward_func(**reward_inputs).logits[:, 0]
            else:
                keys = [key for key in inputs[0] if key not in ["prompt", "completion"]]
                reward_kwargs = {key: [example[key] for example in inputs] for key in keys}
                output_reward_func = reward_func(prompts=prompts, completions=completions, **reward_kwargs)
                rewards_per_func[:, i] = torch.tensor(output_reward_func, dtype=torch.float32, device=device)

        # Gather rewards
        rewards_per_func = gather(rewards_per_func)
        rewards = (rewards_per_func * self.reward_weights.to(device).unsqueeze(0)).sum(dim=1)

        # Save dedup targets and N list for alignment loss in compute_loss
        if is_laser and self._last_policy_n is not None:
            dedup_prompts_text = [prompts[i] for i in range(0, len(prompts), self.num_generations)]
            dedup_histories = [self.prompt2history[p] for p in dedup_prompts_text]
            self._last_dedup_targets = [self.history2target[h] for h in dedup_histories]
            self._last_dedup_n_list = [self._last_policy_n[i] for i in range(0, len(self._last_policy_n), self.num_generations)]

        # Compute grouped-wise rewards and advantages
        mean_grouped_rewards = rewards.view(-1, self.num_generations).mean(dim=1)
        std_grouped_rewards = rewards.view(-1, self.num_generations).std(dim=1)
        mean_grouped_rewards = mean_grouped_rewards.repeat_interleave(self.num_generations, dim=0)
        std_grouped_rewards = std_grouped_rewards.repeat_interleave(self.num_generations, dim=0)
        advantages = (rewards - mean_grouped_rewards) / (std_grouped_rewards + 1e-4)

        process_slice = slice(
            self.accelerator.process_index * len(prompts),
            (self.accelerator.process_index + 1) * len(prompts),
        )
        advantages = advantages[process_slice]
        sliced_rewards = rewards[process_slice]

        # REINFORCE loss for policy head
        self._reinforce_loss = None
        if is_laser and self.use_reinforce and self._reinforce_log_probs is not None:
            # Use raw group rewards (not advantages, since within-group advantage mean is zero)
            local_rewards = sliced_rewards  # [local_batch]
            group_rewards = local_rewards.view(-1, self.num_generations).mean(dim=1)  # [num_dedup]

            # EMA baseline for variance reduction
            current_mean_reward = group_rewards.mean().item()
            self._reward_baseline = 0.99 * self._reward_baseline + 0.01 * current_mean_reward

            # REINFORCE signal with optional N efficiency penalty
            reinforce_signal = group_rewards - self._reward_baseline
            if self.reinforce_n_penalty > 0:
                dedup_n_tensor = torch.tensor(
                    [self._last_policy_n[i] for i in range(0, len(self._last_policy_n), self.num_generations)],
                    device=device, dtype=torch.float32
                )
                reinforce_signal = reinforce_signal - self.reinforce_n_penalty * dedup_n_tensor

            # REINFORCE loss + entropy bonus (prevent collapse to fixed n)
            reinforce_loss = -(reinforce_signal.detach() * self._reinforce_log_probs).mean()
            entropy_loss = -self._reinforce_entropy  # negative because we maximize entropy
            self._reinforce_loss = reinforce_loss * self.reinforce_coef + entropy_loss * self.entropy_coef

            # Log REINFORCE metrics
            self._metrics["reinforce_loss"].append(reinforce_loss.detach().item())
            self._metrics["reinforce_entropy"].append(self._reinforce_entropy.detach().item())
            self._metrics["reward_baseline"].append(self._reward_baseline)
            self._metrics["reinforce_signal_mean"].append(reinforce_signal.mean().detach().item())
            if self.reinforce_n_penalty > 0:
                self._metrics["reinforce_n_penalty_total"].append(
                    (self.reinforce_n_penalty * dedup_n_tensor).mean().item()
                )

        # Log metrics
        reward_per_func = rewards_per_func.mean(0)
        for i, reward_func in enumerate(self.reward_funcs):
            if isinstance(reward_func, nn.Module):
                reward_func_name = reward_func.config._name_or_path.split("/")[-1]
            else:
                reward_func_name = reward_func.__name__
            self._metrics[f"rewards/{reward_func_name}"].append(reward_per_func[i].item())

        self._metrics["reward"].append(rewards.mean().item())
        self._metrics["reward_std"].append(std_grouped_rewards.mean().item())
        self._metrics["categorical_diversity"].append(cate_diversity)
        self._metrics["token_diversity"].append(token_diversity)

        if self.test_during_training:
            for i in range(len(topk)):
                self._metrics[f"NDCG@{topk[i]}"].append(ndcg[i])
                self._metrics[f"HR@{topk[i]}"].append(hr[i])

        # Log mean policy N if available
        if self._last_policy_n is not None:
            self._metrics["mean_policy_n"].append(float(torch.tensor(self._last_policy_n).float().mean().item()))

        if (
            self.log_completions
            and self.state.global_step % self.args.logging_steps == 0
            and "wandb" in self.args.report_to
        ):
            import pandas as pd
            from transformers import is_wandb_available
            if is_wandb_available():
                import wandb

            table = {
                "step": [str(self.state.global_step)] * len(rewards),
                "prompt": gather_object(prompts_text),
                "completion": gather_object(completions_text),
                "reward": rewards.tolist(),
            }
            df = pd.DataFrame(table)
            if wandb.run is not None and self.accelerator.is_main_process:
                wandb.log({"completions": wandb.Table(dataframe=df)})

        return {
            "prompt_ids": prompt_ids,
            "prompt_mask": prompt_mask,
            "completion_ids": completion_ids,
            "completion_mask": completion_mask,
            "ref_per_token_logps": ref_per_token_logps,
            "advantages": advantages,
            "sliced_rewards": sliced_rewards,
        }

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        grpo_loss = super().compute_loss(model, inputs, return_outputs, num_items_in_batch)
        # Note: super().compute_loss() calls _get_per_token_logps → model.forward()
        # which sets self._last_latent_embs if the model has latent reasoning.

        total_loss = grpo_loss

        # Log GRPO loss component
        self._metrics["loss/grpo"].append(grpo_loss.detach().item())

        # REINFORCE loss for policy head
        if self._reinforce_loss is not None:
            self._metrics["loss/reinforce"].append(self._reinforce_loss.detach().item())
            total_loss = total_loss + self._reinforce_loss
        else:
            self._metrics["loss/reinforce"].append(0.0)

        # Alignment loss: bidirectional KL between model's terminal latent hidden
        # state (from Phase 2 forward's latent_embs) and teacher's CoT hidden state.
        # Uses latent_embs which are a byproduct of compute_loss's forward pass —
        # no extra forward needed.
        weighted_alignment = torch.tensor(0.0, device=grpo_loss.device, dtype=torch.float32)
        if (self.use_terminal_kl
            and self._last_latent_embs is not None
            and self._last_dedup_csv_indices is not None
            and self.cot_embeddings is not None):

            alignment_loss = torch.tensor(0.0, device=grpo_loss.device, dtype=torch.float32)
            matched = 0

            for i, csv_idx in enumerate(self._last_dedup_csv_indices):
                # Per-sample anchor: each prompt retrieves its own CoT terminal
                # hidden state via its training-row csv_index.
                if csv_idx >= 0 and csv_idx in self.cot_embeddings:
                    n_i = self._last_dedup_n_list[i]
                    idx_in_batch = i * self.num_generations
                    h_model = self._last_latent_embs[n_i - 1][idx_in_batch].unsqueeze(0).float()
                    h_teacher = self.cot_embeddings[csv_idx].unsqueeze(0).to(h_model.device).float()

                    h_model_log = F.log_softmax(h_model, dim=-1)
                    h_teacher_log = F.log_softmax(h_teacher, dim=-1)
                    h_model_prob = h_model_log.exp()
                    h_teacher_prob = h_teacher_log.exp()
                    kl_pq = (h_model_prob * (h_model_log - h_teacher_log)).sum(dim=-1)
                    kl_qp = (h_teacher_prob * (h_teacher_log - h_model_log)).sum(dim=-1)
                    per_sample_kl = (kl_pq + kl_qp) / 2

                    alignment_loss = alignment_loss + per_sample_kl.squeeze()
                    matched += 1

            if matched > 0:
                alignment_loss = alignment_loss / matched
                weighted_alignment = self.terminal_kl_weight * alignment_loss
                total_loss = total_loss + weighted_alignment

            self._metrics["alignment_matched"].append(matched)
            if matched > 0:
                self._metrics["alignment_loss"].append(alignment_loss.detach().item())
            else:
                self._metrics["alignment_loss"].append(0.0)
        else:
            self._metrics["alignment_matched"].append(0)
            self._metrics["alignment_loss"].append(0.0)

        self._metrics["loss/alignment"].append(weighted_alignment.detach().item())
        self._metrics["loss/total"].append(total_loss.detach().item())
        # Base model vs policy_head loss breakdown
        base_model_loss = grpo_loss.detach().item() + weighted_alignment.detach().item()
        policy_head_loss = self._reinforce_loss.detach().item() if self._reinforce_loss is not None else 0.0
        self._metrics["loss/base_model"].append(base_model_loss)
        self._metrics["loss/policy_head"].append(policy_head_loss)

        return total_loss
