from transformers.generation import LogitsProcessor
from transformers import AutoTokenizer
from typing import Callable, Dict, Iterable, List, Optional, Tuple, Union
import math
import numpy as np
import torch

from transformers.utils import add_start_docstrings

LOGITS_PROCESSOR_INPUTS_DOCSTRING = r"""
    Args:
        input_ids (`torch.LongTensor` of shape `(batch_size, sequence_length)`):
            Indices of input sequence tokens in the vocabulary. [What are input IDs?](../glossary#input-ids)
        scores (`torch.FloatTensor` of shape `(batch_size, config.vocab_size)`):
            Prediction scores of a language modeling head. These can be logits for each vocabulary when not using beam
            search or log softmax for each vocabulary token when using beam search

    Return:
        `torch.FloatTensor` of shape `(batch_size, config.vocab_size)`: The processed prediction scores.

"""

class ConstrainedLogitsProcessor(LogitsProcessor):

    def __init__(
        self,
        prefix_allowed_tokens_fn: Callable[[int, torch.Tensor], List[int]],
        num_beams: int,
        base_model: str = None,
        tokenizer: AutoTokenizer = None,
        debug: bool = False
    ):
        self._prefix_allowed_tokens_fn = prefix_allowed_tokens_fn
        self._num_beams = num_beams
        self.count=0
        self.base_model = base_model
        self.tokenizer = tokenizer
        self.debug = debug
        if self.base_model.lower().find("gpt2") > -1:
            self.prefix_index = 4
        else:
            self.prefix_index = 3

    
    @add_start_docstrings(LOGITS_PROCESSOR_INPUTS_DOCSTRING)
    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        if input_ids.numel() == 0:
            return scores

        if self.debug and self.tokenizer is not None:
            print(f"\n[LogitProcessor] Step {self.count}:")
            print(f"  input_ids shape: {input_ids.shape}")
            for batch_id in range(input_ids.shape[0]):
                sent_tokens = input_ids[batch_id].tolist()
                print(f"  Batch {batch_id} token IDs: {sent_tokens}")
                decoded_text = self.tokenizer.decode(sent_tokens, skip_special_tokens=False)
                print(f"  Batch {batch_id} decoded: {repr(decoded_text)}")

        scores = torch.nn.functional.log_softmax(scores, dim=-1)
        mask = torch.full_like(scores, -1000000)
            
        for batch_id, beam_sent in enumerate(input_ids.view(-1, self._num_beams, input_ids.shape[-1])):
            for beam_id, sent in enumerate(beam_sent):
                if self.count == 0:
                    hash_key = sent[-self.prefix_index:]
                else:
                    hash_key=sent[-self.count:]
                hash_key = hash_key.tolist()
                prefix_allowed_tokens = self._prefix_allowed_tokens_fn(batch_id, hash_key)

                if self.debug and self.tokenizer is not None:
                    print(f"  Batch {batch_id}, Beam {beam_id}:")
                    print(f"    hash_key (token IDs): {hash_key}")
                    if len(hash_key) > 0:
                        decoded_hash_key = self.tokenizer.decode(hash_key, skip_special_tokens=False)
                        print(f"    hash_key (decoded): {repr(decoded_hash_key)}")
                    print(f"    prefix_allowed_tokens (IDs): {prefix_allowed_tokens}")
                    if len(prefix_allowed_tokens) > 0:
                        decoded_allowed = [self.tokenizer.decode([t], skip_special_tokens=False) for t in prefix_allowed_tokens[:5]]  
                        print(f"    prefix_allowed_tokens (decoded, first 5): {decoded_allowed}")
                        if len(prefix_allowed_tokens) > 5:
                            print(f"    ... and {len(prefix_allowed_tokens) - 5} more tokens")

                if len(prefix_allowed_tokens) == 0:
                    continue

                mask[batch_id * self._num_beams + beam_id, prefix_allowed_tokens] = 0

        self.count += 1

        scores = scores + mask
        return scores