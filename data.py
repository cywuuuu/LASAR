import pandas as pd
import torch
from torch.utils.data import Dataset
import numpy as np
from typing import List, Tuple, Optional
import json
import random
from tqdm import tqdm
import os
import copy
import torch.nn.functional as F
from dataclasses import dataclass
from transformers import PreTrainedTokenizerBase
from transformers.data.data_collator import pad_without_fast_tokenizer_warning

# Tqdm refresh interval in seconds
INTERVAL = 1

class Tokenizer:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.bos_id: int = self.tokenizer.bos_token_id
        self.eos_id: int = self.tokenizer.eos_token_id

    def encode(self, s: str, bos: bool, eos: bool) -> List[int]:
        assert type(s) is str
        t = self.tokenizer.encode(s)
        while t[0] == self.bos_id:
            t = t[1:]
        while t[-1] == self.eos_id:
            t = t[:-1]

        if bos and self.bos_id is not None:
            t = [self.bos_id] + t
        if eos and self.eos_id is not None:
            t = t + [self.eos_id]
        return t

    def decode(self, t: List[int]) -> str:
        return self.tokenizer.decode(t)

def build_latent_tokens(
    start_latent_id: Optional[int],
    latent_token_id: Optional[int],
    end_latent_id: Optional[int],
    n_latent_tokens: int,
) -> List[int]:
    return ([] if start_latent_id is None else [start_latent_id]) + \
        [latent_token_id] * n_latent_tokens + \
        ([] if end_latent_id is None else [end_latent_id])

class SFTData(Dataset):
    def __init__(self, train_file, tokenizer, max_len=2048, sample=-1, test = False, seed=0, category="", K=4, dedup=False, use_latent=False):
        self.data = pd.read_csv(train_file)
        random.seed(seed)
        
        if sample > 0:
            self.data = self.data.sample(sample, random_state=seed)
        self.tokenizer = Tokenizer(tokenizer)
        self.test = test
        self.max_len = max_len
        self.category = category
        self.dedup = dedup
        self.use_latent = use_latent
        self.instructs = [
        f"Given a list of {category} the user recetenly enjoy, please write a new {category} that the user may bought",
        f"Considering the {category} that has recently captured the user's interest, kindly create a compilation of other {category} that the user might have played prior to this.",
        f"Based on the user's current gaming preference, please draft a list of potential {category} they may have experienced beforehand.",
        f"Reflecting on the {category} the user has taken pleasure in recently, we request that you formulate a list of {category} that may have preceded the user's current enjoyment.",
        f"In light of the recent gaming enjoyment expressed by the user, please assemble a list of {category} that could potentially include past titles the user has engaged with.",
        f"Taking into account the {category} that has lately provided enjoyment to the user, please put together an inventory of {category} the user might have explored previously.",
        f"Given the user's newfound enjoyment of a particular {category}, would you kindly generate a roster of other {category} that might resonate with their past gaming experiences?",
        f"In response to the user's recent fondness for a specific {category}, we seek your assistance in listing possible {category} the user may have delighted in earlier.",
        f"With respect to the {category} currently enjoyed by the user, please compile a suggestive list of {category} they may have played in the past.",
        f"Bearing in mind the {category} that the user has recently been enthralled by, please construct a catalog of other {category} that the user potentially partook in beforehand.",
        f"In relation to the user's recent entertainment with a given {category}, it would be appreciated if you could curate a list of {category} that might form part of the user's previous gaming history."
        ]
        self.get_inputs()  
    def __len__(self):
        return len(self.data)

    def generate_example_prompt(self, data_point):
        return f"""### Example {data_point["idx"]}:
{data_point["input"]} 

### Response:\n{data_point["output"]}
"""
    
    def generate_prompt(self, data_point):
        return f"""### User Input: 
{data_point["input"]}

### Response:\n{data_point["output"]}"""

    def get_history(self, row):
        row['history_item_title'] = eval(row['history_item_title'])
        L = len(row['history_item_title']) 
        history = ""
        history_str = "::".join(row["history_item_title"])
        for i in range(L):
            if i == 0:
                history += "\"" + row['history_item_title'][i] + "\""
            else:
                history += ",\t\"" + row['history_item_title'][i] + "\""      
        target_item = str(row['item_title'])
        target_item = "\"" + target_item + "\"\n"
        target_item_id = row["item_id"]
        last_history_item_id = eval(row["history_item_id"])[-1]
        return {"input": f"The user has palyed the following {self.category}s before: {history}",
                "output": target_item,
                "history_str": history_str,
                "dedup": target_item_id == last_history_item_id}
    
    def pre(self, idx):
        instruction =  f"""Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request. 

### Instruction:
{self.instructs[random.randint(0, len(self.instructs)-1)]}\n 
""" 
        tokens = self.tokenizer.encode(instruction, bos=True, eos=False)
        
        history = self.get_history(self.data.iloc[idx])
        target_item = history['output']
        history['output'] = ''
        negative_prompt_ids = copy.deepcopy(tokens)
        
                
           
        prompt = self.generate_prompt(history)

        tokens = tokens + self.tokenizer.encode(prompt, bos=False, eos=False)
        history["input"] = ""
        # Debug: After adding prompt
        if self.debug:
            print(f"Debug [{idx}]: After adding prompt tokens: {tokens}")
            print(f"Debug [{idx}]: After adding prompt text: {self.tokenizer.decode(tokens)}")
        
        attention_mask = [1] * len(tokens)
        
        # Generate position_ids (required for proper KV cache handling in coconut-style processing)
        position_ids = list(range(len(tokens)))
        
        if self.test:
            result = {
                "input_ids": tokens,
                "attention_mask": attention_mask,
            }
            # Only add position_ids when using latent tokens
            if self.use_latent:
                result["position_ids"] = position_ids
            # Always add cot_index if we have csv_index column, even in test mode
            if self.has_csv_index and self.use_latent:
                csv_index = self.data.iloc[idx]['csv_index']
                result["cot_index"] = csv_index
            return result    
        
        golden_tokens = self.tokenizer.encode(target_item, bos=False, eos=True)
        # Debug: Golden tokens
        if self.debug:
            print(f"Debug [{idx}]: Golden tokens (target_item): {golden_tokens}")
            print(f"Debug [{idx}]: Golden tokens text: {self.tokenizer.decode(golden_tokens)}")
            print(f"Debug [{idx}]: Target item: {target_item}")
        
        input_prompt_len = len(tokens)
        tokens = tokens + golden_tokens
        attention_mask = [1] * len(tokens)
        
        # Update position_ids for the full sequence
        position_ids = list(range(len(tokens)))
        
        # Debug: Final tokens
        if self.debug:
            print(f"Debug [{idx}]: Final tokens (with golden answer): {tokens}")
            print(f"Debug [{idx}]: Final tokens text: {self.tokenizer.decode(tokens)}")
            print(f"Debug [{idx}]: Input prompt length: {input_prompt_len}")
        labels = [-100] * input_prompt_len + tokens[input_prompt_len:]
        
        if len(tokens) >= self.max_len:
            print(len(tokens))
        
        result = {
            "input_ids": tokens[-self.max_len:],
            "attention_mask": attention_mask[-self.max_len:],
            "labels": labels[-self.max_len:],
        }
        
        # Only add position_ids when using latent tokens
        if self.use_latent:
            result["position_ids"] = position_ids[-self.max_len:]
        
        return result
    

    
    
    def get_inputs(self):
        inputs = []
        for i in tqdm(range(len(self.data)), mininterval=INTERVAL):
            inputs.append(self.pre(i))
            
        self.inputs = inputs
    
    
    def get_all(self):
        temp = []
        for i in range(len(self.data)):
            temp.append(self.get_history(self.data.iloc[i]))
        return temp
    
    def get_inputs_list(self):
        return self.inputs

    def __getitem__(self, idx):
        return self.inputs[idx]

class D3Dataset(Dataset):
    def __init__(self, train_file, max_len=2048, sample=-1, seed=0, category="", dedup=False, use_latent=False):
        self.data = pd.read_csv(train_file)
        random.seed(seed)
        
        if sample > 0:
            self.data = self.data.sample(sample, random_state=seed)
        self.category = category
        self.dedup = dedup
        self.use_latent = use_latent
        self.prompt2history = {}
        self.history2target = {}
        self.instructs = [
        f"Given a list of {category} the user recetenly enjoy, please write a new {category} that the user may bought",
        f"Considering the {category} that has recently captured the user's interest, kindly create a compilation of other {category} that the user might have played prior to this.",
        f"Based on the user's current gaming preference, please draft a list of potential {category} they may have experienced beforehand.",
        f"Reflecting on the {category} the user has taken pleasure in recently, we request that you formulate a list of {category} that may have preceded the user's current enjoyment.",
        f"In light of the recent gaming enjoyment expressed by the user, please assemble a list of {category} that could potentially include past titles the user has engaged with.",
        f"Taking into account the {category} that has lately provided enjoyment to the user, please put together an inventory of {category} the user might have explored previously.",
        f"Given the user's newfound enjoyment of a particular {category}, would you kindly generate a roster of other {category} that might resonate with their past gaming experiences?",
        f"In response to the user's recent fondness for a specific {category}, we seek your assistance in listing possible {category} the user may have delighted in earlier.",
        f"With respect to the {category} currently enjoyed by the user, please compile a suggestive list of {category} they may have played in the past.",
        f"Bearing in mind the {category} that the user has recently been enthralled by, please construct a catalog of other {category} that the user potentially partook in beforehand.",
        f"In relation to the user's recent entertainment with a given {category}, it would be appreciated if you could curate a list of {category} that might form part of the user's previous gaming history."
        ]
        self.get_inputs()  
        

    def __len__(self):
        return len(self.data)
    
    
        
        
    def generate_prompt(self, data_point):
        return f"""### User Input: 
{data_point["input"]}

### Response:\n{data_point["output"]}"""

    def get_history(self, row):
        row['history_item_title'] = eval(row['history_item_title'])
        L = len(row['history_item_title']) 
        history = ""
        history_str = "::".join(row["history_item_title"])
        for i in range(L):
            if i == 0:
                history += "\"" + row['history_item_title'][i] + "\""
            else:
                history += ",\t\"" + row['history_item_title'][i] + "\""      
        target_item = str(row['item_title'])
        target_item = "\"" + target_item + "\"\n"
        target_item_id = row["item_id"]
        last_history_item_id = eval(row["history_item_id"])[-1]
        return {"input": f"The user has palyed the following {self.category}s before: {history}",
                "output": target_item,
                "history_str": history_str,
                "dedup": target_item_id == last_history_item_id}
    
    def pre(self, idx):
        instruction =  f"""Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request. 

### Instruction:
{self.instructs[random.randint(0, len(self.instructs)-1)]}\n 
"""        
        history = self.get_history(self.data.iloc[idx])
        target_item = history['output']
        history['output'] = ''
           
        prompt = self.generate_prompt(history)
        self.prompt2history[instruction + prompt] = history["history_str"]
        self.history2target[history["history_str"]] = target_item
        
        return {
            "prompt": instruction + prompt,
            "completion": target_item,
        }
    
    def get_inputs(self):
        inputs = []
        for i in tqdm(range(len(self.data)), mininterval=INTERVAL):
            inputs.append(self.pre(i))
            
        self.inputs = inputs
    
    
    def get_all(self):
        temp = []
        for i in range(len(self.data)):
            temp.append(self.get_history(self.data.iloc[i]))
        return temp
    
    def get_inputs_list(self):
        return self.inputs

    def __getitem__(self, idx):
        return self.inputs[idx]

class EvalD3Dataset(Dataset):

    def __init__(self, train_file, tokenizer, max_len=2048, sample=-1, test = False, seed=0, category="", K=4, dedup=False, use_latent=False):
        self.data = pd.read_csv(train_file)
        random.seed(seed)
        
        if sample > 0:
            self.data = self.data.sample(sample, random_state=seed)
        self.tokenizer = Tokenizer(tokenizer)
        self.test = test
        self.max_len = max_len
        self.category = category
        self.dedup = dedup
        self.use_latent = use_latent
        self.instructs = [
        f"Given a list of {category} the user recetenly enjoy, please write a new {category} that the user may bought",
        f"Considering the {category} that has recently captured the user's interest, kindly create a compilation of other {category} that the user might have played prior to this.",
        f"Based on the user's current gaming preference, please draft a list of potential {category} they may have experienced beforehand.",
        f"Reflecting on the {category} the user has taken pleasure in recently, we request that you formulate a list of {category} that may have preceded the user's current enjoyment.",
        f"In light of the recent gaming enjoyment expressed by the user, please assemble a list of {category} that could potentially include past titles the user has engaged with.",
        f"Taking into account the {category} that has lately provided enjoyment to the user, please put together an inventory of {category} the user might have explored previously.",
        f"Given the user's newfound enjoyment of a particular {category}, would you kindly generate a roster of other {category} that might resonate with their past gaming experiences?",
        f"In response to the user's recent fondness for a specific {category}, we seek your assistance in listing possible {category} the user may have delighted in earlier.",
        f"With respect to the {category} currently enjoyed by the user, please compile a suggestive list of {category} they may have played in the past.",
        f"Bearing in mind the {category} that the user has recently been enthralled by, please construct a catalog of other {category} that the user potentially partook in beforehand.",
        f"In relation to the user's recent entertainment with a given {category}, it would be appreciated if you could curate a list of {category} that might form part of the user's previous gaming history."
        ]
        self.get_inputs()  
    def __len__(self):
        return len(self.data)

    def generate_example_prompt(self, data_point):
        return f"""### Example {data_point["idx"]}:
{data_point["input"]} 

### Response:\n{data_point["output"]}
"""
    
    def generate_prompt(self, data_point):
        return f"""### User Input: 
{data_point["input"]}

### Response:\n{data_point["output"]}"""

    def get_history(self, row):
        row['history_item_title'] = eval(row['history_item_title'])
        L = len(row['history_item_title']) 
        history = ""
        for i in range(L):
            if i == 0:
                history += "\"" + row['history_item_title'][i] + "\""
            else:
                history += ",\t\"" + row['history_item_title'][i] + "\""      
        target_item = str(row['item_title'])
        target_item = "\"" + target_item + "\""
        target_item_id = row["item_id"]
        last_history_item_id = eval(row["history_item_id"])[-1]
        return {"input": f"The user has palyed the following {self.category}s before: {history}",
                "output": target_item + '\n',
                "dedup": target_item_id == last_history_item_id}
    
    def pre(self, idx):
        instruction =  f"""Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request. 

### Instruction:
{self.instructs[random.randint(0, len(self.instructs)-1)]}\n
"""
        tokens = self.tokenizer.encode(instruction, bos=True, eos=False)
        
        history = self.get_history(self.data.iloc[idx])
        target_item = history['output']
        history['output'] = ''
        negative_prompt_ids = copy.deepcopy(tokens)
        
                
           
        prompt = self.generate_prompt(history)

        tokens = tokens + self.tokenizer.encode(prompt, bos=False, eos=False)
        history["input"] = ""
        
        attention_mask = [1] * len(tokens)
        
        # Generate position_ids (required for proper KV cache handling in coconut-style processing)
        position_ids = list(range(len(tokens)))
        
        if self.test:
            result = {
                "input_ids": tokens,
                "attention_mask": attention_mask,
            }
            # Only add position_ids when using latent tokens
            if self.use_latent:
                result["position_ids"] = position_ids
            return result    
        
        golden_tokens = self.tokenizer.encode(target_item, bos=False, eos=True)
        input_prompt_len = len(tokens)
        tokens = tokens + golden_tokens
        attention_mask = [1] * len(tokens)
        
        # Update position_ids for the full sequence
        position_ids = list(range(len(tokens)))
        
        labels = [-100] * input_prompt_len + tokens[input_prompt_len:]
        
        if len(tokens) >= self.max_len:
            print(len(tokens))
        
        result = {
            "input_ids": tokens[-self.max_len:],
            "attention_mask": attention_mask[-self.max_len:],
            "labels": labels[-self.max_len:],
        }
        
        # Only add position_ids when using latent tokens
        if self.use_latent:
            result["position_ids"] = position_ids[-self.max_len:]
        
        return result
    

    
    
    def get_inputs(self):
        inputs = []
        for i in tqdm(range(len(self.data)), mininterval=INTERVAL):
            inputs.append(self.pre(i))
            
        self.inputs = inputs
    
    
    def get_all(self):
        temp = []
        for i in range(len(self.data)):
            temp.append(self.get_history(self.data.iloc[i]))
        return temp
    
    def get_inputs_list(self):
        return self.inputs

    def __getitem__(self, idx):
        return self.inputs[idx]
    

class SidDataset(Dataset):
    def __init__(self, train_file, max_len=2048, sample=-1, seed=0, category="", dedup=False, use_latent=False):
        self.data = pd.read_csv(train_file)
        random.seed(seed)
        
        if sample > 0:
            self.data = self.data.sample(sample, random_state=seed)
        self.category = category
        self.dedup = dedup
        self.use_latent = use_latent
        self.prompt2history = {}
        self.history2target = {}
        self.get_inputs()        

    def __len__(self):
        return len(self.data)
    
    def generate_prompt(self, data_point):
        return f"""### User Input: 
{data_point["input"]}

### Response:\n{data_point["output"]}"""

    def get_history(self, row):
        row['history_item_sid'] = eval(row['history_item_sid'])
        L = len(row['history_item_sid']) 
        history = ""
        history_str = "::".join(row["history_item_sid"])
        for i in range(L):
            if i == 0:
                history += row['history_item_sid'][i]
            else:
                history += ", " + row['history_item_sid'][i]      
        target_item = str(row['item_sid'])
        target_item_sid = row["item_sid"]
        last_history_item_sid = row['history_item_sid'][-1] if row['history_item_sid'] else None
        return {"input": f"The user has interacted with items {history} in chronological order. Can you predict the next possible item that the user may expect?",
                # Analyze user preferences and then predict the semantic ID of the next item.
                "output": target_item + "\n",
                "history_str": history_str,
                "dedup": target_item_sid == last_history_item_sid}
    
    def pre(self, idx):
        history = self.get_history(self.data.iloc[idx])
        target_item = history['output']
        history['output'] = ''

        prompt = self.generate_prompt(history)
        self.prompt2history[prompt] = history["history_str"]
        self.history2target[history["history_str"]] = target_item

        return {
            "prompt": prompt,
            "completion": target_item,
            "csv_index": int(self.data.iloc[idx]["csv_index"]) if "csv_index" in self.data.columns else -1,
        }
    
    def get_inputs(self):
        inputs = []
        for i in tqdm(range(len(self.data)), mininterval=INTERVAL):
            inputs.append(self.pre(i))
            
        self.inputs = inputs
    
    def get_all(self):
        temp = []
        for i in range(len(self.data)):
            temp.append(self.get_history(self.data.iloc[i]))
        return temp
    
    def get_inputs_list(self):
        return self.inputs

    def __getitem__(self, idx):
        return self.inputs[idx]

class SidSFTDataset(Dataset):
    def __init__(self, train_file, tokenizer, max_len=2048, sample=-1, test=False, seed=0, category="", K=4, dedup=False,
                 use_latent=False, start_latent_id=None, latent_token_id=None, end_latent_id=None, n_latent_tokens=2, debug=False,
                 cot_index_to_segments=None, cot_index_to_hidden_states=None):
        self.data = pd.read_csv(train_file)
        random.seed(seed)
        
        if sample > 0:
            self.data = self.data.sample(sample, random_state=seed)
        self.tokenizer = Tokenizer(tokenizer)
        self.test = test
        self.max_len = max_len
        self.category = category
        self.dedup = dedup
        
        # Latent reasoning parameters
        self.use_latent = use_latent
        self.start_latent_id = start_latent_id
        self.latent_token_id = latent_token_id
        self.end_latent_id = end_latent_id
        self.n_latent_tokens = n_latent_tokens

        # Debug flag
        self.debug = debug

        self.csv_index_to_segments = cot_index_to_segments
        self.csv_index_to_hidden_states = cot_index_to_hidden_states

        # Pre-calculate average segment count for fallback
        self.avg_segment_count = None
        if self.csv_index_to_segments:
            # Calculate average segment count once during initialization
            self.avg_segment_count = sum(self.csv_index_to_segments.values()) / len(self.csv_index_to_segments)
            print(f"[SidSFTDataset] Pre-calculated average segment count: {self.avg_segment_count:.2f}")

        # Check if the dataset has csv_index column
        self.has_csv_index = 'csv_index' in self.data.columns

        self.get_inputs()
    
    def __len__(self):
        return len(self.data)

    def generate_prompt(self, data_point):
        return f"""### User Input: 
{data_point["input"]}

### Response:\n{data_point["output"]}"""

    def get_history(self, row):
        row['history_item_sid'] = eval(row['history_item_sid'])
        L = len(row['history_item_sid']) 
        history = ""
        history_str = ", ".join(row["history_item_sid"])
        for i in range(L):
            if i == 0:
                history += row['history_item_sid'][i]
            else:
                history += ", " + row['history_item_sid'][i]      
        target_item = str(row['item_sid'])
        target_item_sid = row["item_sid"]
        last_history_item_sid = row['history_item_sid'][-1] if row['history_item_sid'] else None
        return {"input": f"The user has interacted with items {history} in chronological order. Can you predict the next possible item that the user may expect?",
                "output": target_item + "\n",
                "history_str": history_str,
                "dedup": target_item_sid == last_history_item_sid}
    
    def pre(self, idx):
        instruction = """Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request. 

### Instruction:
Can you predict the next possible item that the user may expect?

"""
        tokens = self.tokenizer.encode(instruction, bos=True, eos=False)
        # Debug: Initial instruction tokens
        if self.debug:  # Add debug flag check
            print(f"Debug [{idx}]: Initial instruction tokens: {tokens}")
            print(f"Debug [{idx}]: Initial instruction text: {self.tokenizer.decode(tokens)}")
        
        history = self.get_history(self.data.iloc[idx])
        target_item = history['output']
        history['output'] = ''
        negative_prompt_ids = copy.deepcopy(tokens)
        
        prompt = self.generate_prompt(history)
        
        tokens = tokens + self.tokenizer.encode(prompt, bos=False, eos=False)
        history["input"] = ""
        
        # Add latent tokens if enabled
        n_additional_tokens = 0
        if self.use_latent:
            # Get dynamic latent token count based on CoT segments if available
            current_n_latent_tokens = self.n_latent_tokens
            
            # Only use CoT segments if segments mapping is available
            if self.csv_index_to_segments is not None and self.has_csv_index:
                # Use the actual csv_index from the dataframe, not the row index
                csv_index = self.data.iloc[idx]['csv_index']
                if csv_index in self.csv_index_to_segments:
                    current_n_latent_tokens = self.csv_index_to_segments[csv_index]
                else:
                    # If csv_index not found in segments mapping, use average n latent tokens rounded to int
                    if self.avg_segment_count is not None:
                        # Use pre-calculated average segment count
                        current_n_latent_tokens = int(round(self.avg_segment_count))
                    else:
                        # Fallback to default if no segments available
                        current_n_latent_tokens = int(round(self.n_latent_tokens))
            
            latent_tokens = build_latent_tokens(
                start_latent_id=self.start_latent_id,
                latent_token_id=self.latent_token_id,
                end_latent_id=self.end_latent_id,
                n_latent_tokens=current_n_latent_tokens,
            )
            
            # Debug: Latent tokens to be added
            if self.debug:
                print(f"Debug [{idx}]: Latent tokens to add: {latent_tokens}")
                print(f"Debug [{idx}]: Latent tokens decoded: {self.tokenizer.decode(latent_tokens)}")
                print(f"Debug [{idx}]: Start latent id: {self.start_latent_id}, Latent token id: {self.latent_token_id}, End latent id: {self.end_latent_id}, n_latent_tokens: {self.n_latent_tokens}")
            
            # Add latent tokens after the prompt but before the answer
            tokens = tokens + latent_tokens
            n_additional_tokens = len(latent_tokens)
            
            # Debug: After adding latent tokens
            if self.debug:
                print(f"Debug [{idx}]: After adding latent tokens: {tokens}")
                print(f"Debug [{idx}]: After adding latent tokens text: {self.tokenizer.decode(tokens)}")
        
        attention_mask = [1] * len(tokens)
        
        # Generate position_ids (required for proper KV cache handling in coconut-style processing)
        position_ids = list(range(len(tokens)))
        
        # Debug: Position IDs
        if self.debug:
            print(f"Debug [{idx}]: Position IDs: {position_ids}")
            print(f"Debug [{idx}]: Total tokens: {len(tokens)}, Attention mask length: {len(attention_mask)}, Position IDs length: {len(position_ids)}")
        
        if self.test:
            result = {
                "input_ids": tokens,
                "attention_mask": attention_mask,
            }
            # Only add position_ids when using latent tokens
            if self.use_latent:
                result["position_ids"] = position_ids
            return result    
        
        golden_tokens = self.tokenizer.encode(target_item, bos=False, eos=True)
        input_prompt_len = len(tokens)
        tokens = tokens + golden_tokens
        attention_mask = [1] * len(tokens)
        
        # Set labels: mask prompt and latent tokens with -100, only keep answer labels
        labels = [-100] * input_prompt_len + tokens[input_prompt_len:]
        
        # Debug: Labels
        if self.debug:
            print(f"Debug [{idx}]: Labels: {labels}")
            print(f"Debug [{idx}]: Labels decoded (only non -100): {self.tokenizer.decode([t for t in labels if t != -100])}")
            print(f"Debug [{idx}]: Number of masked tokens: {sum(1 for t in labels if t == -100)}")
            print(f"Debug [{idx}]: Number of answer tokens: {sum(1 for t in labels if t != -100)}")
        
        # Generate position_ids (required for proper KV cache handling in coconut-style processing)
        position_ids = list(range(len(tokens)))
        
        if len(tokens) >= self.max_len:
            print(f"Warning: Sequence length {len(tokens)} exceeds max_len {self.max_len}")
        
        # Truncate if needed
        result = {
            "input_ids": tokens[-self.max_len:],
            "attention_mask": attention_mask[-self.max_len:],
            "labels": labels[-self.max_len:],
        }
        
        # Add cot index (which is csv_index from dataframe) instead of full hidden states for zero-copy transfer
        if self.has_csv_index and self.use_latent:
            # Use the actual csv_index from the dataframe, not the row index
            csv_index = self.data.iloc[idx]['csv_index']
            # Always add cot_index if we have csv_index column, regardless of other conditions
            result["cot_index"] = int(csv_index)
        
        # Only add position_ids when using latent tokens
        if self.use_latent:
            result["position_ids"] = position_ids[-self.max_len:]
        return result
    
    def get_inputs(self):
        inputs = []
        for i in tqdm(range(len(self.data)), mininterval=INTERVAL):
            inputs.append(self.pre(i))
            
        self.inputs = inputs
    
    def get_all(self):
        temp = []
        for i in range(len(self.data)):
            temp.append(self.get_history(self.data.iloc[i]))
        return temp
    
    def get_inputs_list(self):
        return self.inputs

    def __getitem__(self, idx):
        return self.inputs[idx]

class ExplicitCoTSFTDataset(Dataset):
    """"""
    def __init__(
        self,
        train_file: str,  
        cot_file: str,     
        tokenizer,
        max_len: int = 2048,
        sample: int = -1,
        test: bool = False,
        seed: int = 0,
        category: str = "",
        max_cot_length: int = 1024,
    ):
        self.data = pd.read_csv(train_file)
        random.seed(seed)

        if sample > 0:
            self.data = self.data.sample(sample, random_state=seed)

        self.tokenizer = Tokenizer(tokenizer)
        self.test = test
        self.max_len = int(max_len) if isinstance(max_len, str) else max_len
        self.category = category
        self.max_cot_length = int(max_cot_length) if isinstance(max_cot_length, str) else max_cot_length

        self.csv_index_to_cot = {}
        if cot_file and os.path.exists(cot_file):
            print(f"[ExplicitCoTSFTDataset] Loading CoT data from {cot_file}...")
            cot_df = pd.read_csv(cot_file)
            for _, row in cot_df.iterrows():
                csv_index = row.get('csv_index')
                cot_text = row.get('cot_gpt_response', '')
                if csv_index is not None and pd.notna(csv_index):
                    self.csv_index_to_cot[int(csv_index)] = str(cot_text) if pd.notna(cot_text) else ""
            print(f"[ExplicitCoTSFTDataset] Loaded {len(self.csv_index_to_cot)} CoT entries")
        else:
            print(f"[ExplicitCoTSFTDataset] Warning: cot_file not provided or not found")

        self.has_csv_index = 'csv_index' in self.data.columns
        if not self.has_csv_index:
            print("[ExplicitCoTSFTDataset] Warning: csv_index column not found in train_file")

        print(f"[ExplicitCoTSFTDataset] Loaded {len(self.data)} samples from {train_file}")
        self.get_inputs()

    def __len__(self):
        return len(self.data)

    def get_history(self, row):
        """"""
        history_sids = eval(row['history_item_sid'])
        history = ", ".join(history_sids)
        target_item = str(row['item_sid'])
        return {
            "input": f"The user has interacted with items {history} in chronological order. Can you predict the next possible item that the user may expect?",
            "output": target_item + "\n",
        }

    def pre(self, idx):
        # 1. Build instruction prompt
        instruction = """Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request.

### Instruction:
Can you predict the next possible item that the user may expect?

"""
        tokens = self.tokenizer.encode(instruction, bos=True, eos=False)

        # 2. Build history prompt
        row = self.data.iloc[idx]
        history = self.get_history(row)
        history['output'] = ''

        prompt = f"""### User Input:
{history["input"]}

### Response:
"""
        tokens = tokens + self.tokenizer.encode(prompt, bos=False, eos=False)
        prompt_len = len(tokens)

        # 3. Get CoT text from csv_index lookup
        cot_text = ""
        if self.has_csv_index:
            csv_index = int(row['csv_index'])
            cot_text = self.csv_index_to_cot.get(csv_index, "")

        if cot_text and len(cot_text) > self.max_cot_length:
            cot_text = cot_text[:self.max_cot_length]

        # 4. Get target item SID
        target_item = str(row['item_sid']) + "\n"

        # 5. Build response: CoT + target
        if cot_text:
            response = cot_text + "\n\n" + target_item
        else:
            response = target_item

        response_tokens = self.tokenizer.encode(response, bos=False, eos=True)

        # 6. Build full sequence
        tokens = tokens + response_tokens
        attention_mask = [1] * len(tokens)

        # 7. Build labels: mask prompt with -100
        labels = [-100] * prompt_len + response_tokens

        # 8. Truncate if needed
        if len(tokens) > self.max_len:
            tokens = tokens[-self.max_len:]
            attention_mask = attention_mask[-self.max_len:]
            labels = labels[-self.max_len:]

        return {
            "input_ids": tokens,
            "attention_mask": attention_mask,
            "labels": labels,
        }

    def get_inputs(self):
        inputs = []
        for i in tqdm(range(len(self.data)), mininterval=INTERVAL):
            inputs.append(self.pre(i))
        self.inputs = inputs

    def get_inputs_list(self):
        return self.inputs

    def __getitem__(self, idx):
        return self.inputs[idx]

class EvalSidDataset(Dataset):

    def __init__(self, train_file, tokenizer, max_len=2048, sample=-1, test = False, seed=0, category="", K=4, dedup=False, use_latent=False,
                 start_latent_id=None, latent_token_id=None, end_latent_id=None, n_latent_tokens=2):
        self.data = pd.read_csv(train_file)
        random.seed(seed)
        
        if sample > 0:
            self.data = self.data.sample(sample, random_state=seed)
        self.tokenizer = Tokenizer(tokenizer)
        self.test = test
        self.max_len = max_len
        self.category = category
        self.dedup = dedup
        
        # Latent reasoning parameters
        self.use_latent = use_latent
        self.start_latent_id = start_latent_id
        self.latent_token_id = latent_token_id
        self.end_latent_id = end_latent_id
        self.n_latent_tokens = n_latent_tokens
        
        self.get_inputs()  
    def __len__(self):
        return len(self.data)

    def generate_example_prompt(self, data_point):
        return f"""### Example {data_point["idx"]}:
{data_point["input"]} 

### Response:\n{data_point["output"]}
"""
    
    def generate_prompt(self, data_point):
        return f"""### User Input: 
{data_point["input"]}

### Response:\n{data_point["output"]}"""

    def get_history(self, row):
        row['history_item_sid'] = eval(row['history_item_sid'])
        L = len(row['history_item_sid']) 
        history = ""
        for i in range(L):
            if i == 0:
                history += row['history_item_sid'][i]
            else:
                history += ", " + row['history_item_sid'][i]      
        target_item = str(row['item_sid'])
        target_item_sid = row["item_sid"]
        last_history_item_sid = row['history_item_sid'][-1] if row['history_item_sid'] else None
        return {"input": # f"The user has interacted with items {history} in chronological order. Can you predict the next possible item that the user may expect?",
                f"Can you predict the next possible item the user may expect, given the following chronological interaction history: {history}",
                "output": target_item + '\n',
                "dedup": target_item_sid == last_history_item_sid}
    
    
    def pre(self, idx):
        instruction =  f"""Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request. 

### Instruction:
Can you predict the next possible item that the user may expect?

"""
        tokens = self.tokenizer.encode(instruction, bos=True, eos=False)
        
        history = self.get_history(self.data.iloc[idx])
        target_item = history['output']
        history['output'] = ''
        negative_prompt_ids = copy.deepcopy(tokens)
        
                
           
        prompt = self.generate_prompt(history)

        tokens = tokens + self.tokenizer.encode(prompt, bos=False, eos=False)
        history["input"] = ""
        
        # Add latent tokens if enabled
        if self.use_latent:
            latent_tokens = build_latent_tokens(
                start_latent_id=self.start_latent_id,
                latent_token_id=self.latent_token_id,
                end_latent_id=self.end_latent_id,
                n_latent_tokens=self.n_latent_tokens,
            )
            
            # Add latent tokens after the prompt but before the answer
            tokens = tokens + latent_tokens
        
        attention_mask = [1] * len(tokens)
        
        # Generate position_ids (required for proper KV cache handling in coconut-style processing)
        position_ids = list(range(len(tokens)))
        
        if self.test:
            result = {
                "input_ids": tokens,
                "attention_mask": attention_mask,
            }
            # Only add position_ids when using latent tokens
            if self.use_latent:
                result["position_ids"] = position_ids
            return result    
        
        golden_tokens = self.tokenizer.encode(target_item, bos=False, eos=True)
        input_prompt_len = len(tokens)
        tokens = tokens + golden_tokens
        attention_mask = [1] * len(tokens)
        
        # Update position_ids for the full sequence
        position_ids = list(range(len(tokens)))
        
        labels = [-100] * input_prompt_len + tokens[input_prompt_len:]
        
        if len(tokens) >= self.max_len:
            print(len(tokens))
        
        result = {
            "input_ids": tokens[-self.max_len:],
            "attention_mask": attention_mask[-self.max_len:],
            "labels": labels[-self.max_len:],
        }
        
        # Only add position_ids when using latent tokens
        if self.use_latent:
            result["position_ids"] = position_ids[-self.max_len:]
        
        return result
    

    
    
    def get_inputs(self):
        inputs = []
        for i in tqdm(range(len(self.data)), mininterval=INTERVAL):
            inputs.append(self.pre(i))
            
        self.inputs = inputs
    
    
    def get_all(self):
        temp = []
        for i in range(len(self.data)):
            temp.append(self.get_history(self.data.iloc[i]))
        return temp
    
    def get_inputs_list(self):
        return self.inputs

    def __getitem__(self, idx):
        return self.inputs[idx]

class EvalSidDataset_sft_prompt(Dataset):

    def __init__(self, train_file, tokenizer, max_len=2048, sample=-1, test = False, seed=0, category="", K=4, dedup=False, use_latent=False,
                 start_latent_id=None, latent_token_id=None, end_latent_id=None, n_latent_tokens=2):
        self.data = pd.read_csv(train_file)
        random.seed(seed)

        if sample > 0:
            self.data = self.data.sample(sample, random_state=seed)
        self.tokenizer = Tokenizer(tokenizer)
        self.test = test
        self.max_len = max_len
        self.category = category
        self.dedup = dedup

        # Latent reasoning parameters
        self.use_latent = use_latent
        self.start_latent_id = start_latent_id
        self.latent_token_id = latent_token_id
        self.end_latent_id = end_latent_id
        self.n_latent_tokens = n_latent_tokens

        self.get_inputs()
    def __len__(self):
        return len(self.data)

    def generate_example_prompt(self, data_point):
        return f"""### Example {data_point["idx"]}:
{data_point["input"]}

### Response:\n{data_point["output"]}
"""

    def generate_prompt(self, data_point):
        return f"""### User Input: 
{data_point["input"]}

### Response:\n{data_point["output"]}"""

    def get_history(self, row):
        row['history_item_sid'] = eval(row['history_item_sid'])
        L = len(row['history_item_sid'])
        history = ""
        for i in range(L):
            if i == 0:
                history += row['history_item_sid'][i]
            else:
                history += ", " + row['history_item_sid'][i]
        target_item = str(row['item_sid'])
        target_item_sid = row["item_sid"]
        last_history_item_sid = row['history_item_sid'][-1] if row['history_item_sid'] else None
        return {"input": f"The user has interacted with items {history} in chronological order. Can you predict the next possible item that the user may expect?",
                "output": target_item + "\n",
                "dedup": target_item_sid == last_history_item_sid}
    
    
    def pre(self, idx):
        instruction =  f"""Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request. 

### Instruction:
Can you predict the next possible item that the user may expect?

"""
        tokens = self.tokenizer.encode(instruction, bos=True, eos=False)
        
        history = self.get_history(self.data.iloc[idx])
        target_item = history['output']
        history['output'] = ''
        negative_prompt_ids = copy.deepcopy(tokens)
        
                
           
        prompt = self.generate_prompt(history)

        tokens = tokens + self.tokenizer.encode(prompt, bos=False, eos=False)
        history["input"] = ""
        
        # Add latent tokens if enabled
        if self.use_latent:
            latent_tokens = build_latent_tokens(
                start_latent_id=self.start_latent_id,
                latent_token_id=self.latent_token_id,
                end_latent_id=self.end_latent_id,
                n_latent_tokens=self.n_latent_tokens,
            )
            
            # Add latent tokens after the prompt but before the answer
            tokens = tokens + latent_tokens
        
        attention_mask = [1] * len(tokens)
        
        # Generate position_ids (required for proper KV cache handling in coconut-style processing)
        position_ids = list(range(len(tokens)))
        
        if self.test:
            result = {
                "input_ids": tokens,
                "attention_mask": attention_mask,
            }
            # Only add position_ids when using latent tokens
            if self.use_latent:
                result["position_ids"] = position_ids
            return result    
        
        golden_tokens = self.tokenizer.encode(target_item, bos=False, eos=True)
        input_prompt_len = len(tokens)
        tokens = tokens + golden_tokens
        attention_mask = [1] * len(tokens)
        
        # Update position_ids for the full sequence
        position_ids = list(range(len(tokens)))
        
        labels = [-100] * input_prompt_len + tokens[input_prompt_len:]
        
        if len(tokens) >= self.max_len:
            print(len(tokens))
        
        result = {
            "input_ids": tokens[-self.max_len:],
            "attention_mask": attention_mask[-self.max_len:],
            "labels": labels[-self.max_len:],
        }
        
        # Only add position_ids when using latent tokens
        if self.use_latent:
            result["position_ids"] = position_ids[-self.max_len:]
        
        return result
    

    
    
    def get_inputs(self):
        inputs = []
        for i in tqdm(range(len(self.data)), mininterval=INTERVAL):
            inputs.append(self.pre(i))
            
        self.inputs = inputs
    
    
    def get_all(self):
        temp = []
        for i in range(len(self.data)):
            temp.append(self.get_history(self.data.iloc[i]))
        return temp
    
    def get_inputs_list(self):
        return self.inputs

    def __getitem__(self, idx):
        return self.inputs[idx]

class SidItemFeatDataset(Dataset):
    def __init__(self, item_file, index_file, tokenizer=None, max_len=2048, sample=-1, test=False, seed=0, category="", use_latent=False):
        """
        Dataset for sid2title and title2sid tasks.
        
        Args:
            item_file: Path to .item.json file with item features
            index_file: Path to .index.json file with item indices  
            tokenizer: Tokenizer for encoding text
            max_len: Maximum sequence length
            sample: Number of samples to use (-1 for all)
            test: Whether this is test mode
            seed: Random seed
            category: Category name for prompts
            use_latent: Whether to use latent tokens
        """
        random.seed(seed)
        
        # Load item features and indices
        with open(item_file, 'r') as f:
            self.item_feat = json.load(f)
        with open(index_file, 'r') as f:
            self.indices = json.load(f)
        
        self.tokenizer = Tokenizer(tokenizer) if tokenizer is not None else None
        self.test = test
        self.max_len = max_len
        self.category = category
        self.use_latent = use_latent
        
        # Build sid2title and title2sid mappings
        self.sid2title = {}
        self.title2sid = {}
        
        for item_id, sids in self.indices.items():
            if item_id in self.item_feat:
                title = self.item_feat[item_id]['title']
                # Concatenate all three semantic IDs as the key
                if len(sids) >= 3:
                    combined_sid = sids[0] + sids[1] + sids[2]
                    self.sid2title[combined_sid] = title
                    self.title2sid[title] = combined_sid
        
        # Create data samples
        self.data = []
        
        # Create sid2title samples
        for sid, title in self.sid2title.items():
            self.data.append({
                'task': 'sid2title',
                'input': sid,
                'output': title
            })
        
        # Create title2sid samples  
        for title, sid in self.title2sid.items():
            self.data.append({
                'task': 'title2sid',
                'input': title,
                'output': sid
            })
        
        if sample > 0 and sample < len(self.data):
            self.data = random.sample(self.data, sample)
        
        if self.tokenizer is not None:
            self.get_inputs()
    
    def __len__(self):
        return len(self.data)
    
    def generate_prompt(self, data_point):
        if data_point['task'] == 'title2sid':
            prompt = f"Which item has the title: {data_point['input']}?"
            response = data_point['output']
        else:  # sid2title
            prompt = f'What is the title of item "{data_point["input"]}"?'
            response = data_point['output']
        
        return f"""### User Input: 
{prompt}

### Response:\n"""
    
    def pre(self, idx):
        if self.tokenizer is None:
            return self.data[idx]
        
        instruction = """Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request. 

### Instruction:
Answer the question about item identification.

"""
        tokens = self.tokenizer.encode(instruction, bos=True, eos=False)
        
        data_point = self.data[idx]
        
        prompt = self.generate_prompt(data_point)
        tokens = tokens + self.tokenizer.encode(prompt, bos=False, eos=False)
        attention_mask = [1] * len(tokens)
        
        # Generate position_ids
        position_ids = list(range(len(tokens)))
        
        if self.test:
            result = {
                "input_ids": tokens,
                "attention_mask": attention_mask,
            }
            # Only add position_ids when using latent tokens
            if self.use_latent:
                result["position_ids"] = position_ids
            return result
        
        target = data_point['output'] + '\n'
        
        golden_tokens = self.tokenizer.encode(target, bos=False, eos=True)
        input_prompt_len = len(tokens)
        tokens = tokens + golden_tokens
        attention_mask = [1] * len(tokens)
        labels = [-100] * input_prompt_len + tokens[input_prompt_len:]
        
        # Update position_ids for the full sequence
        position_ids = list(range(len(tokens)))
        
        if len(tokens) >= self.max_len:
            print(f"Sequence length {len(tokens)} exceeds max_len {self.max_len}")
        
        result = {
            "input_ids": tokens[-self.max_len:],
            "attention_mask": attention_mask[-self.max_len:],
            "labels": labels[-self.max_len:],
        }
        
        # Only add position_ids when using latent tokens
        if self.use_latent:
            result["position_ids"] = position_ids[-self.max_len:]
            # Add cot_index for compatibility with SidSFTDataset in ConcatDataset
            # Use -1 as placeholder since item feature dataset doesn't have csv_index
            result["cot_index"] = None
        
        return result
    
    def get_inputs(self):
        inputs = []
        for i in tqdm(range(len(self.data)), mininterval=INTERVAL):
            inputs.append(self.pre(i))
        self.inputs = inputs
    
    def get_inputs_list(self):
        return self.inputs if hasattr(self, 'inputs') else [self.pre(i) for i in range(len(self))]
    
    def __getitem__(self, idx):
        if hasattr(self, 'inputs'):
            return self.inputs[idx]
        return self.pre(idx)

class RLTitle2SidDataset(Dataset):
    def __init__(self, item_file, index_file, sample=-1, seed=0, category="", dedup=False, use_latent=False):
        """
        RL-specific dataset for title2sid and description2sid tasks.
        Returns prompt-completion pairs for RL training.
        
        Args:
            item_file: Path to .item.json file with item features
            index_file: Path to .index.json file with item indices  
            max_len: Maximum sequence length (not used for RL format)
            sample: Number of samples to use (-1 for all)
            seed: Random seed
            category: Category name for prompts
            dedup: Whether to filter duplicate items
            use_latent: Whether to use latent tokens
        """
        random.seed(seed)
        
        # Load item features and indices
        with open(item_file, 'r') as f:
            self.item_feat = json.load(f)
        with open(index_file, 'r') as f:
            self.indices = json.load(f)
        
        self.category = category
        self.dedup = dedup
        self.use_latent = use_latent
        self.prompt2history = {}
        self.history2target = {}
        
        # Build sid2title and sid2description mappings
        self.sid2title = {}
        self.title2sid = {}
        self.sid2description = {}
        self.description2sid = {}
        
        for item_id, sids in self.indices.items():
            if item_id in self.item_feat:
                title = self.item_feat[item_id]['title']
                description = self.item_feat[item_id]['description']
                
                # Handle description format
                if isinstance(description, str) and description.startswith("['") and description.endswith("']"):
                    try:
                        desc_list = eval(description)
                        description = desc_list[0] if desc_list else description
                    except:
                        pass
                
                # Concatenate all three semantic IDs as the key
                if len(sids) >= 3:
                    combined_sid = sids[0] + sids[1] + sids[2]
                    self.sid2title[combined_sid] = title
                    self.title2sid[title] = combined_sid
                    self.sid2description[combined_sid] = description
                    self.description2sid[description] = combined_sid
        
        # Create data samples
        self.data = []
        
        # Create title2sid samples  
        for title, sid in self.title2sid.items():
            self.data.append({
                'task': 'title2sid',
                'input': title,
                'output': sid
            })
        
        # Create description2sid samples
        for description, sid in self.description2sid.items():
            self.data.append({
                'task': 'description2sid',
                'input': description,
                'output': sid
            })
        
        if sample > 0 and sample < len(self.data):
            self.data = random.sample(self.data, sample)
        
        self.get_inputs()
    
    def __len__(self):
        return len(self.data)
    
    def generate_prompt(self, data_point):
        if data_point['task'] == 'title2sid':
            prompt = f"Which item has the title: {data_point['input']}?"
            response = data_point['output']
        else:  # description2sid
            prompt = f"An item can be described as follows: \"{data_point['input']}\". Which item is it describing?"
            response = data_point['output']
        
        return f"""### User Input: 
{prompt}

### Response:\n"""
    
    def pre(self, idx):
        data_point = self.data[idx]
        prompt = self.generate_prompt(data_point)
        target_item = data_point['output'] + "\n"
        
        self.prompt2history[prompt] = data_point['input']
        self.history2target[data_point['input']] = target_item

        return {
            "prompt": prompt,
            "completion": target_item,
            "csv_index": -1,
        }
    
    def get_inputs(self):
        inputs = []
        for i in tqdm(range(len(self.data)), mininterval=INTERVAL):
            inputs.append(self.pre(i))
        self.inputs = inputs
    
    def get_all(self):
        temp = []
        for i in range(len(self.data)):
            temp.append(self.data[i])
        return temp
    
    def get_inputs_list(self):
        return self.inputs
    
    def __getitem__(self, idx):
        return self.inputs[idx]

class RLSeqTitle2SidDataset(Dataset):
    def __init__(self, train_file, sample=-1, seed=0, category="", dedup=False, use_latent=False,
                 tokenizer=None, max_prompt_length=None):
        """
        RL-specific dataset for sequential recommendation using title sequences.
        Uses user interaction history with item titles to recommend next item's semantic ID.

        Args:
            train_file: Path to CSV file with sequence data (must have history_item_title and item_sid columns)
            sample: Number of samples to use (-1 for all)
            seed: Random seed
            category: Category name for prompts
            dedup: Whether to filter duplicate items
            use_latent: Whether to use latent tokens
            tokenizer: HuggingFace tokenizer for dynamic title truncation
            max_prompt_length: Max tokens for prompt (template preserved, only titles truncated)
        """
        random.seed(seed)
        
        # Load sequence data
        self.data = pd.read_csv(train_file)
        if sample > 0:
            self.data = self.data.sample(sample, random_state=seed)
        
        self.category = category
        self.dedup = dedup
        self.use_latent = use_latent
        self.tokenizer = tokenizer
        self.max_prompt_length = max_prompt_length
        self.prompt2history = {}
        self.history2target = {}

        self.get_inputs()

    def __len__(self):
        return len(self.data)

    def generate_prompt(self, inter_titles):
        return f"Given the title sequence of user historical interactive items: {inter_titles}, can you recommend a suitable next item for the user?"
    
    def get_history(self, row):
        # Parse history_item_title field
        history_item_title = eval(row['history_item_title'])

        # Format title sequence for prompt
        inter_titles = ", ".join([f'"{title}"' for title in history_item_title])
        
        target_sid = row['item_sid']
        
        # Check for deduplication if needed
        is_duplicate = False
        if self.dedup and 'history_item_id' in row:
            try:
                history_item_id = eval(row['history_item_id'])
                target_item_id = row.get('item_id', None)
                last_history_item_id = history_item_id[-1] if history_item_id else None
                is_duplicate = target_item_id == last_history_item_id
            except:
                is_duplicate = False
        
        return {
            "inter_titles": inter_titles,
            "target_sid": target_sid,
            "dedup": is_duplicate,
            "history_str": "::".join(history_item_title)
        }
    
    def generate_formatted_prompt(self, prompt, response):
        return f"""### User Input: 
{prompt}

### Response:\n"""
    
    def pre(self, idx):
        history_data = self.get_history(self.data.iloc[idx])

        # Skip if duplicate and dedup is enabled
        if self.dedup and history_data['dedup']:
            return None

        # Generate prompt using title sequence
        prompt = self.generate_prompt(history_data['inter_titles'])
        target = history_data['target_sid'] + '\n'

        formatted_prompt = self.generate_formatted_prompt(prompt, "")

        if self.tokenizer is not None and self.max_prompt_length is not None:
            all_titles = eval(self.data.iloc[idx]['history_item_title'])
            lo, hi = 1, len(all_titles)
            while lo < hi:
                mid = (lo + hi + 1) // 2
                recent_titles = all_titles[-mid:]  
                recent_titles_str = ", ".join([f'"{t}"' for t in recent_titles])
                test_prompt = self.generate_prompt(recent_titles_str)
                test_formatted = self.generate_formatted_prompt(test_prompt, "")
                n_tokens = len(self.tokenizer(test_formatted, add_special_tokens=False)['input_ids'])
                if n_tokens <= self.max_prompt_length:
                    lo = mid  
                else:
                    hi = mid - 1  
            if lo < len(all_titles):
                recent_titles = all_titles[-lo:]
                recent_titles_str = ", ".join([f'"{t}"' for t in recent_titles])
                prompt = self.generate_prompt(recent_titles_str)
                formatted_prompt = self.generate_formatted_prompt(prompt, "")
        
        self.prompt2history[formatted_prompt] = history_data['history_str']
        self.history2target[history_data['history_str']] = target

        return {
            "prompt": formatted_prompt,
            "completion": target,
            "csv_index": -1,
        }
    
    def get_inputs(self):
        inputs = []
        for i in tqdm(range(len(self.data)), mininterval=INTERVAL):
            result = self.pre(i)
            if result is not None:  # Skip None results from deduplication
                inputs.append(result)
        self.inputs = inputs
    
    def get_all(self):
        temp = []
        for i in range(len(self.data)):
            temp.append(self.get_history(self.data.iloc[i]))
        return temp
    
    def get_inputs_list(self):
        return self.inputs if hasattr(self, 'inputs') else []
    
    def __getitem__(self, idx):
        if hasattr(self, 'inputs'):
            return self.inputs[idx]
        result = self.pre(idx)
        return result if result is not None else {"prompt": "", "completion": ""}
    

class FusionSeqRecDataset(Dataset):
    def __init__(self, train_file, item_file, index_file, tokenizer, max_len=2048, sample=-1, test=False, seed=0, category="", dedup=False, use_latent=False):
        """
        Fusion dataset combining sequence recommendation with item features.
        Uses semantic IDs for user history, outputs item titles or descriptions.
        
        Args:
            train_file: Path to CSV file with sequence data
            item_file: Path to .item.json file with item features
            index_file: Path to .index.json file with item indices
            tokenizer: Tokenizer for encoding text
            max_len: Maximum sequence length
            sample: Number of samples to use (-1 for all)
            test: Whether this is test mode
            seed: Random seed
            category: Category name for prompts
            dedup: Whether to filter duplicate items
            use_latent: Whether to use latent tokens
        """
        random.seed(seed)
        
        # Load sequence data
        self.data = pd.read_csv(train_file)
        if sample > 0:
            self.data = self.data.sample(sample, random_state=seed)
        
        # Load item features and indices
        with open(item_file, 'r') as f:
            self.item_feat = json.load(f)
        with open(index_file, 'r') as f:
            self.indices = json.load(f)
        
        self.tokenizer = Tokenizer(tokenizer)
        self.test = test
        self.max_len = max_len
        self.category = category
        self.dedup = dedup
        self.use_latent = use_latent
        
        # Build sid2title and sid2description mappings
        self.sid2title = {}
        self.sid2description = {}
        
        for item_id, sids in self.indices.items():
            if item_id in self.item_feat:
                title = self.item_feat[item_id]['title']
                description = self.item_feat[item_id]['description']
                
                # Process description according to requirements:
                # 1. If description is empty, use title
                # 2. If description is a list, select the longest one
                # 3. If the longest in list is also empty, use title
                processed_description = self._process_description(description, title)
                
                # Concatenate all three semantic IDs as the key
                if len(sids) >= 3:
                    combined_sid = sids[0] + sids[1] + sids[2]
                    self.sid2title[combined_sid] = title
                    self.sid2description[combined_sid] = processed_description
        self.get_inputs()
    
    def _process_description(self, description, title):
        """
        Process description according to the requirements:
        1. If description is empty, use title
        2. If description is a list, select the longest one
        3. If the longest in list is also empty, use title
        
        Args:
            description: The description field from item_feat
            title: The title field from item_feat
        
        Returns:
            str: Processed description
        """
        # Check if description is empty or None
        if not description or description == '':
            return title
        
        # Check if description is a list (either actual list or string representation)
        if isinstance(description, list):
            # It's already a list
            desc_list = description
        elif isinstance(description, str) and description.startswith('[') and description.endswith(']'):
            try:
                # Try to parse string representation of list
                desc_list = eval(description)
            except:
                # If parsing fails, treat as regular string
                return description if description.strip() else title
        else:
            # Regular string description
            return description if description.strip() else title
        
        # If we have a list, find the longest non-empty item
        if desc_list:
            # Filter out empty strings and find the longest
            non_empty_descriptions = [desc for desc in desc_list if desc and desc.strip()]
            if non_empty_descriptions:
                # Return the longest description
                longest_desc = max(non_empty_descriptions, key=len)
                return longest_desc
            else:
                # All descriptions in list are empty, use title
                return title
        else:
            # Empty list, use title
            return title
    
    def __len__(self):
        return len(self.data)
    
    def generate_prompt_title(self, history):
        return f"The user has sequentially interacted with items {history}. Can you recommend the next item for him? Tell me the title of the item"
    
    def generate_prompt_description(self, history):
        return f"Please review the user's historical interactions: {history}, and describe what kind of item he still needs."
    
    def get_history(self, row):
        history_item_sid = eval(row['history_item_sid'])
        history_str = ", ".join(history_item_sid)
        
        target_sid = row['item_sid']
        
        # Use the new sid2title and sid2description mappings
        if target_sid in self.sid2title:
            target_title = self.sid2title[target_sid]
        else:
            target_title = target_sid
            
        if target_sid in self.sid2description:
            target_description = self.sid2description[target_sid]
            # Clean description if it's a string representation of a list
            if isinstance(target_description, str) and target_description.startswith("['") and target_description.endswith("']"):
                try:
                    desc_list = eval(target_description)
                    target_description = desc_list[0] if desc_list else target_description
                except:
                    pass  # Keep original if eval fails
        else:
            target_description = f"An item with semantic ID {target_sid}"
        
        # Check for deduplication
        last_history_sid = history_item_sid[-1] if history_item_sid else None
        is_duplicate = target_sid == last_history_sid
        
        return {
            "history_str": history_str,
            "target_title": target_title,
            "target_description": target_description,
            "target_sid": target_sid,
            "dedup": is_duplicate
        }
    
    def generate_formatted_prompt(self, prompt, response):
        return f"""### User Input: 
{prompt}

### Response:\n"""
    
    def pre(self, idx):
        instruction = """Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request. 

### Instruction:
Can you recommend the next item for the user based on their interaction history?

"""  
        tokens = self.tokenizer.encode(instruction, bos=True, eos=False)
        
        history_data = self.get_history(self.data.iloc[idx])
        
        # Skip if duplicate and dedup is enabled
        if self.dedup and history_data['dedup']:
            return None
        
        # Randomly choose between title and description tasks
        """if random.random() < 0.5:
            # Title task
            prompt = self.generate_prompt_title(history_data['history_str'])
            target = history_data['target_title'] + '\n'
        else:
            # Description task
            prompt = self.generate_prompt_description(history_data['history_str'])
            target = history_data['target_description'] + '\n'
        """
        prompt = self.generate_prompt_title(history_data['history_str'])
        target = history_data['target_title'] + '\n'

        formatted_prompt = self.generate_formatted_prompt(prompt, "")
        tokens = tokens + self.tokenizer.encode(formatted_prompt, bos=False, eos=False)
        attention_mask = [1] * len(tokens)
        
        # Generate position_ids
        position_ids = list(range(len(tokens)))
        
        if self.test:
            result = {
                "input_ids": tokens,
                "attention_mask": attention_mask,
            }
            # Only add position_ids when using latent tokens
            if self.use_latent:
                result["position_ids"] = position_ids
            return result
        
        golden_tokens = self.tokenizer.encode(target, bos=False, eos=True)
        input_prompt_len = len(tokens)
        tokens = tokens + golden_tokens
        attention_mask = [1] * len(tokens)
        labels = [-100] * input_prompt_len + tokens[input_prompt_len:]
        
        # Update position_ids for the full sequence
        position_ids = list(range(len(tokens)))
        
        if len(tokens) >= self.max_len:
            print(f"Sequence length {len(tokens)} exceeds max_len {self.max_len}")
        
        result = {
            "input_ids": tokens[-self.max_len:],
            "attention_mask": attention_mask[-self.max_len:],
            "labels": labels[-self.max_len:],
        }
        
        # Only add position_ids when using latent tokens
        if self.use_latent:
            result["position_ids"] = position_ids[-self.max_len:]
            result["cot_index"] = None
        
        return result
    
    def get_inputs(self):
        inputs = []
        for i in tqdm(range(len(self.data)), mininterval=INTERVAL):
            result = self.pre(i)
            if result is not None:  # Skip None results from deduplication
                inputs.append(result)
        self.inputs = inputs
    
    def get_inputs_list(self):
        return self.inputs if hasattr(self, 'inputs') else []
    
    def __getitem__(self, idx):
        if hasattr(self, 'inputs'):
            return self.inputs[idx]
        return self.pre(idx)

class TitleHistory2SidSFTDataset(Dataset):
    def __init__(self, train_file, item_file, index_file, tokenizer, max_len=2048, sample=-1, test=False, seed=0, category="", dedup=False, use_latent=False):
        """
        SFT dataset that uses item titles in user history to predict next item's semantic ID.
        
        Args:
            train_file: Path to CSV file with sequence data (must have history_item_title and item_id columns)
            item_file: Path to .item.json file with item features
            index_file: Path to .index.json file with item indices
            tokenizer: Tokenizer for encoding text
            max_len: Maximum sequence length
            sample: Number of samples to use (-1 for all)
            test: Whether this is test mode
            seed: Random seed
            category: Category name for prompts
            dedup: Whether to filter duplicate items
            use_latent: Whether to use latent tokens
        """
        random.seed(seed)
        
        # Load sequence data
        self.data = pd.read_csv(train_file)
        if sample > 0:
            self.data = self.data.sample(sample, random_state=seed)
        
        # Load item features and indices
        with open(item_file, 'r') as f:
            self.item_feat = json.load(f)
        with open(index_file, 'r') as f:
            self.indices = json.load(f)
        
        self.tokenizer = Tokenizer(tokenizer)
        self.test = test
        self.max_len = max_len
        self.category = category
        self.dedup = dedup
        self.use_latent = use_latent
        
        # Build item_id to semantic ID mapping
        self.id2sid = {}
        for item_id, sids in self.indices.items():
            if len(sids) >= 3:
                combined_sid = sids[0] + sids[1] + sids[2]
                self.id2sid[item_id] = combined_sid
        
        self.get_inputs()
    
    def __len__(self):
        return len(self.data)
    
    def generate_prompt(self, data_point):
        return f"""### User Input: 
{data_point["input"]}

### Response:\n{data_point["output"]}"""
    
    def get_history(self, row):
        """Extract user history from title sequence and target semantic ID"""
        # Parse history_item_title field
        history_item_title = eval(row['history_item_title'])
        
        # Format title sequence for prompt
        history_titles = ", ".join([f'"{title}"' for title in history_item_title])
        
        # Get target item's semantic ID from item_id
        target_item_id = str(row['item_id'])
        if target_item_id in self.id2sid:
            target_sid = self.id2sid[target_item_id]
        else:
            target_sid = target_item_id  # Fallback to item_id if no semantic ID found
        
        # Check for deduplication if needed
        is_duplicate = False
        if self.dedup and 'history_item_id' in row:
            try:
                history_item_id = eval(row['history_item_id'])
                last_history_item_id = str(history_item_id[-1]) if history_item_id else None
                is_duplicate = target_item_id == last_history_item_id
            except:
                is_duplicate = False
        
        return {
            "input": f"The user has interacted with the following {self.category} items in chronological order: {history_titles}. Can you predict the next item the user may expect?",
            "output": target_sid + "\n",
            "history_titles": history_titles,
            "target_sid": target_sid,
            "dedup": is_duplicate
        }
    
    def pre(self, idx):
        instruction = """Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request. 

### Instruction:
Based on the user's historical interaction with item titles, predict the semantic ID of the next item they may expect.

"""
        tokens = self.tokenizer.encode(instruction, bos=True, eos=False)
        
        history_data = self.get_history(self.data.iloc[idx])
        
        # Skip if duplicate and dedup is enabled
        if self.dedup and history_data['dedup']:
            return None
        
        target_output = history_data['output']
        history_data['output'] = ''
        
        prompt = self.generate_prompt(history_data)
        tokens = tokens + self.tokenizer.encode(prompt, bos=False, eos=False)
        attention_mask = [1] * len(tokens)
        
        # Generate position_ids (required for proper KV cache handling in coconut-style processing)
        position_ids = list(range(len(tokens)))
        
        if self.test:
            result = {
                "input_ids": tokens,
                "attention_mask": attention_mask,
            }
            # Only add position_ids when using latent tokens
            if self.use_latent:
                result["position_ids"] = position_ids
            return result
        
        golden_tokens = self.tokenizer.encode(target_output, bos=False, eos=True)
        input_prompt_len = len(tokens)
        tokens = tokens + golden_tokens
        attention_mask = [1] * len(tokens)
        
        # Update position_ids for the full sequence
        position_ids = list(range(len(tokens)))
        
        labels = [-100] * input_prompt_len + tokens[input_prompt_len:]
        
        if len(tokens) >= self.max_len:
            print(f"Sequence length {len(tokens)} exceeds max_len {self.max_len}")
        
        result = {
            "input_ids": tokens[-self.max_len:],
            "attention_mask": attention_mask[-self.max_len:],
            "labels": labels[-self.max_len:],
        }
        
        # Only add position_ids when using latent tokens
        if self.use_latent:
            result["position_ids"] = position_ids[-self.max_len:]
        
        return result
    
    def get_inputs(self):
        inputs = []
        for i in tqdm(range(len(self.data)), mininterval=INTERVAL):
            result = self.pre(i)
            if result is not None:  # Skip None results from deduplication
                inputs.append(result)
        self.inputs = inputs
    
    def get_all(self):
        temp = []
        for i in range(len(self.data)):
            temp.append(self.get_history(self.data.iloc[i]))
        return temp
    
    def get_inputs_list(self):
        return self.inputs if hasattr(self, 'inputs') else []

    def __getitem__(self, idx):
        if hasattr(self, 'inputs'):
            return self.inputs[idx]
        result = self.pre(idx)
        return result if result is not None else {"input_ids": [], "attention_mask": [], "labels": []}

from typing import Dict, Optional
from torch.nn.utils.rnn import pad_sequence

@dataclass
class MyCollator:
    """"""
    tokenizer: PreTrainedTokenizerBase  
    start_latent_id: Optional[int] = None  
    latent_id: Optional[int] = None  
    end_latent_id: Optional[int] = None  
    label_pad_token_id: Optional[int] = -100  
    use_cot: bool = False  
    hidden_size: int = 0  
    cot_storage: Optional[Dict[int, torch.Tensor]] = None  
    def __call__(self, features, return_tensors=None):
        assert self.tokenizer.padding_side == "right"

        latent_positions = {}
        latent_counts = {}
        earliest_latent = []
        
        for i, feature in enumerate(features):
            if self.latent_id is not None and self.latent_id in feature["input_ids"]:
                positions = [idx for idx, tok in enumerate(feature["input_ids"]) if tok == self.latent_id]
                if positions:
                    latent_positions[i] = positions
                    latent_counts[i] = len(positions)
                    earliest_latent.append(positions[0])  
        
        if len(earliest_latent) > 0:  
            latest_earliest_latent = max(earliest_latent)
            max_n_latents = max(latent_counts.values()) if latent_counts else 0
            
            for i, feature in enumerate(features):
                if i in latent_positions:
                    n_tok_pad = latest_earliest_latent - latent_positions[i][0]
                else:
                    n_tok_pad = 0  
                
                if i in latent_counts:
                    n_right_pad = max_n_latents - latent_counts[i]
                else:
                    n_right_pad = 0
                
                feature["position_ids"] = [0] * n_tok_pad + feature["position_ids"]
                if n_right_pad > 0 and i in latent_positions:
                    last_latent_pos = latent_positions[i][-1] + n_tok_pad
                    feature["position_ids"] = (
                        feature["position_ids"][:last_latent_pos + 1] + 
                        [feature["position_ids"][last_latent_pos] + j + 1 for j in range(n_right_pad)] +
                        feature["position_ids"][last_latent_pos + 1:]
                    )
                
                feature["input_ids"] = [
                    self.tokenizer.pad_token_id  
                ] * n_tok_pad + feature["input_ids"]
                
                if n_right_pad > 0 and i in latent_positions:
                    last_latent_pos = latent_positions[i][-1] + n_tok_pad
                    feature["input_ids"] = (
                        feature["input_ids"][:last_latent_pos + 1] + 
                        [self.tokenizer.pad_token_id] * n_right_pad + 
                        feature["input_ids"][last_latent_pos + 1:]
                    )
                
                if "labels" in feature:
                    feature["labels"] = [self.label_pad_token_id] * n_tok_pad + feature["labels"]
                    if n_right_pad > 0 and i in latent_positions:
                        last_latent_pos = latent_positions[i][-1] + n_tok_pad
                        feature["labels"] = (
                            feature["labels"][:last_latent_pos + 1] + 
                            [self.label_pad_token_id] * n_right_pad + 
                            feature["labels"][last_latent_pos + 1:]
                        )
                    
                    if self.end_latent_id is not None:
                        feature["labels"] = [self.label_pad_token_id if tok == self.end_latent_id else label for tok, label in zip(feature["input_ids"], feature["labels"])]
                
                feature["attention_mask"] = [0] * n_tok_pad + feature["attention_mask"]
                if n_right_pad > 0 and i in latent_positions:
                    last_latent_pos = latent_positions[i][-1] + n_tok_pad
                    feature["attention_mask"] = (
                        feature["attention_mask"][:last_latent_pos + 1] + 
                        [0] * n_right_pad + 
                        feature["attention_mask"][last_latent_pos + 1:]
                    )

        return_tensors = "pt" if return_tensors is None else return_tensors

        label_name = "label" if "label" in features[0].keys() else "labels"

        non_label_position_features = [
            {
                k: v
                for k, v in feature.items()
                if k != label_name and k != "position_ids" and k != "cot_index"  
            }
            for feature in features
        ]

        batch = pad_without_fast_tokenizer_warning(
            self.tokenizer,
            non_label_position_features,
            padding=True,  
            pad_to_multiple_of=None,  
            return_tensors=return_tensors,  
        )

        labels = (
            [feature[label_name] for feature in features]
            if label_name in features[0].keys()
            else None
        )
        if labels is not None:
            max_label_length = max(len(l) for l in labels)  
            batch["labels"] = [
                label + [self.label_pad_token_id] * (max_label_length - len(label))
                for label in labels
            ]
            batch["labels"] = torch.tensor(batch["labels"], dtype=torch.int64)  

        position_ids = (
            [feature["position_ids"] for feature in features]
            if "position_ids" in features[0].keys()
            else None
        )
        if position_ids is not None:
            max_pos_length = max(len(l) for l in position_ids)  
            batch["position_ids"] = [
                position_id + [0] * (max_pos_length - len(position_id))  
                for position_id in position_ids
            ]
            batch["position_ids"] = torch.tensor(batch["position_ids"], dtype=torch.int64)  
        

        if self.use_cot and self.cot_storage is not None:

            valid_entries = []
            # Create cot_valid_mask to indicate which samples have valid CoT data
            cot_valid_mask = torch.zeros(len(features), dtype=torch.bool)
            
            for i, f in enumerate(features):
                cot_idx = f.get("cot_index")
                if cot_idx is not None:
                    # Handle both scalar (from HF Dataset) and list format

                    if cot_idx in self.cot_storage:
                        valid_entries.append((i, cot_idx))
                        cot_valid_mask[i] = True
            

            if valid_entries:
                indices, cot_indices = zip(*valid_entries)
                
                tensors = [self.cot_storage[cot_idx] for cot_idx in cot_indices]
                
                padded_block = pad_sequence(tensors, batch_first=True, padding_value=0.0)
                
                if len(indices) == len(features):
                    batch["cot_hidden_states"] = padded_block
                
                else:
                    max_len = padded_block.shape[1]
                    
                    final_tensor = torch.zeros(
                        (len(features), max_len, self.hidden_size), 
                        dtype=torch.float32
                    )
                    
                    final_tensor[list(indices)] = padded_block
                    batch["cot_hidden_states"] = final_tensor
            
            # Always add cot_valid_mask to batch, even if no valid entries
            batch["cot_valid_mask"] = cot_valid_mask

        return batch

class PreferenceSFTDataset(Dataset):
    def __init__(self, user_preference_file, index_file, tokenizer, max_len=2048, sample=-1, test=False, seed=0, category="", dedup=False, use_latent=False):
        """
        SFT dataset that uses user interaction history and preferences from preference file.
        
        Args:
            user_preference_file: Path to JSON file with user preferences (format: {"user": "user_id", "user_preference": ["pref text", ...]})
            index_file: Path to .index.json file mapping item_id to semantic IDs
            tokenizer: Tokenizer for encoding text
            max_len: Maximum sequence length
            sample: Number of samples to use (-1 for all)
            test: Whether this is test mode
            seed: Random seed
            category: Category name for prompts
            dedup: Whether to filter duplicate items
            use_latent: Whether to use latent tokens
        """
        random.seed(seed)
        
        # Load user preferences - handle both JSON and JSONL formats
        with open(user_preference_file, 'r') as f:
            try:
                preference_data = json.load(f)
            except json.JSONDecodeError:
                # Try JSONL format (multiple JSON objects, one per line)
                f.seek(0)
                preference_data = []
                for line in f:
                    line = line.strip()
                    if line:
                        preference_data.append(json.loads(line))
        
        # Handle new flat structure: each item is a separate training sample
        self.training_samples = []
        
        for item in preference_data:
            if item.get('split') == 'train':  # Only process train data
                user_id = item['user']
                preference_text = item.get('user_preference', '')
                context = item.get('context', {})
                history_items = context.get('history_items', [])
                target_item = context.get('target_item')
                
                # Create interaction history by combining history_items and target_item
                interaction_history = history_items + ([target_item] if target_item is not None else [])
                
                # Each item becomes a separate training sample
                self.training_samples.append({
                    'user_id': user_id,
                    'preference_text': preference_text,
                    'interaction_history': interaction_history
                })
        
        # Load index mapping
        with open(index_file, 'r') as f:
            self.indices = json.load(f)
        
        self.tokenizer = Tokenizer(tokenizer)
        self.test = test
        self.max_len = max_len
        self.category = category
        self.dedup = dedup
        
        # Find users with preferences and prepare data
        self.matched_data = self._prepare_preference_data()
        
        if sample > 0 and sample < len(self.matched_data):
            self.matched_data = random.sample(self.matched_data, sample)
        
        self.get_inputs()
    
    def _prepare_preference_data(self):
        """Prepare data directly from training samples"""
        matched_data = []
        
        for sample in self.training_samples:
            interaction_history = sample['interaction_history']
            # Skip samples without sufficient interaction history (need at least 2 items)
            if not interaction_history or len(interaction_history) < 2:
                continue
            
            # Use all items except the last one as input history
            # Use the last item as the target to predict
            input_history = interaction_history[:-1]  # All but last item
            target_item = interaction_history[-1]     # Last item as target
            
            # Create data point from each training sample
            row_dict = {
                'user_id': sample['user_id'],
                'user_preference': sample['preference_text'],
                'input_history': input_history,
                'target_item_id': target_item
            }
            
            matched_data.append(row_dict)
        
        return matched_data
    
    def __len__(self):
        return len(self.matched_data)
    
    def _convert_to_semantic_ids(self, item_ids):
        """Convert item IDs to semantic ID format using index.json"""
        semantic_ids = []
        
        for item_id in item_ids:
            item_id_str = str(item_id)
            if item_id_str in self.indices:
                sids = self.indices[item_id_str]
                if len(sids) >= 3:
                    # Combine the three semantic IDs
                    combined_sid = sids[0] + sids[1] + sids[2]
                    semantic_ids.append(combined_sid)
                else:
                    semantic_ids.append(item_id_str)
            else:
                semantic_ids.append(item_id_str)
        
        return semantic_ids
    
    def get_history_and_preference(self, row_data):
        """Extract and format user history and preference"""
        # Get input history item IDs (all but last item) and convert to semantic IDs
        input_history_ids = row_data['input_history']
        history_semantic_ids = self._convert_to_semantic_ids(input_history_ids)
        
        # Format semantic IDs as a comma-separated string
        history_str = ", ".join(history_semantic_ids)
        
        # Get user preference
        user_preference = row_data['user_preference']
        
        # Get target item semantic ID
        target_item_id = row_data['target_item_id']
        target_semantic_ids = self._convert_to_semantic_ids([target_item_id])
        target_sid = target_semantic_ids[0] if target_semantic_ids else str(target_item_id)
        
        result = {
            "input": f"The user has interacted with items {history_str} in chronological order. Can you analyze the user's preferences and predict the next item?",
            "output": f"### Reasoning:\n{user_preference}\n### Response:\n{target_sid}",
            "history_semantic_ids": history_semantic_ids,
            "user_preference": user_preference,
            "target_sid": target_sid
        }
        return result
    
    def generate_prompt(self, data_point):
        return f"""### User Input: 
{data_point["input"]}

### Response:\n{data_point["output"]}"""
    
    def pre(self, idx):
        instruction = """Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request. 

### Instruction:
Analyze the user's interaction history, provide insights about their preferences, and predict the next item's semantic ID.

"""
        tokens = self.tokenizer.encode(instruction, bos=True, eos=False)
        
        row_data = self.matched_data[idx]
        history_and_pref = self.get_history_and_preference(row_data)
        
        # Skip empty histories or missing targets
        if not history_and_pref['history_semantic_ids'] or not history_and_pref['target_sid']:
            return None
        
        target_output = history_and_pref['output']
        history_and_pref['output'] = ''
        
        prompt = self.generate_prompt(history_and_pref)
        tokens = tokens + self.tokenizer.encode(prompt, bos=False, eos=False)
        attention_mask = [1] * len(tokens)
        
        # Generate position_ids (required for proper KV cache handling in coconut-style processing)
        position_ids = list(range(len(tokens)))
        
        if self.test:
            result = {
                "input_ids": tokens,
                "attention_mask": attention_mask,
            }
            # Only add position_ids when using latent tokens
            if self.use_latent:
                result["position_ids"] = position_ids
            return result
        
        golden_tokens = self.tokenizer.encode(target_output, bos=False, eos=True)
        input_prompt_len = len(tokens)
        tokens = tokens + golden_tokens
        attention_mask = [1] * len(tokens)
        
        # Update position_ids for the full sequence
        position_ids = list(range(len(tokens)))
        
        labels = [-100] * input_prompt_len + tokens[input_prompt_len:]
        
        if len(tokens) >= self.max_len:
            print(f"Sequence length {len(tokens)} exceeds max_len {self.max_len}")
        
        result = {
            "input_ids": tokens[-self.max_len:],
            "attention_mask": attention_mask[-self.max_len:],
            "labels": labels[-self.max_len:],
        }
        
        # Only add position_ids when using latent tokens
        if self.use_latent:
            result["position_ids"] = position_ids[-self.max_len:]
        
        return result
    
    def get_inputs(self):
        inputs = []
        for i in tqdm(range(len(self.matched_data)), mininterval=INTERVAL):
            result = self.pre(i)
            if result is not None:  # Skip None results from empty histories
                inputs.append(result)
        self.inputs = inputs
    
    def get_all(self):
        temp = []
        for i in range(len(self.matched_data)):
            temp.append(self.get_history_and_preference(self.matched_data[i]))
        return temp
    
    def get_inputs_list(self):
        return self.inputs if hasattr(self, 'inputs') else []

    def __getitem__(self, idx):
        if hasattr(self, 'inputs'):
            return self.inputs[idx]
        result = self.pre(idx)
        return result if result is not None else {"input_ids": [], "attention_mask": [], "labels": []}

class UserPreference2sidSFTDataset(Dataset):
    def __init__(self, user_preference_file, index_file, tokenizer, max_len=2048, sample=-1, test=False, seed=0, category="", dedup=False, use_latent=False):
        """
        SFT dataset that uses user interaction history with preferences to predict next item's semantic ID.
        Uses interaction history from preference file, predicts the last item in the sequence.
        
        Args:
            user_preference_file: Path to JSON file with user preferences
            index_file: Path to .index.json file mapping item_id to semantic IDs
            tokenizer: Tokenizer for encoding text
            max_len: Maximum sequence length
            sample: Number of samples to use (-1 for all)
            test: Whether this is test mode
            seed: Random seed
            category: Category name for prompts
            dedup: Whether to filter duplicate items
            use_latent: Whether to use latent tokens
        """
        random.seed(seed)
        
        # Load user preferences - handle both JSON and JSONL formats
        with open(user_preference_file, 'r') as f:
            try:
                preference_data = json.load(f)
            except json.JSONDecodeError:
                # Try JSONL format (multiple JSON objects, one per line)
                f.seek(0)
                preference_data = []
                for line in f:
                    line = line.strip()
                    if line:
                        preference_data.append(json.loads(line))
        
        # Handle new flat structure: each item is a separate training sample
        self.training_samples = []
        
        for item in preference_data:
            if item.get('split') == 'train':  # Only process train data
                user_id = item['user']
                preference_text = item.get('user_preference', '')
                context = item.get('context', {})
                history_items = context.get('history_items', [])
                target_item = context.get('target_item')
                
                # Create interaction history by combining history_items and target_item
                interaction_history = history_items + ([target_item] if target_item is not None else [])
                
                # Each item becomes a separate training sample
                self.training_samples.append({
                    'user_id': user_id,
                    'preference_text': preference_text,
                    'interaction_history': interaction_history
                })
        
        # Load index mapping
        with open(index_file, 'r') as f:
            self.indices = json.load(f)
        
        self.tokenizer = Tokenizer(tokenizer)
        self.test = test
        self.max_len = max_len
        self.category = category
        self.dedup = dedup
        
        # Prepare training data from preference file interaction histories
        self.matched_data = self._prepare_sequence_data()
        
        if sample > 0 and sample < len(self.matched_data):
            self.matched_data = random.sample(self.matched_data, sample)
        
        self.get_inputs()
    
    def _prepare_sequence_data(self):
        """Prepare sequence prediction data from training samples"""
        matched_data = []
        
        for sample in self.training_samples:
            interaction_history = sample['interaction_history']
            
            # Skip samples without sufficient interaction history (need at least 2 items)
            if not interaction_history or len(interaction_history) < 2:
                continue
            
            # Use all items except the last one as input history
            # Use the last item as the target to predict
            input_history = interaction_history[:-1]  # All but last item
            target_item = interaction_history[-1]     # Last item as target
            
            row_dict = {
                'user_id': sample['user_id'],
                'user_preference': sample['preference_text'],
                'input_history': input_history,
                'target_item_id': target_item
            }
            
            matched_data.append(row_dict)
        
        return matched_data
    
    def __len__(self):
        return len(self.matched_data)
    
    def _convert_to_semantic_ids(self, item_ids):
        """Convert item IDs to semantic ID format using index.json"""
        semantic_ids = []
        
        for item_id in item_ids:
            item_id_str = str(item_id)
            if item_id_str in self.indices:
                sids = self.indices[item_id_str]
                if len(sids) >= 3:
                    # Combine the three semantic IDs
                    combined_sid = sids[0] + sids[1] + sids[2]
                    semantic_ids.append(combined_sid)
                else:
                    semantic_ids.append(item_id_str)
            else:
                semantic_ids.append(item_id_str)
        
        return semantic_ids
    
    def get_input_and_target(self, row_data):
        """Extract and format user history, preference, and target item"""
        # Get input history item IDs and convert to semantic IDs
        input_history_ids = row_data['input_history']
        history_semantic_ids = self._convert_to_semantic_ids(input_history_ids)
        
        # Format semantic IDs as a comma-separated string
        history_str = ", ".join(history_semantic_ids)
        
        # Get user preference
        user_preference = row_data['user_preference']
        
        # Get target item semantic ID
        target_item_id = row_data['target_item_id']
        target_semantic_ids = self._convert_to_semantic_ids([target_item_id])
        target_sid = target_semantic_ids[0] if target_semantic_ids else str(target_item_id)
        
        return {
            "input": f"The user has interacted with items {history_str} in chronological order. Can you analyze the user's preferences?\n### Reasoning:\n{user_preference}\nCan you predict the next possible item that the user may expect?",
            "output": target_sid,
            "history_semantic_ids": history_semantic_ids,
            "user_preference": user_preference,
            "target_sid": target_sid
        }
    
    def generate_prompt(self, data_point):
        return f"""### User Input: 
{data_point["input"]}

### Response:\n{data_point["output"]}"""
    
    def pre(self, idx):
        instruction = """Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request. 

### Instruction:
Based on the user interaction history and preference analysis, predict the next item's semantic ID.

"""
        tokens = self.tokenizer.encode(instruction, bos=True, eos=False)
        
        row_data = self.matched_data[idx]
        input_and_target = self.get_input_and_target(row_data)
        
        # Skip empty histories or missing targets
        if not input_and_target['history_semantic_ids'] or not input_and_target['target_sid']:
            return None
        
        target_output = input_and_target['output']
        input_and_target['output'] = ''
        
        prompt = self.generate_prompt(input_and_target)
        tokens = tokens + self.tokenizer.encode(prompt, bos=False, eos=False)
        attention_mask = [1] * len(tokens)
        
        # Generate position_ids (required for proper KV cache handling in coconut-style processing)
        position_ids = list(range(len(tokens)))
        
        if self.test:
            result = {
                "input_ids": tokens,
                "attention_mask": attention_mask,
            }
            # Only add position_ids when using latent tokens
            if self.use_latent:
                result["position_ids"] = position_ids
            return result
        
        golden_tokens = self.tokenizer.encode(target_output + '\n', bos=False, eos=True)
        input_prompt_len = len(tokens)
        tokens = tokens + golden_tokens
        attention_mask = [1] * len(tokens)
        
        # Update position_ids for the full sequence
        position_ids = list(range(len(tokens)))
        
        labels = [-100] * input_prompt_len + tokens[input_prompt_len:]
        
        if len(tokens) >= self.max_len:
            print(f"Sequence length {len(tokens)} exceeds max_len {self.max_len}")
        
        result = {
            "input_ids": tokens[-self.max_len:],
            "attention_mask": attention_mask[-self.max_len:],
            "labels": labels[-self.max_len:],
        }
        
        # Only add position_ids when using latent tokens
        if self.use_latent:
            result["position_ids"] = position_ids[-self.max_len:]
        
        return result
    
    def get_inputs(self):
        inputs = []
        for i in tqdm(range(len(self.matched_data)), mininterval=INTERVAL):
            result = self.pre(i)
            if result is not None:  # Skip None results from empty histories or missing targets
                inputs.append(result)
        self.inputs = inputs
    
    def get_all(self):
        temp = []
        for i in range(len(self.matched_data)):
            temp.append(self.get_input_and_target(self.matched_data[i]))
        return temp
    
    def get_inputs_list(self):
        return self.inputs if hasattr(self, 'inputs') else []

    def __getitem__(self, idx):
        if hasattr(self, 'inputs'):
            return self.inputs[idx]
        result = self.pre(idx)
        return result if result is not None else {"input_ids": [], "attention_mask": [], "labels": []}
