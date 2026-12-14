import pandas as pd
import torch
import json
import os
import argparse
from llama_index.core.node_parser import SemanticSplitterNodeParser
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.core import Document
from transformers import AutoModelForCausalLM, AutoTokenizer
import tqdm
os.environ['HF_ENDPOINT'] = 'https://huggingface.co'

def parse_args():
    parser = argparse.ArgumentParser(description='COT Semantic Segmentation and Hidden State Extraction')
    parser.add_argument('--cot_csv_path', type=str, default='data/Amazon/Beauty/cot_associated/enhanced_cot_beauty_training_data.csv',
                        help='Path to the COT associated CSV file')
    parser.add_argument('--model_name', type=str, default='Qwen3-0.6B',
                        help='Name or path of the pre-trained language model')
    parser.add_argument('--embed_model_name', type=str, default='bge-small-en-v1.5',
                        help='Name of the embedding model for semantic segmentation')
    parser.add_argument('--output_path', type=str, default='data/Amazon/Beauty/cot_split_hidden_states/cot_split_hidden_states_simple',
                        help='Path to save the results (without extension)')
    parser.add_argument('--output_format', type=str, default='parquet', choices=['json', 'parquet', 'both'],
                        help='Output format (json, parquet, or both)')
    parser.add_argument('--with_original', action='store_true',
                        help='If specified, merge results with original CSV and save as complete Parquet file')
    parser.add_argument('--batch_size', type=int, default=8,
                        help='Batch size for processing')
    parser.add_argument('--sample_limit', type=int, default=None,
                        help='Limit the number of samples to process (for testing)')
    return parser.parse_args()

def read_cot_data(csv_path, sample_limit=None):
    """Read and process COT data, preserving association fields"""
    print(f"Reading COT data from {csv_path}...")
    df = pd.read_csv(csv_path)
    
    cot_data = []
    for idx, row in df.iterrows():
        text = row['cot_gpt_response']
        
        if '<think>' in text:
            cot_text = text.split('<think>')[1].split('</think>')[0]
        else:
            cot_text = text
        
        cot_data.append({
            'cot_text': cot_text.strip(),
            'cot_index': row['cot_index'],
            'csv_index': row['csv_index'],
            'user_id': row['user_id'],
            'csv_target_item_sid': row['csv_target_item_sid'],
            'cot_recommended_sid': row['cot_recommended_sid'],
            'original_row': row.to_dict()
        })
    
    if sample_limit is not None:
        cot_data = cot_data[:sample_limit]
    
    print(f"Read {len(cot_data)} COT samples with associated metadata")
    return cot_data

def perform_semantic_segmentation(cot_data, embed_model_name="BAAI/bge-small-en-v1.5"):
    print(f"Loading embedding model: {embed_model_name}...")
    embed_model = HuggingFaceEmbedding(model_name=embed_model_name)
    
    splitter = SemanticSplitterNodeParser(
        embed_model=embed_model,
        buffer_size=2,
        breakpoint_percentile_threshold=80 
    )
    
    processed_data = []
    
    print("Starting segmentation...")
    for data_item in tqdm.tqdm(cot_data, desc="Segmenting"):
        original_text = data_item.get('cot_text', "")
        
        if not original_text:
            continue

        try:
            nodes = splitter.get_nodes_from_documents([Document(text=original_text)])
            segments = [node.text for node in nodes]
            
            separator = "\n" 
            clean_text = separator.join(segments)
            
            positions = []
            current_pos = 0
            for segment in segments:
                current_pos += len(segment)
                pos_to_add = min(current_pos - 1, len(clean_text) - 1)
                positions.append(pos_to_add)
                if segment != segments[-1]:
                    current_pos += len(separator)
            

            processed_data.append({
                **data_item,
                'cot_text': clean_text,
                'segments': segments,
                'segment_positions': positions
            })
            
        except Exception as e:
            print(f"Error: {e}")
            processed_data.append({
                **data_item,
                'segments': [original_text],
                'segment_positions': [0, len(original_text)]
            })
            
    return processed_data

def load_llm_model(model_name_or_path="gpt2"):
    """Load pre-trained language model"""
    print(f"Loading LLM model: {model_name_or_path}...")
    

    tokenizer = AutoTokenizer.from_pretrained(
        model_name_or_path,
        trust_remote_code=True
    )
    
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id
    
    tokenizer.padding_side = "left"
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    if device.type == "cuda":
        torch_dtype = torch.float16
    else:
        torch_dtype = torch.float32
    
    print(f"Selected dtype: {torch_dtype}")
    
    model = AutoModelForCausalLM.from_pretrained(
        model_name_or_path,
        trust_remote_code=True,
        output_hidden_states=True,
        dtype=torch_dtype,
    )
    
    model.to(device)
    print(f"Model loaded on {device}")
    print(f"Model dtype: {model.dtype}")
    print(f"Tokenizer padding side: {tokenizer.padding_side}")
    
    return model, tokenizer, device

def find_split_point_tokens(text, split_positions, tokenizer):
    """Find token indices corresponding to split points
    
    Use tokenizer encode_plus for accurate token positions, avoiding manual calculation errors.
    Handles BOS and other special tokens, providing offset_mapping for precise locations.
    """
    encoding = tokenizer.encode_plus(
        text,
        return_tensors=None,
        return_offsets_mapping=True,
        add_special_tokens=True
    )
    
    token_ids = encoding['input_ids']
    offset_mapping = encoding['offset_mapping']
    
    tokens = tokenizer.convert_ids_to_tokens(token_ids)
    
    split_token_indices = []
    current_token_idx = 0
    
    for split_pos in split_positions:
        while current_token_idx < len(offset_mapping):
            start, end = offset_mapping[current_token_idx]
            if end >= split_pos:
                split_token_indices.append(current_token_idx)
                break
            current_token_idx += 1
        
        if current_token_idx >= len(offset_mapping):
            split_token_indices.append(len(offset_mapping) - 1)
            break
    
    return split_token_indices, tokens

def extract_split_point_hidden_states(model, tokenizer, text, split_positions, device):
    """Extract last hidden states at split points
    
    Supports single and batch inputs:
    - Single text/positions returns a single result list
    - Lists of texts/positions returns a list of result lists
    
    Logic:
    - Multiple segments: extract all split point hidden states + last token hidden state
    - Single segment: extract only the last token hidden state
    - Ensures at least one hidden state per text
    """
    is_batch = isinstance(text, list)
    
    if not is_batch:
        split_token_indices, tokens = find_split_point_tokens(text, split_positions, tokenizer)
        
        inputs = tokenizer(text, return_tensors="pt", padding=True, truncation=True)
        inputs = {k: v.to(device) for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = model(**inputs)
        
        last_hidden_states = outputs.hidden_states[-1]
        
        split_hidden_states = []
        
        extracted_indices = set()
        
        if split_token_indices:
            for idx in split_token_indices:
                if idx < last_hidden_states.shape[1]:
                    hidden_state = last_hidden_states[0, idx, :].cpu().numpy().tolist()
                    split_hidden_states.append({
                        "token_index": idx,
                        "token": tokens[idx] if idx < len(tokens) else "<out_of_range>",
                        "hidden_state": hidden_state
                    })
                    extracted_indices.add(idx)
        
        seq_len = last_hidden_states.shape[1]
        if seq_len > 0:
            idx = seq_len - 1
            if idx not in extracted_indices:
                hidden_state = last_hidden_states[0, idx, :].cpu().numpy().tolist()
                split_hidden_states.append({
                    "token_index": idx,
                    "token": tokens[idx] if idx < len(tokens) else "<out_of_range>",
                    "hidden_state": hidden_state
                })
        
        return split_hidden_states
    else:
        batch_size = len(text)
        all_split_hidden_states = []
        
        all_split_token_indices = []
        all_tokens = []
        
        for i in range(batch_size):
            split_token_indices, tokens = find_split_point_tokens(text[i], split_positions[i], tokenizer)
            all_split_token_indices.append(split_token_indices)
            all_tokens.append(tokens)
        
        inputs = tokenizer(text, return_tensors="pt", padding=True, truncation=True)
        inputs = {k: v.to(device) for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = model(**inputs)
        
        last_hidden_states = outputs.hidden_states[-1]

        # Left padding pushes each sample's real tokens to the right, so real token j sits at
        # physical column j + pad_i. split_token_indices are unpadded indices and must be
        # shifted by the sample's own pad width to index the padded hidden states.
        pad_offsets = []
        if 'attention_mask' in inputs:
            own_lens = inputs['attention_mask'].sum(dim=1)
            pad_offsets = (last_hidden_states.shape[1] - own_lens).tolist()
        else:
            pad_offsets = [0] * batch_size

        for i in range(batch_size):
            split_token_indices = all_split_token_indices[i]
            tokens = all_tokens[i]
            split_hidden_states = []
            pad_i = int(pad_offsets[i])

            extracted_indices = set()
            
            if split_token_indices:
                for idx in split_token_indices:
                    col = idx + pad_i
                    if col < last_hidden_states.shape[1]:
                        hidden_state = last_hidden_states[i, col, :].cpu().numpy().tolist()
                        split_hidden_states.append({
                            "token_index": idx,
                            "token": tokens[idx] if idx < len(tokens) else "<out_of_range>",
                            "hidden_state": hidden_state
                        })
                        extracted_indices.add(idx)

            seq_len = last_hidden_states.shape[1]
            if seq_len > 0:
                # Under left padding the last column is always this sample's own final token,
                # so the column index stays as is; only the recorded token_index is converted
                # back to the unpadded index.
                col = seq_len - 1
                idx = col - pad_i
                if idx not in extracted_indices:
                    hidden_state = last_hidden_states[i, col, :].cpu().numpy().tolist()
                    split_hidden_states.append({
                        "token_index": idx,
                        "token": tokens[idx] if idx < len(tokens) else "<out_of_range>",
                        "hidden_state": hidden_state
                    })
            
            all_split_hidden_states.append(split_hidden_states)
        
        return all_split_hidden_states

def save_results(processed_data, output_path, output_format='parquet', cot_csv_path=None, with_original=False):
    """Save results to specified format, including all association fields"""
    print(f"Saving results with format: {output_format}...")
    
    output_dir = os.path.dirname(output_path)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)
    
    results = []
    for item in processed_data:
        result = {
            "cot_index": item["cot_index"],
            "csv_index": item["csv_index"],
            "user_id": item["user_id"],
            "csv_target_item_sid": item["csv_target_item_sid"],
            "cot_recommended_sid": item["cot_recommended_sid"],
            
            "original_cot_text": item["cot_text"],
            "segments": item["segments"],
            "segment_positions": item["segment_positions"],
            "split_point_hidden_states": item["split_point_hidden_states"],
            "num_segments": len(item["segments"]),
            "num_split_points": len(item["split_point_hidden_states"])
        }
        results.append(result)
    
    if output_format in ['json', 'both']:
        json_path = f"{output_path}.json"
        print(f"Saving to JSON: {json_path}")
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
    
    if output_format in ['parquet', 'both']:
        parquet_path = f"{output_path}.parquet"
        print(f"Saving to Parquet: {parquet_path}")
        
        expanded_data = []
        
        for result in results:
            base_info = {
                "cot_index": result["cot_index"],
                "csv_index": result["csv_index"],
                "user_id": result["user_id"],
                "csv_target_item_sid": result["csv_target_item_sid"],
                "cot_recommended_sid": result["cot_recommended_sid"],
                
                "original_cot_text": result["original_cot_text"],
                "segments": result["segments"],
                "segment_positions": result["segment_positions"],
                "num_segments": result["num_segments"],
                "num_split_points": result["num_split_points"]
            }
            
            if result["split_point_hidden_states"]:
                for i, hidden_state_info in enumerate(result["split_point_hidden_states"]):
                    if hidden_state_info["hidden_state"] is not None:
                        row = base_info.copy()
                        row.update({
                            "split_point_index": i,
                            "token_index": hidden_state_info["token_index"],
                            "token": hidden_state_info["token"],
                            "hidden_state": hidden_state_info["hidden_state"]
                        })
                        expanded_data.append(row)
        
        df = pd.DataFrame(expanded_data)
        df.to_parquet(parquet_path, index=False, compression='snappy')
    
    if with_original and cot_csv_path is not None:
        print(f"\nMerging results with original CSV data...")
        
        original_df = pd.read_csv(cot_csv_path)
        
        results_df = pd.DataFrame(results)
        
        merged_df = original_df.merge(
            results_df, 
            on=['cot_index', 'csv_index'], 
            how='left',
            suffixes=('', '_processed')
        )
        
        full_parquet_path = f"{output_path}_full.parquet"
        print(f"Saving complete merged data to: {full_parquet_path}")
        merged_df.to_parquet(full_parquet_path, index=False, compression='snappy')
        
        print(f"Complete merged data saved successfully!")
    
    print(f"Results saved successfully")

def main():
    args = parse_args()
    
    cot_data = read_cot_data(args.cot_csv_path, args.sample_limit)
    
    cache_file = f"{args.output_path}.seg_cache.json"
    if os.path.exists(cache_file):
        print(f"Found cached semantic segmentation results. Loading from {cache_file}...")
        with open(cache_file, 'r', encoding='utf-8') as f:
            processed_data = json.load(f)
        print(f"Loaded cached results successfully!")
    else:
        processed_data = perform_semantic_segmentation(cot_data, args.embed_model_name)
        print(f"Saving semantic segmentation results to cache: {cache_file}")
        os.makedirs(os.path.dirname(cache_file), exist_ok=True)
        with open(cache_file, 'w', encoding='utf-8') as f:
            json.dump(processed_data, f, ensure_ascii=False, indent=2)
        print(f"Cache saved successfully!")
    
    model, tokenizer, device = load_llm_model(args.model_name)
    
    print("Extracting split point hidden states...")
    
    total_samples = len(processed_data)
    batch_size = args.batch_size
    
    for batch_start in tqdm.tqdm(range(0, total_samples, batch_size), desc="Extracting hidden states"):
        batch_end = min(batch_start + batch_size, total_samples)
        batch_data = processed_data[batch_start:batch_end]
        
        try:
            if batch_size == 1:
                data_item = batch_data[0]
                text = data_item['cot_text']
                positions = data_item['segment_positions']
                hidden_states = extract_split_point_hidden_states(model, tokenizer, text, positions, device)
                data_item['split_point_hidden_states'] = hidden_states
            else:
                texts = [item['cot_text'] for item in batch_data]
                positions_list = [item['segment_positions'] for item in batch_data]
                
                batch_hidden_states = extract_split_point_hidden_states(model, tokenizer, texts, positions_list, device)
                
                for i, data_item in enumerate(batch_data):
                    data_item['split_point_hidden_states'] = batch_hidden_states[i]
        except Exception as e:
            for i, data_item in enumerate(batch_data):
                sample_idx = batch_start + i
                print(f"Error extracting hidden states for sample {sample_idx}: {e}")
                data_item['split_point_hidden_states'] = []
    
    save_results(processed_data, args.output_path, args.output_format, args.cot_csv_path, args.with_original)
    
    print("Processing complete!")
    
    total_samples = len(processed_data)
    total_segments = sum(len(item['segments']) for item in processed_data)
    total_hidden_states = sum(len(item['split_point_hidden_states']) for item in processed_data)
    
    print(f"\nStatistics:")
    print(f"- Total samples processed: {total_samples}")
    print(f"- Average segments per sample: {total_segments / total_samples:.2f}")
    print(f"- Average hidden states per sample: {total_hidden_states / total_samples:.2f}")

if __name__ == "__main__":
    main()