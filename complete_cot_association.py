#!/usr/bin/env python3

import json
import pandas as pd
from pathlib import Path
import ast
import os
import argparse
import re
from typing import Dict, List, Optional, Tuple

default_csv_path = 'data/Amazon/Beauty/train/Beauty_5_2016-10-2018-11.csv'
default_jsonl_path = 'data/Amazon/Beauty/cot_associated/result.jsonl'
default_inter_json_path = 'data/Amazon/Beauty/Beauty.inter.json'
default_output_dir = 'data/Amazon/Beauty/cot_associated'

def parse_args():
    parser = argparse.ArgumentParser(description='Complete COT association with CSV training samples')
    parser.add_argument('--csv_path', type=str, default=default_csv_path,
                        help='Path to the CSV training samples file')
    parser.add_argument('--jsonl_path', type=str, default=default_jsonl_path,
                        help='Path to the JSONL COT data file')
    parser.add_argument('--inter_json_path', type=str, default=default_inter_json_path,
                        help='Path to the inter.json file containing user sequences')
    parser.add_argument('--output_dir', type=str, default=default_output_dir,
                        help='Directory to save the enhanced training data')
    parser.add_argument('--show_matches', type=int, default=3,
                        help='Number of matching examples to show during processing')
    parser.add_argument('--output_filename', type=str, default='enhanced_cot_beauty_training_data.csv',
                        help='Filename for the enhanced training data')
    parser.add_argument('--tail_discard', type=int, default=2,
                        help='Number of tail interactions to discard (same as construct_cot.py)')
    return parser.parse_args()

def load_inter_json(inter_json_path: str) -> Dict[str, List[int]]:
    """Load inter.json file to get complete interaction sequences for each user"""
    with open(inter_json_path, 'r', encoding='utf-8') as f:
        inter_data = json.load(f)
    return {k: v for k, v in inter_data.items()}

def build_jsonl_index(jsonl_path: str) -> Dict[Tuple[str, int, int], Dict]:
    """Build index for JSONL file for fast lookup
    
    Index key format: (user_id, target_index, history_length)
    Value: complete JSONL sample data
    """
    index = {}
    with open(jsonl_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                sample = json.loads(line)
                key = (
                    sample.get('user_id'),
                    sample.get('target_index'),
                    sample.get('history_length')
                )
                index[key] = sample
            except json.JSONDecodeError:
                continue
    return index

def delete_step4(response): 
    """Delete content after Step 4 using regex""" 
    match = re.search(r'^(.*?)\s*Step 4', response, re.DOTALL) 
    if match: 
        return match.group(1).strip() + '.' 
    return response

def main():
    args = parse_args()
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    print('=' * 60)
    print('COMPLETE COT-CSV ASSOCIATION DEMONSTRATION')
    print('=' * 60)
    
    print('\n1. Loading datasets...')
    
    beauty_df = pd.read_csv(args.csv_path)
    print(f'   Loaded {len(beauty_df)} CSV training samples')
    
    if 'csv_index' not in beauty_df.columns:
        beauty_df['csv_index'] = range(len(beauty_df))
        print(f'   Created standard csv_index for {len(beauty_df)} CSV samples')
        
        backup_path = args.csv_path + '.bak'
        if os.path.exists(args.csv_path):
            os.rename(args.csv_path, backup_path)
            print(f'   Created backup of original CSV to: {backup_path}')
        
        beauty_df.to_csv(args.csv_path, index=False)
        print(f'   Updated original CSV with fixed index: {args.csv_path}')
    
    user_sequences = load_inter_json(args.inter_json_path)
    print(f'   Loaded complete sequences for {len(user_sequences)} users')
    
    jsonl_index = build_jsonl_index(args.jsonl_path)
    print(f'   Built index for {len(jsonl_index)} JSONL samples')
    
    print('\n2. Performing association...')
    
    enhanced_data = []
    matched_samples = 0
    
    from tqdm import tqdm
    for csv_idx, csv_row in tqdm(beauty_df.iterrows(), total=len(beauty_df), desc="Processing CSV samples"):
        try:
            csv_user_id = csv_row['user_id']
            user_id = csv_user_id[1:]
            item_id_list_str = csv_row['history_item_id']
            target_item = csv_row['item_id']
            
            item_id_list = ast.literal_eval(item_id_list_str)
            history_length = len(item_id_list)
            
            if user_id not in user_sequences:
                continue
            
            full_sequence = user_sequences[user_id]
            trimmed_sequence = full_sequence[:-args.tail_discard] if args.tail_discard > 0 else full_sequence[:]
            
            try:
                target_index = trimmed_sequence.index(target_item)
            except ValueError:
                continue
            
            expected_history = trimmed_sequence[target_index - history_length:target_index]
            if item_id_list != expected_history:
                continue
            
            key = (str(user_id), target_index, history_length)
            jsonl_sample = jsonl_index.get(key)
            
            if not jsonl_sample:
                continue
            
            matched_samples += 1
            
            cot_index = matched_samples
            
            assistant_response = delete_step4(jsonl_sample['assistant_response'])
            
            enhanced_record = {
                'user_id': csv_row['user_id'],
                'csv_history_item_titles': csv_row['history_item_title'],
                'csv_history_item_ids': csv_row['history_item_id'],
                'csv_history_item_sids': csv_row['history_item_sid'],
                'csv_target_item_title': csv_row['item_title'],
                'csv_target_item_id': csv_row['item_id'],
                'csv_target_item_sid': csv_row['item_sid'],
                
                'cot_user_prompt': jsonl_sample['user_prompt'],
                'cot_gpt_response': assistant_response,
                
                'csv_index': csv_row['csv_index'],
                'cot_index': cot_index,
                'cot_recommended_sid': csv_row['item_sid'],
                'target_index': target_index,
                'history_length': history_length
            }
            
            enhanced_data.append(enhanced_record)
            
            if matched_samples <= args.show_matches:
                print(f'\n   === MATCH #{matched_samples} ===')
                print(f'   CSV Sample Index: {csv_row["csv_index"]} (use this index to look up in the final CSV)')
                print(f'   User ID: {user_id}')
                print(f'   Target Index: {target_index}')
                print(f'   History Length: {history_length}')
                print(f'   Target Item: {target_item}')
                print(f'   CSV Target Item: {csv_row["item_title"]}')
                print(f'\n   Match evidence:')
                print(f'   1. User ID matched: {user_id}')
                print(f'   2. History length matched: {history_length}')
                print(f'   3. Target item position matched: {target_index}')
                print(f'   4. History sequence match verification:')
                print(f'      CSV history item IDs: {item_id_list[:3]}...')
                print(f'      Expected history item IDs: {expected_history[:3]}...')
                print(f'      Sequence consistency: {item_id_list == expected_history}')
                print(f'\n   JSONL User Prompt snippet: {jsonl_sample["user_prompt"][:500]}...')
                print(f'   JSONL Assistant Response snippet: {jsonl_sample["assistant_response"][:500]}...')
        
        except Exception as e:
            if csv_idx < 10:
                print(f'   Error processing CSV {csv_idx}: {e}')
            continue
    
    print(f'\n3. Processed {len(beauty_df)} CSV samples')
    print(f'   Matched {matched_samples} samples with COT reasoning')
    
    print('\n4. Saving results...')
    
    if not enhanced_data:
        print('   No matches found!')
        return
    
    enhanced_df = pd.DataFrame(enhanced_data)
    print(f'   Generated {len(enhanced_df)} enhanced training records')
    
    output_file = os.path.join(args.output_dir, args.output_filename)
    enhanced_df.to_csv(output_file, index=False)
    print(f'   Enhanced training data saved to: {output_file}')
    
    matched_csv_indices = enhanced_df['csv_index'].tolist()
    matched_original_df = beauty_df[beauty_df['csv_index'].isin(matched_csv_indices)]
    
    csv_dir = os.path.dirname(args.csv_path)
    csv_filename = os.path.basename(args.csv_path)
    csv_name, csv_ext = os.path.splitext(csv_filename)
    matched_csv_filename = f'{csv_name}_matched{csv_ext}'
    matched_csv_path = os.path.join(csv_dir, matched_csv_filename)
    
    matched_original_df.to_csv(matched_csv_path, index=False)
    print(f'   Matched original CSV samples saved to: {matched_csv_path}')
    
    print('\n5. Enhanced Data Statistics:')
    print(f'   Total matched samples: {matched_samples}')
    print(f'   Unique CSV samples used: {enhanced_df["csv_index"].nunique()}')
    print(f'   Matching rate: {matched_samples / len(beauty_df):.2%}')
    
    print('\n' + '=' * 60)
    print('ASSOCIATION COMPLETE!')
    print('\nEnhanced training data includes:')
    print('   - CSV sample historical context (titles, IDs, SIDs)')
    print('   - CSV sample target item (ground truth)')
    print('   - COT reasoning process (user prompt and assistant response)')
    print('   - Matching metadata for verification')
    print('=' * 60)

if __name__ == '__main__':
    main()