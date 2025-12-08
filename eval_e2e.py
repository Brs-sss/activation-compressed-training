"""
End-to-end evaluation script for TriviaQA, HotpotQA, and WikiMQA datasets.

Usage:
    python eval_e2e.py --dataset <triviaqa|hotpotqa|wikimqa> --model_path <path>
    
    Required arguments:
        --dataset: Dataset to evaluate on (triviaqa, hotpotqa, or wikimqa)
        --model_path: Path to model or HuggingFace model identifier
    
    Optional arguments:
        --max_samples: Number of samples to evaluate (default: 200)
        --max_gen_len: Maximum generation length in tokens (default: 10)
        --verbose: Print detailed output for each sample
        --dataset_path: Custom dataset directory path
        --tokenizer_path: Custom tokenizer path (defaults to model_path)
    
    Examples:
        python eval_e2e.py --dataset triviaqa --model_path meta-llama/Llama-3.1-8B-Instruct
        python eval_e2e.py --dataset hotpotqa --model_path ./models/my_model --max_samples 100
    
    Results are saved to: results_{dataset}_{timestamp}.csv
    Note: You must implement your own model loading and generation function.
"""

import os
import json
import re
import string
import collections
import csv
import datetime
from tqdm import tqdm
from transformers import AutoTokenizer
from datasets import load_dataset
import argparse
from typing import List, Dict, Any, Optional
import torch
from transformers import AutoModelForCausalLM
from peft import PeftModel


def normalize_answer(s):
    """Normalize answer string by removing articles, punctuation, and normalizing whitespace."""
    def remove_articles(text):
        return re.sub(r"\b(a|an|the)\b", " ", text)
    def white_space_fix(text):
        return " ".join(text.split())
    def remove_punc(text):
        exclude = set(string.punctuation)
        return "".join(ch for ch in text if ch not in exclude)
    return white_space_fix(remove_articles(remove_punc(s.lower())))


def compute_f1(a_pred: str, a_gold: str, tokenizer) -> float:
    """Compute F1 score between predicted and gold answers using tokenizer-based token matching."""
    gold_toks = tokenizer.encode(normalize_answer(a_gold))[1:]  # Skip BOS token
    pred_toks = tokenizer.encode(normalize_answer(a_pred))[1:]  # Skip BOS token
    
    common = collections.Counter(gold_toks) & collections.Counter(pred_toks)
    num_same = sum(common.values())
    
    if len(gold_toks) == 0 or len(pred_toks) == 0:
        return int(gold_toks == pred_toks)
    
    if num_same == 0:
        return 0.0
    
    precision = 1.0 * num_same / len(pred_toks)
    recall = 1.0 * num_same / len(gold_toks)
    return (2 * precision * recall) / (precision + recall)


def _load_from_dir(dataset_path: str, max_samples: Optional[int] = None) -> List[Dict[str, Any]]:
    """Helper function to load samples from directory structure."""
    contexts_dir = os.path.join(dataset_path, "contexts")
    questions_dir = os.path.join(dataset_path, "questions")
    answers_dir = os.path.join(dataset_path, "answers")
    
    if not all(os.path.exists(d) for d in [contexts_dir, questions_dir, answers_dir]):
        raise ValueError(f"Dataset path {dataset_path} does not contain required subdirectories")
    
    indices = sorted([int(f.replace('.json', '')) for f in os.listdir(questions_dir) if f.endswith('.json')])
    if max_samples:
        indices = indices[:max_samples]
    
    samples = []
    for idx in indices:
        q_file = os.path.join(questions_dir, f"{idx}.json")
        a_file = os.path.join(answers_dir, f"{idx}.json")
        c_file = os.path.join(contexts_dir, f"{idx}.json")
        
        if not all(os.path.exists(f) for f in [q_file, a_file, c_file]):
            continue
        
        question = json.load(open(q_file))["question"]
        answers = json.load(open(a_file))["answer"]
        context = json.load(open(c_file))["context"]
        
        # Format context
        if isinstance(context, list):
            if context and isinstance(context[0], tuple):
                context = ' '.join([' '.join(item[1]) for item in context])
            elif context and isinstance(context[0], dict):
                context = "".join([f"{ctx['title']}\n\n{ctx['text']}\n\n" for ctx in context])
            else:
                context = " ".join(context)
        
        samples.append({'question': question, 'answers': answers, 'context': str(context)})
    
    return samples


def prepare_triviaqa_dataset(base_dir: str = "datasets", split: str = 'validation', max_context_length: Optional[int] = None):
    """Prepare TriviaQA dataset by downloading from HuggingFace if not already present."""
    dataset_dir = os.path.join(base_dir, "triviaqa")
    contexts_dir = os.path.join(dataset_dir, "contexts")
    questions_dir = os.path.join(dataset_dir, "questions")
    answers_dir = os.path.join(dataset_dir, "answers")
    
    if (os.path.exists(contexts_dir) and os.path.exists(questions_dir) and 
        os.path.exists(answers_dir) and len(os.listdir(questions_dir)) > 0):
        print(f"TriviaQA dataset already exists at {dataset_dir}, skipping download.")
        return dataset_dir
    
    print(f"Downloading TriviaQA dataset from HuggingFace...")
    os.makedirs(dataset_dir, exist_ok=True)
    os.makedirs(contexts_dir, exist_ok=True)
    os.makedirs(questions_dir, exist_ok=True)
    os.makedirs(answers_dir, exist_ok=True)
    
    samples_hf = load_dataset("mandarjoshi/trivia_qa", 'rc.wikipedia', split=split)
    sample_indices = []
    filtered_count = 0
    
    for i, sample in tqdm(enumerate(samples_hf), desc="Saving TriviaQA samples"):
        context = sample["entity_pages"]["wiki_context"]
        context_str = " ".join(context) if isinstance(context, list) else context
        
        if max_context_length is not None and len(context_str) > max_context_length:
            filtered_count += 1
            continue
        
        sample_indices.append(i)
        question = sample["question"]
        answers = sample["answer"]['normalized_aliases']
        
        json.dump({"question": question}, open(os.path.join(questions_dir, f"{i}.json"), 'w'))
        json.dump({"answer": answers}, open(os.path.join(answers_dir, f"{i}.json"), 'w'))
        json.dump({"context": context}, open(os.path.join(contexts_dir, f"{i}.json"), 'w'))
    
    msg = f"TriviaQA dataset prepared: {len(sample_indices)} samples saved"
    if filtered_count > 0:
        msg += f" (filtered out {filtered_count} samples with context > {max_context_length} chars)"
    print(msg)
    return dataset_dir


def prepare_hotpotqa_dataset(base_dir: str = "datasets", split: str = 'test'):
    """Prepare HotpotQA dataset by downloading from LongBench if not already present."""
    dataset_dir = os.path.join(base_dir, "hotpot")
    contexts_dir = os.path.join(dataset_dir, "contexts")
    questions_dir = os.path.join(dataset_dir, "questions")
    answers_dir = os.path.join(dataset_dir, "answers")
    
    if (os.path.exists(contexts_dir) and os.path.exists(questions_dir) and 
        os.path.exists(answers_dir) and len(os.listdir(questions_dir)) > 0):
        print(f"HotpotQA dataset already exists at {dataset_dir}, skipping download.")
        return dataset_dir
    
    print(f"Downloading HotpotQA dataset from LongBench (HuggingFace)...")
    os.makedirs(dataset_dir, exist_ok=True)
    os.makedirs(contexts_dir, exist_ok=True)
    os.makedirs(questions_dir, exist_ok=True)
    os.makedirs(answers_dir, exist_ok=True)
    
    samples_hf = load_dataset('THUDM/LongBench', 'hotpotqa', split=split, trust_remote_code=True)
    sample_indices = []
    
    for i, sample in tqdm(enumerate(samples_hf), desc="Saving HotpotQA samples"):
        question = sample["input"]
        answer = sample["answers"][0] if isinstance(sample["answers"], list) else sample["answers"]
        context = sample["context"]
        
        sample_indices.append(i)
        json.dump({"question": question}, open(os.path.join(questions_dir, f"{i}.json"), 'w'))
        json.dump({"answer": [answer]}, open(os.path.join(answers_dir, f"{i}.json"), 'w'))
        json.dump({"context": context}, open(os.path.join(contexts_dir, f"{i}.json"), 'w'))
    
    print(f"HotpotQA dataset prepared: {len(sample_indices)} samples saved to {dataset_dir}")
    return dataset_dir


def prepare_wikimqa_dataset(base_dir: str = "datasets", split: str = 'test'):
    """Prepare WikiMQA dataset by downloading from LongBench if not already present."""
    dataset_dir = os.path.join(base_dir, "wikimqa")
    contexts_dir = os.path.join(dataset_dir, "contexts")
    questions_dir = os.path.join(dataset_dir, "questions")
    answers_dir = os.path.join(dataset_dir, "answers")
    
    if (os.path.exists(contexts_dir) and os.path.exists(questions_dir) and 
        os.path.exists(answers_dir) and len(os.listdir(questions_dir)) > 0):
        print(f"WikiMQA dataset already exists at {dataset_dir}, skipping download.")
        return dataset_dir
    
    print(f"Downloading WikiMQA dataset from LongBench (HuggingFace)...")
    os.makedirs(dataset_dir, exist_ok=True)
    os.makedirs(contexts_dir, exist_ok=True)
    os.makedirs(questions_dir, exist_ok=True)
    os.makedirs(answers_dir, exist_ok=True)
    
    try:
        samples_hf = load_dataset('THUDM/LongBench', '2wikimqa', split=split, trust_remote_code=True)
        sample_indices = []
        
        for i, sample in tqdm(enumerate(samples_hf), desc="Saving WikiMQA samples"):
            question = sample["input"]
            answers = sample["answers"]
            answers = [answers] if isinstance(answers, str) else (answers if isinstance(answers, list) else [str(answers)])
            context = sample.get("context", [])
            
            sample_indices.append(i)
            json.dump({"question": question}, open(os.path.join(questions_dir, f"{i}.json"), 'w'))
            json.dump({"answer": answers}, open(os.path.join(answers_dir, f"{i}.json"), 'w'))
            json.dump({"context": context}, open(os.path.join(contexts_dir, f"{i}.json"), 'w'))
        
        print(f"WikiMQA dataset prepared: {len(sample_indices)} samples saved to {dataset_dir}")
        return dataset_dir
    except Exception as e:
        print(f"Warning: Could not download WikiMQA from LongBench: {e}")
        raise


def load_triviaqa_dataset(dataset_path: Optional[str] = None, split: str = 'validation', max_samples: Optional[int] = None) -> List[Dict[str, Any]]:
    """Load TriviaQA dataset."""
    if dataset_path:
        return _load_from_dir(dataset_path, max_samples)
    
    # Load from HuggingFace
    samples_hf = load_dataset("mandarjoshi/trivia_qa", 'rc.wikipedia', split=split)
    samples = []
    for i, sample in enumerate(samples_hf):
        if max_samples and i >= max_samples:
            break
        question = sample["question"]
        answers = sample["answer"]['normalized_aliases']
        context = sample["entity_pages"]["wiki_context"]
        context = " ".join(context) if isinstance(context, list) else context
        samples.append({'question': question, 'answers': answers, 'context': context})
    return samples


def load_hotpotqa_dataset(dataset_path: str, max_samples: Optional[int] = None) -> List[Dict[str, Any]]:
    """Load HotpotQA dataset from directory structure."""
    return _load_from_dir(dataset_path, max_samples)


def load_wikimqa_dataset(dataset_path: str, max_samples: Optional[int] = None, num_contexts: int = 3) -> List[Dict[str, Any]]:
    """Load WikiMQA dataset from directory structure."""
    samples = _load_from_dir(dataset_path, max_samples)
    # Apply num_contexts limit if needed (handled in _load_from_dir for list of dicts)
    return samples


def build_qa_prompt(context: str, question: str) -> str:
    """Build QA prompt from context and question."""
    prefix = "Answer the question based on the given passages. Only give me the answer and do not output any other words.\n\nThe following are given passages.\n"
    q_prompt = f"\n\nAnswer the question based on the given passages. Answer the question within 5 words. Do NOT repeat the question or output any other words. Question: {question}\nAnswer:"
    return f"{prefix}{context}{q_prompt}"


def evaluate_dataset(samples: List[Dict[str, Any]], model, tokenizer, generate_fn, 
                     max_gen_len: int = 10, verbose: bool = True, 
                     build_prompt_fn=None) -> Dict[str, Any]:
    """
    Evaluate model on a dataset and compute F1 scores.
    
    Returns:
        Dictionary with 'f1', 'num_samples', 'f1_list', and 'detailed_results'
        where 'detailed_results' contains list of dicts with 'question', 'ground_truth', 'prediction', 'score'
    """
    if build_prompt_fn is None:
        build_prompt_fn = build_qa_prompt
    
    detailed_results = []
    iterator = tqdm(samples) if verbose else samples
    
    for sample in iterator:
        question = sample['question']
        answers = sample['answers']
        context = sample['context']
        
        input_text = build_prompt_fn(context, question)
        model_completion = generate_fn(model, tokenizer, input_text, max_gen_len)
        model_answer = normalize_answer(model_completion)
        
        # Compute F1 against all gold answers, take the maximum
        f1_scores = [compute_f1(model_answer, normalize_answer(answer), tokenizer) for answer in answers]
        f1 = max(f1_scores)
        best_answer = answers[f1_scores.index(f1)]
        
        detailed_results.append({
            'question': question,
            'ground_truth': best_answer,
            'prediction': model_completion.strip(),
            'score': f1
        })
        
        if verbose:
            print(f"Question: {question}")
            print(f"Model Answer: {model_completion.strip()}")
            print(f"Gold Answers: {answers}")
            print(f"F1: {f1:.4f}\n")
    
    avg_f1 = sum(r['score'] for r in detailed_results) / len(detailed_results) if detailed_results else 0.0
    
    return {
        'f1': avg_f1,
        'num_samples': len(detailed_results),
        'f1_list': [r['score'] for r in detailed_results],
        'detailed_results': detailed_results
    }


def default_generate_fn(model, tokenizer, input_text: str, max_gen_len: int) -> str:
    """Generate a short answer using greedy decoding."""
    device = next(model.parameters()).device
    inputs = tokenizer(
        input_text,
        return_tensors="pt",
        truncation=True,
        padding=False,
    ).to(device)

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_gen_len,
            do_sample=False,
            temperature=0.7,
            pad_token_id=tokenizer.eos_token_id,
        )[0]

    # Only decode newly generated tokens
    generated = output_ids[inputs["input_ids"].shape[-1]:]
    return tokenizer.decode(generated, skip_special_tokens=True)


def load_model(model_path: str, adapter_path: Optional[str] = None):
    """Load base model and optionally attach a PEFT adapter."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device.type == "cuda" else torch.float32

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        dtype=dtype,
    ).to(device)

    if adapter_path:
        print(f"Loading adapter from {adapter_path}...")
        model = PeftModel.from_pretrained(model, adapter_path).to(device)

    model.eval()
    return model


def main():
    parser = argparse.ArgumentParser(description='End-to-end evaluation for QA datasets (TriviaQA, HotpotQA, WikiMQA)')
    parser.add_argument('--dataset', type=str, required=True, choices=['triviaqa', 'hotpotqa', 'wikimqa'],
                       help='Dataset to evaluate on')
    parser.add_argument('--model_path', type=str, default="TinyLlama/TinyLlama-1.1B-Chat-v1.0", help='Path to model (or model identifier for HuggingFace)')
    parser.add_argument('--tokenizer_path', type=str, default=None, help='Path to tokenizer (defaults to model_path if not provided)')
    parser.add_argument('--dataset_path', type=str, default=None, help='Path to dataset directory')
    parser.add_argument('--max_samples', type=int, default=200, help='Maximum number of samples to evaluate')
    parser.add_argument('--max_gen_len', type=int, default=10, help='Maximum generation length in tokens')
    parser.add_argument('--verbose', action='store_true', help='Print detailed output for each sample')
    parser.add_argument('--adapter', type=str, default=None, help='Optional path to PEFT adapter to load')
    
    args = parser.parse_args()
    
    # Load tokenizer
    tokenizer_path = args.tokenizer_path or args.model_path
    print(f"Loading tokenizer from {tokenizer_path}...")
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # Load model (with optional adapter)
    print(f"Loading model from {args.model_path}...")
    model = load_model(args.model_path, args.adapter)
    
    # Prepare and load dataset
    print(f"\nPreparing {args.dataset} dataset...")
    base_dir = "datasets"
    
    if args.dataset == 'triviaqa':
        dataset_dir = prepare_triviaqa_dataset(base_dir=base_dir)
        samples = load_triviaqa_dataset(dataset_path=args.dataset_path or dataset_dir, max_samples=args.max_samples)
    elif args.dataset == 'hotpotqa':
        dataset_dir = prepare_hotpotqa_dataset(base_dir=base_dir)
        samples = load_hotpotqa_dataset(args.dataset_path or dataset_dir, max_samples=args.max_samples)
    elif args.dataset == 'wikimqa':
        dataset_dir = prepare_wikimqa_dataset(base_dir=base_dir)
        samples = load_wikimqa_dataset(args.dataset_path or dataset_dir, max_samples=args.max_samples)
    
    print(f"Loaded {len(samples)} samples")
    
    # Evaluate
    print("\nEvaluating...")
    results = evaluate_dataset(
        samples=samples,
        model=model,
        tokenizer=tokenizer,
        generate_fn=default_generate_fn,
        max_gen_len=args.max_gen_len,
        verbose=args.verbose
    )
    
    # Print results
    print("\n" + "="*70)
    print("Evaluation Results")
    print("="*70)
    print(f"Dataset: {args.dataset}")
    print(f"Number of samples: {results['num_samples']}")
    print(f"Average F1: {results['f1']:.4f}")
    print("="*70)
    
    # Save results to CSV
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    adapter = os.path.basename(os.path.normpath(args.adapter)) if args.adapter else "base"
    csv_file = f"results_{adapter}_{args.dataset}_{timestamp}.csv"
    
    with open(csv_file, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['question', 'ground_truth', 'prediction', 'score'])
        writer.writeheader()
        writer.writerows(results['detailed_results'])
    
    print(f"\nResults saved to: {csv_file}")


if __name__ == "__main__":
    main()
