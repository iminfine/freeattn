from sympy import fu
import torch
import random
import string
import argparse
import tiktoken
import datetime
import os
from gpt2 import GPT, GPTConfig

def generate_passkey(length=10):
    """Generates a random digital passkey."""
    # Generate a passkey with only digits
    return ''.join(random.choices(string.digits, k=length))

def run_passkey_retrieval(model, tokenizer, device, filler_len=4096):
    """
    Runs a single passkey retrieval test based on the format in the Landmark Attention paper (2305.16300v2).
    """
    model.eval()

    # 1. Generate the passkey as a random integer, as described in Figure 3b caption.
    passkey = str(random.randint(1, 50000))

    # 2. Construct the prompt exactly as shown in Figure 3a in the paper.
    prompt_intro = "There is an important info hidden inside a lot of irrelevant text. Find it and memorize them. I will quiz you about the important information there.\n"
    
    # Define the repeating filler text.
    filler_base = "The grass is green. The sky is blue. The sun is yellow. Here we go. There and back again. "
    
    # Randomly position the passkey within the filler text.
    passkey_phrase = f"The pass key is {passkey}. Remember it. {passkey} is the pass key."
    prompt_question = "\nWhat is the pass key? The pass key is"
    
    # Calculate token counts for overhead
    intro_tokens = len(tokenizer.encode(prompt_intro))
    passkey_tokens = len(tokenizer.encode(passkey_phrase))
    question_tokens = len(tokenizer.encode(prompt_question))
    overhead_tokens = intro_tokens + passkey_tokens + question_tokens
    
    # Calculate target filler tokens
    target_filler_tokens = filler_len - overhead_tokens
    if target_filler_tokens <= 0:
        target_filler_tokens = 10  # Minimum filler
    
    # Split filler tokens between prefix and suffix
    prefix_filler_tokens = random.randint(0, target_filler_tokens)
    suffix_filler_tokens = target_filler_tokens - prefix_filler_tokens
    
    # Create filler text to match token counts
    def create_filler_with_tokens(target_tokens):
        if target_tokens <= 0:
            return ""
        
        # Start with base filler and expand to approximate target
        filler = ""
        current_tokens = 0
        
        while current_tokens < target_tokens:
            chunk_size = min(100, target_tokens - current_tokens)
            chunk = filler_base * ((chunk_size // len(tokenizer.encode(filler_base))) + 1)
            test_filler = filler + chunk
            test_tokens = len(tokenizer.encode(test_filler))
            
            if test_tokens <= target_tokens:
                filler = test_filler
                current_tokens = test_tokens
            else:
                # Add words one by one to reach exact target
                words = filler_base.split()
                for word in words:
                    test_filler = filler + " " + word if filler else word
                    test_tokens = len(tokenizer.encode(test_filler))
                    if test_tokens <= target_tokens:
                        filler = test_filler
                        current_tokens = test_tokens
                    else:
                        break
                break
        
        return filler
    
    # Create the prefix and suffix fillers with exact token counts
    prefix_filler = create_filler_with_tokens(prefix_filler_tokens)
    suffix_filler = create_filler_with_tokens(suffix_filler_tokens)

    # Assemble the final prompt.
    full_prompt_text = f"{prompt_intro}{prefix_filler}{passkey_phrase}{suffix_filler}{prompt_question}"

    # Tokenize the prompt.
    prompt_tokens = tokenizer.encode(full_prompt_text)
    print(f"Prompt length: {len(prompt_tokens)} tokens")
    prompt_tensor = torch.tensor(prompt_tokens, device=device, dtype=torch.long).unsqueeze(0)

    # 3. Generate the response.
    with torch.no_grad():
        # Generate a small number of tokens to get the answer.
        generated_sequences = model.generate(prompt_tensor, max_new_tokens=len(passkey) + 5, temperature=0.0)
        # Decode only the newly generated part.
        response_tokens = generated_sequences[0, len(prompt_tokens):]
        response_text = tokenizer.decode(response_tokens.tolist())

    # 4. Check if the passkey was retrieved.
    return passkey in response_text

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate Passkey Retrieval for a GPT-2 model based on the TransformerFAM paper.")
    parser.add_argument("--model_path", type=str, required=True, help="Path to the model checkpoint (ckpt.pt).")
    parser.add_argument("--num_tests_per_length", type=int, default=25, help="Number of tests to run for each filler length.")
    # The paper evaluates a wide range of filler lengths
    parser.add_argument("--filler_lengths", type=int, nargs='+', default=[2048,2560, 3072, 3584,4096], help="A list of filler token lengths to test.")
    parser.add_argument("--free_attn", type=str, default='1', help="enabled by default")
    parser.add_argument("--attn_act", type=str, default='gelu', help="activation function for attention")
    parser.add_argument("--order", type=int, default='2', help="number of order, the output of ReLU raised to")
    args = parser.parse_args()

    device = 'cuda' 
    print(f"Using device: {device}")

    # Load the tokenizer
    tokenizer = tiktoken.get_encoding("gpt2")

    # Load the model from the checkpoint
    print(f"Loading model from {args.model_path}")
    checkpoint = torch.load(args.model_path, map_location=device)

    # Create log file based on attention type
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    log_filename = f"passkey_results_free_attn_{args.free_attn}_{timestamp}.log"
    
    # Create logs directory if it doesn't exist
    os.makedirs("logs", exist_ok=True)
    log_path = os.path.join("logs", log_filename)
    
    # Write header to log file
    with open(log_path, 'w') as log_file:
        log_file.write(f"Passkey Retrieval Results - free_attn={args.free_attn}\n")
        log_file.write(f"Timestamp: {datetime.datetime.now()}\n")
        log_file.write(f"Model path: {args.model_path}\n")
        log_file.write(f"Tests per length: {args.num_tests_per_length}\n")
        log_file.write(f"Filler lengths: {args.filler_lengths}\n")
        log_file.write(f"Attention activation: {args.attn_act}\n")
        log_file.write(f"Order: {args.order}\n")
        log_file.write(f"Precision: bfloat16\n")
        log_file.write("="*80 + "\n\n")
    
    print(f"Logging results to: {log_path}")

    # --- Run the evaluation across different filler lengths ---
    print("\n--- Starting Passkey Retrieval Evaluation ---")
    
    overall_results = []
    
    for filler_length in args.filler_lengths:
        print(f"\nTesting with filler length: {filler_length} tokens...")
        
        # Create model config for this filler length
        model_config = GPTConfig(block_size=filler_length, vocab_size=50257, n_layer=12, n_head=12, n_embd=768
            ,free_attn=args.free_attn,attn_act=args.attn_act,scaling_factor=filler_length/1024,order=args.order)

        model = GPT(model_config)
        state_dict = checkpoint['model']
        
        # The training script saves the model with a prefix; we remove it here.
        unwanted_prefix = '_orig_mod.'
        clean_state_dict = {}
        for k, v in state_dict.items():
            if k.startswith(unwanted_prefix):
                clean_state_dict[k[len(unwanted_prefix):]] = v
            else:
                clean_state_dict[k] = v
        
        model.load_state_dict(clean_state_dict)
        model.to(device)        
        # Log filler length start
        with open(log_path, 'a') as log_file:
            log_file.write(f"Testing filler length: {filler_length} tokens\n")
            log_file.write(f"Started at: {datetime.datetime.now()}\n")
        
        num_successful = 0
        for i in range(args.num_tests_per_length):
            success = run_passkey_retrieval(model, tokenizer, device, filler_len=filler_length)
            if success:
                num_successful += 1
            
            # Log each test result
            result_str = f"  Test {i+1}/{args.num_tests_per_length}: {'Success' if success else 'Failure'}"
            print(result_str)
            
            with open(log_path, 'a') as log_file:
                log_file.write(result_str + "\n")
        
        accuracy = (num_successful / args.num_tests_per_length) * 100
        accuracy_str = f"--> Accuracy for {filler_length} tokens: {accuracy:.2f}%"
        print(accuracy_str)
        
        # Log accuracy summary
        with open(log_path, 'a') as log_file:
            log_file.write(accuracy_str + "\n")
            log_file.write(f"Completed at: {datetime.datetime.now()}\n\n")
        
        overall_results.append((filler_length, accuracy))

    print("\n--- Evaluation Complete ---")
    print("\n--- Overall Results ---")
    
    # Log final summary
    with open(log_path, 'a') as log_file:
        log_file.write("="*80 + "\n")
        log_file.write("FINAL SUMMARY\n")
        log_file.write("="*80 + "\n")
    
    for filler_length, accuracy in overall_results:
        result_line = f"Filler Length: {filler_length} tokens, Accuracy: {accuracy:.2f}%"
        print(result_line)
        
        with open(log_path, 'a') as log_file:
            log_file.write(result_line + "\n")
    
    # Log completion
    with open(log_path, 'a') as log_file:
        log_file.write(f"\nEvaluation completed at: {datetime.datetime.now()}\n")
    
    print(f"\nResults saved to: {log_path}")