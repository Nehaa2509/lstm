import torch
import torch.nn as nn
import numpy as np

def clean_seed(seed_text, char_to_idx, lowercase=True):
    """
    Cleans the seed text to ensure all characters are present in the vocabulary.
    Replaces unknown characters with a space or default character if necessary.
    """
    if lowercase:
        seed_text = seed_text.lower()
        
    cleaned = []
    vocab_chars = set(char_to_idx.keys())
    
    # Fallback default character in case vocab is empty or completely fails
    default_char = ' ' if ' ' in vocab_chars else list(char_to_idx.keys())[0]
    
    for char in seed_text:
        if char in vocab_chars:
            cleaned.append(char)
        else:
            # Replace unknown chars with space or default
            cleaned.append(default_char)
            
    return "".join(cleaned)

def generate_text(model, char_to_idx, idx_to_char, seed_text, gen_length=500, temperature=1.0, device="cpu", seq_length=100):
    """
    Generates new text starting from a seed sequence.
    
    Args:
        model: Trained PyTorch LSTM model.
        char_to_idx: Vocabulary index mapping.
        idx_to_char: Inverse vocabulary mapping.
        seed_text: Input text to seed the generation.
        gen_length: Number of characters to generate.
        temperature: Controls randomness of predictions.
                     - T -> 0: highly deterministic, repetitive.
                     - T -> 1: standard sampling.
                     - T > 1: highly creative, more chaotic/errors.
        device: Device to run predictions on.
        seq_length: The length of inputs the model expects (hyperparameter).
        
    Returns:
        The generated text string (including the seed).
    """
    model.eval()
    model.to(device)
    
    # 1. Clean the seed text
    cleaned_seed = clean_seed(seed_text, char_to_idx)
    
    # 2. Adjust seed sequence length to match seq_length
    if len(cleaned_seed) < seq_length:
        # Prepend space padding if the seed is too short
        padding_char = ' ' if ' ' in char_to_idx else list(char_to_idx.keys())[0]
        cleaned_seed = (padding_char * (seq_length - len(cleaned_seed))) + cleaned_seed
    elif len(cleaned_seed) > seq_length:
        # Truncate seed to the last seq_length characters
        cleaned_seed = cleaned_seed[-seq_length:]
        
    # Convert seed to indices
    input_indices = [char_to_idx[char] for char in cleaned_seed]
    input_tensor = torch.tensor([input_indices], dtype=torch.long).to(device)
    
    generated_chars = []
    
    # We generate character by character
    with torch.no_grad():
        # Initialize hidden state (can pass None to let LSTM auto-initialize)
        hidden = None
        
        for _ in range(gen_length):
            # Forward pass: logits shape is (1, vocab_size)
            logits, hidden = model(input_tensor, hidden)
            
            # Apply temperature scaling
            # Prevent division by zero
            temp = max(temperature, 1e-6)
            logits = logits / temp
            
            # Convert to probability distribution
            probs = torch.softmax(logits, dim=-1).squeeze(0).cpu().numpy()
            
            # Re-normalize to ensure sum is exactly 1.0 (prevents floating point error in np.random.choice)
            probs = probs / np.sum(probs)
            
            # Sample next character index from probability distribution
            sampled_idx = np.random.choice(len(probs), p=probs)
            
            # Convert back to character
            sampled_char = idx_to_char[sampled_idx]
            generated_chars.append(sampled_char)
            
            # Shift the input window: append the new character, drop the first character
            new_input = input_indices[1:] + [sampled_idx]
            input_indices = new_input
            input_tensor = torch.tensor([input_indices], dtype=torch.long).to(device)
            
    # Reassemble the final output: user seed + generated characters
    return seed_text + "".join(generated_chars)
