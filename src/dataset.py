import os
import urllib.request
import string
import torch
from torch.utils.data import Dataset, DataLoader

# Default URL for Tiny Shakespeare dataset
DEFAULT_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"

def download_dataset(url=DEFAULT_URL, dest_dir="data", filename="shakespeare.txt"):
    """
    Downloads the dataset from the specified URL and saves it to dest_dir/filename.
    """
    os.makedirs(dest_dir, exist_ok=True)
    dest_path = os.path.join(dest_dir, filename)
    
    if os.path.exists(dest_path):
        print(f"Dataset already exists at: {dest_path}")
        return dest_path
        
    print(f"Downloading dataset from: {url}")
    try:
        urllib.request.urlretrieve(url, dest_path)
        print(f"Dataset downloaded successfully to: {dest_path}")
    except Exception as e:
        print(f"Error downloading dataset: {e}")
        # Fallback: create a small sample text so the script doesn't crash completely
        print("Creating a small fallback sample text...")
        fallback_text = (
            "To be, or not to be, that is the question:\n"
            "Whether 'tis nobler in the mind to suffer\n"
            "The slings and arrows of outrageous fortune,\n"
            "Or to take arms against a sea of troubles\n"
        ) * 100
        with open(dest_path, "w", encoding="utf-8") as f:
            f.write(fallback_text)
            
    return dest_path

def preprocess_text(text, lowercase=True, remove_punctuation=False):
    """
    Preprocesses the text by converting to lowercase and optionally removing punctuation.
    Note: For character-level Shakespeare generation, keeping punctuation and newlines
    is highly recommended to preserve dramatic dialogue structure.
    """
    if lowercase:
        text = text.lower()
        
    if remove_punctuation:
        # Keep spaces and newlines, remove other punctuation
        translator = str.maketrans("", "", string.punctuation)
        text = text.translate(translator)
        
    return text

class ShakespeareDataset(Dataset):
    """
    PyTorch Dataset for character-level text generation.
    """
    def __init__(self, text, seq_length, step=3, char_to_idx=None):
        self.text = text
        self.seq_length = seq_length
        self.step = step
        
        # Build vocabulary if not provided
        if char_to_idx is None:
            self.chars = sorted(list(set(text)))
            self.char_to_idx = {char: idx for idx, char in enumerate(self.chars)}
            self.idx_to_char = {idx: char for idx, char in enumerate(self.chars)}
        else:
            self.char_to_idx = char_to_idx
            self.chars = sorted(list(char_to_idx.keys()))
            self.idx_to_char = {idx: char for char, idx in char_to_idx.items()}
            
        self.vocab_size = len(self.chars)
        
        # Create sequences
        self.sequences = []
        self.targets = []
        
        for i in range(0, len(self.text) - self.seq_length, self.step):
            seq = self.text[i:i + self.seq_length]
            target = self.text[i + self.seq_length]
            
            # Convert to indices
            seq_idx = [self.char_to_idx[c] for c in seq]
            target_idx = self.char_to_idx[target]
            
            self.sequences.append(seq_idx)
            self.targets.append(target_idx)
            
    def __len__(self):
        return len(self.sequences)
        
    def __getitem__(self, idx):
        return (
            torch.tensor(self.sequences[idx], dtype=torch.long),
            torch.tensor(self.targets[idx], dtype=torch.long)
        )

def get_datasets(file_path, seq_length, step=3, val_split=0.1, lowercase=True, remove_punctuation=False):
    """
    Loads text from file_path, preprocesses it, splits it chronologically into
    train and validation segments, and returns train and validation ShakespeareDataset instances.
    """
    with open(file_path, 'r', encoding='utf-8') as f:
        raw_text = f.read()
        
    clean_text = preprocess_text(raw_text, lowercase=lowercase, remove_punctuation=remove_punctuation)
    
    # Establish complete vocabulary from full text to ensure identical mappings
    chars = sorted(list(set(clean_text)))
    char_to_idx = {char: idx for idx, char in enumerate(chars)}
    
    # Split text sequentially (prevents train-val overlap in sliding window)
    split_idx = int(len(clean_text) * (1 - val_split))
    train_text = clean_text[:split_idx]
    val_text = clean_text[split_idx:]
    
    print(f"Total characters: {len(clean_text)}")
    print(f"Vocabulary size: {len(chars)}")
    print(f"Train characters: {len(train_text)}")
    print(f"Validation characters: {len(val_text)}")
    
    train_dataset = ShakespeareDataset(train_text, seq_length, step=step, char_to_idx=char_to_idx)
    val_dataset = ShakespeareDataset(val_text, seq_length, step=step, char_to_idx=char_to_idx)
    
    return train_dataset, val_dataset
