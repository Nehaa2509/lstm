import os
import argparse
import torch
from torch.utils.data import DataLoader

from src.dataset import download_dataset, get_datasets
from src.model import LSTMTextGenerator
from src.train import train_model
from src.generate import generate_text

def plot_loss(train_losses, val_losses, output_path="loss_plot.png"):
    """
    Plots the training and validation loss curves and saves them to a file.
    """
    try:
        import matplotlib.pyplot as plt
        plt.figure(figsize=(10, 6))
        plt.plot(train_losses, label='Training Loss')
        plt.plot(val_losses, label='Validation Loss')
        plt.xlabel('Epochs')
        plt.ylabel('Cross Entropy Loss')
        plt.title('LSTM Text Generator Training and Validation Loss')
        plt.legend()
        plt.grid(True)
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Loss plot saved to: {output_path}")
    except Exception as e:
        print(f"Could not generate plot: {e}")

def main():
    parser = argparse.ArgumentParser(description="Generative AI with LSTM - Character-Level Text Generation")
    subparsers = parser.add_subparsers(dest="command", help="Sub-commands")
    
    # 1. Download command
    download_parser = subparsers.add_parser("download", help="Download the Shakespeare dataset")
    download_parser.add_argument("--url", type=str, default=None, help="Custom URL for dataset text file")
    
    # 2. Train command
    train_parser = subparsers.add_parser("train", help="Train the LSTM model")
    train_parser.add_argument("--data_path", type=str, default="data/shakespeare.txt", help="Path to text dataset")
    train_parser.add_argument("--seq_length", type=int, default=100, help="Input sequence length (window size)")
    train_parser.add_argument("--step", type=int, default=3, help="Step size for sliding window sequence extraction")
    train_parser.add_argument("--batch_size", type=int, default=128, help="Batch size for DataLoader")
    train_parser.add_argument("--embedding_dim", type=int, default=128, help="Character embedding dimension")
    train_parser.add_argument("--hidden_dim", type=int, default=256, help="LSTM hidden units dimension")
    train_parser.add_argument("--num_layers", type=int, default=2, help="Number of stacked LSTM layers")
    train_parser.add_argument("--dropout", type=float, default=0.2, help="Dropout rate")
    train_parser.add_argument("--lr", type=float, default=0.002, help="Learning rate")
    train_parser.add_argument("--epochs", type=int, default=20, help="Number of training epochs")
    train_parser.add_argument("--patience", type=int, default=5, help="Early stopping patience")
    train_parser.add_argument("--model_name", type=str, default="best_model.pt", help="Filename to save the best model checkpoint")
    train_parser.add_argument("--lowercase", action="store_true", default=True, help="Convert text to lowercase")
    train_parser.add_argument("--remove_punct", action="store_true", default=False, help="Remove punctuation from text")
    
    # 3. Generate command
    gen_parser = subparsers.add_parser("generate", help="Generate text from seed sequence")
    gen_parser.add_argument("--model_name", type=str, default="best_model.pt", help="Filename of trained checkpoint")
    gen_parser.add_argument("--seed", type=str, default="ROMEO:", help="Seed text to start generation")
    gen_parser.add_argument("--length", type=int, default=500, help="Number of characters to generate")
    gen_parser.add_argument("--temp", type=float, default=0.8, help="Temperature for generation sampling")
    
    args = parser.parse_args()
    
    if args.command == "download":
        from src.dataset import DEFAULT_URL
        url = args.url if args.url else DEFAULT_URL
        download_dataset(url=url)
        
    elif args.command == "train":
        # 1. Download if not present
        if not os.path.exists(args.data_path):
            download_dataset()
            
        # 2. Get Train and Val datasets
        train_dataset, val_dataset = get_datasets(
            file_path=args.data_path,
            seq_length=args.seq_length,
            step=args.step,
            val_split=0.1,
            lowercase=args.lowercase,
            remove_punctuation=args.remove_punct
        )
        
        # 3. Create DataLoaders
        train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)
        
        # 4. Initialize Model
        vocab_size = train_dataset.vocab_size
        model = LSTMTextGenerator(
            vocab_size=vocab_size,
            embedding_dim=args.embedding_dim,
            hidden_dim=args.hidden_dim,
            num_layers=args.num_layers,
            dropout=args.dropout
        )
        
        # Save training parameters for reconstruction during generation
        hyperparameters = {
            'vocab_size': vocab_size,
            'embedding_dim': args.embedding_dim,
            'hidden_dim': args.hidden_dim,
            'num_layers': args.num_layers,
            'dropout': args.dropout,
            'seq_length': args.seq_length,
            'lowercase': args.lowercase,
            'remove_punct': args.remove_punct
        }
        
        # 5. Device configuration
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Device: {device}")
        
        # 6. Train model
        train_losses, val_losses = train_model(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            epochs=args.epochs,
            lr=args.lr,
            device=device,
            patience=args.patience,
            checkpoint_dir="models",
            checkpoint_name=args.model_name,
            char_to_idx=train_dataset.char_to_idx,
            hyperparameters=hyperparameters
        )
        
        # 7. Plot Loss
        plot_loss(train_losses, val_losses)
        
    elif args.command == "generate":
        checkpoint_path = os.path.join("models", args.model_name)
        if not os.path.exists(checkpoint_path):
            print(f"Error: Model checkpoint not found at {checkpoint_path}. Train the model first.")
            return
            
        # 1. Load checkpoint
        print(f"Loading checkpoint from {checkpoint_path}...")
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
        
        # 2. Extract configuration
        hyperparameters = checkpoint['hyperparameters']
        char_to_idx = checkpoint['char_to_idx']
        idx_to_char = {idx: char for char, idx in char_to_idx.items()}
        
        # 3. Instantiate model with original dimensions
        model = LSTMTextGenerator(
            vocab_size=hyperparameters['vocab_size'],
            embedding_dim=hyperparameters['embedding_dim'],
            hidden_dim=hyperparameters['hidden_dim'],
            num_layers=hyperparameters['num_layers'],
            dropout=hyperparameters['dropout']
        )
        model.load_state_dict(checkpoint['model_state_dict'])
        
        # 4. Configure device
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # 5. Generate text
        print(f"\n--- Generating text with Temperature={args.temp} ---")
        generated = generate_text(
            model=model,
            char_to_idx=char_to_idx,
            idx_to_char=idx_to_char,
            seed_text=args.seed,
            gen_length=args.length,
            temperature=args.temp,
            device=device,
            seq_length=hyperparameters['seq_length']
        )
        
        print("\n=== GENERATED TEXT ===")
        print(generated)
        print("======================\n")
        
    else:
        parser.print_help()

if __name__ == "__main__":
    main()
