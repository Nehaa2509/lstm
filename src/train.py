import os
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm

def train_model(model, train_loader, val_loader, epochs, lr, device, patience=5, checkpoint_dir="models", checkpoint_name="best_model.pt", char_to_idx=None, hyperparameters=None):
    """
    Trains the LSTM model and implements validation check, early stopping, and checkpoint saving.
    Saves a comprehensive dictionary containing model weights, vocabulary mapping, and hyperparameters.
    """
    os.makedirs(checkpoint_dir, exist_ok=True)
    checkpoint_path = os.path.join(checkpoint_dir, checkpoint_name)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    
    # Track metrics
    train_losses = []
    val_losses = []
    
    best_val_loss = float('inf')
    epochs_no_improve = 0
    
    print(f"Training on device: {device}")
    model.to(device)
    
    for epoch in range(1, epochs + 1):
        # 1. Training Phase
        model.train()
        total_train_loss = 0.0
        train_batches = 0
        
        # Use tqdm progress bar for batches
        train_bar = tqdm(train_loader, desc=f"Epoch {epoch}/{epochs} [Train]", leave=False)
        for inputs, targets in train_bar:
            inputs, targets = inputs.to(device), targets.to(device)
            
            # Zero gradients
            optimizer.zero_grad()
            
            # Forward pass
            logits, _ = model(inputs)
            
            # Compute loss
            loss = criterion(logits, targets)
            
            # Backward pass and optimization
            loss.backward()
            optimizer.step()
            
            # Track stats
            total_train_loss += loss.item()
            train_batches += 1
            train_bar.set_postfix(loss=loss.item())
            
        avg_train_loss = total_train_loss / train_batches
        train_losses.append(avg_train_loss)
        
        # 2. Validation Phase
        model.eval()
        total_val_loss = 0.0
        val_batches = 0
        
        with torch.no_grad():
            for inputs, targets in val_loader:
                inputs, targets = inputs.to(device), targets.to(device)
                
                # Forward pass
                logits, _ = model(inputs)
                
                # Compute loss
                loss = criterion(logits, targets)
                
                total_val_loss += loss.item()
                val_batches += 1
                
        avg_val_loss = total_val_loss / val_batches
        val_losses.append(avg_val_loss)
        
        print(f"Epoch {epoch:02d}/{epochs:02d} | Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f}")
        
        # 3. Early Stopping & Checkpoint Logic
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            epochs_no_improve = 0
            
            # Save checkpoint dictionary
            checkpoint = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'char_to_idx': char_to_idx,
                'hyperparameters': hyperparameters,
                'val_loss': best_val_loss
            }
            torch.save(checkpoint, checkpoint_path)
            print(f"  --> Saved new best model checkpoint to {checkpoint_path} (Val Loss: {best_val_loss:.4f})")
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f"\nEarly Stopping triggered! No validation improvement for {patience} epochs.")
                break
                
    # Load the best model weights back before returning
    if os.path.exists(checkpoint_path):
        print(f"Loading best model checkpoint back from {checkpoint_path} for evaluation/generation...")
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        
    return train_losses, val_losses
