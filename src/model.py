import torch
import torch.nn as nn

class LSTMTextGenerator(nn.Module):
    """
    LSTM-based Neural Network for Character/Word Level Text Generation.
    
    Architecture:
    1. Embedding Layer: Map sparse token/character indices to dense vectors.
    2. LSTM Layer(s): Recurrent layer to capture sequential dependencies.
    3. Dropout Layer: Regularization to prevent overfitting.
    4. Dense Layer: Linear projection to logit scores over the vocabulary.
    """
    def __init__(self, vocab_size, embedding_dim=128, hidden_dim=256, num_layers=2, dropout=0.2):
        super(LSTMTextGenerator, self).__init__()
        
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        
        # 1. Embedding Layer
        self.embedding = nn.Embedding(num_embeddings=vocab_size, embedding_dim=embedding_dim)
        
        # 2. LSTM Layers
        # If num_layers = 1, dropout cannot be applied inside LSTM, so we conditionally set it
        lstm_dropout = dropout if num_layers > 1 else 0.0
        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            dropout=lstm_dropout,
            batch_first=True
        )
        
        # 3. Dropout Layer
        self.dropout = nn.Dropout(p=dropout)
        
        # 4. Dense (Linear) output layer
        self.fc = nn.Linear(in_features=hidden_dim, out_features=vocab_size)
        
    def forward(self, x, hidden=None):
        """
        Forward pass.
        x shape: (batch_size, seq_length)
        hidden: state tuple (h_n, c_n) for the LSTM, optional
        
        Returns:
            logits: (batch_size, vocab_size) predictions for the next token
            hidden: (h_n, c_n) current hidden states of LSTM
        """
        # Embed the input sequence: (batch_size, seq_length) -> (batch_size, seq_length, embedding_dim)
        embedded = self.embedding(x)
        
        # Pass through LSTM: (batch_size, seq_length, embedding_dim) -> (batch_size, seq_length, hidden_dim)
        # and retrieve the updated hidden states
        lstm_out, hidden = self.lstm(embedded, hidden)
        
        # We only predict the next token, which corresponds to the last time-step of the LSTM output
        # Get output at the last time-step: (batch_size, hidden_dim)
        last_time_step_out = lstm_out[:, -1, :]
        
        # Apply dropout
        dropout_out = self.dropout(last_time_step_out)
        
        # Project to vocabulary size: (batch_size, vocab_size)
        logits = self.fc(dropout_out)
        
        return logits, hidden

    def init_hidden(self, batch_size, device):
        """
        Initializes cell state and hidden state to zeros.
        """
        weight = next(self.parameters()).data
        hidden = (
            weight.new_zeros(self.num_layers, batch_size, self.hidden_dim).to(device),
            weight.new_zeros(self.num_layers, batch_size, self.hidden_dim).to(device)
        )
        return hidden
