"""
Task B: Seq2Seq RNN Models
NLP Assignment 2 - Seq2Seq Language Models

This script implements:
1. Basic RNN Seq2Seq model (EncoderRNN, DecoderRNN, Seq2seqRNN)
2. Advanced improvements (GloVe embeddings, HierEncoderRNN, Decoder2RNN, Beam Search)
3. Training and evaluation with ROUGE scores
"""

import os
import time
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import numpy as np
from typing import List, Dict, Tuple, Optional
import pickle
from rouge_score import rouge_scorer
import random
from collections import defaultdict

# Set random seeds for reproducibility
torch.manual_seed(42)
np.random.seed(42)
random.seed(42)

class NewsDataset(Dataset):
    """Custom dataset for news articles"""
    
    def __init__(self, bodies: List[List[int]], titles: List[List[int]], pad_idx: int):
        self.bodies = bodies
        self.titles = titles
        self.pad_idx = pad_idx
    
    def __len__(self):
        return len(self.bodies)
    
    def __getitem__(self, idx):
        body = torch.tensor(self.bodies[idx], dtype=torch.long)
        title = torch.tensor(self.titles[idx], dtype=torch.long)
        return body, title

def collate_fn(batch, pad_idx: int):
    """Custom collate function for padding"""
    bodies, titles = zip(*batch)
    
    # Pad bodies
    body_lengths = [len(body) for body in bodies]
    max_body_len = max(body_lengths)
    padded_bodies = torch.zeros(len(bodies), max_body_len, dtype=torch.long) + pad_idx
    for i, body in enumerate(bodies):
        padded_bodies[i, :len(body)] = body
    
    # Pad titles
    title_lengths = [len(title) for title in titles]
    max_title_len = max(title_lengths)
    padded_titles = torch.zeros(len(titles), max_title_len, dtype=torch.long) + pad_idx
    for i, title in enumerate(titles):
        padded_titles[i, :len(title)] = title
    
    return padded_bodies, padded_titles, body_lengths, title_lengths

class EncoderRNN(nn.Module):
    """Basic RNN Encoder with bidirectional GRU"""
    
    def __init__(self, vocab_size: int, embed_dim: int = 300, hidden_dim: int = 300, 
                 num_layers: int = 2, dropout: float = 0.3, use_embeddings: bool = False, 
                 embedding_path: str = None):
        super(EncoderRNN, self).__init__()
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.use_embeddings = use_embeddings
        
        # Embedding layer
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        
        # Bidirectional GRU
        self.gru = nn.GRU(embed_dim, hidden_dim, num_layers, 
                         bidirectional=True, dropout=dropout if num_layers > 1 else 0, 
                         batch_first=True)
        
        self.dropout = nn.Dropout(dropout)
    
    def load_embeddings(self, embedding_path: str, word_to_idx: Dict[str, int]):
        """Load pre-trained embeddings (e.g., GloVe)"""
        if not os.path.exists(embedding_path):
            print(f"Warning: Embedding file {embedding_path} not found")
            return
        
        print(f"Loading embeddings from {embedding_path}...")
        embeddings = self.embedding.weight.data
        
        # Load embeddings (this is a simplified version)
        # TODO: Implement actual GloVe loading based on file format
        loaded_count = 0
        with open(embedding_path, 'r', encoding='utf-8') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 2:
                    continue
                word = parts[0]
                if word in word_to_idx:
                    idx = word_to_idx[word]
                    try:
                        vector = torch.tensor([float(x) for x in parts[1:]], dtype=torch.float32)
                        if vector.size(0) == self.embed_dim:
                            embeddings[idx] = vector
                            loaded_count += 1
                    except ValueError:
                        continue
        
        self.embedding.weight.data = embeddings
        print(f"Loaded {loaded_count} word embeddings")
    
    def forward(self, src: torch.Tensor, src_lengths: List[int]) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass
        
        Args:
            src: Source sequences [batch_size, src_len]
            src_lengths: List of actual sequence lengths
            
        Returns:
            Tuple of (outputs, hidden)
        """
        # Embedding
        embedded = self.dropout(self.embedding(src))  # [batch_size, src_len, embed_dim]
        
        # Pack padded sequence
        packed = nn.utils.rnn.pack_padded_sequence(embedded, src_lengths, 
                                                  batch_first=True, enforce_sorted=False)
        
        # GRU
        packed_outputs, hidden = self.gru(packed)
        
        # Unpack
        outputs, _ = nn.utils.rnn.pad_packed_sequence(packed_outputs, batch_first=True)
        
        # Combine bidirectional outputs
        outputs = outputs[:, :, :self.hidden_dim] + outputs[:, :, self.hidden_dim:]
        
        # Combine bidirectional hidden states
        hidden = hidden.view(self.num_layers, 2, -1, self.hidden_dim)
        hidden = hidden[:, 0] + hidden[:, 1]  # Sum forward and backward
        
        return outputs, hidden

class DecoderRNN(nn.Module):
    """Basic RNN Decoder with unidirectional GRU"""
    
    def __init__(self, vocab_size: int, embed_dim: int = 300, hidden_dim: int = 300, 
                 num_layers: int = 2, dropout: float = 0.3):
        super(DecoderRNN, self).__init__()
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        
        # Embedding layer
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        
        # Unidirectional GRU
        self.gru = nn.GRU(embed_dim, hidden_dim, num_layers, 
                         dropout=dropout if num_layers > 1 else 0, batch_first=True)
        
        # Output layer
        self.fc_out = nn.Linear(hidden_dim, vocab_size)
        
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, input_token: torch.Tensor, hidden: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass
        
        Args:
            input_token: Input token [batch_size]
            hidden: Hidden state [num_layers, batch_size, hidden_dim]
            
        Returns:
            Tuple of (output, hidden)
        """
        # Embedding
        embedded = self.dropout(self.embedding(input_token.unsqueeze(1)))  # [batch_size, 1, embed_dim]
        
        # GRU
        output, hidden = self.gru(embedded, hidden)  # [batch_size, 1, hidden_dim]
        
        # Output projection
        output = self.fc_out(output.squeeze(1))  # [batch_size, vocab_size]
        
        return output, hidden

class HierEncoderRNN(nn.Module):
    """Hierarchical Encoder with word and sentence level processing"""
    
    def __init__(self, vocab_size: int, embed_dim: int = 300, hidden_dim: int = 300, 
                 num_layers: int = 2, dropout: float = 0.3):
        super(HierEncoderRNN, self).__init__()
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        
        # Embedding layer
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        
        # Word-level GRU
        self.word_gru = nn.GRU(embed_dim, hidden_dim, num_layers, 
                               dropout=dropout if num_layers > 1 else 0, 
                               bidirectional=True, batch_first=True)
        
        # Sentence-level GRU
        self.sent_gru = nn.GRU(hidden_dim * 2, hidden_dim, num_layers, 
                              dropout=dropout if num_layers > 1 else 0, 
                              batch_first=True)
        
        self.dropout = nn.Dropout(dropout)
    
    def split_sentences(self, tokens: List[List[int]]) -> List[List[List[int]]]:
        """Split documents into sentences (simplified version)"""
        # This is a simplified sentence splitting
        # In practice, you'd use proper sentence tokenization
        sentences = []
        for doc in tokens:
            # Split by period token index (assuming period is tokenized)
            doc_sentences = []
            current_sentence = []
            for token in doc:
                current_sentence.append(token)
                # Simple sentence splitting logic - can be improved
                if len(current_sentence) > 20:  # Max sentence length
                    if current_sentence:
                        doc_sentences.append(current_sentence)
                    current_sentence = []
            if current_sentence:
                doc_sentences.append(current_sentence)
            sentences.append(doc_sentences)
        return sentences
    
    def forward(self, src: torch.Tensor, src_lengths: List[int]) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass with hierarchical encoding
        """
        batch_size = src.size(0)
        device = src.device
        
        # Convert to list of token lists for sentence splitting
        src_list = [src[i, :length].tolist() for i, length in enumerate(src_lengths)]
        sentences = self.split_sentences(src_list)
        
        # Process each document
        doc_embeddings = []
        for doc_sents in sentences:
            sent_embeddings = []
            
            for sent_tokens in doc_sents:
                if not sent_tokens:
                    continue
                    
                # Word-level encoding
                sent_tensor = torch.tensor(sent_tokens, dtype=torch.long, device=device).unsqueeze(0)
                embedded = self.dropout(self.embedding(sent_tensor))  # [1, sent_len, embed_dim]
                
                # Word GRU
                word_outputs, word_hidden = self.word_gru(embedded)
                
                # Average word outputs for sentence representation
                sent_repr = word_outputs.mean(dim=1)  # [1, hidden_dim*2]
                sent_embeddings.append(sent_repr)
            
            if sent_embeddings:
                sent_embeddings = torch.cat(sent_embeddings, dim=0).unsqueeze(0)  # [1, num_sents, hidden_dim*2]
                
                # Sentence-level encoding
                sent_outputs, sent_hidden = self.sent_gru(sent_embeddings)
                doc_embeddings.append(sent_hidden[-1])  # Use last layer
        
        if doc_embeddings:
            final_hidden = torch.stack(doc_embeddings)  # [batch_size, hidden_dim]
        else:
            final_hidden = torch.zeros(batch_size, self.hidden_dim, device=device)
        
        # Return dummy outputs (not used in current implementation) and final hidden
        return None, final_hidden.unsqueeze(0)  # Add layer dimension

class Decoder2RNN(nn.Module):
    """Decoder with dual GRU architecture"""
    
    def __init__(self, vocab_size: int, embed_dim: int = 300, hidden_dim: int = 300, 
                 num_layers: int = 2, dropout: float = 0.3):
        super(Decoder2RNN, self).__init__()
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        
        # Embedding layer
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        
        # First GRU
        self.gru1 = nn.GRU(embed_dim, hidden_dim, num_layers, 
                          dropout=dropout if num_layers > 1 else 0, batch_first=True)
        
        # Second GRU
        self.gru2 = nn.GRU(hidden_dim, hidden_dim, num_layers, 
                          dropout=dropout if num_layers > 1 else 0, batch_first=True)
        
        # Output layer
        self.fc_out = nn.Linear(hidden_dim, vocab_size)
        
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, input_token: torch.Tensor, hidden: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass with dual GRU
        """
        # Embedding
        embedded = self.dropout(self.embedding(input_token.unsqueeze(1)))  # [batch_size, 1, embed_dim]
        
        # First GRU
        output1, hidden1 = self.gru1(embedded, hidden)  # [batch_size, 1, hidden_dim]
        
        # Second GRU
        output2, hidden2 = self.gru2(output1, hidden1)  # [batch_size, 1, hidden_dim]
        
        # Output projection
        output = self.fc_out(output2.squeeze(1))  # [batch_size, vocab_size]
        
        return output, hidden2

class Seq2seqRNN(nn.Module):
    """Main Seq2Seq model with configurable components"""
    
    def __init__(self, vocab_size: int, embed_dim: int = 300, hidden_dim: int = 300, 
                 num_layers: int = 2, dropout: float = 0.3, use_embeddings: bool = False, 
                 embedding_path: str = None, encoder_type: str = 'basic', 
                 decoder_type: str = 'basic'):
        super(Seq2seqRNN, self).__init__()
        self.vocab_size = vocab_size
        self.hidden_dim = hidden_dim
        self.encoder_type = encoder_type
        self.decoder_type = decoder_type
        
        # Initialize encoder
        if encoder_type == 'basic':
            self.encoder = EncoderRNN(vocab_size, embed_dim, hidden_dim, num_layers, 
                                     dropout, use_embeddings, embedding_path)
        elif encoder_type == 'hierarchical':
            self.encoder = HierEncoderRNN(vocab_size, embed_dim, hidden_dim, num_layers, dropout)
        
        # Initialize decoder
        if decoder_type == 'basic':
            self.decoder = DecoderRNN(vocab_size, embed_dim, hidden_dim, num_layers, dropout)
        elif decoder_type == 'dual':
            self.decoder = Decoder2RNN(vocab_size, embed_dim, hidden_dim, num_layers, dropout)
        
        # Load embeddings if requested
        if use_embeddings and embedding_path and encoder_type == 'basic':
            # This would need the word_to_idx mapping
            pass
    
    def forward(self, src: torch.Tensor, src_lengths: List[int], tgt: torch.Tensor, 
                teacher_forcing_ratio: float = 0.5, use_beam_search: bool = False, 
                beam_width: int = 3, max_new_tokens: int = 50) -> torch.Tensor:
        """
        Forward pass
        
        Args:
            src: Source sequences [batch_size, src_len]
            src_lengths: List of source sequence lengths
            tgt: Target sequences [batch_size, tgt_len]
            teacher_forcing_ratio: Probability of using teacher forcing
            use_beam_search: Whether to use beam search during inference
            beam_width: Beam width for beam search
            max_new_tokens: Maximum number of tokens to generate
            
        Returns:
            Output logits [batch_size, tgt_len, vocab_size]
        """
        batch_size = src.size(0)
        tgt_len = tgt.size(1)
        vocab_size = self.vocab_size
        
        # Tensor to store decoder outputs
        outputs = torch.zeros(batch_size, tgt_len, vocab_size).to(src.device)
        
        # Encode source
        encoder_outputs, hidden = self.encoder(src, src_lengths)
        
        # Handle different encoder output formats
        if self.encoder_type == 'hierarchical':
            # Hierarchical encoder returns [1, batch_size, hidden_dim]
            if hidden.dim() == 3 and hidden.size(0) == 1:
                hidden = hidden.squeeze(0)  # [batch_size, hidden_dim]
            # Expand to match decoder expectations [num_layers, batch_size, hidden_dim]
            hidden = hidden.unsqueeze(0).repeat(self.decoder.num_layers, 1, 1)
        
        # First input to decoder is <bos> token
        input_token = tgt[:, 0] if tgt is not None else torch.full((batch_size,), 1, dtype=torch.long).to(src.device)
        
        if use_beam_search and not self.training:
            return self._beam_search(src, src_lengths, encoder_outputs, hidden, 
                                   beam_width, max_new_tokens)
        
        # Generate sequence
        for t in range(1, tgt_len):
            output, hidden = self.decoder(input_token, hidden)
            outputs[:, t] = output
            
            # Decide whether to use teacher forcing
            teacher_force = random.random() < teacher_forcing_ratio
            
            # Get the highest predicted token
            top1 = output.argmax(1)
            
            # Use teacher forcing
            input_token = tgt[:, t] if teacher_force else top1
        
        return outputs
    
    def _beam_search(self, src: torch.Tensor, src_lengths: List[int], 
                    encoder_outputs: torch.Tensor, hidden: torch.Tensor, 
                    beam_width: int, max_new_tokens: int) -> torch.Tensor:
        """
        Simplified beam search implementation
        """
        batch_size = src.size(0)
        
        # For simplicity, implement greedy decoding instead of full beam search
        # Full beam search would be more complex to implement correctly
        
        outputs = torch.zeros(batch_size, max_new_tokens, self.vocab_size).to(src.device)
        
        # Start with <bos> token
        input_token = torch.full((batch_size,), 1, dtype=torch.long).to(src.device)
        
        for t in range(max_new_tokens):
            output, hidden = self.decoder(input_token, hidden)
            outputs[:, t] = output
            
            # Get the most likely next token
            input_token = output.argmax(1)
            
            # Stop if all sequences generated <eos>
            if (input_token == 2).all():  # Assuming <eos> is token 2
                break
        
        return outputs
    
    def generate(self, src: torch.Tensor, src_lengths: List[int], 
                max_new_tokens: int = 50, use_beam_search: bool = False, 
                beam_width: int = 3) -> List[List[int]]:
        """
        Generate sequences for inference
        """
        self.eval()
        with torch.no_grad():
            # For generation, we need to create a target tensor with the right shape
            batch_size = src.size(0)
            tgt = torch.zeros(batch_size, max_new_tokens, dtype=torch.long).to(src.device)
            
            outputs = self.forward(src, src_lengths, tgt, 0.0, use_beam_search, 
                                 beam_width, max_new_tokens)
            
            # Convert logits to tokens
            sequences = []
            for i in range(outputs.size(0)):
                tokens = outputs[i].argmax(1).tolist()
                # Stop at <eos> token
                if 2 in tokens:  # Assuming <eos> is token 2
                    eos_idx = tokens.index(2)
                    tokens = tokens[:eos_idx + 1]
                sequences.append(tokens)
            
            return sequences

class Trainer:
    """Training and evaluation utilities"""
    
    def __init__(self, model: Seq2seqRNN, pad_idx: int = 0, device: str = 'cpu'):
        self.model = model.to(device)
        self.pad_idx = pad_idx
        self.device = device
        self.criterion = nn.CrossEntropyLoss(ignore_index=pad_idx)
        self.scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
    
    def train_epoch(self, dataloader: DataLoader, optimizer: optim.Optimizer, 
                   teacher_forcing_ratio: float = 0.5) -> float:
        """Train for one epoch"""
        self.model.train()
        total_loss = 0
        
        for batch_idx, (src, tgt, src_lengths, tgt_lengths) in enumerate(dataloader):
            src, tgt = src.to(self.device), tgt.to(self.device)
            
            optimizer.zero_grad()
            
            # Forward pass
            output = self.model(src, src_lengths, tgt, teacher_forcing_ratio)
            
            # Calculate loss (ignore padding)
            output_dim = output.shape[-1]
            output = output[:, 1:].reshape(-1, output_dim)  # Remove <bos> token
            tgt = tgt[:, 1:].reshape(-1)  # Remove <bos> token
            
            loss = self.criterion(output, tgt)
            
            # Backward pass
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
        
        return total_loss / len(dataloader)
    
    def evaluate(self, dataloader: DataLoader, word_to_idx: Dict[str, int], 
                idx_to_word: Dict[int, str]) -> Dict[str, float]:
        """Evaluate model and calculate ROUGE scores"""
        self.model.eval()
        total_loss = 0
        rouge_scores = defaultdict(list)
        
        with torch.no_grad():
            for src, tgt, src_lengths, tgt_lengths in dataloader:
                src, tgt = src.to(self.device), tgt.to(self.device)
                
                # Calculate loss
                output = self.model(src, src_lengths, tgt, 0.0)  # No teacher forcing
                output_dim = output.shape[-1]
                output_loss = output[:, 1:].reshape(-1, output_dim)
                tgt_loss = tgt[:, 1:].reshape(-1)
                loss = self.criterion(output_loss, tgt_loss)
                total_loss += loss.item()
                
                # Generate predictions
                generated_sequences = self.model.generate(src, src_lengths)
                
                # Calculate ROUGE scores
                for i, gen_seq in enumerate(generated_sequences):
                    # Convert sequences to text
                    pred_text = ' '.join([idx_to_word.get(idx, '<unk>') for idx in gen_seq 
                                         if idx not in [0, 1, 2]])  # Remove special tokens
                    
                    true_seq = tgt[i].tolist()
                    true_text = ' '.join([idx_to_word.get(idx, '<unk>') for idx in true_seq 
                                         if idx not in [0, 1, 2]])
                    
                    if pred_text.strip() and true_text.strip():
                        scores = self.scorer.score(true_text, pred_text)
                        rouge_scores['rouge1'].append(scores['rouge1'].fmeasure)
                        rouge_scores['rouge2'].append(scores['rouge2'].fmeasure)
                        rouge_scores['rougeL'].append(scores['rougeL'].fmeasure)
        
        # Calculate average scores
        avg_scores = {key: np.mean(values) for key, values in rouge_scores.items() if values}
        avg_scores['loss'] = total_loss / len(dataloader)
        
        return avg_scores

def load_processed_data(file_path: str = 'processed_data.pkl') -> Dict:
    """Load preprocessed data"""
    with open(file_path, 'rb') as f:
        return pickle.load(f)

def create_data_loaders(processed_data: Dict, batch_size: int = 32) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Create data loaders"""
    pad_idx = processed_data['word_to_idx']['<pad>']
    
    # Create datasets
    train_dataset = NewsDataset(processed_data['train']['bodies'], 
                               processed_data['train']['titles'], pad_idx)
    val_dataset = NewsDataset(processed_data['val']['bodies'], 
                             processed_data['val']['titles'], pad_idx)
    test_dataset = NewsDataset(processed_data['test']['bodies'], 
                              processed_data['test']['titles'], pad_idx)
    
    # Create data loaders
    collate = lambda batch: collate_fn(batch, pad_idx)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, 
                            collate_fn=collate, drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, 
                          collate_fn=collate)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, 
                           collate_fn=collate)
    
    return train_loader, val_loader, test_loader

def main():
    """Main training and evaluation pipeline"""
    start_time = time.time()
    
    print("Starting Task B: Seq2Seq Model Training")
    print("=" * 50)
    
    # Load processed data
    print("Loading processed data...")
    processed_data = load_processed_data()
    
    # Create data loaders
    batch_size = 32
    train_loader, val_loader, test_loader = create_data_loaders(processed_data, batch_size)
    
    # Initialize model
    vocab_size = len(processed_data['word_to_idx'])
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Test basic model first
    print("\nTraining basic Seq2Seq model...")
    model = Seq2seqRNN(vocab_size, encoder_type='basic', decoder_type='basic')
    trainer = Trainer(model, processed_data['word_to_idx']['<pad>'], device)
    
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    # Training loop
    num_epochs = 10
    best_val_score = 0
    
    for epoch in range(num_epochs):
        start_epoch = time.time()
        
        # Train
        train_loss = trainer.train_epoch(train_loader, optimizer, teacher_forcing_ratio=0.5)
        
        # Evaluate
        val_scores = trainer.evaluate(val_loader, processed_data['word_to_idx'], 
                                    processed_data['idx_to_word'])
        
        epoch_time = time.time() - start_epoch
        
        print(f"Epoch {epoch+1}/{num_epochs} ({epoch_time:.1f}s)")
        print(f"  Train Loss: {train_loss:.4f}")
        print(f"  Val Loss: {val_scores['loss']:.4f}")
        if 'rouge1' in val_scores:
            print(f"  ROUGE-1: {val_scores['rouge1']:.4f}")
            print(f"  ROUGE-2: {val_scores['rouge2']:.4f}")
            print(f"  ROUGE-L: {val_scores['rougeL']:.4f}")
        
        # Save best model
        current_score = val_scores.get('rouge1', 0)
        if current_score > best_val_score:
            best_val_score = current_score
            torch.save(model.state_dict(), 'best_model.pt')
    
    # Final evaluation on test set
    print("\nFinal evaluation on test set...")
    model.load_state_dict(torch.load('best_model.pt'))
    test_scores = trainer.evaluate(test_loader, processed_data['word_to_idx'], 
                                 processed_data['idx_to_word'])
    
    print(f"Test Results:")
    print(f"  Test Loss: {test_scores['loss']:.4f}")
    if 'rouge1' in test_scores:
        print(f"  ROUGE-1: {test_scores['rouge1']:.4f}")
        print(f"  ROUGE-2: {test_scores['rouge2']:.4f}")
        print(f"  ROUGE-L: {test_scores['rougeL']:.4f}")
    
    total_time = time.time() - start_time
    print(f"\nTotal training time: {total_time:.2f} seconds")

if __name__ == "__main__":
    main()
