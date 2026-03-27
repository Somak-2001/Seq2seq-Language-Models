"""
Simple demonstration of the basic Seq2Seq model
"""

import time
import torch
import torch.optim as optim
import numpy as np
import random
import pickle
from typing import Dict

# Import our model classes
from taskB import Seq2seqRNN, Trainer, NewsDataset, collate_fn

def create_simple_data(vocab_size: int = 500, num_samples: int = 200):
    """Create simple dummy data"""
    print(f"Creating simple dataset with {num_samples} samples...")
    
    bodies = []
    titles = []
    
    for _ in range(num_samples):
        body_len = random.randint(15, 30)
        body = [random.randint(3, vocab_size-1) for _ in range(body_len)]
        bodies.append(body)
        
        title_len = random.randint(5, 10)
        title = [random.randint(3, vocab_size-1) for _ in range(title_len)]
        titles.append(title)
    
    # Split data
    train_size = int(0.8 * num_samples)
    val_size = int(0.1 * num_samples)
    
    train_bodies = bodies[:train_size]
    train_titles = titles[:train_size]
    
    val_bodies = bodies[train_size:train_size + val_size]
    val_titles = titles[train_size:train_size + val_size]
    
    test_bodies = bodies[train_size + val_size:]
    test_titles = titles[train_size + val_size:]
    
    # Create vocabulary
    special_tokens = ['<pad>', '<bos>', '<eos>', '<unk>']
    vocabulary = special_tokens + [f'token_{i}' for i in range(vocab_size - len(special_tokens))]
    word_to_idx = {word: idx for idx, word in enumerate(vocabulary)}
    idx_to_word = {idx: word for idx, word in enumerate(vocabulary)}
    
    return {
        'word_to_idx': word_to_idx,
        'idx_to_word': idx_to_word,
        'train': {'bodies': train_bodies, 'titles': train_titles},
        'val': {'bodies': val_bodies, 'titles': val_titles},
        'test': {'bodies': test_bodies, 'titles': test_titles}
    }

def create_data_loaders(processed_data: Dict, batch_size: int = 16):
    """Create data loaders"""
    pad_idx = processed_data['word_to_idx']['<pad>']
    
    train_dataset = NewsDataset(processed_data['train']['bodies'], 
                               processed_data['train']['titles'], pad_idx)
    val_dataset = NewsDataset(processed_data['val']['bodies'], 
                             processed_data['val']['titles'], pad_idx)
    test_dataset = NewsDataset(processed_data['test']['bodies'], 
                              processed_data['test']['titles'], pad_idx)
    
    collate = lambda batch: collate_fn(batch, pad_idx)
    
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size, 
                                               shuffle=True, collate_fn=collate, drop_last=True)
    val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=batch_size, 
                                           shuffle=False, collate_fn=collate)
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=batch_size, 
                                            shuffle=False, collate_fn=collate)
    
    return train_loader, val_loader, test_loader

def main():
    """Simple demo with basic model only"""
    print("Simple NLP Assignment 2 Demo")
    print("=" * 40)
    
    start_time = time.time()
    
    # Create data
    processed_data = create_simple_data()
    
    # Create data loaders
    train_loader, val_loader, test_loader = create_data_loaders(processed_data)
    
    # Initialize basic model
    vocab_size = len(processed_data['word_to_idx'])
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    model = Seq2seqRNN(
        vocab_size=vocab_size,
        embed_dim=128,
        hidden_dim=128,
        num_layers=1,
        dropout=0.2,
        encoder_type='basic',
        decoder_type='basic'
    )
    
    trainer = Trainer(model, processed_data['word_to_idx']['<pad>'], device)
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Using device: {device}")
    
    # Training
    num_epochs = 5
    print(f"\nTraining for {num_epochs} epochs...")
    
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
    
    # Final test evaluation
    print(f"\nFinal test evaluation:")
    test_scores = trainer.evaluate(test_loader, processed_data['word_to_idx'], 
                                 processed_data['idx_to_word'])
    
    print(f"  Test Loss: {test_scores['loss']:.4f}")
    if 'rouge1' in test_scores:
        print(f"  ROUGE-1: {test_scores['rouge1']:.4f}")
        print(f"  ROUGE-2: {test_scores['rouge2']:.4f}")
        print(f"  ROUGE-L: {test_scores['rougeL']:.4f}")
    
    total_time = time.time() - start_time
    print(f"\nTotal demo time: {total_time:.2f} seconds")
    print("Demo completed successfully!")

if __name__ == "__main__":
    main()
