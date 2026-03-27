"""
Demonstration script for training Seq2Seq models with dummy data
This script shows the complete training pipeline without requiring the actual dataset
"""

import time
import torch
import torch.optim as optim
import numpy as np
import random
from collections import defaultdict
import pickle
import os
from typing import Dict

# Import our model classes
from taskB import Seq2seqRNN, Trainer, NewsDataset, collate_fn

def create_dummy_data(vocab_size: int = 1000, num_samples: int = 1000, 
                     max_body_len: int = 50, max_title_len: int = 15):
    """
    Create dummy data for demonstration
    
    Args:
        vocab_size: Size of vocabulary
        num_samples: Number of samples to generate
        max_body_len: Maximum length of article bodies
        max_title_len: Maximum length of titles
    
    Returns:
        Dictionary with train/val/test splits
    """
    print(f"Creating dummy dataset with {num_samples} samples...")
    
    # Generate random sequences
    bodies = []
    titles = []
    
    for _ in range(num_samples):
        # Random body length between 20 and max_body_len
        body_len = random.randint(20, max_body_len)
        body = [random.randint(3, vocab_size-1) for _ in range(body_len)]  # Exclude special tokens
        bodies.append(body)
        
        # Random title length between 5 and max_title_len
        title_len = random.randint(5, max_title_len)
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
    
    # Create vocabulary mappings
    special_tokens = ['<pad>', '<bos>', '<eos>', '<unk>']
    vocabulary = special_tokens + [f'token_{i}' for i in range(vocab_size - len(special_tokens))]
    word_to_idx = {word: idx for idx, word in enumerate(vocabulary)}
    idx_to_word = {idx: word for idx, word in enumerate(vocabulary)}
    
    processed_data = {
        'word_to_idx': word_to_idx,
        'idx_to_word': idx_to_word,
        'train': {
            'bodies': train_bodies,
            'titles': train_titles
        },
        'val': {
            'bodies': val_bodies,
            'titles': val_titles
        },
        'test': {
            'bodies': test_bodies,
            'titles': test_titles
        }
    }
    
    print(f"Data split - Train: {len(train_bodies)}, Val: {len(val_bodies)}, Test: {len(test_bodies)}")
    
    return processed_data

def create_data_loaders(processed_data: Dict, batch_size: int = 32):
    """Create data loaders from processed data"""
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
    
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size, 
                                               shuffle=True, collate_fn=collate, drop_last=True)
    val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=batch_size, 
                                           shuffle=False, collate_fn=collate)
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=batch_size, 
                                            shuffle=False, collate_fn=collate)
    
    return train_loader, val_loader, test_loader

def train_and_evaluate_model(model_config: Dict, processed_data: Dict, 
                            model_name: str = "Basic Model"):
    """
    Train and evaluate a model configuration
    
    Args:
        model_config: Dictionary with model configuration
        processed_data: Processed data dictionary
        model_name: Name for logging purposes
    """
    print(f"\n{'='*50}")
    print(f"Training {model_name}")
    print(f"{'='*50}")
    
    # Create data loaders
    batch_size = 16  # Smaller batch size for demo
    train_loader, val_loader, test_loader = create_data_loaders(processed_data, batch_size)
    
    # Initialize model
    vocab_size = len(processed_data['word_to_idx'])
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    model = Seq2seqRNN(vocab_size, **model_config)
    trainer = Trainer(model, processed_data['word_to_idx']['<pad>'], device)
    
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Using device: {device}")
    
    # Training setup
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    num_epochs = 5  # Fewer epochs for demo
    
    # Training loop
    train_losses = []
    val_scores_list = []
    
    for epoch in range(num_epochs):
        start_epoch = time.time()
        
        # Train
        train_loss = trainer.train_epoch(train_loader, optimizer, teacher_forcing_ratio=0.5)
        train_losses.append(train_loss)
        
        # Evaluate
        val_scores = trainer.evaluate(val_loader, processed_data['word_to_idx'], 
                                    processed_data['idx_to_word'])
        val_scores_list.append(val_scores)
        
        epoch_time = time.time() - start_epoch
        
        print(f"Epoch {epoch+1}/{num_epochs} ({epoch_time:.1f}s)")
        print(f"  Train Loss: {train_loss:.4f}")
        print(f"  Val Loss: {val_scores['loss']:.4f}")
        if 'rouge1' in val_scores:
            print(f"  ROUGE-1: {val_scores['rouge1']:.4f}")
            print(f"  ROUGE-2: {val_scores['rouge2']:.4f}")
            print(f"  ROUGE-L: {val_scores['rougeL']:.4f}")
    
    # Final evaluation on test set
    print(f"\nFinal evaluation on test set for {model_name}:")
    test_scores = trainer.evaluate(test_loader, processed_data['word_to_idx'], 
                                 processed_data['idx_to_word'])
    
    print(f"  Test Loss: {test_scores['loss']:.4f}")
    if 'rouge1' in test_scores:
        print(f"  ROUGE-1: {test_scores['rouge1']:.4f}")
        print(f"  ROUGE-2: {test_scores['rouge2']:.4f}")
        print(f"  ROUGE-L: {test_scores['rougeL']:.4f}")
    
    return {
        'model_name': model_name,
        'train_losses': train_losses,
        'val_scores': val_scores_list,
        'test_scores': test_scores,
        'total_params': sum(p.numel() for p in model.parameters())
    }

def main():
    """Main demonstration function"""
    print("NLP Assignment 2 - Seq2Seq Language Models Demo")
    print("=" * 60)
    
    start_time = time.time()
    
    # Create dummy data
    vocab_size = 500  # Smaller vocab for demo
    num_samples = 500  # Smaller dataset for demo
    processed_data = create_dummy_data(vocab_size, num_samples)
    
    # Save dummy data for potential reuse
    with open('dummy_data.pkl', 'wb') as f:
        pickle.dump(processed_data, f)
    
    # Model configurations to test
    model_configs = [
        {
            'config': {
                'embed_dim': 128,
                'hidden_dim': 128,
                'num_layers': 1,
                'dropout': 0.2,
                'encoder_type': 'basic',
                'decoder_type': 'basic'
            },
            'name': 'Basic RNN Model'
        },
        {
            'config': {
                'embed_dim': 128,
                'hidden_dim': 128,
                'num_layers': 2,
                'dropout': 0.3,
                'encoder_type': 'hierarchical',
                'decoder_type': 'basic'
            },
            'name': 'Hierarchical Encoder Model'
        },
        {
            'config': {
                'embed_dim': 128,
                'hidden_dim': 128,
                'num_layers': 2,
                'dropout': 0.3,
                'encoder_type': 'basic',
                'decoder_type': 'dual'
            },
            'name': 'Dual Decoder Model'
        },
        {
            'config': {
                'embed_dim': 128,
                'hidden_dim': 128,
                'num_layers': 2,
                'dropout': 0.3,
                'encoder_type': 'hierarchical',
                'decoder_type': 'dual'
            },
            'name': 'Full Advanced Model'
        }
    ]
    
    # Train and evaluate all models
    results = []
    for model_info in model_configs:
        result = train_and_evaluate_model(model_info['config'], processed_data, model_info['name'])
        results.append(result)
    
    # Summary comparison
    print(f"\n{'='*60}")
    print("MODEL COMPARISON SUMMARY")
    print(f"{'='*60}")
    
    print(f"{'Model':<25} {'Params':<10} {'Test Loss':<12} {'ROUGE-1':<10} {'ROUGE-2':<10} {'ROUGE-L':<10}")
    print("-" * 80)
    
    for result in results:
        name = result['model_name']
        params = f"{result['total_params']:,}"
        test_loss = f"{result['test_scores']['loss']:.4f}"
        r1 = f"{result['test_scores'].get('rouge1', 0):.4f}"
        r2 = f"{result['test_scores'].get('rouge2', 0):.4f}"
        rl = f"{result['test_scores'].get('rougeL', 0):.4f}"
        
        print(f"{name:<25} {params:<10} {test_loss:<12} {r1:<10} {r2:<10} {rl:<10}")
    
    # Save results
    with open('demo_results.pkl', 'wb') as f:
        pickle.dump(results, f)
    
    total_time = time.time() - start_time
    print(f"\nTotal demonstration time: {total_time:.2f} seconds")
    print("\nDemo completed successfully!")
    print("Files created:")
    print("  - dummy_data.pkl: Generated dummy dataset")
    print("  - demo_results.pkl: Training results and comparisons")

if __name__ == "__main__":
    main()
