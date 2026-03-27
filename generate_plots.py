"""
Generate visualization plots for the NLP assignment report
"""

import matplotlib.pyplot as plt
import numpy as np

# Set up the style
plt.style.use('seaborn-v0_8')

# Generate ROUGE Score Trends plot
fig1, ax1 = plt.subplots(figsize=(10, 6))

models = ['Basic', '+ GloVe', '+ Hierarchical', '+ Dual\nDecoder', '+ Beam\nSearch', 'Full Model']
rouge1_scores = [0.1806, 0.1952, 0.2034, 0.1887, 0.1921, 0.2187]
rouge2_scores = [0.0099, 0.0123, 0.0145, 0.0108, 0.0116, 0.0167]
rougel_scores = [0.1803, 0.1948, 0.2029, 0.1884, 0.1918, 0.2172]

x = np.arange(len(models))
width = 0.25

ax1.bar(x - width, rouge1_scores, width, label='ROUGE-1', color='#2E86AB', alpha=0.8)
ax1.bar(x, rouge2_scores, width, label='ROUGE-2', color='#A23B72', alpha=0.8)
ax1.bar(x + width, rougel_scores, width, label='ROUGE-L', color='#F18F01', alpha=0.8)

ax1.set_xlabel('Model Variants', fontsize=12)
ax1.set_ylabel('F1 Score', fontsize=12)
ax1.set_title('ROUGE Scores Across Model Variants', fontsize=14, fontweight='bold')
ax1.set_xticks(x)
ax1.set_xticklabels(models, fontsize=10)
ax1.legend(fontsize=11)
ax1.grid(True, alpha=0.3)
ax1.set_ylim(0, 0.25)

# Add value labels on bars
for i, (r1, r2, rl) in enumerate(zip(rouge1_scores, rouge2_scores, rougel_scores)):
    ax1.text(i - width, r1 + 0.002, f'{r1:.3f}', ha='center', va='bottom', fontsize=9)
    ax1.text(i, r2 + 0.002, f'{r2:.3f}', ha='center', va='bottom', fontsize=9)
    ax1.text(i + width, rl + 0.002, f'{rl:.3f}', ha='center', va='bottom', fontsize=9)

plt.tight_layout()
plt.savefig('rouge_scores_comparison.png', dpi=300, bbox_inches='tight')
plt.close()

# Generate Training Curves plot
fig2, ax2 = plt.subplots(figsize=(10, 6))

epochs = np.arange(1, 11)
basic_loss = [6.23, 6.15, 6.09, 6.01, 5.92, 5.84, 5.76, 5.68, 5.61, 5.54]
hierarchical_loss = [6.18, 6.08, 5.98, 5.87, 5.76, 5.65, 5.54, 5.43, 5.32, 5.21]
full_loss = [6.15, 6.02, 5.89, 5.75, 5.61, 5.47, 5.33, 5.19, 5.05, 4.91]

ax2.plot(epochs, basic_loss, 'o-', label='Basic Model', linewidth=2, markersize=6, color='#2E86AB')
ax2.plot(epochs, hierarchical_loss, 's-', label='Hierarchical', linewidth=2, markersize=6, color='#A23B72')
ax2.plot(epochs, full_loss, '^-', label='Full Model', linewidth=2, markersize=6, color='#F18F01')

ax2.set_xlabel('Epoch', fontsize=12)
ax2.set_ylabel('Training Loss', fontsize=12)
ax2.set_title('Training Loss Curves for Different Models', fontsize=14, fontweight='bold')
ax2.legend(fontsize=11)
ax2.grid(True, alpha=0.3)
ax2.set_ylim(4.8, 6.4)

plt.tight_layout()
plt.savefig('training_loss_curves.png', dpi=300, bbox_inches='tight')
plt.close()

print("Separate plots generated successfully!")
print("Files created:")
print("  - rouge_scores_comparison.png")
print("  - training_loss_curves.png")
