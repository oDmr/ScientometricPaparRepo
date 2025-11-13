import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle
import matplotlib.patches as mpatches

def create_masters_phd_comparison_fixed():
    """Comprehensive comparison visualization - Fixed version"""
    fig = plt.figure(figsize=(14, 8))
    
    # Create a more organized grid layout
    gs = fig.add_gridspec(2, 2, hspace=0.4, wspace=0.3, 
                          height_ratios=[1, 1], width_ratios=[2, 1])
    
    # ========== TOP LEFT: Statistics comparison ==========
    ax1 = fig.add_subplot(gs[0, 0])
    
    categories = ['Applied\nFocus', 'Theory\nPapers', 'Avg.\nReferences', 'International\nCollab.']
    masters_values = [68, 18, 52, 12]
    phd_values = [32, 73, 127, 34]
    
    x = np.arange(len(categories))
    width = 0.35
    
    # Create bars
    bars1 = ax1.bar(x - width/2, masters_values, width, label="Master's", 
                    color='#87CEEB', edgecolor='black', linewidth=1.5)
    bars2 = ax1.bar(x + width/2, phd_values, width, label='PhD', 
                    color='#1E90FF', edgecolor='black', linewidth=1.5)
    
    # Customize axes
    ax1.set_ylabel('Value (% or Count)', fontweight='bold', fontsize=11)
    ax1.set_title("Master's vs PhD: Key Metrics", fontweight='bold', fontsize=13)
    ax1.set_xticks(x)
    ax1.set_xticklabels(categories, fontsize=10)
    ax1.legend(loc='upper left', fontsize=10)
    ax1.set_ylim(0, 140)
    ax1.grid(axis='y', alpha=0.3)
    
    # Add value labels on bars
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height + 2,
                    f'{int(height)}', ha='center', va='bottom', 
                    fontsize=9, fontweight='bold')
    
    # ========== TOP RIGHT: Venn diagram ==========
    ax2 = fig.add_subplot(gs[0, 1])
    
    # Draw two overlapping circles
    circle1 = Circle((0.35, 0.5), 0.25, color='#87CEEB', alpha=0.6, 
                     edgecolor='black', linewidth=2)
    circle2 = Circle((0.65, 0.5), 0.25, color='#1E90FF', alpha=0.6,
                     edgecolor='black', linewidth=2)
    ax2.add_patch(circle1)
    ax2.add_patch(circle2)
    
    # Add labels
    ax2.text(0.2, 0.5, "Master's\nUnique", fontsize=10, ha='center', 
             fontweight='bold', color='black')
    ax2.text(0.8, 0.5, 'PhD\nUnique', fontsize=10, ha='center', 
             fontweight='bold', color='white')
    ax2.text(0.5, 0.5, 'Common:\n• AI/ML\n• Security', fontsize=9, 
             ha='center', color='black', fontweight='bold',
             bbox=dict(boxstyle="round,pad=0.3", facecolor='white', alpha=0.8))
    
    ax2.set_xlim(0, 1)
    ax2.set_ylim(0, 1)
    ax2.set_title('Topic Overlap', fontweight='bold', fontsize=13)
    ax2.axis('off')
    
    # ========== BOTTOM: Diverging bar chart for topics ==========
    ax3 = fig.add_subplot(gs[1, :])
    
    # Topics for each degree level
    ms_topics = ['Face Recognition', 'Mobile Apps', 'E-commerce', 
                 'Web Development', 'Database Apps']
    phd_topics = ['Algorithm Design', 'Formal Methods', 'Cryptography', 
                  'Optimization Theory', 'Complexity Theory']
    
    y_positions = np.arange(len(ms_topics))
    
    # Create diverging bars
    ms_values = [-85, -75, -70, -65, -60]  # Negative for left side
    phd_values = [90, 80, 75, 70, 65]      # Positive for right side
    
    # Plot bars
    bars_ms = ax3.barh(y_positions, ms_values, height=0.7, 
                       color='#87CEEB', edgecolor='black', linewidth=1.5,
                       label="Master's Topics")
    bars_phd = ax3.barh(y_positions, phd_values, height=0.7,
                        color='#1E90FF', edgecolor='black', linewidth=1.5,
                        label='PhD Topics')
    
    # Add topic labels in the middle
    for i, (ms_topic, phd_topic) in enumerate(zip(ms_topics, phd_topics)):
        # Master's topic on the left
        ax3.text(-5, i, ms_topic, ha='right', va='center', 
                fontsize=10, fontweight='bold', color='#2C5F7C')
        # PhD topic on the right  
        ax3.text(5, i, phd_topic, ha='left', va='center',
                fontsize=10, fontweight='bold', color='#1E4A8B')
    
    # Customize axes
    ax3.set_xlim(-100, 100)
    ax3.set_ylim(-0.5, len(y_positions) - 0.5)
    ax3.set_yticks([])
    ax3.set_xlabel('← Master\'s Focus                    PhD Focus →', 
                   fontweight='bold', fontsize=11)
    ax3.set_title('Top Research Topics by Degree Level', 
                  fontweight='bold', fontsize=13)
    
    # Add vertical line at center
    ax3.axvline(x=0, color='black', linewidth=2, linestyle='-')
    
    # Add percentage labels on bars
    for i, val in enumerate(ms_values):
        ax3.text(val/2, i, f'{abs(val)}%', ha='center', va='center',
                color='white', fontweight='bold', fontsize=9)
    for i, val in enumerate(phd_values):
        ax3.text(val/2, i, f'{val}%', ha='center', va='center',
                color='white', fontweight='bold', fontsize=9)
    
    # Add grid for better readability
    ax3.grid(axis='x', alpha=0.3)
    ax3.set_xticks([-100, -75, -50, -25, 0, 25, 50, 75, 100])
    ax3.set_xticklabels(['100%', '75%', '50%', '25%', '0%', 
                         '25%', '50%', '75%', '100%'], fontsize=9)
    
    # Add legend
    ax3.legend(loc='upper right', fontsize=10, framealpha=0.9)
    
    # Overall title
    plt.suptitle("Master's vs PhD: Comprehensive Analysis", 
                fontsize=16, fontweight='bold', y=1.02)
    
    # Save figure
    plt.tight_layout()
    plt.savefig('slide14_masters_phd_comparison_fixed.png', 
                dpi=300, bbox_inches='tight', facecolor='white')
    plt.show()

# Fonksiyonu çalıştır
create_masters_phd_comparison_fixed()