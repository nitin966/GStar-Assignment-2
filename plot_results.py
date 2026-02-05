import matplotlib.pyplot as plt
import numpy as np

def plot_training_results():
    """
    Plots the accuracy curves for the GRPO and Dr.GRPO experiments.
    """
    # --- Data Extracted From Your Logs ---

    # GRPO (L=256)
    grpo_256_steps = [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120]
    grpo_256_accuracy = [0.4, 0.6, 6.2, 17.5, 26.4, 30.2, 34.0, 34.2, 37.0, 38.5, 39.9, 38.2, 41.3]

    # Dr.GRPO (L=256)
    dr_grpo_256_steps = [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130]
    dr_grpo_256_accuracy = [0.4, 0.3, 12.7, 23.6, 27.7, 34.3, 37.6, 40.6, 43.7, 46.5, 47.3, 48.8, 48.8, 37.8]
    
    # GRPO (L=512)
    grpo_512_steps = np.arange(0, 151, 10) # Steps from 0 to 150, every 10
    grpo_512_accuracy = [14.7, 25.3, 42.5, 47.9, 49.3, 50.9, 51.6, 51.2, 51.1, 50.6, 53.2, 52.9, 52.6, 52.7, 51.0, 49.4]
    
    # Dr.GRPO (L=512)
    dr_grpo_512_steps = [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130]
    dr_grpo_512_accuracy = [14.7, 24.6, 41.8, 46.9, 49.4, 49.7, 50.2, 51.8, 56.0, 54.8, 52.8, 49.3, 46.4, 35.4]

    baseline_accuracy = 37.0

    # --- Plotting Setup ---
    plt.style.use('seaborn-v0_8-whitegrid')
    fig, ax = plt.subplots(figsize=(14, 8))

    # --- Plot Each Experiment ---
    ax.plot(grpo_256_steps, grpo_256_accuracy, marker='o', linestyle='-', label='GRPO (L=256)', markersize=5)
    ax.plot(dr_grpo_256_steps, dr_grpo_256_accuracy, marker='X', linestyle='-', label='Dr.GRPO (L=256)', markersize=6)
    ax.plot(grpo_512_steps, grpo_512_accuracy, marker='s', linestyle='--', label='GRPO (L=512)', markersize=5)
    ax.plot(dr_grpo_512_steps, dr_grpo_512_accuracy, marker='D', linestyle='--', label='Dr.GRPO (L=512)', markersize=5)

    # --- Plot Baseline and Final Touches ---
    ax.axhline(y=baseline_accuracy, color='r', linestyle=':', linewidth=2, label=f'L=1024 Zero-Shot Baseline ({baseline_accuracy}%)')

    ax.set_title('Model Accuracy vs. Training Steps on Countdown Task', fontsize=16, fontweight='bold')
    ax.set_xlabel('Training Steps', fontsize=12)
    ax.set_ylabel('Accuracy (%)', fontsize=12)
    ax.legend(fontsize=11, loc='lower right')
    ax.set_ylim(0, 65) # Set a consistent y-axis limit for better comparison
    ax.set_xlim(0, max(grpo_512_steps) + 5) # Adjust x-axis to fit all data
    ax.tick_params(axis='both', which='major', labelsize=10)
    ax.grid(True, which='both', linestyle='--', linewidth=0.5)
    
    # --- Save and Show Plot ---
    output_filename = 'training_comparison.png'
    plt.savefig(output_filename, dpi=300, bbox_inches='tight')
    print(f"Plot saved successfully as '{output_filename}'")
    plt.show()

if __name__ == '__main__':
    plot_training_results()


