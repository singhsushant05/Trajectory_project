import matplotlib.pyplot as plt
import matplotlib.patches as patches

fig, ax = plt.subplots(figsize=(10, 4))
ax.axis('off')

# Full trajectory line
plt.plot([1, 9], [3, 3], color='gray', linestyle='--', linewidth=2)
for i in range(1, 10):
    plt.plot(i, 3, marker='o', color='gray', markersize=8)
ax.text(5, 3.3, "Raw Trajectory Recording", fontsize=12, fontweight='bold', ha='center')

# Windowing explanation
ax.text(0.5, 2.2, "Sliding Window Extraction:", fontsize=12, fontweight='bold', ha='left')

# Obs window
rect_obs = patches.Rectangle((0.8, 1.7), 3.4, 0.6, linewidth=2, edgecolor='blue', facecolor='#e6f2ff')
ax.add_patch(rect_obs)
for i in range(1, 5):
    plt.plot(i, 2, marker='o', color='blue', markersize=8)
ax.text(2.5, 1.4, "Observed (8 frames)", fontsize=10, ha='center', color='blue')

# Pred window
rect_pred = patches.Rectangle((4.8, 1.7), 4.4, 0.6, linewidth=2, edgecolor='red', facecolor='#ffe6e6')
ax.add_patch(rect_pred)
for i in range(5, 10):
    plt.plot(i, 2, marker='o', color='red', markersize=8)
ax.text(7, 1.4, "Target / Predicted (12 frames)", fontsize=10, ha='center', color='red')

# Normalization explanation
ax.text(0.5, 0.5, "Coordinate Normalization:", fontsize=12, fontweight='bold', ha='left')

# Arrow pointing to the last obs frame
ax.annotate('Last observed position becomes\nthe Origin (0,0)', 
            xy=(4.0, 1.9), xytext=(4.0, 0.5),
            arrowprops=dict(facecolor='black', shrink=0.05, width=1.5, headwidth=8),
            ha='center', fontsize=11, fontweight='bold')

plt.xlim(0, 10)
plt.ylim(0, 3.8)
plt.tight_layout()
plt.savefig('sliding_window.png', dpi=300, bbox_inches='tight')
print("sliding_window.png saved.")
