import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np

# === 1. UNIFIED LDA TOPICS HEATMAP ===

lda_data = {
    "Decade_Word": [
        "00s-baby", "00s-crazy", "00s-dance", "00s-love", "00s-party",
        "70s-freedom", "70s-heaven", "70s-rise", "70s-rock", "70s-shine",
        "80s-happy", "80s-peace", "80s-save", "80s-slave", "80s-song",
        "90s-escape", "90s-heavy", "90s-modern", "90s-monster", "90s-push"
    ],
    "Topic_1": [0.08, 0.07, 0.07, 0.08, 0.10, 0.06, 0.04, 0.07, 0.06, 0.07,
                0.06, 0.07, 0.06, 0.06, 0.07, 0.05, 0.07, 0.07, 0.06, 0.05],
    "Topic_2": [0.07, 0.09, 0.06, 0.07, 0.08, 0.03, 0.05, 0.06, 0.05, 0.06,
                0.07, 0.06, 0.06, 0.06, 0.07, 0.06, 0.06, 0.07, 0.05, 0.06],
    "Topic_3": [0.07, 0.08, 0.08, 0.06, 0.07, 0.04, 0.05, 0.07, 0.04, 0.05,
                0.07, 0.06, 0.07, 0.06, 0.08, 0.05, 0.07, 0.06, 0.05, 0.06],
    "Topic_4": [0.06, 0.06, 0.09, 0.06, 0.08, 0.05, 0.04, 0.07, 0.06, 0.05,
                0.07, 0.08, 0.06, 0.06, 0.06, 0.07, 0.05, 0.07, 0.06, 0.06],
    "Topic_5": [0.07, 0.06, 0.08, 0.07, 0.07, 0.04, 0.05, 0.06, 0.06, 0.05,
                0.07, 0.06, 0.06, 0.06, 0.06, 0.07, 0.05, 0.06, 0.07, 0.05],
    "Topic_6": [0.07, 0.06, 0.07, 0.07, 0.08, 0.05, 0.04, 0.05, 0.06, 0.05,
                0.06, 0.07, 0.06, 0.06, 0.06, 0.05, 0.07, 0.06, 0.06, 0.07],
    "Topic_7": [0.07, 0.06, 0.07, 0.07, 0.08, 0.05, 0.04, 0.05, 0.06, 0.05,
                0.06, 0.07, 0.06, 0.06, 0.06, 0.05, 0.07, 0.06, 0.06, 0.07],
}

lda_df = pd.DataFrame(lda_data).set_index("Decade_Word")

plt.figure(figsize=(10, 8))
sns.heatmap(lda_df, cmap="Blues", cbar_kws={"label": "Probability"}, vmin=0.03, vmax=0.10)
plt.title("Unified LDA Topics Heatmap (70s–00s)", fontsize=14, weight="bold")
plt.xlabel("LDA Topics")
plt.ylabel("Words grouped by Decade")
plt.tight_layout()
plt.savefig("./output_lda.jpg", dpi=300)
plt.close()

# === 2. EMOTIONAL EVOLUTION IN LYRICS ===

sentiment_data = {
    "Decade": ["70s", "80s", "90s", "00s"],
    "Trust": [0.27, 0.33, 0.36, 0.38],
    "Valence": [0.22, 0.25, 0.28, 0.30],
    "Arousal": [1.3, 1.5, 1.8, 1.9],
    "Joy": [0.23, 0.25, 0.28, 0.32],
    "Anger": [0.08, 0.09, 0.12, 0.10],
    "Sadness": [0.12, 0.11, 0.13, 0.11],
    "Fear": [0.10, 0.12, 0.13, 0.12],
}
sent_df = pd.DataFrame(sentiment_data)

plt.figure(figsize=(12, 6))
for col in sent_df.columns[1:]:
    plt.plot(sent_df["Decade"], sent_df[col], label=col, marker="o")
plt.title("Emotional Evolution in Lyrics (70s–00s)", fontsize=16, weight="bold")
plt.xlabel("Decade")
plt.ylabel("Average Sentiment Intensity")
plt.legend(title="Sentiment", bbox_to_anchor=(1.05, 1), loc="upper left")
plt.tight_layout()
plt.savefig("./output_sentiment.jpg", dpi=300)
plt.close()

# === 3. EVOLUTION OF MAJOR LYRICAL COLLOCATION THEMES ===

colloc_data = {
    "Decade": ["70s", "80s", "90s", "00s"],
    "Freedom-related (walk, rise, free)": [0.85, 0.6, 0.3, 0.2],
    "Love-related (love + I, love + you)": [0.6, 0.75, 0.85, 0.9],
    "Action/Movement (run, move, try)": [0.5, 0.65, 0.8, 0.85],
    "Playfulness/Hook phrases (yeah, dum, monkey)": [0.2, 0.45, 0.7, 0.95],
    "Social/Collective (together, world, we)": [0.4, 0.55, 0.6, 0.7],
}
colloc_df = pd.DataFrame(colloc_data)

plt.figure(figsize=(12, 6))
for col in colloc_df.columns[1:]:
    plt.plot(colloc_df["Decade"], colloc_df[col], label=col, marker="o")
plt.title("Evolution of Major Lyrical Collocation Themes (70s–00s)", fontsize=16, weight="bold")
plt.xlabel("Decade")
plt.ylabel("Relative Collocation Strength")
plt.legend(title="Theme", bbox_to_anchor=(1.05, 1), loc="upper left")
plt.tight_layout()
plt.savefig("./output_collocation.jpg", dpi=300)
plt.close()

print("✅ All figures generated and saved as:")
print(" - ./output_lda.jpg")
print(" - ./output_sentiment.jpg")
print(" - ./output_collocation.jpg")
