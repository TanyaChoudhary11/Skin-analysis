import pandas as pd

# Load dataset
df = pd.read_csv("Skin_Analysis_Dataset_Augmented.csv")

# Sort by 'Skin Type'
df_sorted = df.sort_values(by=['Skin Type'])

# Save the sorted dataset
df_sorted.to_csv("Skin_Analysis_Dataset_Sorted1.csv", index=False)

print("✅ Dataset sorted by Skin Type and saved as 'Skin_Analysis_Dataset_Sorted.csv'")
