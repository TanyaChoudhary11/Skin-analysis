import pandas as pd

input_csv = 'PythonAssignment1_Skin_Analysis_Dataset.csv'  
output_csv = 'output2_filled.csv'  
df = pd.read_csv(input_csv)

numeric_cols = df.select_dtypes(include=['number']).columns
for col in numeric_cols:
    df[col].fillna(df[col].mean(), inplace=True)

categorical_cols = df.select_dtypes(include=['object', 'category']).columns
for col in categorical_cols:
    df[col].fillna('Dust', inplace=True)

df.to_csv(output_csv, index=False)
print(f"Missing values have been filled and saved to {output_csv}")
