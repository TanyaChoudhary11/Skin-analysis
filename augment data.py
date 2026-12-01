import pandas as pd
import numpy as np
from sklearn.utils import resample

data = pd.read_csv('output2_filled.csv')

skin_type_counts = data['Skin Type'].value_counts()
minority_skin_type = skin_type_counts.idxmin()
minority_data = data[data['Skin Type'] == minority_skin_type]
synthetic_data = resample(minority_data, 
                          replace=True, 
                          n_samples=100,  
                          random_state=42)
data_augmented = pd.concat([data, synthetic_data])

data_augmented['Hydration Score'] = data_augmented['Water Intake (liters/day)'] / data_augmented['Age']

bins = [0, 2, 5, np.inf]
labels = ['Low', 'Moderate', 'High']
data_augmented['Sun Exposure Category'] = pd.cut(data_augmented['Sun Exposure (hours/day)'], bins=bins, labels=labels)

noise = np.random.normal(0, 0.1, size=data_augmented.shape[0])
data_augmented['Water Intake (liters/day)'] = data_augmented['Water Intake (liters/day)'] + noise

data_augmented['Water Intake (liters/day)'] = data_augmented['Water Intake (liters/day)'].clip(lower=0)

noise = np.random.normal(0, 0.2, size=data_augmented.shape[0])
data_augmented['Sun Exposure (hours/day)'] = data_augmented['Sun Exposure (hours/day)'] + noise

data_augmented['Sun Exposure (hours/day)'] = data_augmented['Sun Exposure (hours/day)'].clip(lower=0)

augmented_file_path = 'Skin_Analysis_Dataset_Augmented.csv'
data_augmented.to_csv(augmented_file_path, index=False)

print(f"Augmented dataset saved to {augmented_file_path}")
