import os
import pandas as pd

origin = os.path.join(os.path.dirname(__file__), '..', 'SMSSpamCollection')

df = pd.read_csv(origin, sep='\t', header=None, names=['v1', 'v2'])

output_path = os.path.join(os.path.dirname(__file__), 'spam.csv')
df.to_csv(output_path, index=False)
print(f"Created {output_path} with {len(df)} rows")
print(df.head())
