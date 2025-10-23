import pandas as pd
import numpy as np
import os


TARGET_ROOT = './exps_main'
DATASETS = ['etth1', 'etth2', 'ettm1', 'ettm2', 'exchange_ltsf', 'weather_ltsf', 'electricity_ltsf']
PREDS = [96, 192, 336, 720]
SEEDS = [0, 1, 2, 3, 4, 5]

columns = []

for pred in PREDS:
    for seed in SEEDS:
        columns.append(f'{pred}_ND_seed{seed}')
        columns.append(f'{pred}_CRPS_seed{seed}')


for pred in PREDS:
    columns.append(f'{pred}_ND_avg')
    columns.append(f'{pred}_CRPS_avg')

result_df = pd.DataFrame(index=DATASETS, columns=columns)
result_df.index.name = 'Dataset'


for dataset in DATASETS:
    nd_avg_values = {pred: [] for pred in PREDS}
    crps_avg_values = {pred: [] for pred in PREDS}
    
    for pred in PREDS:
        for seed in SEEDS:
            file_path = f'{TARGET_ROOT}/{dataset}_TimeMDN_CTX96_PRED{pred}_seed{seed}/horizons_results.csv'
            
            if os.path.exists(file_path):
                try:
                    df = pd.read_csv(file_path)
                    
                    last_row = df.iloc[-1]
                    
                    nd_value = last_row['test_ND']
                    crps_value = last_row['test_CRPS']
                    
                    result_df.loc[dataset, f'{pred}_ND_seed{seed}'] = nd_value
                    result_df.loc[dataset, f'{pred}_CRPS_seed{seed}'] = crps_value
                    
                    nd_avg_values[pred].append(nd_value)
                    crps_avg_values[pred].append(crps_value)
                    
                except Exception as e:
                    print(f'Error reading {file_path}: {e}')
                    result_df.loc[dataset, f'{pred}_ND_seed{seed}'] = np.nan
                    result_df.loc[dataset, f'{pred}_CRPS_seed{seed}'] = np.nan
                    nd_avg_values[pred].append(np.nan)
                    crps_avg_values[pred].append(np.nan)
            else:
                print(f'File not found: {file_path}')
                result_df.loc[dataset, f'{pred}_ND_seed{seed}'] = np.nan
                result_df.loc[dataset, f'{pred}_CRPS_seed{seed}'] = np.nan
                nd_avg_values[pred].append(np.nan)
                crps_avg_values[pred].append(np.nan)
    
    for pred in PREDS:
        if any(not np.isnan(v) for v in nd_avg_values[pred]):
            result_df.loc[dataset, f'{pred}_ND_avg'] = np.nanmean(nd_avg_values[pred])
        if any(not np.isnan(v) for v in crps_avg_values[pred]):
            result_df.loc[dataset, f'{pred}_CRPS_avg'] = np.nanmean(crps_avg_values[pred])

output_file = 'statistical_results.csv'
result_df.to_csv(output_file)
print(f'Results saved to {output_file}')

print('\nResults Summary:')
print(result_df)

print('\nColumn order:')
for i, col in enumerate(result_df.columns):
    print(f'{i+1}. {col}')
