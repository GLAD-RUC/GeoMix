import pandas as pd
import tqdm

df1 = pd.read_csv('./data/ConductData/DiffMixData.csv')
df2 = pd.read_csv('./data/ConductData/CALiSol.csv')

output_rows = []
eps = 1e-5
cnt = 0

for idx, row in df1.iterrows():
    cnt += 1
    if cnt % 10 == 0:
        print(cnt)
    salt_name = row['salt']
    solvent_set = set()
    solvent_ratios = {}
    for i in range(1, 5):
        if row[f'sub{i}_name'] != 'NULL' and row[f'x{i} (mole fraction)'] > 0:
            solvent_set.add(row[f'sub{i}_name'])
            solvent_ratios[row[f'sub{i}_name']] = row[f'x{i} (mole fraction)']
    
    for idx2, row2 in df2.iterrows():
        if row2['salt'] == salt_name:
            solvent_set2 = set()
            solvent_ratios2 = {}
            for i in range(1, 5):
                if row2[f'sub{i}_name'] != 'NULL' and row2[f'x{i} (mole fraction)'] > 0:
                    solvent_set2.add(row2[f'sub{i}_name'])
                    solvent_ratios2[row2[f'sub{i}_name']] = row2[f'x{i} (mole fraction)']
                
            if solvent_set == solvent_set2:
                ratio_same = True
                for solvent in solvent_set:
                    if solvent_ratios[solvent] - solvent_ratios2[solvent] < eps:
                        ratio_same = False
                
                if ratio_same:
                    print(row)
                    print(row2)
                    print('------------------------')
                else:
                    output_rows.append(row)

output_df = pd.DataFrame(output_rows)
output_df.to_csv('./data/ConductData/DiffMixData2.csv', index=False, encoding='utf-8')