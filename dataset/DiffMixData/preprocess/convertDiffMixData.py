import pandas as pd

df = pd.read_csv('./data/DiffMixData/published_AEM_data.csv')

output_rows = []
for idx, row in df.iterrows():
    output_row = {
        "sub1_name": "NULL",
        "x1 (mole fraction)": 0,
        "sub2_name": "NULL",
        "x2 (mole fraction)": 0,
        "sub3_name": "NULL",
        "x3 (mole fraction)": 0,
        "sub4_name": "NULL",
        "x4 (mole fraction)": 0
    }
    
    iddx = 1
    for i in range(1,4):
        if row['x'+str(i)+' (mole fraction)'] > 0:
            output_row['sub'+str(iddx)+'_name'] = row['sub'+str(i)+'_name']
            output_row['x'+str(iddx)+' (mole fraction)'] = row['x'+str(i)+' (mole fraction)']
            iddx += 1
    
    output_row['salt'] = row['salt']
    output_row['x5 (anion, mole fraction)'] = row['x4 (anion, mole fraction)']
    output_row['x6 (cation, mole fraction)'] = row['x5 (cation, mole fraction)']
    output_row["temperature (K)"] = row["temperature (K)"]
    output_row["ionic conductivity (mS/cm)"] = row["ionic conductivity (mS/cm)"]

    output_rows.append(output_row)

output_df = pd.DataFrame(output_rows)
output_df.to_csv('./data/ConductData/DiffMixData.csv', index=False)