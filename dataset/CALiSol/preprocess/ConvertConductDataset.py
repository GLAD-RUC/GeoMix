import pandas as pd

solvent_name_ls = [
    'EC', 'PC', 'DMC', 'EMC', 'DEC', 'DME', 'DMSO', 'AN', 'MOEMC',
    'TFP', 'EA', 'MA', 'FEC', 'DOL', '2-MeTHF', 'DMM', 'Freon 11',
    'Methylene chloride', 'THF', 'Toluene', 'Sulfolane', '2-Glyme',
    '3-Glyme', '4-Glyme', '3-Me-2-Oxazolidinone', '3-MeSulfolane',
    'Ethyldiglyme', 'DMF', 'Ethylbenzene', 'Ethylmonoglyme', 'Benzene',
    'g-Butyrolactone', 'Cumene', 'Propylsulfone', 'Pseudocumeme',
    'TEOS', 'm-Xylene', 'o-Xylene'
]

salt_name_ls = [
    'LiPF6', 'LiBF4', 'LiAsF6', 'LiBOB', 'LiBPFPB', 'LiBMB', 'LiFSI',
    'LiTDI', 'LiPDI', 'LiTFSI', 'LiClO4', 'LiCF3SO3', 'LiN(CF3SO2)2'
]

molar_weights = {'EC': 88.06, 'PC': 102.08, 'DMC': 90.08,'EMC': 104.10, 'DEC': 118.132, 'DME': 90.12, 'DMSO': 78.13, 'AN': 41.05, 'MOEMC': 134.13, 'TFP': 344.07, 'EA': 88.10, 'MA': 74.08, 'FEC': 106.05, 'DOL': 74.08, '2-MeTHF': 86.13, 'DMM': 162.2, 'Freon 11': 137.36, 'Methylene chloride': 84.93, 'THF': 72.10, 'Toluene': 92.14, 'Sulfolane': 120.17, '2-Glyme': 134.17, '3-Glyme': 178.22, '4-Glyme': 222.28, '3-Me-2-Oxazolidinone': 101.10, '3-MeSulfolane': 134.20, 'Ethyldiglyme': 134.17, 'DMF': 73.09, 'Ethylbenzene': 106.17, 'Ethylmonoglyme': 76.10, 'Benzene': 78.11, 'g-Butyrolactone': 86.09, 'Cumene': 120.19, 'Propylsulfone': 150.24, 'Pseudocumeme': 120.19, 'TEOS': 208.33, 'm-Xylene': 106.17, 'o-Xylene': 106.16} # Molar weights of different organic solvents  [g / mol]

molar_weights_salts = {'LiPF6': 151.91, 'LiBF4': 93.75, 'LiFSI': 187.7, 'LiTDI': 192.1, 'LiPDI': 242.1, 'LiTFSI': 287.07, 'LiClO4': 160.44, 'LiAsF6': 195.9, 'LiBOB': 193.79, 'LiCF3SO3': 156.01, 'LiBPFPB': 193.8, 'LiBMB': 221.85, 'LiN(CF3SO2)2': 287.07} # Molar weights of salts in [g / mol]. Note that LiClO4 exists in hydrous and anyhydrous form

densities = {'EC': 1.3210, 'PC': 1.205, 'DMC': 1.07, 'EMC': 0.902, 'DEC': 0.975, 'DME': 0.86, 'DMSO': 1.1004, 'AN': 0.786, 'MOEMC': 1.5, 'TFP': 1.487, 'EA': 0.902, 'MA': 0.932, 'FEC': 1.454, 'DOL': 1.06, '2-MeTHF': 0.854, 'DMM': 0.902, 'Freon 11': 1.49, 'Methylene chloride': 1.33, 'THF': 0.888, 'Toluene': 0.867, 'Sulfolane': 1.26, '2-Glyme': 0.937, '3-Glyme': 0.986, '4-Glyme': 1.009, '3-Me-2-Oxazolidinone': 1.17, '3-MeSulfolane': 1.20, 'Ethyldiglyme': 0.937, 'DMF': 0.944, 'Ethylbenzene': 0.866, 'Ethylmonoglyme': 0.965, 'Benzene': 0.876, 'g-Butyrolactone': 1.13, 'Cumene': 0.862, 'Propylsulfone': 1.109, 'Pseudocumeme': 0.876, 'TEOS': 0.940, 'm-Xylene': 0.860, 'o-Xylene': 0.87596} # g / cm3 at 25 C

df = pd.read_csv('./data/CALiSol23_cleaned.csv')
solvent_ratio_cols = df.columns[df.columns.get_loc('solvent ratio type')+1:]

output_rows = []

for idx, row in df.iterrows():
    # print(row)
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
    salt_name = row['salt']

    solvent_set = {}
    solvent_ratios = row[solvent_ratio_cols].values.astype(float)
    for solvent_name, ratio in zip(solvent_name_ls, solvent_ratios):
        if ratio > 0:
            solvent_set[solvent_name] = ratio
        
    if len(solvent_set) >= 5:
        print(solvent_set)

    # get salt molar
    if row['c units'] == 'mol/kg':
        # first get the full solvent weight to get the salt n
        weight_dict = {}
        if row['solvent ratio type'] == 'v': # volume ratio
            for solvent_name, ratio in solvent_set.items():
                weight_dict[solvent_name] = ratio * densities[solvent_name] # g = cm3 * g/cm3
        elif row['solvent ratio type'] == 'mol': # mol ratio
            for solvent_name, ratio in solvent_set.items():
                weight_dict[solvent_name] = ratio * molar_weights[solvent_name] # g = mol * g/mol
        elif row['solvent ratio type'] == 'w': # weight ratio
            for solvvent_name, ratio in solvent_set.items():
                weight_dict[solvent_name] = ratio # g = g
        
        sum_solv_weight = sum(weight_dict.values())
        salt_molar = row['c'] * sum_solv_weight / 1000 # mol = mol/kg * g / 1000
    
    elif row['c units'] == 'mol/l':
        # first get the full solvent volume to get the salt n
        volume_dict = {}
        if row['solvent ratio type'] == 'w': # weight ratio
            for solvent_name, ratio in solvent_set.items():
                volume_dict[solvent_name] = ratio / densities[solvent_name] # cm3 = g / g/cm3
        elif row['solvent ratio type'] == 'mol': # mol ratio
            for solvent_name, ratio in solvent_set.items():
                volume_dict[solvent_name] = ratio * molar_weights[solvent_name] / densities[solvent_name] # cm3 = mol * g/mol / g/cm3
        elif row['solvent ratio type'] == 'v': # volume ratio
            for solvent_name, ratio in solvent_set.items():
                volume_dict[solvent_name] = ratio # cm3 = cm3
        
        sum_solv_volume = sum(volume_dict.values())
        salt_molar = row['c'] * sum_solv_volume / 1000 # mol = mol/l * cm3 / 1000

    # get solvent molar
    molar_dict = {}
    if row['solvent ratio type'] == 'w': # weight ratio
        for solvent_name, ratio in solvent_set.items():
            molar_dict[solvent_name] = ratio / molar_weights[solvent_name] # mol = g / g/mol
    elif row['solvent ratio type'] == 'mol': # mol ratio
        for solvent_name, ratio in solvent_set.items():
            molar_dict[solvent_name] = ratio # mol = mol
    elif row['solvent ratio type'] == 'v': # volume ratio
        for solvent_name, ratio in solvent_set.items(): # mol = cm3 * g/cm3 / g/mol
            molar_dict[solvent_name] = ratio * densities[solvent_name] / molar_weights[solvent_name]

    # normalization
    sum_solv_molar = sum(molar_dict.values())
    sum_molar = sum_solv_molar + 2 * salt_molar # all anion/cation ratio is 1:1 

    molar_ratio_dict = {}
    iddx = 1
    for solvent_name, ratio in molar_dict.items():
        molar_ratio_dict[solvent_name] = ratio / sum_molar
        output_row['sub'+str(iddx)+'_name'] = solvent_name
        output_row['x'+str(iddx)+' (mole fraction)'] = molar_ratio_dict[solvent_name]
        iddx += 1

    output_row['salt'] = row['salt']
    output_row['x5 (anion, mole fraction)'] = salt_molar / sum_molar
    output_row['x6 (cation, mole fraction)'] = salt_molar / sum_molar
    output_row["temperature (K)"] = row['T']
    output_row["ionic conductivity (mS/cm)"] = row['k']

    output_rows.append(output_row)
    # print(output_row)

output_df = pd.DataFrame(output_rows)

output_df.to_csv('./data/ConductData/CALiSol.csv', index=False, encoding='utf-8')