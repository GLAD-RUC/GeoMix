import urllib
import pickle
import os
import pandas as pd
import numpy as np
import csv

import pandas as pd
# from transform_smiles import create_pytorch_geometric_graph_data_list_from_smiles_and_labels, get_all_atoms, calmv


names_solvents = {
    'EC' : "Ethylene carbonate",
    'PC' : "Propylene carbonate",
    'DMC' : "Dimethyl carbonate",
    'EMC' : "Ethyl Methyl Carbonate", 
    'DEC' : "Diethyl carbonate",
    'DME' : "Dimethoxyethane", 
    'DMSO' : "Dimethyl sulfoxide", 
    'AN' : "Acetonitrile", 
    'MOEMC' : "2-Methoxyethyl (methyl) carbonate", 
    'TFP' : "Tris(2,2,2-trifluoroethyl) phosphate", 
    'EA' : "Ethyl acetate", 
    'MA' : "Methyl acetate", 
    'FEC' : "Fluoroethylene carbonate", 
    'DOL': "Dioxolane", 
    '2-MeTHF': "2-Methyltetrahydrofuran", 
    'DMM' : "Dipropylene glycol dimethyl ether", 
    'Freon 11' : "Trichlorofluoromethane", 
    'Methylene chloride' : 'Methylene chloride', 
    'THF' : "Tetrahydrofuran", 
    'Toluene' : "Toluene", 
    'Sulfolane' : "Sulfolane", 
    '2-Glyme': "Diglyme", 
    '3-Glyme': "Triglyme", 
    '4-Glyme': "tetraglyme", 
    '3-Me-2-Oxazolidinone' : "3-Me-2-Oxazolidinone", 
    '3-MeSulfolane' : "3-Methylsulfolane", 
    'Ethyldiglyme' : "2-(2-Ethoxyethoxy)ethanol", 
    'DMF' : "Dimethylformamide", 
    'Ethylbenzene': 'Ethylbenzene', 
    'Ethylmonoglyme': "ethylene glycol monomethyl", 
    'Benzene' : "Benzene", 
    'g-Butyrolactone' : "gamma-Butyrolactone", 
    'Cumene' : "Cumene", 
    'Propylsulfone' : 'Propyl sulfone', 
    'Pseudocumeme' : "1,2,4-Trimethylbenzene", 
    'TEOS' : "Tetraethyl orthosilicate", 
    'm-Xylene' : 'm-Xylene', 
    'o-Xylene' : 'o-Xylene'
}

smiles_solvents = {
    'EC': 'C1COC(=O)O1',
    'PC': 'CC1COC(=O)O1',
    'DMC': 'COC(=O)OC', 
    'EMC': 'CCOC(=O)OC',
    'DEC': 'CCOC(=O)OCC',
    'DME': 'COCCOC',
    'DMSO': 'CS(=O)C',
    'AN': 'CC#N',
    'MOEMC': 'C[C@@H]1CCO[C@@H]2N1C(=O)C3=C(C(=O)C(=CN3C2)C4=NN=C(S4)CC5=C(C=C(C=C5)F)F)OC(=O)OCCOC',
    'TFP': 'C(C(F)(F)F)OP(=O)(OCC(F)(F)F)OCC(F)(F)F', 
    'EA': 'CCOC(=O)C',
    'MA': 'CC(=O)OC',
    'FEC': 'C1C(OC(=O)O1)F',
    'DOL': 'C1COCO1',
    '2-MeTHF': 'CC1CCCO1',
    'DMM': 'CCC(O)OCCCOC',
    'Freon 11': 'C(F)(Cl)(Cl)Cl',
    'Methylene chloride': 'C(Cl)Cl',
    'THF': 'C1CCOC1',
    'Toluene': 'CC1=CC=CC=C1',
    'Sulfolane': 'C1CCS(=O)(=O)C1',
    '2-Glyme': 'COCCOCCOC',
    '3-Glyme': 'COCCOCCOCCOC',
    '4-Glyme': 'COCCOCCOCCOCCOC',
    '3-Me-2-Oxazolidinone': 'CN1CCOC1=O',
    '3-MeSulfolane': 'CC1CCS(=O)(=O)C1',
    'Ethyldiglyme': 'CCOCCOCCO',
    'DMF': 'CN(C)C=O',
    'Ethylbenzene': 'CCC1=CC=CC=C1',
    'Ethylmonoglyme': 'COCCO',
    'Benzene': 'C1=CC=CC=C1',
    'g-Butyrolactone': 'C1CC(=O)OC1',
    'Cumene': 'CC(C)C1=CC=CC=C1', 
    'Propylsulfone': 'CCCS(=O)(=O)CCC', 
    'Pseudocumeme': 'CC1=CC(=C(C=C1)C)C', 
    'TEOS': 'CCO[Si](OCC)(OCC)OCC', 
    'm-Xylene': 'CC1=CC(=CC=C1)C',
    'o-Xylene': 'CC1=CC=CC=C1C'
}

molar_weights = {'EC': 88.06,
       'PC' : 102.08, 'DMC' : 90.08,'EMC' : 104.10, 'DEC' : 118.132,
        'DME' : 90.12, 'DMSO' : 78.13, 'AN': 41.05, 'MOEMC': 134.13, 'TFP': 344.07, 'EA' : 88.10,
       'MA': 74.08, 'FEC': 106.05, 'DOL': 74.08, '2-MeTHF' : 86.13, 'DMM': 162.2, 'Freon 11' : 137.36,
       'Methylene chloride' : 84.93,
       'THF' : 72.10, 'Toluene' : 92.14, 'Sulfolane' : 120.17, '2-Glyme' : 134.17, '3-Glyme' : 178.22,
                 '4-Glyme' : 222.28,
       '3-Me-2-Oxazolidinone' : 101.10, '3-MeSulfolane' : 134.20, 'Ethyldiglyme': 134.17, 'DMF' : 73.09,
       'Ethylbenzene' : 106.17, 'Ethylmonoglyme' : 76.10, 'Benzene' : 78.11, 'g-Butyrolactone' : 86.09,
       'Cumene' : 120.19, 'Propylsulfone' : 150.24, 'Pseudocumeme' : 120.19, 'TEOS' : 208.33, 'm-Xylene' : 106.17,
       'o-Xylene' : 106.16} # Molar weights of different organic solvents  [g / mol]

molar_weights_salts = {'LiPF6' : 151.91, 'LiBF4': 93.75,
                      'LiFSI': 187.7, 'LiTDI' : 192.1, 'LiPDI' : 242.1, 'LiTFSI' : 287.07, 'LiClO4' : 160.44, 'LiAsF6' : 195.9,
 'LiBOB' : 193.79, 'LiCF3SO3' : 156.01, 'LiBPFPB' : 193.8, 'LiBMB': 221.85, 'LiN(CF3SO2)2' : 287.07} # Molar weights of salts in [g / mol]. Note that LiClO4 exists in hydrous and anyhydrous form
# Note that the weight of LiBMB was calculated theoretically

names_salts = {'LiPF6' : "Lithium hexafluorophosphate", 'LiBF4': "Lithium tetrafluoroborate",
                      'LiFSI': "Lithium Bis(fluorosulfonyl)imide", 'LiTDI' : "lithium 2-trifluoromethyl-4,5-dicyanoimidazole", 
               'LiPDI' : "lithium 4,5-dicyano-2-(pentafluoroethyl)imidazolide", 'LiTFSI': "Lithium bis(trifluoromethanesulfonyl)imide", 
               'LiClO4' : "Lithium perchlorate", 'LiAsF6' : "Lithium hexafluoroarsenate(V)",
 'LiBOB' : "Lithium bis(oxalato)borate", 'LiCF3SO3' : "Lithium triflate", 'LiBPFPB' : "Lithium bis(oxalate)borate",
               'LiBMB' : "lithium bis(malonato)borate", 'LiN(CF3SO2)2' : "lithium bis(trifluoromethanesulfonimide)"}

densities = {'EC': 1.3210,
       'PC' : 1.205, 'DMC' : 1.07, 'EMC' : 0.902, 'DEC' : 0.975,
        'DME' : 0.86, 'DMSO' : 1.1004, 'AN': 0.786, 'MOEMC': 1.5, 'TFP': 1.487, 'EA' : 0.902,
       'MA': 0.932, 'FEC': 1.454, 'DOL': 1.06, '2-MeTHF' : 0.854, 'DMM': 0.902, 'Freon 11': 1.49, 'Methylene chloride': 1.33,
       'THF': 0.888, 'Toluene' : 0.867, 'Sulfolane' : 1.26, '2-Glyme': 0.937, '3-Glyme': 0.986, '4-Glyme': 1.009,
       '3-Me-2-Oxazolidinone': 1.17, '3-MeSulfolane': 1.20, 'Ethyldiglyme' : 0.937, 'DMF': 0.944,
       'Ethylbenzene': 0.866, 'Ethylmonoglyme': 0.965, 'Benzene': 0.876, 'g-Butyrolactone' : 1.13,
       'Cumene': 0.862, 'Propylsulfone' : 1.109, 'Pseudocumeme': 0.876, 'TEOS': 0.940, 'm-Xylene' : 0.860,
       'o-Xylene': 0.87596} # g / cm3 at 25 C

# os.chdir('/home/zhouyf06/code/molsets/formulation_data/CALiSol-23')

# smiles_dict = {}
# with open('calisolsmile.csv','r',encoding='utf-8') as file1:
#     file_lines = file1.readlines()
#     for line in file_lines:
#         parts = line.strip().split(' ; ')
#         if len(parts) >= 3:
#             key = parts[1]
#             value = parts[2]
#             smiles_dict[key] = value

df = pd.read_csv('CALiSol-23 Dataset.txt')

df = df.dropna(subset=['k'])

# df['k'] = np.log(1 + df['k'])

# df["solvant_sum"] = df.iloc[:,7:].sum(axis=1)

num_all_data = len(df)

# for solvent ratio represent by w
solvent_ratio_w_w = df[(df['solvent ratio type'] == 'w') &  (df['c units'] == 'mol/kg')].copy()

solvent_ratio_w_v = df[(df['solvent ratio type'] == 'w') &  (df['c units'] == 'mol/l')].copy()

assert (len(solvent_ratio_w_w)+len(solvent_ratio_w_v)) == len(df[df['solvent ratio type'] == 'w'])


# solvent_ratio_w_w

solvent_ratio_w_w_rho = solvent_ratio_w_w.copy()

for lq in names_solvents.keys():
    solvent_ratio_w_w_rho.loc[:,lq]/=densities[lq]

solvent_ratio_w_w['solvents_rho'] = solvent_ratio_w_w.iloc[:,7:].sum(axis=1) / solvent_ratio_w_w_rho.iloc[:,7:].sum(axis=1)

for lq in names_solvents.keys():
    solvent_ratio_w_w.loc[:,lq]/=molar_weights[lq]
    
solvent_ratio_w_w.loc[:,"c"]/= 1000

solvent_ratio_w_w["solution_mol_sum"] = solvent_ratio_w_w.iloc[:,7:45].sum(axis=1) + solvent_ratio_w_w["c"]

# solvent_ratio_w_w.loc[:,'solvents_rho'] = -1

for ing in ["c"]+list(names_solvents.keys()):
    solvent_ratio_w_w.loc[:,ing]/=solvent_ratio_w_w["solution_mol_sum"]

# solvent_ratio_w_v
solvent_ratio_w_v_rho = solvent_ratio_w_v.copy()

for lq in names_solvents.keys():
    solvent_ratio_w_v_rho.loc[:,lq]/=densities[lq]

solvent_ratio_w_v['solvents_rho'] = solvent_ratio_w_v.iloc[:,7:].sum(axis=1) / solvent_ratio_w_v_rho.iloc[:,7:].sum(axis=1)

solvent_ratio_w_v.loc[:,"c"]/= 1000 * solvent_ratio_w_v['solvents_rho']

for lq in names_solvents.keys():
    solvent_ratio_w_v.loc[:,lq]/=molar_weights[lq]

solvent_ratio_w_v["solution_mol_sum"] = solvent_ratio_w_v.iloc[:,7:45].sum(axis=1) + solvent_ratio_w_v["c"]

for ing in ["c"]+list(names_solvents.keys()):
    solvent_ratio_w_v.loc[:,ing]/=solvent_ratio_w_v["solution_mol_sum"]


# for solvent ratio represent by v
solvent_ratio_v = df[df['solvent ratio type'] == 'v'].copy()

assert len(solvent_ratio_v) == len(solvent_ratio_v[solvent_ratio_v['c units'] == 'mol/l'])

solvent_ratio_v_rho = solvent_ratio_v.copy()

for lq in names_solvents.keys():
    solvent_ratio_v_rho.loc[:, lq] = solvent_ratio_v_rho.loc[:, lq].astype(float)
    solvent_ratio_v_rho.loc[:,lq]*=densities[lq]

solvent_ratio_v['solvents_rho'] = solvent_ratio_v_rho.iloc[:,7:].sum(axis=1) / solvent_ratio_v.iloc[:,7:].sum(axis=1)

solvent_ratio_v.loc[:,"c"]/= 1000

for lq in names_solvents.keys():
    solvent_ratio_v.loc[:,lq] *= densities[lq] / molar_weights[lq]

solvent_ratio_v["solution_mol_sum"] = solvent_ratio_v.iloc[:,7:45].sum(axis=1) + solvent_ratio_v["c"]

for ing in ["c"]+list(names_solvents.keys()):
    solvent_ratio_v.loc[:,ing]/=solvent_ratio_v["solution_mol_sum"]



# for solvent ratio represent by mol
solvent_ratio_m = df[df['solvent ratio type'] == 'mol'].copy()

assert len(solvent_ratio_m) == len(solvent_ratio_m[solvent_ratio_m['c units'] == 'mol/l'])

solvent_ratio_m_w = solvent_ratio_m.copy()

solvent_ratio_m_v = solvent_ratio_m.copy()

for lq in names_solvents.keys():
    solvent_ratio_m_v.loc[:,lq] *= molar_weights[lq]/densities[lq]

for lq in names_solvents.keys():
    solvent_ratio_m_w.loc[:,lq] *= molar_weights[lq]

solvent_ratio_m.loc[:,"c"] *= solvent_ratio_m_v.iloc[:,7:].sum(axis=1)/1000

solvent_ratio_m['solvents_rho'] = solvent_ratio_m_w.iloc[:,7:].sum(axis=1)/solvent_ratio_m_v.iloc[:,7:].sum(axis=1)

solvent_ratio_m["solution_mol_sum"] = solvent_ratio_m.iloc[:,7:45].sum(axis=1) + solvent_ratio_m["c"]

for ing in ["c"]+list(names_solvents.keys()):
    solvent_ratio_m.loc[:,ing]/=solvent_ratio_m["solution_mol_sum"]


print(f"wwrate: {len(solvent_ratio_w_w)/num_all_data}, wvrate: {len(solvent_ratio_w_v)/num_all_data}, vrate: {len(solvent_ratio_v)/num_all_data}, mrate: {len(solvent_ratio_m)/num_all_data}")

all_data = pd.concat([solvent_ratio_w_w, solvent_ratio_w_v, solvent_ratio_v, solvent_ratio_m], axis=0, ignore_index=True)
# all_data = pd.concat([solvent_ratio_w_w], axis=0, ignore_index=True)

# 数据转换

# =======================================================================================================================================

# 构造数据集

all_data = all_data[:500].copy()

dataset = []

output_dir = "./calisol_data_ww_small_atomfrac"
if not os.path.exists(output_dir):
    os.mkdir(output_dir)

with open(os.path.join(output_dir, 'salts.csv'), mode='w', newline='') as salts_file:
    salts_writer = csv.writer(salts_file, delimiter=';') 

    with open(os.path.join(output_dir, 'solvents.csv'), mode='w', newline='') as solvents_file:
        solvents_writer = csv.writer(solvents_file, delimiter=';') 

        with open(os.path.join(output_dir, 'prop_k.csv'), mode='w', newline='') as properties_file:
            properties_writer = csv.writer(properties_file, delimiter=';') 

            for index, row in all_data.iterrows():

                
                solvents_graph = []
                solvent_frac = []
                salt_frac = []
                salt_graph = []
                # solvent_mv = [88.062,104.105,90.078]
                solvent_mv = []
                # additive_mass_perc_list = []
                properties_list = []

                solvents_csv = []
                solution_counter = 0

                solvents_atoms_frac = []

                # 处理溶剂的图数据
                for i in names_solvents.keys():
                    if row[i] == 0:
                        continue
                    else:
                        graph = create_pytorch_geometric_graph_data_list_from_smiles_and_labels([smiles_dict[i]])[0]
                        solvents_graph.append(graph)
                        solvent_frac.append(row[i])
                        solvent_mv.append(molar_weights[i])

                        solution_counter += 1
                        solvents_csv.append(smiles_dict[i])
                        solvents_csv.append(row[i])
                        solvents_atoms_frac.append(get_all_atoms(smiles_dict[i], row[i]))

                
                if solution_counter != 1:
                    prop_solvents_rho = -1
                else:
                    prop_solvents_rho = row['solvents_rho']
                

                # 处理锂盐的图数据

                salts_csv = []
                salt_mv = []

                    # print(salt_smiles)
                

                if False:
                    salt_split = smiles_dict[row["salt"]].split(".")
                    for ion in salt_split:
                        salt_graph_in = create_pytorch_geometric_graph_data_list_from_smiles_and_labels([ion])[0]
                        salt_graph.append(salt_graph_in)
                        salt_frac.append(row["c"])
                        salt_mv.append(calmv(ion))
                else:
                    salt_graph_in = create_pytorch_geometric_graph_data_list_from_smiles_and_labels([smiles_dict[row["salt"]]])[0]
                    salt_graph.append(salt_graph_in)
                    salt_frac.append(row["c"])
                    salt_mv = [molar_weights_salts[row["salt"]]]
                solution_counter += 1
                salts_csv.append(smiles_dict[row["salt"]])
                salts_csv.append(row["c"])

                salts_atoms_frac = get_all_atoms(smiles_dict[row["salt"]], row["c"])

                # 添加剂质量占比
                # additive_mass_perc_list.append(row[6])

                solvents_atoms_frac = [sum(col) for col in zip(*solvents_atoms_frac)]
                
                li = (solvents_atoms_frac[0]+salts_atoms_frac[0])/(solvents_atoms_frac[4]+salts_atoms_frac[4])
                o = (solvents_atoms_frac[2]+salts_atoms_frac[2])/(solvents_atoms_frac[4]+salts_atoms_frac[4])
                so = (solvents_atoms_frac[2])/(solvents_atoms_frac[4])
                ao = (salts_atoms_frac[2])/(salts_atoms_frac[4]-salts_atoms_frac[0])
                c = (solvents_atoms_frac[1]+salts_atoms_frac[1])/(solvents_atoms_frac[4]+salts_atoms_frac[4])
                sc = (solvents_atoms_frac[1])/(solvents_atoms_frac[4])
                ac = (salts_atoms_frac[1])/(salts_atoms_frac[4]-salts_atoms_frac[0])
                # f = (solvents_atoms_frac[3]+salts_atoms_frac[3])/(solvents_atoms_frac[4]+salts_atoms_frac[4])
                # sf = (solvents_atoms_frac[3])/(solvents_atoms_frac[4])
                # af = (salts_atoms_frac[3])/(salts_atoms_frac[4]-salts_atoms_frac[0])
                fo = (solvents_atoms_frac[3]+salts_atoms_frac[3])/(solvents_atoms_frac[2]+salts_atoms_frac[2])
                fc = (solvents_atoms_frac[3]+salts_atoms_frac[3])/(solvents_atoms_frac[1]+salts_atoms_frac[1])
                oc = (solvents_atoms_frac[2]+salts_atoms_frac[2])/(solvents_atoms_frac[1]+salts_atoms_frac[1])
                
                sum_frac = sum(solvent_frac) + sum(salt_frac)
                solvent_frac = list(np.array(solvent_frac,dtype=np.float32)/sum_frac)
                salt_frac = list(np.array(salt_frac,dtype=np.float32)/sum_frac)


                # 温度 密度
                solution_prop = [row["T"]] + [li,o,so,ao,c,sc,ac,fo,fc,oc]
                # solution_prop = [row["T"], row['solvents_rho']]

                #写明文input
                solvents_csv = [solution_counter, row["T"]] + solvents_csv
                salts_csv = [solution_counter, row["T"]] + salts_csv
                solvents_writer.writerow(solvents_csv)
                salts_writer.writerow(salts_csv)

                # 混合物的三种性质d
                properties_list= [row["k"]]

                properties_writer.writerow([row["k"], row['solvents_rho']])

                item = tuple([solvents_graph, solvent_mv, solvent_frac, salt_graph, salt_mv, salt_frac, solution_prop, properties_list])


                dataset.append(item)

with open(os.path.join(output_dir, 'data_k.pkl'), 'wb') as f:
    pickle.dump(dataset, f)

# print("hello")

# name_list=[]
# a=[]
# cc=[]
# d=[]
# e=[]
# f=[]
# g=[]
# #readlines读取的每行是字符串格式，采用以下代码将其转换成列表格式
# for key in names_solvents:
#     # j=i.strip() #去掉每行头尾空白
#     name_list.append(str(names_solvents[key]))
# for k in  name_list:
#     results = pubchempy.get_compounds(k, 'name')
#     for l in results:
#         try:
#             print('CID: {}\tMass: {}\tName: {}\tMolfor: {}\tSmi: {}\tSyn: {}'.format(l.cid,l.exact_mass,l.iupac_name,l.molecular_formula,l.isomeric_smiles,l.synonyms[0]))
#             MFs=l.molecular_formula
#             MWs=l.molecular_weight
#             ISs=l.isomeric_smiles
#             Sys=l.synonyms
#             Cis=l.cid
#             a.append(k)
#             cc.append(MFs)
#             d.append(ISs)
#             e.append(Sys)
#             f.append(Cis)
#             g.append(MWs)
#         except (pubchempy.BadRequestError,TimeoutError,urllib.error.URLError,ValueError):
#             pass
#         dataframe=pd.DataFrame({'name':a,'molecular_formula':cc,'molecular_weight':g,'smiles':d,'synonyms':e,'cid':f})
#         # dataframe.to_csv ("D://imput.csv",index=False,sep=',')



