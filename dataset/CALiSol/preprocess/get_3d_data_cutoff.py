import os
import pubchempy as pcp
from rdkit import Chem
from rdkit.Chem import AllChem
import torch
from torch_geometric.data import Data
import networkx as nx
import numpy as np

smiles_solvents = {
    # solvents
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


smiles_salts = {
    # salt
    # 'LiPF6': 'F[P-](F)(F)(F)(F)F',  
    # 'LiBF4': '[B-](F)(F)(F)F', 
    # 'LiFSI': '[N-](S(=O)(=O)F)S(=O)(=O)F', 
    # 'LiTDI': 'C(#N)C1=C(N=C([N-]1)C(F)(F)F)C#N', 
    # 'LiPDI': 'C(#N)C1=C(N=C([N-]1)C(C(F)(F)F)(F)F)C#N', 
    # 'LiTFSI': 'C(F)(F)(F)S(=O)(=O)[N-]S(=O)(=O)C(F)(F)F', 
    # 'LiClO4': '[O-]Cl(=O)(=O)=O', 
    # 'LiAsF6': 'F[As-](F)(F)(F)(F)F', 
    # 'LiBOB': '[B-]12(OC(=O)C(=O)O1)OC(=O)C(=O)O2', 
    # 'LiCF3SO3': 'C(F)(F)(F)S(=O)(=O)[O-]', 
    # 'LiBPFPB': '[B-]12(OC(=O)C(=O)O1)OC(=O)C(=O)O2', 
    # 'LiBMB': '[B-](C(C(C=O)O)C(C=O)O)(C(C(C=O)O)C(C=O)O)', 
    # 'LiN(CF3SO2)2': 'C(F)(F)(F)S(=O)(=O)[N-]S(=O)(=O)C(F)(F)F'
}


# Download 3D structure and return as PyG format
def to_3d_strcture(smiles_dict, output_file, radius=6.0):
    name_list = list(smiles_dict.keys())
    smiles_list = list(smiles_dict.values())

    coords_list = []
    atomic_numbers_list = []
    edge_index_list = []
    edge_attr_list = []
    
    for name, smiles in smiles_dict.items():
        # search from PubChem
        compounds = pcp.get_compounds(smiles, 'smiles')
        if not compounds:
            compounds = pcp.get_compounds(name, 'name')
            if not compounds:
                print(f"Cannot find molecule: {smiles}")
                continue
        compound = compounds[0]
        cid = compound.cid

        # download 3D structure (SDF format)
        sdf_path = os.path.join("./data/SDF_data/", f"{cid}.sdf")
        try:
            pcp.download('SDF', sdf_path, cid, record_type='3d', overwrite=True)
        except pcp.NotFoundError as e:
            print(f"Cannot find the 3D structure of {name}, which CID is {cid}. {e}")
            continue

        # convert SDF to RDKit
        # mol = Chem.MolFromMolBlock(sdf)
        # load from SDF
        supplier = Chem.SDMolSupplier(sdf_path)
        mol = supplier[0]  # assume only one molecule in SDF
        if mol is None:
            print(f"cannot resolve {smiles}")
            continue

        mol = AllChem.AddHs(mol)
        
        # Generate 3D coordinates
        AllChem.EmbedMolecule(mol)
        AllChem.MMFFOptimizeMolecule(mol)

        # Get 3D coordinates and atomic numbers
        conf = mol.GetConformer()
        num_atoms = mol.GetNumAtoms()
        coords = np.array([list(conf.GetAtomPosition(i)) for i in range(mol.GetNumAtoms())])
        atomic_numbers = np.array([atom.GetAtomicNum() for atom in mol.GetAtoms()])

        # Extract edges (bond indices)
        # edge_index = []
        edge_index = [[], []]
        edge_attr = []
        for i in range(num_atoms):
            for j in range(i+1, num_atoms):
                distance = np.linalg.norm(coords[i] - coords[j])
                if distance <= radius:
                    # add bidirectional edges
                    edge_index[0].extend([i, j])
                    edge_index[1].extend([j, i])
                    edge_attr.extend([distance, distance])

        # for bond in mol.GetBonds():
        #     start, end = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        #     # edge_index.append([start, end])
        #     # edge_index.append([end, start])
        #     edge_index[0].append(start)
        #     edge_index[0].append(end)
        #     edge_index[1].append(end)
        #     edge_index[1].append(start)
        #     # print(edge_index)
        #     edge_attr.append(bond.GetBondTypeAsDouble())
        #     edge_attr.append(bond.GetBondTypeAsDouble())

        # Append to lists
        coords_list.append(coords)
        atomic_numbers_list.append(atomic_numbers)
        edge_index_list.append(edge_index)
        edge_attr_list.append(edge_attr)

    # # Convert to np arrays
    # coordinates_array = np.array(coords_list)
    # atomic_numbers_array = np.array(atomic_numbers_list)
    
    # Save to a .npz file (compressed format)
    np.savez(output_file, 
             name_list=np.array(name_list, dtype=object), 
             coordinates=np.array(coords_list, dtype=object), 
             atomic_numbers=np.array(atomic_numbers_list, dtype=object), 
             edge_index=np.array(edge_index_list, dtype=object),  
             edge_attr=np.array(edge_attr_list, dtype=object))
    print(f"3D structure with edges saved to {output_file}.")

# Example usage
# smiles_input = smiles_solvents
# output_path = "./data/CoordData/coords-solvent-pubchem.npz"
# to_3d_strcture(smiles_input, output_path)

smiles_input = smiles_solvents
output_path = "./data/CoordData/coords-solvent-pubchem-radius.npz"
to_3d_strcture(smiles_input, output_path)

# To load the saved .npz file later:
data = np.load(output_path, allow_pickle=True)
print("Loaded names:\n", data['name_list'])
# print("Loaded 3D coordinates:\n", data['coordinates'])
# print("Loaded atomic numbers:\n", data['atomic_numbers'])
# print("Loaded edge index:\n", data['edge_index'])
# print("edge_index shape", data['edge_index'].shape)
# print("Loaded edge attr:\n", data['edge_attr'])
# print("edge_attr shape", data['edge_attr'].shape)

