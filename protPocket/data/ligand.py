from rdkit import Chem
import torch
from typing import Tuple
import biotite.structure as struc
import numpy as np
from pathlib import Path
from unimol_tools import MolPredict,UniMolRepr
from torch_geometric.data import Data

def read_mol2(ligand_filepath: str|Path) -> Chem.Mol:
    ligand_filepath = Path(ligand_filepath)
    if not ligand_filepath.exists():
        raise ValueError(f"{ligand_filepath} does not exist")
    mol = Chem.MolFromMol2File(str(ligand_filepath), sanitize=False,removeHs=False)
    return mol
    try:
        Chem.SanitizeMol(mol, 
                        sanitizeOps=Chem.SanitizeFlags.SANITIZE_ALL ^ 
                                    Chem.SanitizeFlags.SANITIZE_PROPERTIES)
    except:
        print("Partial sanitization failed, proceeding anyway")
    return mol

def parse_ligand(ligand_filepath: str|Path) -> struc.AtomArray:
    raise NotImplementedError("I don't think I have any need to use biotite for the ligand")
    mol = read_mol2(ligand_filepath)
    conf = mol.GetConformer()
    n_atoms = mol.GetNumAtoms()
    # Extract coordinates and build AtomArray
    coord = np.array([[conf.GetAtomPosition(i).x,
                    conf.GetAtomPosition(i).y,
                    conf.GetAtomPosition(i).z] for i in range(n_atoms)])

    elements = np.array([atom.GetSymbol() for atom in mol.GetAtoms()])
    atom_names = np.array([atom.GetSymbol() + str(i+1) 
                        for i, atom in enumerate(mol.GetAtoms())])

    atom_array = struc.AtomArray(n_atoms)
    atom_array.coord = coord
    atom_array.element = elements
    atom_array.atom_name = atom_names
    atom_array.res_name = np.full(n_atoms, 'GSP')
    atom_array.res_id = np.ones(n_atoms, dtype=int)
    atom_array.chain_id = np.full(n_atoms, 'A')
    atom_array.hetero = np.ones(n_atoms, dtype=bool)
    return atom_array

def get_smiles(ligand_filepath: str|Path) -> str:
    mol = read_mol2(ligand_filepath)
    smiles = Chem.MolToSmiles(mol,)
    return smiles

def get_unimol(**kwargs):

    clf = UniMolRepr(data_type=kwargs.get("data_type",'molecule'),
                     remove_hs=kwargs.get("remove_hs",False),
                     model_name=kwargs.get('model_name','unimolv2'),
                     model_size=kwargs.get('model_size','1.1B'))
    return clf

def get_ligand_repr(clf:UniMolRepr,smiles:str)->np.ndarray:
    smiles_strings = [smiles]
    unimol_repr = clf.get_repr(smiles_strings, return_atomic_reprs=True)
    # Ensure unimol_repr is a dictionary-like object
    if isinstance(unimol_repr, dict) and 'atomic_reprs' in unimol_repr:
        atom_reprs = np.array(unimol_repr['atomic_reprs'])
    else:
        raise ValueError("The output of clf.get_repr does not contain 'atomic_reprs'")
    
    return atom_reprs

def get_edges(mol: Chem.Mol) -> Tuple[np.ndarray, np.ndarray]:
    bond_type_to_index = {1.: 0, 2.:1, 3.: 2, 1.5: 3}
    n_bond_types = len(bond_type_to_index)
    edge_index = []
    edge_attr = []
    for bond in mol.GetBonds():
        i,j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        edge_index.append([i,j])
        bond_vec = np.zeros(n_bond_types + 2,dtype=bool)
        bond_vec[bond_type_to_index[bond.GetBondTypeAsDouble()]] = True
        bond_vec[-2] = bond.GetIsAromatic()
        bond_vec[-1] = bond.IsInRing()
        edge_attr.append(bond_vec)
    return np.array(edge_index), np.array(edge_attr)

def radius_graph_simple(coords, r, loop=False):
    """
    Create edge_index from coordinates using pure PyTorch
    Works for small-medium sized molecules (~100-500 atoms)
    
    Args:
        coords: (N, 3) tensor of coordinates
        r: cutoff radius
        loop: include self-loops?
    
    Returns:
        edge_index: (2, num_edges) tensor
    """
    n_atoms = coords.shape[0]
    
    # Compute pairwise distance matrix
    # Broadcasting: (N, 1, 3) - (1, N, 3) = (N, N, 3)
    diff = coords.unsqueeze(0) - coords.unsqueeze(1)
    distances = torch.norm(diff, dim=-1)  # (N, N)
    
    # Find pairs within cutoff
    mask = distances < r
    
    # Remove self-loops if needed
    if not loop:
        mask = mask & ~torch.eye(n_atoms, dtype=torch.bool, device=coords.device)
    
    # Get edge indices
    edge_index = mask.nonzero(as_tuple=False).t()  # (2, num_edges)
    
    return edge_index


def get_ligand_graph(mol: Chem.Mol, **kwargs) -> Data:
    edge_cutoff = kwargs.get("edge_cutoff",10)
    num_rbf = kwargs.get("num_rbf",50)
    gamma_factor = kwargs.get("gamma_factor",10.0) # gamma = gamma_factor / edge_cutoff
    all_coords = get_coordinates(mol)
    edge_index = radius_graph_simple(all_coords, r=edge_cutoff, loop=False)
    row, col = edge_index
    edge_vec = all_coords[row] - all_coords[col]
    edge_length = edge_vec.norm(dim=-1, keepdim=True)
    # RBF encoding
    centers = torch.linspace(0, edge_cutoff, num_rbf)
    gamma = gamma_factor / edge_cutoff
    edge_attr = torch.exp(-gamma * (edge_length - centers) ** 2)
    # node features
    unimol = get_unimol()
    node_features = torch.from_numpy(get_ligand_repr(unimol, Chem.MolToSmiles(mol)))
    ligand_graph = Data(x=node_features,
                        edge_index=edge_index,
                        edge_attr=edge_attr)
    return ligand_graph

def get_coordinates(mol: Chem.Mol)-> torch.Tensor:
    """Extract 3D coordinates from RDKit mol"""
    conf = mol.GetConformer()
    coords = np.array([
        [conf.GetAtomPosition(i).x, 
         conf.GetAtomPosition(i).y, 
         conf.GetAtomPosition(i).z]
        for i in range(mol.GetNumAtoms())
    ])
    return torch.from_numpy(coords)