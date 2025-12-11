from biotite.structure.atoms import AtomArray, Atom
from pathlib import Path
from collections import defaultdict
import numpy as np
import re

AMINO_ACID_MAP = {
    'ALA': 'A', 'ARG': 'R', 'ASN': 'N', 'ASP': 'D', 'CYS': 'C',
    'GLU': 'E', 'GLN': 'Q', 'GLY': 'G', 'HIS': 'H', 'ILE': 'I',
    'LEU': 'L', 'LYS': 'K', 'MET': 'M', 'PHE': 'F', 'PRO': 'P',
    'SER': 'S', 'THR': 'T', 'TRP': 'W', 'TYR': 'Y', 'VAL': 'V'
}


def parse_mol2(mol2_path: str) -> tuple:
    """Parse residue centroids, IDs, names, and atom coordinates from a protein .mol2 file."""
    residue_coords = defaultdict(list)
    residue_names = {}
    with open(mol2_path, 'r') as file:
        lines = file.readlines()

    in_atom_section = False
    for line in lines:
        if line.strip() == "@<TRIPOS>ATOM":
            in_atom_section = True
            continue
        if in_atom_section and line.strip() == "@<TRIPOS>BOND":
            break
        if in_atom_section:
            match = re.match(
                r'\s*(\d+)\s+([A-Za-z0-9]+)\s+([-+]?\d+\.\d+)\s+([-+]?\d+\.\d+)\s+([-+]?\d+\.\d+)\s+([A-Za-z0-9.]+)\s+(\d+)\s+([A-Za-z0-9]+)\s+([0-9.-]+)',
                line)
            if match:
                atom_id, atom_name, x, y, z, atom_type, residue_id, residue_name, _ = match.groups()
                residue_name = re.sub(r'\d+$', '', residue_name)
                if residue_name in AMINO_ACID_MAP:
                    residue_coords[int(residue_id)].append([float(x), float(y), float(z)])
                    residue_names[int(residue_id)] = residue_name

    residue_centers = []
    residue_ids = []
    residue_name_list = []
    residue_atom_coords = []
    for res_id, coords in residue_coords.items():
        if coords:
            coords_array = np.array(coords)
            residue_centers.append(np.mean(coords_array, axis=0))
            residue_ids.append(res_id)
            residue_name_list.append(residue_names[res_id])
            residue_atom_coords.append(coords_array)

    return np.array(residue_centers), residue_ids, residue_name_list, residue_atom_coords

def read_structure(mol2_path: str|Path,chain_id='A')->AtomArray:
    atoms = []
    mol2_path = Path(mol2_path)
    if not mol2_path.exists():
        raise ValueError(f"{mol2_path} does not exist")
    with open(mol2_path,'r') as f:
        lines = f.readlines()
    in_atom_section = False
    for line in lines:
        if line.strip() == "@<TRIPOS>ATOM":
            in_atom_section = True
            continue
        if in_atom_section and line.strip() == "@<TRIPOS>BOND":
            break
        if in_atom_section:
            match = re.match(
                r'\s*(\d+)\s+([A-Za-z0-9]+)\s+([-+]?\d+\.\d+)\s+([-+]?\d+\.\d+)\s+([-+]?\d+\.\d+)\s+([A-Za-z0-9.]+)\s+(\d+)\s+([A-Za-z0-9]+)\s+([0-9.-]+)',
                line)
            if match:
                atom_id, atom_name, x, y, z, atom_type, residue_id, residue_name, _ = match.groups()
                match = re.match(r'([A-Z]+)(\d+)$', residue_name)
                if match:
                    res_name, res_num = match.groups()
                    res_id = res_num
                else:
                    res_name = residue_name
                    res_id = residue_id
                atom = Atom((x,y,z),chain_id=chain_id,res_id=res_id,res_name=res_name,atom_name=atom_name, )
                atoms.append(atom)
    array = AtomArray(len(atoms))
    for i, atm in enumerate(atoms):
        array[i] = atm
    return array