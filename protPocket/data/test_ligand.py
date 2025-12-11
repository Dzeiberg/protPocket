from ligand import read_mol2,get_edges,get_ligand_graph
import os
import dotenv
from pathlib import Path
dotenv.load_dotenv()


def read_mol():
    return read_mol2(Path(os.getenv("scPDB_dir")) / "1a2b_1/ligand.mol2") # type: ignore

def testing_ligand():
    mol = read_mol()
    edge_index, edge_attrs = get_edges(mol)
    assert edge_index.shape[0] == edge_attrs.shape[0]

def test_graph_generation():
    mol = read_mol()
    ligand_graph = get_ligand_graph(mol)

if __name__ == "__main__":
    testing_ligand()
    test_graph_generation()