from protein import read_structure
import dotenv
import os
from biotite import structure as biostruc
from biotite.structure.atoms import AtomArray
from biotite.structure.io.pdb import PDBFile,get_structure
from biotite.database import rcsb
from pathlib import Path


dotenv.load_dotenv()

def test_read_mol():
    filepath: Path = Path(str(os.getenv("scPDB_dir"))) / "1ozp_2" / "protein.mol2"
    structure : AtomArray = read_structure(filepath)
    rcsb.fetch("1ozp",'pdb','/tmp/pdb_files/')
    file = PDBFile.read("/tmp/pdb_files/1ozp.pdb")
    pdb_structure = get_structure(file)[0]
    pdb_structure_backbone = pdb_structure[biostruc.filter_peptide_backbone(pdb_structure)]
    mol_backbone: AtomArray = structure[biostruc.filter_peptide_backbone(structure)] # type: ignore
    biostruc.infer_elements(mol_backbone)
    pdb_CA = pdb_structure_backbone[pdb_structure_backbone.atom_name == "CA"]
    mol_CA = mol_backbone[mol_backbone.atom_name == "CA"]
    assert (pdb_CA.coord == mol_CA.coord).all()


if __name__ == "__main__":
    test_read_mol()