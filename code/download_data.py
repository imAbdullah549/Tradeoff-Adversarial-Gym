"""Download the checksum-verified official PneumoniaMNIST128 archive."""
import argparse, hashlib
from pathlib import Path
from urllib.request import urlretrieve

URL='https://zenodo.org/records/10519652/files/pneumoniamnist_128.npz?download=1'
MD5='05b46931834c231683c68f40c47b2971'
def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--out',type=Path,required=True); a=p.parse_args()
    a.out.parent.mkdir(parents=True,exist_ok=True)
    if not a.out.exists():
        partial=a.out.with_suffix('.download'); urlretrieve(URL,partial)
        assert hashlib.md5(partial.read_bytes()).hexdigest()==MD5,'Downloaded dataset checksum mismatch'
        partial.replace(a.out)
    assert hashlib.md5(a.out.read_bytes()).hexdigest()==MD5,'Existing dataset checksum mismatch'
    print(f'Verified {a.out}: MD5 {MD5}')
if __name__=='__main__':main()
