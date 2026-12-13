"""CPU inference with released weights and frozen probe. Input .npy is [B,6,3,64,64] RGB uint8."""
import numpy as np,torch as t
from pathlib import Path
import argparse,sys,json,hashlib,tempfile,os
import prepare
from probes import replay
def predict():
    ag=argparse.ArgumentParser(description=__doc__)
    ag.add_argument('--arch',choices=['gru','transformer'],required=True)
    ag.add_argument('--input',type=Path)
    ag.add_argument('--output',type=Path,required=True)
    opts=ag.parse_args()
    out=opts.output.resolve()
    if out.exists():raise FileExistsError(out)
    root=Path(__file__).resolve().parents[1]
    folder=root/'data/scale100'/opts.arch/'W_17'
    if opts.input:
        frames=np.load(opts.input,allow_pickle=False)
    else:frames=np.load(root/'videos/case-input.npz')['frames']
    assert frames.dtype==np.uint8 and frames.shape[1:]==(6,3,64,64)
    weights=root/'weights'/(opts.arch+'-W-17.pt')
    assert hashlib.sha256(weights.read_bytes()).hexdigest()==json.loads((folder/'probe.json').read_text())['checkpoint_sha256']
    wd=Path.cwd()
    with tempfile.TemporaryDirectory() as work:
        try:
            prepare.setup(Path(work))
            sys.path.insert(0,str(Path(work)/'scale100'/opts.arch))
            from pilot import Model
            m=Model(True).eval()
            m.load_state_dict(t.load(weights,map_location='cpu',weights_only=True))
            p=t.load(folder/'frozen.pt',map_location='cpu',weights_only=True)
            with t.no_grad():
                z=m.enc(t.from_numpy(frames).flatten(0,1).float()/255).reshape(len(frames),6,128)
                y=m.roll(z,10)
                rgb=m.dec(y.flatten(0,1)).reshape(len(frames),10,3,64,64)
                xy=replay(p,'pred',y)
            np.savez_compressed(out,xy=xy.numpy(),rgb=(rgb*255).round().byte().numpy())
            print('Saved',out,tuple(xy.shape),tuple(rgb.shape))
        finally:os.chdir(wd)
if __name__=='__main__':predict()
