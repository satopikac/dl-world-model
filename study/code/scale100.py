"""Build isolated GRU and Transformer runs from the archived sources."""
from pathlib import Path
import subprocess, sys, json, time, os, fcntl

temporal = """
        self.embed = nn.Linear(128,384)
        self.pos = nn.Parameter(t.randn(1,16,384)*0.02)
        self.blocks = nn.ModuleList([
            nn.TransformerEncoderLayer(384,6,1536,dropout=0.,activation='gelu',
                                       batch_first=True,norm_first=True)
            for _ in range(4)])
        self.norm = nn.LayerNorm(384)
        self.project = nn.Linear(384,256)
        self.register_buffer('mask',t.ones(16,16,dtype=t.bool).triu(1),persistent=False)
"""
roll = """
    def history(self,z):
        n = z.shape[1]
        x = self.embed(z.float()) + self.pos[:,:n]
        for block in self.blocks:
            x = block(x,src_mask=self.mask[:n,:n])
        return self.project(self.norm(x[:,-1]))

    def roll(self,z,h):
        x = z[:,:6].float()
        preds = []
        for _ in range(h):
            y = self.head(self.history(x))
            preds.append(y)
            x = t.cat([x,y[:,None]],1)
        return t.stack(preds,1)
"""

def prepare(arch):
    dest=Path('scale100')/arch
    dest.mkdir(parents=True,exist_ok=True)
    for name in 'train ab_train pilot trajectories evaluate ab_eval verify ab_verify summarize ab_summary validation100'.split():
        src=Path(name+'.py')
        code=src.read_text()
        if name in ('train','ab_train'):
            code=code.replace('default=20000','default=100000').replace('config=dict(kind=',f'config=dict(architecture="{arch}",kind=')
        if arch=='transformer':
            if name=='pilot':
                code=code.replace('        self.gru=nn.GRU(128,256,batch_first=True)',temporal)
                code=code[:code.index('    def roll(')]+roll+code[code.index('\ndef sigreg'):]
            if name in ('evaluate','ab_eval'):
                code=code.replace('_, state = m.gru(hist)','state = m.history(hist)').replace('_,state = m.gru(hist)','state = m.history(hist)').replace('state[0]','state').replace('random_model.gru(z)[1][0]','random_model.history(z)')
        if name=='pilot':
            code=code.replace('(3,32),(32,64),(64,128)','(3,64),(64,128),(128,256)').replace('Conv2d(128,16,1)','Conv2d(256,64,1)').replace('Linear(1024,128)','Linear(4096,128)')
            if arch=='gru':
                code=code.replace('nn.GRU(128,256,batch_first=True)','nn.GRU(128,640,num_layers=3,batch_first=True)').replace('nn.Linear(256,128)','nn.Linear(640,128)').replace('state[0]','state[-1]')
        if arch=='gru' and name in ('evaluate','ab_eval'):
            code=code.replace('state[0]','state[-1]').replace('random_model.gru(z)[1][0]','random_model.gru(z)[1][-1]')
        if name=='verify':
            code=code.replace('len(log)==30','len(log)==100')
        if name in ('train','ab_train'):
            code=code.replace('default=30)','default=100)').replace('default=64)','default=256)')
            code=code.replace("'pilot.py','trajectories.py'", "'pilot.py','trajectories.py','validation100.py','evaluate.py'")
            code=code.replace('    records=[]','    from validation100 import validate\n    records=[]')
            code=code.replace('        records.append(row)',"""
        if stage!='ae' and ((epoch+1)%5==0 or epoch+1==a.epochs):
            with t.random.fork_rng(devices=[0]):
                row.update(validate(m,kind))
            if row['val_hit_fde'] < min((r['val_hit_fde'] for r in records if 'val_hit_fde' in r), default=float('inf')):
                save(folder,'best.pt',m.state_dict())
                row['best']=True
        records.append(row)""")
            code=code.replace("save(folder,'final.pt',m.state_dict())","save(folder,'final.pt',t.load(folder/'best.pt',map_location='cpu',weights_only=True))")
            code=code.replace("for i,idx in enumerate(perm.split(a.batch)):","for i,idx in enumerate(perm.split(a.batch)):")
        if name=='trajectories':
            code=code.replace("('train',20000)","('train',100000)")
        out=dest/src
        if out.exists() and out.read_text()!=code: raise RuntimeError(out)
        out.write_text(code)

