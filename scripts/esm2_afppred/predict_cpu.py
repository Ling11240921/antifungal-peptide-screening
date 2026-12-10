
import ast,csv,sys,torch
from pathlib import Path
import torch.nn as nn
from transformers import AutoTokenizer,AutoModelForSequenceClassification,set_seed
src=Path(sys.argv[1]);device='cpu';checkpoint=str(src/'models--facebook--esm2_t30_150M_UR50D')
set_seed(4);torch.set_num_threads(1)
tree=ast.parse((src/'ESM2-AFPpred.py').read_text(encoding='utf-8-sig'))
cls=next(n for n in ast.walk(tree) if isinstance(n,ast.ClassDef) and n.name=='ESModel')
exec(compile(ast.fix_missing_locations(ast.Module(body=[cls],type_ignores=[])),'official_ESModel','exec'))
tokenizer=AutoTokenizer.from_pretrained(checkpoint,local_files_only=True)
model=ESModel()
state=torch.load(str(src/'models/train_best_model.pth'),map_location='cpu',mmap=True,weights_only=True)
# Stop on all architecture mismatches; never silently ignore unexpected keys.
model.load_state_dict(state,strict=True);del state
model.eval()
with open(sys.argv[2],newline='') as f: rows=list(csv.DictReader(f))
with open(sys.argv[3],'w',newline='') as f:
 w=csv.writer(f);w.writerow(['sequence','Prediction','P_AFP','confidence'])
 with torch.inference_mode():
  for i,row in enumerate(rows,1):
   seq=row['sequence'];x=tokenizer(seq,max_length=30,padding='max_length',truncation=True,return_tensors='pt')
   probs=model(x)[0];idx=int(probs.argmax());p=float(probs[1]);conf=float(probs.max())
   w.writerow([seq,'AFP' if idx==1 else 'non-AFP',p,conf]);f.flush()
   if i%50==0:print(i,len(rows),flush=True)
