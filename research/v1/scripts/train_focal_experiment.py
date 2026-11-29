"""Controlled RoBERTa+BiLSTM experiment: weighted CE vs focal loss.
Run from nlp-project: python train_focal_experiment.py --data-dir .
Requires: torch transformers numpy scikit-learn tqdm
Uses train_d.jsonl and val_d.jsonl, NEVER test_d.jsonl.
"""
import argparse, json, math, random, gc
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup
from sklearn.metrics import f1_score, accuracy_score, confusion_matrix, classification_report
from sklearn.utils.class_weight import compute_class_weight
from tqdm.auto import tqdm

class DialogueData(Dataset):
    def __init__(self, rows, tokenizer, max_len=512):
        self.labels = [min(int(r['label'].split('_')[-1]), 3) for r in rows]
        self.texts = [r.get('text_nospk') or r.get('text') for r in rows]
        self.enc = tokenizer(self.texts, truncation=True, max_length=max_len, return_token_type_ids=False)
    def __len__(self): return len(self.labels)
    def __getitem__(self, i):
        return {'input_ids':self.enc['input_ids'][i], 'attention_mask':self.enc['attention_mask'][i], 'labels':self.labels[i]}

class Net(nn.Module):
    def __init__(self, name):
        super().__init__()
        self.encoder=AutoModel.from_pretrained(name)
        H=self.encoder.config.hidden_size
        self.lstm=nn.LSTM(H,256,batch_first=True,bidirectional=True)
        self.drop=nn.Dropout(0.2)
        self.fc=nn.Linear(1024,4)
    def forward(self,input_ids,attention_mask):
        h=self.encoder(input_ids=input_ids,attention_mask=attention_mask).last_hidden_state
        h=h.to(self.lstm.weight_ih_l0.dtype)
        packed=nn.utils.rnn.pack_padded_sequence(h,attention_mask.sum(1).cpu(),batch_first=True,enforce_sorted=False)
        o,_=self.lstm(packed)
        o,_=nn.utils.rnn.pad_packed_sequence(o,batch_first=True,total_length=h.shape[1])
        m=attention_mask.unsqueeze(-1).to(o.dtype)
        mean=(o*m).sum(1)/m.sum(1).clamp(min=1)
        mx=o.masked_fill(m==0,-1e4).max(1).values
        return self.fc(self.drop(torch.cat([mean,mx],dim=1)))

def loss_fn(logits,y,weights,gamma):
    # CE is identical to the previous weighted CE when gamma=0.
    # Focal: class-weighted CE times (1-p_true)^gamma, normalized by weight sum.
    logp=torch.log_softmax(logits.float(),dim=-1)
    logpt=logp.gather(1,y[:,None]).squeeze(1)
    pt=logpt.exp()
    w=weights[y]
    loss= -w*((1-pt).clamp(min=1e-6)**gamma)*logpt
    return loss.sum()/w.sum().clamp(min=1e-6)

def load_jsonl(path):
    with open(path,encoding='utf-8') as f:return [json.loads(x) for x in f if x.strip()]

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--data-dir',default='.')
    p.add_argument('--output-dir',default='focal_experiment')
    p.add_argument('--model',default='roberta-base')
    p.add_argument('--epochs',type=int,default=4)
    p.add_argument('--batch-size',type=int,default=8)
    p.add_argument('--accum',type=int,default=2)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--gammas',nargs='+',type=float,default=[0,1.5,2])
    args=p.parse_args()
    data=Path(args.data_dir); out=Path(args.output_dir);out.mkdir(parents=True,exist_ok=True)
    tr=load_jsonl(data/'train_d.jsonl'); va=load_jsonl(data/'val_d.jsonl')
    assert len(tr)==2470 and len(va)==352,(len(tr),len(va))
    train_groups={r['group'] for r in tr}; val_groups={r['group'] for r in va}
    assert not train_groups & val_groups,'Group leakage!'
    tok=AutoTokenizer.from_pretrained(args.model)
    train=DialogueData(tr,tok); valid=DialogueData(va,tok)
    def collate(batch):
        enc=tok.pad([{'input_ids':x['input_ids'],'attention_mask':x['attention_mask']} for x in batch],return_tensors='pt')
        enc['labels']=torch.tensor([x['labels'] for x in batch],dtype=torch.long)
        return enc
    weights=compute_class_weight('balanced',classes=np.arange(4),y=np.array(train.labels))**0.5
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('Device:',device,'class weights:',weights,'train:',len(train),'val:',len(valid),flush=True)
    if device.type=='cpu': print('WARNING: CPU training will be very slow. Prefer Colab GPU.',flush=True)
    results=[]
    for gamma in args.gammas:
        random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed)
        if torch.cuda.is_available():torch.cuda.manual_seed_all(args.seed)
        print('\n=== gamma',gamma,'===',flush=True)
        model=Net(args.model).to(device)
        w=torch.tensor(weights,dtype=torch.float32,device=device)
        enc_params=[x for n,x in model.named_parameters() if n.startswith('encoder.')]
        head_params=[x for n,x in model.named_parameters() if not n.startswith('encoder.')]
        opt=torch.optim.AdamW([{'params':enc_params,'lr':2e-5},{'params':head_params,'lr':1e-3}],weight_decay=0.01)
        loader=DataLoader(train,batch_size=args.batch_size,shuffle=True,collate_fn=collate)
        val_loader=DataLoader(valid,batch_size=16,shuffle=False,collate_fn=collate)
        steps=math.ceil(len(loader)/args.accum)*args.epochs
        scheduler=get_linear_schedule_with_warmup(opt,int(0.1*steps),steps)
        best=-1;best_epoch=0;hist=[]
        for epoch in range(1,args.epochs+1):
            model.train();opt.zero_grad(set_to_none=True);total=0
            for step,b in enumerate(tqdm(loader,desc=f'g={gamma} epoch={epoch}',leave=False)):
                b={k:v.to(device) for k,v in b.items()}
                logits=model(b['input_ids'],b['attention_mask'])
                loss=loss_fn(logits,b['labels'],w,gamma)
                (loss/args.accum).backward();total+=loss.item()
                if (step+1)%args.accum==0 or step+1==len(loader):
                    nn.utils.clip_grad_norm_(model.parameters(),1.0)
                    opt.step();scheduler.step();opt.zero_grad(set_to_none=True)
            model.eval(); pred=[];true=[]; probs=[]
            with torch.inference_mode():
                for b in val_loader:
                    b={k:v.to(device) for k,v in b.items()}
                    logits=model(b['input_ids'],b['attention_mask'])
                    pr=torch.softmax(logits.float(),-1).cpu().numpy()
                    probs.extend(pr.tolist());pred.extend(pr.argmax(1).tolist());true.extend(b['labels'].cpu().tolist())
            score=f1_score(true,pred,average='macro',zero_division=0)
            per=f1_score(true,pred,average=None,labels=np.arange(4),zero_division=0).round(4).tolist()
            rec={'epoch':epoch,'val_macro_f1':round(float(score),5),'val_accuracy':round(float(accuracy_score(true,pred)),5),'per_class_f1':per,'train_loss':round(total/len(loader),5)}
            hist.append(rec);print(json.dumps(rec,ensure_ascii=False),flush=True)
            if score>best:
                best=score;best_epoch=epoch
                ckpt=out/f'best_gamma_{gamma:g}.pt'
                torch.save({k:v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu() for k,v in model.state_dict().items()},ckpt)
                np.save(out/f'val_probs_gamma_{gamma:g}.npy',np.array(probs,dtype=np.float32))
                (out/f'confusion_gamma_{gamma:g}.json').write_text(json.dumps({'matrix':confusion_matrix(true,pred,labels=np.arange(4)).tolist(),'report':classification_report(true,pred,labels=np.arange(4),output_dict=True,zero_division=0)},ensure_ascii=False,indent=2),encoding='utf-8')
        results.append({'gamma':gamma,'best_val_macro_f1':float(best),'best_epoch':best_epoch,'history':hist})
        del model,opt,scheduler;gc.collect()
        if torch.cuda.is_available():torch.cuda.empty_cache()
    results.sort(key=lambda x:x['best_val_macro_f1'],reverse=True)
    (out/'results.json').write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf-8')
    print('\nFINAL RANKING (validation only):')
    for r in results:print('gamma=',r['gamma'],'macro F1=',round(r['best_val_macro_f1'],4),'epoch=',r['best_epoch'])
    print('Saved:',out.resolve())

if __name__=='__main__':main()
