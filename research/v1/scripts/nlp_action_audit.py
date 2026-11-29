"""Run: python nlp_action_audit.py --data-dir . --tokenizer-dir service/models/final_tok
Requires numpy, scikit-learn; optional transformers for exact token counts.
Never trains on test; uses validation for model selection.
"""
import argparse, json, re, hashlib, csv
from pathlib import Path
from collections import Counter
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.metrics import f1_score, accuracy_score, confusion_matrix, classification_report
from sklearn.pipeline import make_pipeline

def load(p):
    return [json.loads(line) for line in p.open(encoding='utf8') if line.strip()]
def label(r):
    v=r.get('label',r.get('labels'))
    return min(int(str(v).split('_')[-1]),3)
def norm(s):return re.sub(r'\s+',' ',s).strip().lower()
def digest(s):return hashlib.sha256(norm(s).encode()).hexdigest()
def metrics(y,p):return {'macro_f1':round(f1_score(y,p,labels=[0,1,2,3],average='macro',zero_division=0),4),'accuracy':round(accuracy_score(y,p),4)}
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--data-dir',type=Path,default=Path('.'));ap.add_argument('--tokenizer-dir',type=Path,default=Path('service/models/final_tok'));ap.add_argument('--out-dir',type=Path,default=Path('audit_results'));a=ap.parse_args()
    a.out_dir.mkdir(exist_ok=True,parents=True)
    tr,va,te=[load(a.data_dir/f) for f in ('train_d.jsonl','val_d.jsonl','test_d.jsonl')]
    sets={'train':tr,'val':va,'test':te}
    report={'sizes':{k:len(v) for k,v in sets.items()},'labels':{k:dict(sorted(Counter(label(r) for r in v).items())) for k,v in sets.items()}}
    for x,y in [('train','val'),('train','test'),('val','test')]:
        groups_x={r.get('group',r.get('movie')) for r in sets[x]}; groups_y={r.get('group',r.get('movie')) for r in sets[y]}
        texts_x={digest(r['text_nospk']) for r in sets[x]}; texts_y={digest(r['text_nospk']) for r in sets[y]}
        report[f'{x}_{y}_overlap']={'groups':len(groups_x&groups_y),'exact_texts':len(texts_x&texts_y)}
    tokenizer=None
    try:
        from transformers import AutoTokenizer
        tokenizer=AutoTokenizer.from_pretrained(str(a.tokenizer_dir),local_files_only=True)
    except Exception as e: report['tokenizer_warning']=str(e)[:200]
    if tokenizer:
        for split,rows in sets.items():
            lengths=[len(tokenizer(r['text_nospk'],add_special_tokens=True,truncation=False)['input_ids']) for r in rows]
            report[f'{split}_tokens']={'p50':float(np.percentile(lengths,50)),'p90':float(np.percentile(lengths,90)),'p95':float(np.percentile(lengths,95)),'over512':int(sum(x>512 for x in lengths)),'fraction_over512':round(np.mean(np.array(lengths)>512),4)}
            with (a.out_dir/f'{split}_lengths.csv').open('w',newline='',encoding='utf8') as f:
                w=csv.writer(f);w.writerow(['index','label4','tokens','over512','group']);w.writerows((i,label(r),lengths[i],int(lengths[i]>512),r.get('group',r.get('movie',''))) for i,r in enumerate(rows))
    # Cheap diagnostic baselines, not a promise of higher F1.
    Xtr=[r['text_nospk'] for r in tr];ytr=np.array([label(r) for r in tr]);Xva=[r['text_nospk'] for r in va];yva=np.array([label(r) for r in va]);Xte=[r['text_nospk'] for r in te];yte=np.array([label(r) for r in te])
    candidates=[]
    for ngram in [(1,2),(1,3)]:
        for C in [0.1,1,10]:
            model=make_pipeline(TfidfVectorizer(ngram_range=ngram,min_df=2,max_features=80000,sublinear_tf=True),LinearSVC(C=C,class_weight='balanced',random_state=42))
            model.fit(Xtr,ytr);p=model.predict(Xva)
            candidates.append((f'word{ngram}_C{C}',metrics(yva,p),ngram,C))
    candidates.sort(key=lambda x:x[1]['macro_f1'],reverse=True)
    name,val_score,ngram,C=candidates[0]
    # Refit on train+validation, report test as exploratory only; test has been used for prior model selection.
    model=make_pipeline(TfidfVectorizer(ngram_range=ngram,min_df=2,max_features=80000,sublinear_tf=True),LinearSVC(C=C,class_weight='balanced',random_state=42))
    model.fit(Xtr+Xva,np.r_[ytr,yva]);pred=model.predict(Xte)
    report['tfidf_candidates_val']=[{'model':x[0],**x[1]} for x in candidates]
    report['tfidf_best_val']={'model':name,**val_score}
    report['tfidf_test_exploratory']=metrics(yte,pred)
    report['tfidf_test_confusion']=confusion_matrix(yte,pred,labels=[0,1,2,3]).tolist()
    report['tfidf_test_per_class']=classification_report(yte,pred,labels=[0,1,2,3],output_dict=True,zero_division=0)
    with (a.out_dir/'tfidf_test_errors.csv').open('w',newline='',encoding='utf8') as f:
        w=csv.writer(f);w.writerow(['index','true','pred','group','text']);w.writerows((i,int(yte[i]),int(pred[i]),r.get('group',r.get('movie','')),r['text_nospk']) for i,r in enumerate(te) if pred[i]!=yte[i])
    (a.out_dir/'audit_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')
    print(json.dumps({k:v for k,v in report.items() if k not in ['tfidf_candidates_val','tfidf_test_per_class']},ensure_ascii=False,indent=2))
    print('Saved:',a.out_dir.resolve())
if __name__=='__main__':main()
