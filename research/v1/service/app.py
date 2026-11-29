import json, re, time, logging
from pathlib import Path
import numpy as np, torch
from torch import nn
from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from transformers import AutoConfig, AutoModel, AutoTokenizer

BASE = Path(__file__).parent / "models"
CFG = json.loads((BASE / "service_config.json").read_text(encoding="utf-8"))
NAMES = ["Clean (манипуляции нет)",
         "Persuasion_Seduction (убеждение, соблазнение)",
         "Aggression_Intimidation (агрессия, давление)",
         "Defensive_SelfPositioning (оправдание, уклонение, роль жертвы)"]

logging.basicConfig(filename="service.log", level=logging.INFO, format="%(asctime)s %(message)s", encoding="utf-8")

class Net(nn.Module):
    def __init__(self, cfg_dir, K=4, hidden=256):
        super().__init__()
        self.encoder = AutoModel.from_config(AutoConfig.from_pretrained(cfg_dir))
        H = self.encoder.config.hidden_size
        self.lstm = nn.LSTM(H, hidden, batch_first=True, bidirectional=True)
        self.drop = nn.Dropout(0.2)
        self.fc = nn.Linear(hidden * 4, K)
    def forward(self, input_ids, attention_mask):
        h = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        packed = nn.utils.rnn.pack_padded_sequence(h, attention_mask.sum(1).cpu(), batch_first=True, enforce_sorted=False)
        o, _ = self.lstm(packed)
        o, _ = nn.utils.rnn.pad_packed_sequence(o, batch_first=True, total_length=h.size(1))
        m = attention_mask.unsqueeze(-1).float()
        mean = (o * m).sum(1) / m.sum(1).clamp(min=1)
        mx = o.masked_fill(m == 0, -1e4).max(1).values
        return self.fc(self.drop(torch.cat([mean, mx], dim=1)))

tok = AutoTokenizer.from_pretrained(BASE / "final_tok")
MODELS = []
for s in CFG["seeds"]:
    net = Net(BASE / "final_tok")
    sd = {k: (v.float() if v.is_floating_point() else v)
          for k, v in torch.load(BASE / f"final_k4_s{s}.pt", map_location="cpu").items()}
    missing, _ = net.load_state_dict(sd, strict=False)
    assert not [k for k in missing if "position_ids" not in k], missing
    MODELS.append(net.eval())

@torch.inference_mode()
def probs(texts, models=None, bs=16):
    models = models or MODELS
    out = []
    for i in range(0, len(texts), bs):
        enc = tok(texts[i:i + bs], return_tensors="pt", truncation=True, max_length=512,
                  padding=True, return_token_type_ids=False)
        p = torch.stack([torch.softmax(m(enc["input_ids"], enc["attention_mask"]), -1) for m in models]).mean(0)
        out.append(p.numpy())
    return np.vstack(out)

def explain(text, c):
    """Deletion-based class support over the full ensemble.
    This measures sensitivity, NOT a validated identification of manipulation.
    """
    turns = [t.strip() for t in text.split("|") if t.strip()]
    if not turns:
        return {"top_turn": "", "turns": [], "key_words": [], "warning": "Нет реплик"}
    base = float(probs([text])[0, c])
    if len(turns) == 1:
        return {"top_turn": turns[0], "turns": [], "key_words": [], "warning": "Недостаточно реплик для оценки влияния"}
    variants = [" | ".join(turns[:i] + turns[i+1:]) for i in range(len(turns))]
    impacts = base - probs(variants)[:, c]
    top = int(np.argmax(impacts))
    scored = [{"turn": t, "importance": float(v)} for t, v in zip(turns, impacts)]
    if impacts[top] <= 0:
        return {"top_turn": "", "turns": scored, "key_words": [],
                "warning": "Ни одна реплика не повысила вероятность выбранного класса при удалении остальных"}
    words = turns[top].split()
    if len(words) <= 1:
        return {"top_turn": turns[top], "turns": scored, "key_words": []}
    pre, post = turns[:top], turns[top+1:]
    n = min(len(words), 60)
    variants = [" | ".join(pre + [" ".join(words[:i] + words[i+1:])] + post) for i in range(n)]
    dw = base - probs(variants)[:, c]
    best = [int(i) for i in np.argsort(-dw)[:5] if dw[i] > 0]
    return {"top_turn": turns[top], "turns": scored,
            "key_words": [{"word": words[i], "importance": float(dw[i])} for i in best]}

app = FastAPI(title="Детектор манипуляций в диалогах")

@app.middleware("http")
async def log_requests(request: Request, call_next):
    t0 = time.perf_counter()
    response = await call_next(request)
    logging.info("%s %s -> %s, %.0f ms", request.method, request.url.path, response.status_code,
                 (time.perf_counter() - t0) * 1000)
    return response

class Req(BaseModel):
    dialogue: str | None = None
    turns: list[str] | None = None
    explain: bool = True

@app.get("/health")
def health():
    return {"status": "ok", "models": len(MODELS), "tau": CFG["tau"]}

@app.post("/predict")
def predict(req: Req):
    text = " | ".join(t.strip() for t in req.turns if t.strip()) if req.turns else (req.dialogue or "")
    text = re.sub(r"\s+", " ", text).strip()
    if len(text.split()) < 3:
        raise HTTPException(status_code=400, detail="Слишком короткий текст: нужен диалог из нескольких слов или реплик")
    t0 = time.perf_counter()
    n_tokens = len(tok(text, truncation=False, add_special_tokens=True)["input_ids"])
    p = probs([text])[0]
    c = int(p.argmax()); conf = float(p[c])
    res = {"predicted": f"CLASS_{c}", "predicted_name": NAMES[c], "confidence": conf,
           "abstain": conf < CFG["tau"],
            "input_tokens": n_tokens, "truncated": n_tokens > 512,
           "top2": [{"class": f"CLASS_{i}", "name": NAMES[i], "p": float(p[i])} for i in np.argsort(-p)[:2]],
           "probabilities": {f"CLASS_{i}": float(p[i]) for i in range(len(p))}}
    if req.explain and not res["abstain"]:
        res["explanation"] = explain(text, c)
    res["inference_ms"] = (time.perf_counter() - t0) * 1000
    logging.info("predict: words=%d class=%d conf=%.2f abstain=%s inference=%.0f ms",
                 len(text.split()), c, conf, res["abstain"], res["inference_ms"])
    return res

PAGE = """<!doctype html><html><head><meta charset='utf-8'><title>Детектор манипуляций</title>
<style>body{font-family:Arial;max-width:820px;margin:30px auto}textarea{width:100%;height:170px}
.box{background:#f4f6fa;padding:12px;border-radius:8px;margin-top:12px}mark{background:#ffb74d}</style></head><body>
<h2>Детектор манипуляций в диалогах</h2>
<p>Вставьте диалог, реплики разделяйте символом |</p>
<textarea id='t'></textarea><br><button onclick='go()'>Анализировать</button><div id='out'></div>
<script>
const esc=s=>String(s).replace(/[&<>]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]));
async function go(){
 const out=document.getElementById('out'); out.innerHTML='Считаю...';
 const r=await fetch('/predict',{method:'POST',headers:{'Content-Type':'application/json'},
   body:JSON.stringify({dialogue:document.getElementById('t').value})});
 const d=await r.json();
 if(!r.ok){out.innerHTML='<div class=box>'+esc(d.detail||'Ошибка')+'</div>';return;}
 let h='<div class=box><b>Ответ: '+(d.abstain?'не уверена (отказ от ответа)':esc(d.predicted_name))+'</b><br>Уверенность: '
   +d.confidence.toFixed(2)+'<br>Два самых вероятных вида: '
   +d.top2.map(x=>esc(x.name)+' ('+x.p.toFixed(2)+')').join('; ')+'</div>';
 if(d.explanation){h+='<div class=box><b>Самая важная реплика:</b> '+esc(d.explanation.top_turn)
   +'<br><b>Ключевые слова:</b> '+d.explanation.key_words.map(w=>'<mark>'+esc(w.word)+'</mark>').join(' ')+(d.explanation.warning?'<br>'+esc(d.explanation.warning):'')+'<br><small>Влияние на прогноз, не доказательство манипуляции.</small></div>';}
 h+='<div class=box>Время ответа: '+d.inference_ms.toFixed(0)+' мс</div>';
 out.innerHTML=h;}
</script></body></html>"""

@app.get("/", response_class=HTMLResponse)
def index():
    return PAGE