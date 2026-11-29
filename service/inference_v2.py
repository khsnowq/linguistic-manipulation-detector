
import gc
import json
import re
import time
import threading
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

from torch import nn
from transformers import (
    AutoTokenizer,
    AutoModel,
    AutoModelForSequenceClassification
)


BASE = Path(__file__).resolve().parent.parent
DEPLOYMENT = BASE / "deployment"

CONFIG = json.loads(
    (DEPLOYMENT / "system_config.json").read_text(
        encoding="utf-8"
    )
)

DEVICE = torch.device("cpu")

torch.set_num_threads(4)

LOCK = threading.Lock()

TECHNIQUES = [
    "Persuasion or Seduction",
    "Accusation",
    "Denial",
    "Evasion",
    "Feigning Innocence",
    "Rationalization",
    "Playing Victim Role",
    "Playing Servant Role",
    "Shaming or Belittlement",
    "Intimidation",
    "Brandishing Anger"
]

THRESHOLD = 0.5
DIALOGUE_MAX_LENGTH = 256
EVIDENCE_MAX_LENGTH = 512
CONTEXT_WINDOW = 2


# ==================================================
# 1. Model architectures
# ==================================================

class BinaryHead(nn.Module):

    def __init__(self):
        super().__init__()

        self.dropout = nn.Dropout(0.1)
        self.dense = nn.Linear(768, 768)
        self.out_proj = nn.Linear(768, 1)

    def forward(self, x):

        x = self.dropout(x)
        x = torch.tanh(self.dense(x))
        x = self.dropout(x)

        return self.out_proj(x)


class TechniqueHead(nn.Module):

    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Dropout(0.1),
            nn.Linear(768, 768),
            nn.Tanh(),
            nn.Dropout(0.1),
            nn.Linear(768, 11)
        )

    def forward(self, x):
        return self.network(x)


# ==================================================
# 2. Loading saved checkpoints
# ==================================================

def load_state(path):

    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=True
    )

    for key in [
        "model_state_dict",
        "state_dict",
        "head_state_dict",
        "model_state",
        "head_state"
    ]:
        if key in checkpoint:
            checkpoint = checkpoint[key]
            break

    if not isinstance(checkpoint, dict):
        raise ValueError(f"Invalid checkpoint: {path}")

    return checkpoint


def load_head(head, path):

    head.load_state_dict(
        load_state(path),
        strict=True
    )

    return head.to(DEVICE).float().eval()


# ==================================================
# 3. Dialogue parsing
# ==================================================

def parse_dialogue(text):

    text = text.strip()

    if not text:
        raise ValueError("Dialogue is empty.")

    # Speaker: text
    pattern = re.compile(
        r"(?m)^[ \t]*([^:\n|]{1,40}):[ \t]*"
    )

    # Support old pipe-separated input
    text = text.replace("|", "\n")

    matches = list(pattern.finditer(text))

    if not matches:
        raise ValueError(
            "Use the format Person1: text, "
            "Person2: text, each turn on a new line."
        )

    if text[:matches[0].start()].strip():
        raise ValueError(
            "Every dialogue turn must have a speaker."
        )

    turns = []
    speakers = {}

    for i, match in enumerate(matches):

        end = (
            matches[i + 1].start()
            if i + 1 < len(matches)
            else len(text)
        )

        speaker = match.group(1).strip()
        content = text[match.end():end].strip()

        if not content:
            continue

        if speaker not in speakers:
            speakers[speaker] = (
                f"Person{len(speakers) + 1}"
            )

        turns.append({
            "turn_id": len(turns),
            "speaker": speakers[speaker],
            "original_speaker": speaker,
            "text": content
        })

    if len(turns) < 2:
        raise ValueError(
            "Enter at least two dialogue turns."
        )

    return turns


def format_turn(turn):

    return f"{turn['speaker']}: {turn['text']}"


def format_dialogue(turns):

    return "\n".join(
        f"{turn['speaker']}: "
        + re.sub(r"\s+", " ", turn["text"]).strip()
        for turn in turns
    )


# ==================================================
# 4. Shared frozen encoder
# ==================================================

@torch.inference_mode()
def encode_dialogue(text):

    path = DEPLOYMENT / "shared_frozen_encoder"

    tokenizer = AutoTokenizer.from_pretrained(
        path,
        local_files_only=True
    )

    encoder = AutoModel.from_pretrained(
        path,
        local_files_only=True
    ).to(DEVICE).float().eval()

    try:

        n_tokens = len(
            tokenizer(
                text,
                truncation=False,
                verbose=False
            )["input_ids"]
        )

        inputs = tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=DIALOGUE_MAX_LENGTH,
            padding=True
        )

        inputs = {
            key: value.to(DEVICE)
            for key, value in inputs.items()
        }

        embedding = encoder(
            **inputs
        ).last_hidden_state[:, 0, :]

        return (
            embedding.cpu(),
            n_tokens
        )

    finally:

        del encoder
        del tokenizer
        gc.collect()


# ==================================================
# 5. Binary classification — E9
# ==================================================

@torch.inference_mode()
def predict_binary(embedding):

    path = DEPLOYMENT / "binary"

    fusion = joblib.load(
        path / "fusion_model.joblib"
    )

    fold_probabilities = []

    for fold in range(5):

        head = load_head(
            BinaryHead(),
            path / f"head_fold_{fold}.pt"
        )

        logit = float(
            head(embedding).reshape(-1)[0]
        )

        features = pd.DataFrame({
            "dialogue_logit": [logit]
        })

        probability = fusion.predict_proba(
            features
        )[0, 1]

        fold_probabilities.append(
            float(probability)
        )

        del head

    probability = float(
        np.mean(fold_probabilities)
    )

    return {
        "prediction": int(
            probability >= THRESHOLD
        ),
        "probability": probability,
        "threshold": THRESHOLD,
        "fold_probabilities": fold_probabilities
    }


# ==================================================
# 6. Technique classification — E10d
# ==================================================

@torch.inference_mode()
def predict_techniques(embedding):

    head = load_head(
        TechniqueHead(),
        DEPLOYMENT / "techniques" / "head.pt"
    )

    probabilities = torch.sigmoid(
        head(embedding)
    ).reshape(-1).cpu().numpy()

    results = []

    for name, probability in zip(
        TECHNIQUES,
        probabilities
    ):

        probability = float(probability)

        results.append({
            "name": name,
            "probability": probability,
            "detected": probability >= THRESHOLD
        })

    del head

    return sorted(
        results,
        key=lambda item: item["probability"],
        reverse=True
    )


# ==================================================
# 7. Evidence context construction
# ==================================================

def build_context(turns, index):

    previous = turns[
        max(0, index - CONTEXT_WINDOW):index
    ]

    following = turns[
        index + 1:index + 1 + CONTEXT_WINDOW
    ]

    previous_text = "\n".join(
        format_turn(turn) for turn in previous
    )

    following_text = "\n".join(
        format_turn(turn) for turn in following
    )

    return (
        f"Previous context:\n{previous_text}\n"
        f"[TARGET TURN]\n"
        f"Following context:\n{following_text}"
    )


# ==================================================
# 8. Evidence detection — E8b
# ==================================================

@torch.inference_mode()
def predict_evidence(turns):

    path = DEPLOYMENT / "evidence"

    tokenizer = AutoTokenizer.from_pretrained(
        path,
        local_files_only=True
    )

    model = (
        AutoModelForSequenceClassification
        .from_pretrained(
            path,
            local_files_only=True
        )
        .to(DEVICE)
        .float()
        .eval()
    )

    results = []

    try:

        batch_size = 4

        for start in range(
            0, len(turns), batch_size
        ):

            batch = turns[
                start:start + batch_size
            ]

            targets = [
                format_turn(turn)
                for turn in batch
            ]

            contexts = [
                build_context(turns, start + i)
                for i in range(len(batch))
            ]

            inputs = tokenizer(
                targets,
                contexts,
                return_tensors="pt",
                padding=True,
                truncation="longest_first",
                max_length=EVIDENCE_MAX_LENGTH
            )

            inputs = {
                key: value.to(DEVICE)
                for key, value in inputs.items()
            }

            logits = model(
                **inputs
            ).logits.reshape(-1)

            probabilities = torch.sigmoid(
                logits
            ).cpu().numpy()

            for turn, probability in zip(
                batch, probabilities
            ):

                probability = float(probability)

                results.append({
                    **turn,
                    "probability": probability,
                    "detected": (
                        probability >= THRESHOLD
                    )
                })

        return results

    finally:

        del model
        del tokenizer
        gc.collect()


# ==================================================
# 9. Complete analysis pipeline
# ==================================================

def analyze_dialogue(text):

    with LOCK:

        start = time.perf_counter()

        turns = parse_dialogue(text)

        normalized_text = format_dialogue(turns)

        embedding, n_tokens = encode_dialogue(
            normalized_text
        )

        binary = predict_binary(embedding)

        techniques = predict_techniques(
            embedding
        )

        del embedding
        gc.collect()

        evidence = predict_evidence(turns)

        detected_techniques = [
            item for item in techniques
            if item["detected"]
        ]

        detected_evidence = [
            item for item in evidence
            if item["detected"]
        ]

        ranked_evidence = sorted(
            evidence,
            key=lambda item: (
                -item["probability"],
                item["turn_id"]
            )
        )

        warnings = []

        if n_tokens > DIALOGUE_MAX_LENGTH:
            warnings.append(
                "Dialogue classification input "
                "was truncated to 256 tokens."
            )

        if bool(binary["prediction"]) != bool(
            detected_evidence
        ):
            warnings.append(
                "Binary and evidence models disagree."
            )

        if bool(binary["prediction"]) != bool(
            detected_techniques
        ):
            warnings.append(
                "Binary and technique models disagree."
            )

        return {
            "binary": binary,
            "techniques": techniques,
            "evidence": evidence,
            "top_evidence": ranked_evidence[:3],
            "summary": {
                "n_turns": len(turns),
                "n_detected_techniques": len(
                    detected_techniques
                ),
                "n_detected_evidence": len(
                    detected_evidence
                )
            },
            "input_tokens": n_tokens,
            "truncated": (
                n_tokens > DIALOGUE_MAX_LENGTH
            ),
            "warnings": warnings,
            "inference_ms": (
                time.perf_counter() - start
            ) * 1000
        }
