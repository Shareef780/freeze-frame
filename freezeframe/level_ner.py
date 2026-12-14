"""[Building Transformer-Based NLP Applications]
Text-to-level: token classification turns "5 enemies with shotguns in the warehouse, fast"
into a level config.

  * `make_dataset()`  generates BIO-tagged training sentences
  * `train_bert()`    fine-tunes a BERT token-classification model on them
  * `LevelTagger`     uses the fine-tuned model when present, else the rule tagger
                      (the same rules the offline browser game uses)
"""
from __future__ import annotations

import random
import re

LABELS = ["O", "B-COUNT", "B-WEAPON", "B-ARENA", "I-ARENA", "B-MOD"]
NUM_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
             "a": 1, "an": 1, "couple": 2, "few": 3, "several": 4, "many": 6, "lots": 7, "horde": 8}
WEAPONS = {"pistol": "pistol", "pistols": "pistol", "handgun": "pistol", "handguns": "pistol", "gun": "pistol", "guns": "pistol",
           "shotgun": "shotgun", "shotguns": "shotgun", "fists": "melee", "knives": "melee", "knife": "melee", "bats": "melee", "melee": "melee", "unarmed": "melee"}
ARENAS = {"pillar hall": "pillars", "pillars": "pillars", "hall": "pillars", "warehouse": "warehouse", "crates": "warehouse",
          "corridor": "corridor", "hallway": "corridor", "tunnel": "corridor", "rooftop": "rooftop", "roof": "rooftop"}
MODS = {"fast": "fast", "quick": "fast", "slow": "slow", "dark": "dark", "night": "dark", "boss": "boss", "angry": "fast"}


def rule_tag(text: str) -> list[tuple[str, str]]:
    toks = re.findall(r"[A-Za-z]+|\d+", text)
    tags = ["O"] * len(toks); low = [t.lower() for t in toks]
    for i, t in enumerate(low):
        if t.isdigit() or (t in NUM_WORDS and t not in ("a", "an")): tags[i] = "B-COUNT"
        elif t in WEAPONS: tags[i] = "B-WEAPON"
        elif t in MODS: tags[i] = "B-MOD"
    for i in range(len(low)):
        two = " ".join(low[i:i + 2])
        if two in ARENAS: tags[i], tags[i + 1] = "B-ARENA", "I-ARENA"
        elif low[i] in ARENAS and tags[i] == "O": tags[i] = "B-ARENA"
    return list(zip(toks, tags))


def to_level(tagged) -> dict:
    cfg = {"count": 3, "weapons": [], "arena": "pillars", "mods": []}
    i = 0
    while i < len(tagged):
        tok, tag = tagged[i]; low = tok.lower()
        if tag == "B-COUNT": cfg["count"] = max(1, min(12, int(low) if low.isdigit() else NUM_WORDS.get(low, 3)))
        elif tag == "B-WEAPON": cfg["weapons"].append(WEAPONS.get(low, "pistol"))
        elif tag == "B-ARENA":
            phrase = low + (" " + tagged[i + 1][0].lower() if i + 1 < len(tagged) and tagged[i + 1][1] == "I-ARENA" else "")
            cfg["arena"] = ARENAS.get(phrase, ARENAS.get(low, "pillars"))
        elif tag == "B-MOD": cfg["mods"].append(MODS[low])
        i += 1
    cfg["weapons"] = cfg["weapons"] or ["pistol"]
    return cfg


# ---------------- synthetic training data for BERT ----------------
TEMPLATES = ["{n} enemies with {w} in the {a}", "give me {n} {w} guys in a {a}", "{a} with {n} enemies , {m}",
             "{m} {a} , {n} enemies carrying {w}", "spawn {n} {w} in the {a} and make it {m}", "{n} {m} enemies with {w}"]


def make_dataset(n=4000, seed=0):
    rng = random.Random(seed); out = []
    for _ in range(n):
        s = rng.choice(TEMPLATES).format(n=rng.choice(["3", "5", "two", "four", "several", "8"]), w=rng.choice(list(WEAPONS)),
                                         a=rng.choice(list(ARENAS)), m=rng.choice(list(MODS)))
        tagged = rule_tag(s)
        out.append({"tokens": [t for t, _ in tagged], "ner_tags": [LABELS.index(g) for _, g in tagged]})
    return out


def train_bert(out_dir="models/level-ner", base="bert-base-cased", epochs=2):
    from datasets import Dataset
    from transformers import (AutoModelForTokenClassification, AutoTokenizer, DataCollatorForTokenClassification,
                              Trainer, TrainingArguments)
    tok = AutoTokenizer.from_pretrained(base)
    model = AutoModelForTokenClassification.from_pretrained(base, num_labels=len(LABELS), id2label=dict(enumerate(LABELS)),
                                                            label2id={l: i for i, l in enumerate(LABELS)})

    def encode(ex):
        enc = tok(ex["tokens"], is_split_into_words=True, truncation=True)
        enc["labels"] = [-100 if w is None else ex["ner_tags"][w] for w in enc.word_ids()]
        return enc

    ds = Dataset.from_list(make_dataset()).map(encode, remove_columns=["tokens", "ner_tags"])
    Trainer(model=model, args=TrainingArguments(out_dir, num_train_epochs=epochs, per_device_train_batch_size=32, report_to=[]),
            train_dataset=ds, data_collator=DataCollatorForTokenClassification(tok)).train()
    model.save_pretrained(out_dir); tok.save_pretrained(out_dir)


class LevelTagger:
    def __init__(self, model_dir="models/level-ner"):
        self.pipe = None
        try:
            from pathlib import Path
            if Path(model_dir).exists():
                from transformers import pipeline
                self.pipe = pipeline("token-classification", model=model_dir)
        except ImportError:
            pass
        self.backend = "BERT token classification" if self.pipe else "rule tagger (offline)"

    def tag(self, text: str):
        if not self.pipe:
            return rule_tag(text)
        toks = re.findall(r"[A-Za-z]+|\d+", text); tags = ["O"] * len(toks)
        for ent in self.pipe(" ".join(toks)):
            word = ent["word"].replace("##", "")
            for i, t in enumerate(toks):
                if t.startswith(word) and tags[i] == "O": tags[i] = ent["entity"]; break
        return list(zip(toks, tags))

    def level(self, text: str) -> dict:
        return to_level(self.tag(text))
