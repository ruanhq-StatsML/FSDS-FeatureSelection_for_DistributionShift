"""spaCy / VADER text meta-features (ModaSense `text_meta`) and the block grouping used in the audit."""
from collections import Counter

import numpy as np
import pandas as pd

SURFACE = ["char_len", "word_count", "space_ratio", "digit_ratio", "upper_ratio", "token_count", "sent_count", "avg_token_len",
           "avg_sent_len", "type_token_ratio", "hapax_ratio", "punct_ratio", "exclam_ratio", "question_ratio"]
SYNTAX = ["noun_ratio", "verb_ratio", "entity_density", "avg_dep_depth", "max_dep_depth", "avg_dep_distance", "neg_ratio",
          "clause_ratio", "hedge_ratio", "contrast_ratio", "modal_ratio"]
SENTIMENT = ["vader_neg", "vader_neu", "vader_pos", "vader_compound", "polar_gap", "sentiment_std"]
GROUPS = {"surface": SURFACE, "syntax": SYNTAX, "vader": SENTIMENT}


def text_meta(texts, n_process=1):
    import spacy
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

    nlp = spacy.load("en_core_web_sm", disable=["lemmatizer"])
    vader = SentimentIntensityAnalyzer()
    neg = {"no", "not", "n't", "never", "neither", "nor", "nobody", "nothing", "nowhere", "none"}
    clause = {"advcl", "ccomp", "xcomp", "relcl", "acl", "csubj", "csubjpass"}
    hedge = {"perhaps", "maybe", "possibly", "probably", "apparently", "seem", "somewhat"}
    contrast = {"but", "however", "although", "though", "nevertheless", "whereas", "yet"}
    rows = []
    for doc in nlp.pipe(texts, batch_size=128, n_process=n_process):
        s = doc.text
        nc = max(len(s), 1)
        tokens = [t for t in doc if not t.is_space]
        words = [t for t in tokens if not t.is_punct]
        sents = list(doc.sents)
        nt, ns = max(len(tokens), 1), max(len(sents), 1)
        freq = Counter(t.lower_ for t in words if t.is_alpha)
        depths = [sum(1 for _ in t.ancestors) for t in words]
        distances = [abs(t.i - t.head.i) for t in words if t.head != t]
        v = vader.polarity_scores(s)
        sentiment = [vader.polarity_scores(sent.text)["compound"] for sent in sents]
        rows.append({
            "char_len": len(s), "word_count": len(s.split()),
            "space_ratio": s.count(" ") / nc,
            "digit_ratio": sum(c.isdigit() for c in s) / nc,
            "upper_ratio": sum(c.isupper() for c in s) / nc,
            "token_count": len(tokens), "sent_count": len(sents),
            "avg_token_len": sum(len(t.text) for t in tokens) / nt,
            "avg_sent_len": len(tokens) / ns,
            "type_token_ratio": len(freq) / max(sum(freq.values()), 1),
            "hapax_ratio": sum(c == 1 for c in freq.values()) / max(len(freq), 1),
            "punct_ratio": sum(t.is_punct for t in tokens) / nt,
            "exclam_ratio": sum(t.text == "!" for t in tokens) / nt,
            "question_ratio": sum(t.text == "?" for t in tokens) / nt,
            "noun_ratio": sum(t.pos_ == "NOUN" for t in tokens) / nt,
            "verb_ratio": sum(t.pos_ == "VERB" for t in tokens) / nt,
            "entity_density": len(doc.ents) / nt,
            "avg_dep_depth": np.mean(depths) if depths else 0.0,
            "max_dep_depth": max(depths, default=0),
            "avg_dep_distance": np.mean(distances) if distances else 0.0,
            "neg_ratio": sum(t.dep_ == "neg" or t.lower_ in neg for t in tokens) / nt,
            "clause_ratio": sum(t.dep_ in clause for t in tokens) / nt,
            "hedge_ratio": sum(t.lower_ in hedge for t in tokens) / nt,
            "contrast_ratio": sum(t.lower_ in contrast for t in tokens) / nt,
            "modal_ratio": sum(t.tag_ == "MD" for t in tokens) / nt,
            **{f"vader_{key}": value for key, value in v.items()},
            "polar_gap": v["pos"] - v["neg"],
            "sentiment_std": np.std(sentiment) if sentiment else 0.0,
        })
    return pd.DataFrame(rows, dtype=float)
