import os
import re
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from huggingface_hub.constants import HF_HUB_CACHE
from transformers import pipeline


MODEL_IDS = {
    "sentiment": "krimits/distilbert-hotel-reviews",
    "classification": "cross-encoder/nli-deberta-v3-xsmall",
    "entities": "dslim/distilbert-NER",
}

ASPECTS = {
    "Price": r"\b(price[sy]?|costs?|rates?|fees?|cheap|affordable|expensive|overpriced|value|budget)\b",
    "Service": r"\b(service|staff|employees?|reception|receptionists?|front desk|check.in|housekeeping)\b",
    "Rooms": r"\b(rooms?|suites?|beds?|bathrooms?|showers?|balcon(?:y|ies))\b",
    "Food": r"\b(food|meals?|breakfast|lunch|dinner|buffets?|restaurants?|drinks?)\b",
}

ASPECT_TOPICS = {"Price": "price", "Service": "customer service", "Rooms": "hotel rooms", "Food": "food"}
TOPICS = list(ASPECT_TOPICS.values()) + ["location", "public transportation", "tourist attractions"]
TRANSPORT_INTENT = "find a flight or transport"
TRAIN_LABEL = "book a train ticket"
INTENTS = [
    "find a hotel", TRANSPORT_INTENT, "plan an itinerary", "find a restaurant",
    "ask about travel costs", "get help with a travel problem", TRAIN_LABEL,
]
TOPIC_THRESHOLD = 0.5
MAX_TEXT_LENGTH = 1000

CLAUSE_BREAK = re.compile(
    r"(?<=[.!?;])\s+|,?\s+(?:but|however|although|whereas|yet)\b[:,]?\s+"
    r"|,\s+|\s+and\s+(?=(?:the|a|an|our|my|their|its)\b)",
    re.IGNORECASE,
)

TRAVEL_ENTITIES = {
    "Budget": re.compile(
        r"(?:[$€£]\s*\d+(?:,\d{3})*(?:\.\d{1,2})?|\b\d+(?:,\d{3})*(?:\.\d{1,2})?\s*(?:USD|EUR|GBP|dollars?)\b)",
        re.IGNORECASE,
    ),
    "Date": re.compile(
        r"\b(?:\d{4}-\d{2}-\d{2}|(?:January|February|March|April|May|June|July|August|"
        r"September|October|November|December)\s+\d{1,2}|(?:next|this)\s+"
        r"(?:Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday))\b",
        re.IGNORECASE,
    ),
    "Duration": re.compile(r"\b\d+(?:\s+|-)(?:days?|nights?|weeks?)\b", re.IGNORECASE),
}


def load_model(name):
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    tasks = {
        "sentiment": "sentiment-analysis",
        "classification": "zero-shot-classification",
        "entities": "token-classification",
    }
    model_folder = snapshot_download(
        MODEL_IDS[name],
        local_dir=Path(HF_HUB_CACHE) / "mytravelhelper" / MODEL_IDS[name].replace("/", "--"),
        allow_patterns=[
            "config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json",
            "special_tokens_map.json", "added_tokens.json", "spm.model", "vocab.txt",
        ],
    )
    options = {"aggregation_strategy": "first"} if name == "entities" else {}
    return pipeline(
        tasks[name],
        model=model_folder,
        device=-1,
        model_kwargs={"use_safetensors": True},
        **options,
    )


def analyze_review(text, sentiment_model, topic_model):
    clauses = []
    clause_aspects = []
    for clause in CLAUSE_BREAK.split(text):
        aspects = [name for name, pattern in ASPECTS.items() if re.search(pattern, clause, re.IGNORECASE)]
        if aspects:
            clauses.append(clause.strip())
            clause_aspects.append(aspects)

    scores = sentiment_model([text] + clauses, truncation=True, max_length=256, batch_size=4)
    aspect_results = []
    for clause, aspects, score in zip(clauses, clause_aspects, scores[1:]):
        for aspect in aspects:
            aspect_results.append({"aspect": aspect, "evidence": clause, **score})

    explicit_topics = {ASPECT_TOPICS[item["aspect"]] for item in aspect_results}
    topics = topic_model(text, TOPICS, hypothesis_template="This travel review mentions {}.", multi_label=True, batch_size=4)
    topic_results = []
    for label, score in zip(topics["labels"], topics["scores"]):
        if label in explicit_topics or score >= TOPIC_THRESHOLD:
            topic_results.append({"label": label, "score": score})

    return {"overall": scores[0], "aspects": aspect_results, "topics": topic_results}


def analyze_request(text, intent_model, entity_model):
    intents = intent_model(text, INTENTS, hypothesis_template="The traveler wants to {}.", batch_size=4)
    label = intents["labels"][0]
    if label == TRAIN_LABEL:
        label = TRANSPORT_INTENT
    intent = {"label": label, "score": intents["scores"][0]}

    entities = []
    seen = set()
    entity_labels = {"LOC": "Location", "ORG": "Organization", "PER": "Person", "MISC": "Other name"}
    matches = []
    travel_spans = []
    for label, pattern in TRAVEL_ENTITIES.items():
        for match in pattern.finditer(text):
            matches.append((match.start(), label, match.group()))
            travel_spans.append(match.span())

    for item in entity_model(text):
        start = item["start"]
        end = item["end"]
        if any(start < right and end > left for left, right in travel_spans):
            continue
        label = entity_labels.get(item["entity_group"], item["entity_group"])
        matches.append((start, label, text[start:end]))

    for _, label, value in sorted(matches):
        key = (label, value.lower())
        if key not in seen:
            entities.append({"type": label, "value": value})
            seen.add(key)

    return {"intent": intent, "entities": entities}
