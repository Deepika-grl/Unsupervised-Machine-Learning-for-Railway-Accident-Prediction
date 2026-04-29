import pickle
import nltk
from nltk.corpus import stopwords

# Download required data
nltk.download("stopwords")

# Load trained LDA model and dictionary
lda_model = pickle.load(open("models/lda_model.pkl", "rb"))
dictionary = pickle.load(open("models/dictionary.pkl", "rb"))

stop_words = set(stopwords.words("english"))

# ❌ Words that should NEVER form a valid accident by themselves
INVALID_WORDS = {
    "hello", "hi", "hey", "thanks", "thank", "please",
    "good", "morning", "evening", "night"
}

# 🔒 General accident keywords (domain filter)
ACCIDENT_KEYWORDS = {
    "passenger", "train", "platform", "slip", "fall",
    "stairs", "steps", "escalator", "electric", "shock",
    "hit", "struck", "crowd", "injured",
    "railway", "station", "woman", "women", "man", "child", "worker",
    "electrocution", "electrocuted", "wire", "overhead"
}

# 🚨 Electrical keywords (highest priority)
ELECTRICAL_KEYWORDS = {
    "electric", "electrical", "shock",
    "electrocution", "electrocuted",
    "current", "wire", "overhead"
}

# 🚨 Train struck keywords (NEW – ONLY ADDITION)
TRAIN_KEYWORDS = {
    "train", "hit", "struck", "collision", "run", "tracks"
}

# 🚨 Escalator keywords
ESCALATOR_KEYWORDS = {
    "escalator", "crowd", "overcrowded", "rush", "stampede"
}

# 🚨 Stairs keywords
STAIRS_KEYWORDS = {
    "stairs", "steps", "staircase", "footbridge", "overbridge"
}

# 🚨 Fall / slip keywords
FALL_KEYWORDS = {
    "slip", "slipped", "fall", "fell", "fallen", "floor", "wet"
}

# 🔁 Natural language normalization
SYNONYM_MAP = {
    "fallen": "fall",
    "fell": "fall",
    "falling": "fall",
    "steps": "stairs",
    "affected": "injured",
    "women": "woman",
"men": "man" 
}

# Cluster labels
CLUSTERS = {
    0: "Fall / Stairs Accident",
    1: "Train Struck Accident",
    2: "Electrical Accident",
    3: "Escalator / Crowd Accident"
}


def preprocess(text):
    words = text.lower().split()
    tokens = []

    for w in words:
        w = "".join(ch for ch in w if ch.isalpha())
        if not w:
            continue
        if w in stop_words:
            continue
        if w in SYNONYM_MAP:
            w = SYNONYM_MAP[w]
        tokens.append(w)

    return tokens

def is_valid_accident(tokens):
    return any(w in ACCIDENT_KEYWORDS for w in tokens)

def has_sufficient_context(tokens):
    """
    Require at least TWO meaningful accident-related terms
    to avoid cases like: 'hello shock'
    """
    meaningful = [
        w for w in tokens
        if w in ACCIDENT_KEYWORDS and w not in INVALID_WORDS
    ]
    return len(meaningful) >= 2

def predict_cluster(text):
    tokens = preprocess(text)

    if not tokens:
        return {"error": "Invalid input"}

    # ❌ Reject greetings / meaningless inputs
    if all(w in INVALID_WORDS for w in tokens):
        return {"error": "Input is not a valid accident description"}

    # ❌ Require sufficient accident context
    if not has_sufficient_context(tokens):
        return {"error": "Please provide a complete accident description"}

    # ❌ Reject non-railway text
    if not is_valid_accident(tokens):
        return {"error": "Input is not a railway accident report"}

    # 🚨 Electrical (highest priority)
    if any(w in ELECTRICAL_KEYWORDS for w in tokens):
        return {"cluster": "Electrical Accident", "confidence": 95.0}

    # 🚨 Train struck (FIXED PRIORITY)
    if any(w in TRAIN_KEYWORDS for w in tokens):
        return {"cluster": "Train Struck Accident", "confidence": 95.0}

    # 🚨 Escalator / Crowd
    if any(w in ESCALATOR_KEYWORDS for w in tokens):
        return {"cluster": "Escalator / Crowd Accident", "confidence": 92.0}

    # 🚨 Fall / Stairs (MERGED – FIXED)
    if any((w in FALL_KEYWORDS) or (w in STAIRS_KEYWORDS) for w in tokens):
        return {"cluster": "Fall / Stairs Accident", "confidence": 90.0}

    # 🧠 LDA fallback (edge cases)
    bow = dictionary.doc2bow(tokens)
    topics = lda_model.get_document_topics(bow, minimum_probability=0)

    scores = {CLUSTERS[int(t)]: float(p) for t, p in topics}
    cluster = max(scores, key=scores.get)
    confidence = round(scores[cluster] * 100, 2)

    return {"cluster": cluster, "confidence": confidence}

    # 🧠 LDA fallback (rare edge cases)
    bow = dictionary.doc2bow(tokens)
    topics = lda_model.get_document_topics(bow, minimum_probability=0)

    scores = {CLUSTERS[int(t)]: float(p) for t, p in topics}
    cluster = max(scores, key=scores.get)
    confidence = round(scores[cluster] * 100, 2)

    return {"cluster": cluster, "confidence": confidence}
