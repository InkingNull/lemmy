"""Language Evolution Engine v6.0 — The Neural Map

Neural Map additions on top of v5.0:
  * Synapses: weighted word-word association graph, learned Hebbian-style from
    your verdicts with bounded updates (w += lr * factor * (target - w)),
    adjacency weighting (distance 1 = full, distance 2 = half), and decay.
  * Three-way verdicts: (y) makes sense / (s) right structure, nonsense words /
    (n) broken - so structure learning and word wiring get separate signals.
  * Ollama advisory: an optional local model (urllib only, zero deps) suggests
    a verdict ("Ollama thinks: jumbled") - your key is always the applied one.
  * [N]eighbors command + synapse stats in [V]iew; undo reverses wiring too.
  * Activation-driven generation (phase 2): sentences are now associative walks -
    a seed word's activation spreads across synapses, and slot candidates are
    picked by activation weight with a permanent noise floor (>= 5% random), so
    bonds bias word choice but never dictate it.
  * Soft categories (phase 3): tags are now priors in [0, 1] instead of hard
    lists - verdicts shift them toward/away from the slots words appear in, so
    words self-organize. Membership = prior >= 0.5, with an argmax fallback so
    no word is ever orphaned. Old saves migrate automatically.
  * Episodic memory (phase 4): every judged sentence is kept (capped at 200,
    persisted). [Z]consolidate replays them all through the wiring rule - a
    'sleep' that re-strengthens good bonds and re-weakens bad ones. Undo also
    reverts the episode.
  * Export (phase 5): [E]xport writes lemmy_graph.json (raw graph data) and
    lemmy_graph.dot (Graphviz - edge thickness = |weight|, green/red =
    wired/rejected, node fill = leading category).
  * [O]utomate trust ladder (phase 6): the AI judge earns autonomy through
    Wilson-scored agreement with you. Advisory (recommendation only) ->
    assist (Enter accepts) at 10 joint votes -> auto at trust >= 0.70 over
    15 votes, applying verdicts at eta x trust. Episodic memory feeds
    few-shot prompts so the judge conditions on your taste; pop quizzes
    (every 5th-20th sentence, scaling with trust) keep it honest, and it
    demotes itself the moment trust slips.
  * Conversation (phase 7): [C]onverse talks to the brain - your words seed
    activation, the cascade is shown as the brain state, and LEMMY replies
    by walking that cascade with its own grammar (no Ollama in this loop).
    Every exchange wires your words to its reply under the same bounded
    Hebbian rule; an optional y/s/n rates the structure it used (same
    Wilson voting as [L]); unknown words are collected and offered for
    learning once, at exit.
  * Styling: cobalt + gold ANSI theme with a clean degradation ladder -
    24-bit truecolor, basic 16, or plain text for pipes, tests and
    NO_COLOR terminals.

All phases complete. LEMMY runs fine without Ollama - the advisory line
simply stays silent if the server is not running.
"""

from __future__ import annotations

import json
import math
import os
import random
import string
import sys
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path

# Fixed-order category tuple (a set would make iteration order non-deterministic)
CATEGORIES: tuple[str, ...] = (
    "noun", "verb", "adjective", "adverb", "pronoun",
    "preposition", "conjunction", "articles", "other",
)

VOWELS = "aeiou"

# --------------------------------------------------------------------------
# Heuristic tagger (#12): suffix rules + curated overrides for words the
# rules would misread. Fallback is ["noun", "verb"] - the pool is noun-heavy
# and many English words work as both.
# --------------------------------------------------------------------------

_SUFFIX_RULES: tuple[tuple[str, str], ...] = (
    ("ly", "adverb"),
    ("ation", "noun"), ("tion", "noun"), ("sion", "noun"), ("ness", "noun"),
    ("ment", "noun"), ("ity", "noun"), ("ance", "noun"), ("ence", "noun"),
    ("ship", "noun"), ("hood", "noun"), ("dom", "noun"), ("ism", "noun"),
    ("ist", "noun"), ("logy", "noun"), ("graphy", "noun"), ("ery", "noun"),
    ("ary", "noun"), ("age", "noun"), ("or", "noun"), ("er", "noun"),
    ("able", "adjective"), ("ible", "adjective"), ("ful", "adjective"),
    ("ous", "adjective"), ("ive", "adjective"), ("less", "adjective"),
    ("ish", "adjective"), ("ic", "adjective"), ("al", "adjective"),
    ("ate", "verb"), ("ize", "verb"), ("ise", "verb"),
)

# Words the suffix rules (or the fallback) would clearly mis-tag.
_OVERRIDE_TAGS: dict[str, tuple[str, ...]] = {
    "answer": ("verb", "noun"),
    "best": ("adjective",),
    "blank": ("adjective",),
    "bold": ("adjective",),
    "broke": ("adjective", "verb"),
    "could": ("verb",),
    "brief": ("adjective",),
    "brilliant": ("adjective",),
    "broad": ("adjective",),
    "certain": ("adjective",),
    "clumsy": ("adjective",),
    "cloudy": ("adjective",),
    "common": ("adjective", "noun"),
    "compact": ("adjective", "noun"),
    "complex": ("adjective", "noun"),
    "consider": ("verb",),
    "constant": ("adjective", "noun"),
    "cool": ("adjective", "verb", "noun"),
    "cover": ("verb", "noun"),
    "crazy": ("adjective",),
    "creep": ("verb", "noun"),
    "crisp": ("adjective",),
    "crucial": ("adjective",),
    "crude": ("adjective",),
    "crooked": ("adjective",),
    "culture": ("noun",),
    "curly": ("adjective",),
    "cut": ("verb", "noun", "adjective"),
}


def suggest_tags(word: str) -> list[str]:
    """Guess part-of-speech tags for a word using overrides + suffix rules.

    Used both to auto-tag the extended pool at build time and as the default
    answer when prompting the user for new words.
    """
    word = word.strip().lower()
    if word in _OVERRIDE_TAGS:
        return list(_OVERRIDE_TAGS[word])
    for suffix, tag in _SUFFIX_RULES:
        if word.endswith(suffix) and len(word) > len(suffix) + 1:
            return [tag]
    return ["noun", "verb"]


# --------------------------------------------------------------------------
# Default library, restructured so every section carries its own tags (#2).
# Words appearing in several sections automatically collect several tags
# (e.g. "in" -> preposition + adverb, "end" -> noun + verb).
# --------------------------------------------------------------------------

DEFAULT_SECTIONS: tuple[tuple[tuple[str, ...], tuple[str, ...]], ...] = (
    # --- PRONOUNS & DETERMINERS ---
    (("articles",), ("the", "a", "an")),
    (("pronoun",), (
        "this", "that", "these", "those", "he", "it", "they", "i", "she",
        "you", "we", "me", "him", "them", "us", "his", "her", "their", "my",
        "your", "our", "its", "who", "whom", "whose", "which", "what",
        "someone", "somebody", "something", "anyone", "anybody", "anything",
        "everyone", "everybody", "everything", "nobody", "nothing",
        "myself", "himself", "herself", "themselves", "yourselves",
        "ourselves", "itself", "any", "some", "every", "each", "all",
        "both", "either",
    )),

    # --- PREPOSITIONS ---
    (("preposition",), (
        "to", "of", "in", "for", "on", "with", "from", "at", "by", "about",
        "through", "over", "under", "between", "among", "against", "during",
        "before", "after", "above", "below", "around", "behind", "beyond",
        "towards", "within", "without", "until", "since",
    )),

    # --- CONJUNCTIONS (since/until/unless also merge with prepositions) ---
    (("conjunction",), (
        "and", "but", "or", "so", "because", "yet", "although", "though",
        "unless", "while", "whereas", "if", "whether", "since", "until",
        "provided", "lest",
    )),

    # --- AUXILIARY & CORE STRUCTURAL VERBS ---
    (("verb",), (
        "is", "was", "are", "were", "have", "had", "can", "said", "do", "go",
        "see", "am", "been", "has", "does", "did", "done", "goes", "went",
        "gone", "sees", "saw", "seen", "make", "makes", "made", "get",
        "gets", "got", "know", "knows", "knew", "known", "take", "takes",
        "took", "taken", "come", "comes", "came", "think", "thinks",
        "thought", "give", "gives", "gave", "given", "find", "finds",
        "found", "say", "says", "tell",
    )),

    # --- BASE NOUNS (PEOPLE & ENTITIES) ---
    (("noun",), (
        "time", "people", "way", "day", "man", "thing", "woman", "life",
        "child", "world", "school", "state", "family", "student", "group",
        "country", "problem", "hand", "part", "place", "case", "week",
        "company", "system", "program", "question", "work", "number",
        "night", "home", "water", "room", "mother", "area", "money", "story",
        "fact", "month", "lot", "right", "study", "book", "eye", "job",
        "word", "business", "issue", "side", "kind", "head", "house",
        "service", "friend", "father", "power", "hour", "game", "line",
        "end", "member", "law", "car", "city", "community", "name", "idea",
        "kid", "body", "information", "back", "face", "others", "office",
        "level", "door", "health", "person", "art", "war", "history",
        "party", "result", "change", "morning", "reason", "research",
        "girl", "guy", "moment", "air", "teacher", "force", "education",
        "foot", "boy", "century", "market", "food", "music", "mind", "desk",
        "paper", "phone", "computer", "engine", "matrix",
    )),

    # --- NOUNS (OBJECTS & ENVIRONMENTS) ---
    (("noun",), (
        "table", "chair", "window", "floor", "wall", "roof", "street",
        "road", "path", "park", "garden", "forest", "tree", "flower",
        "river", "lake", "ocean", "sea", "sky", "cloud", "sun", "moon",
        "star", "fire", "ice", "stone", "rock", "sand", "dirt", "gold",
        "silver", "iron", "metal", "glass", "wood", "cloth", "coat", "shoe",
        "hat", "shirt", "bag", "box", "cup", "plate", "knife", "fork",
        "spoon", "key", "lock", "clock", "watch", "coin", "card", "map",
        "flag", "picture", "light", "shadow", "mirror", "sound", "voice",
        "breath", "blood", "bone", "heart", "brain", "skin", "hair", "bird",
        "fish", "dog", "cat", "horse", "animal", "insect", "plant", "seed",
        "fruit", "root", "leaf", "ship", "boat", "plane", "train", "truck",
        "wheel", "station", "bridge", "gate", "fence",
    )),

    # --- BASE VERBS (ACTIONS & STATES; within-section dups removed) ---
    (("verb",), (
        "run", "walk", "jump", "fly", "swim", "drive", "ride", "sit",
        "stand", "lie", "sleep", "wake", "eat", "drink", "cook", "wash",
        "clean", "open", "close", "turn", "push", "pull", "drop", "lift",
        "hold", "carry", "bring", "send", "throw", "catch", "hit", "kick",
        "break", "fix", "build", "destroy", "burn", "melt", "freeze",
        "grow", "die", "live", "stay", "leave", "start", "stop", "wait",
        "watch", "listen", "hear", "speak", "talk", "read", "write", "draw",
        "paint", "sing", "dance", "play", "win", "lose", "meet", "love",
        "hate", "fear", "hope", "wish", "want", "need", "like", "seem",
        "look", "feel", "show", "hide", "seek", "find", "keep", "save",
        "spend", "buy", "sell", "pay", "cost", "lend", "borrow", "receive",
        "share", "help", "hurt", "cure", "heal", "change", "move", "begin",
        "end", "happen", "occur", "exist", "appear", "vanish", "fail",
        "succeed", "try", "attempt",
    )),

    # --- BASE ADJECTIVES (DESCRIPTIONS) ---
    (("adjective",), (
        "good", "bad", "big", "small", "hot", "cold", "warm", "cool",
        "dark", "soft", "hard", "heavy", "light", "fast", "slow", "sweet",
        "sour", "bitter", "salty", "loud", "quiet", "dry", "wet", "clean",
        "dirty", "new", "old", "young", "fresh", "stale", "ripe", "rotten",
        "sharp", "dull", "smooth", "rough", "flat", "round", "square",
        "thick", "thin", "wide", "narrow", "deep", "shallow", "high", "low",
        "long", "short", "tall", "near", "far", "early", "late", "first",
        "last", "next", "past", "free", "busy", "rich", "poor", "full",
        "empty", "strong", "weak", "safe", "hidden", "bright", "pale",
        "red", "blue", "green", "yellow", "black", "white", "gray", "brown",
        "orange", "happy", "sad", "angry", "afraid", "brave", "proud",
        "kind", "cruel", "wise", "clever", "foolish", "honest", "false",
        "true", "real", "fake", "pure", "mixed",
    )),

    # --- BASE ADVERBS (MODIFIERS; "slowly" deduped) ---
    (("adverb",), (
        "now", "then", "today", "yesterday", "tomorrow", "tonight", "soon",
        "already", "always", "never", "sometimes", "often", "seldom",
        "rarely", "usually", "generally", "here", "there", "everywhere",
        "nowhere", "somewhere", "anywhere", "up", "down", "in", "out",
        "away", "back", "forward", "backward", "sideways", "inside",
        "outside", "very", "too", "so", "quite", "rather", "fairly",
        "almost", "nearly", "completely", "hardly", "scarcely", "barely",
        "just", "well", "badly", "fast", "slowly", "loudly", "quietly",
        "softly", "hard", "easily", "clearly", "suddenly", "quickly",
    )),

    # --- ABSTRACT CONCEPTS & SYSTEM NODES ---
    (("noun",), (
        "truth", "lies", "peace", "chaos", "order", "law", "crime", "guilt",
        "shame", "honor", "glory", "fame", "luck", "fate", "chance", "risk",
        "danger", "safety", "health", "disease", "pain", "pleasure", "joy",
        "grief", "anger", "fear", "love", "hate", "desire", "greed", "envy",
        "pride", "trust", "doubt", "faith", "belief", "opinion", "thought",
        "mind", "soul", "spirit", "ghost", "shadow", "dream", "memory",
        "future", "past", "present", "age", "youth", "death", "birth",
        "nature", "space", "earth", "world", "universe", "heaven", "hell",
        "god", "magic", "science", "art", "music", "drama", "poetry",
        "prose", "text", "code", "file", "data", "record",
    )),
)

# --- EXTENDED EXPANSION POOL (auto-tagged by suggest_tags at build time) ---
EXTENDED_POOL: tuple[str, ...] = (
    "ability", "absence", "accident", "account", "act", "action", "activity", "actor",
    "addition", "address", "adult", "advice", "affair", "afternoon", "age", "agency",
    "agent", "agreement", "air", "alarm", "alcohol", "alternative", "ambition", "amount",
    "amusement", "anger", "angle", "animal", "ankle", "answer", "anxiety", "apartment",
    "apology", "appearance", "apple", "applause", "application", "appointment", "approval",
    "arch", "argument", "arm", "army", "arrangement", "art", "article", "artist",
    "ash", "aspect", "assistance", "assistant", "association", "assumption", "atmosphere",
    "attack", "attempt", "attendance", "attention", "attitude", "audience", "aunt",
    "author", "authority", "average", "award", "awareness", "baby", "back", "background",
    "bacon", "bad", "bag", "baggage", "bake", "balance", "ball", "band", "bandage",
    "bank", "bar", "bargain", "bark", "barrel", "barrier", "base", "baseball", "basement",
    "basin", "basis", "basket", "basketball", "bat", "bath", "bathroom", "battle",
    "bay", "beach", "bead", "beam", "bean", "bear", "beard", "beast", "beat",
    "beauty", "bed", "bedroom", "beef", "beer", "beetle", "beggar", "beginning",
    "behavior", "behind", "belief", "bell", "belly", "belt", "bench", "bend",
    "benefit", "berry", "best", "bet", "between", "beyond", "bicycle", "bid",
    "big", "bike", "bill", "billion", "bin", "bind", "biography", "biology",
    "bird", "birth", "birthday", "biscuit", "bit", "bite", "bitter", "black",
    "blade", "blame", "blank", "blanket", "blast", "blaze", "bleed", "blend",
    "bless", "blind", "blink", "block", "blood", "bloom", "blossom", "blot",
    "blow", "blue", "blush", "board", "boat", "body", "boil", "bold",
    "bolt", "bomb", "bond", "bone", "book", "bookcase", "boom", "boot",
    "border", "bore", "birth", "borrow", "boss", "both", "bottle", "bottom",
    "bough", "bounce", "bound", "boundary", "bow", "bowl", "box", "boy",
    "brace", "brain", "brake", "branch", "brand", "brass", "brave", "bread",
    "break", "breakfast", "breast", "breath", "breathe", "breeze", "brick", "bridge",
    "brief", "bright", "brilliant", "bring", "brisk", "broad", "broadcast", "broke",
    "brook", "broom", "broth", "brother", "brow", "brown", "brush", "bubble",
    "bucket", "buckle", "bud", "budget", "buffalo", "bug", "bugle", "build",
    "building", "bulb", "bulk", "bull", "bullet", "bunch", "bundle", "burden",
    "bureau", "burn", "burst", "bury", "bus", "bush", "business", "busy", "case", "cash", "cask", "cast", "castle", "casual", "cat", "catalog",
    "catch", "category", "caterpillar", "cattle", "cause", "caution", "cave", "cavity",
    "cease", "ceiling", "celebration", "cell", "cellar", "cement", "cemetery", "census",
    "center", "central", "century", "cereal", "ceremony", "certain", "certificate", "chain",
    "chair", "chairman", "chalk", "challenge", "chamber", "champion", "chance", "change",
    "channel", "chapel", "chapter", "character", "characteristic", "charge", "charity", "charm",
    "chart", "charter", "chase", "chasm", "cheap", "cheat", "check", "cheek",
    "cheer", "cheese", "chef", "chemical", "chemist", "chemistry", "cheque", "cherry",
    "chest", "chew", "chicken", "chief", "child", "childhood", "chill", "chime",
    "chimney", "chin", "china", "chip", "chirp", "chisel", "chocolate", "choice",
    "choir", "choke", "choose", "chop", "chord", "chorus", "chosen", "christ",
    "chrome", "chuckle", "church", "churn", "cider", "cigar", "cigarette", "circle",
    "circuit", "circular", "circulation", "circumstance", "circus", "cistern", "citation", "citizen",
    "city", "civil", "civilization", "claim", "clam", "clamp", "clan", "clap",
    "clarity", "clash", "clasp", "class", "classic", "classical", "classification", "classroom",
    "claw", "clay", "clean", "cleaner", "clear", "clearance", "cleave", "cleft",
    "clergyman", "clerk", "clever", "click", "client", "cliff", "climate", "climb",
    "cling", "clinic", "clip", "cloak", "clock", "clod", "clog", "cloister",
    "close", "closet", "closure", "cloth", "clothes", "clothing", "cloud", "cloudy",
    "clove", "clover", "clown", "club", "cluck", "clump", "clumsy", "cluster",
    "clutch", "coach", "coal", "coast", "coat", "cob", "cobbler", "cobra",
    "cobweb", "cock", "cocktail", "cocoa", "coconut", "cocoon", "cod", "code",
    "coffee", "coffin", "cog", "coil", "coin", "coincidence", "coke", "cold",
    "collapse", "collar", "colleague", "collect", "collection", "collective", "collector", "college",
    "collision", "colloquial", "colony", "color", "column", "colt", "comb", "combat",
    "combination", "combine", "combustion", "come", "comedy", "comet", "comfort", "comfortable",
    "comic", "comma", "command", "commander", "commandment", "commence", "commend", "comment",
    "commerce", "commercial", "commission", "commissioner", "commit", "committee", "commodity", "common",
    "commonwealth", "commotion", "commune", "communication", "community", "compact", "companion", "company",
    "comparative", "compare", "comparison", "compass", "compassion", "compel", "compensation", "compete",
    "competition", "competitive", "competitor", "complaint", "complement", "complete", "completion", "complex",
    "complexity", "compliance", "complication", "compliment", "component", "compose", "composer", "composition",
    "compound", "comprehension", "compress", "compression", "compromise", "compulsion", "computation", "computer",
    "comrade", "conceal", "concede", "conceit", "concept", "conception", "concern", "concert",
    "concession", "conclusion", "concrete", "condition", "conduct", "conductor", "cone", "conference",
    "confession", "confidence", "confident", "confine", "confinement", "confirm", "confirmation", "conflict",
    "confluence", "conform", "confusion", "congratulation", "congregation", "congress", "conjunction", "connect",
    "connection", "conquer", "conqueror", "conquest", "conscience", "conscious", "consciousness", "consent",
    "consequence", "conservation", "conservative", "consider", "considerable", "consideration", "consign", "consist",
    "consolation", "console", "consonant", "conspicuous", "conspiracy", "constable", "constant", "constellation",
    "constitution", "constraint", "construct", "construction", "consul", "consult", "consultation", "consume",
    "consumer", "consumption", "contact", "contagion", "contain", "container", "contempt", "contend",
    "content", "contention", "contest", "context", "continent", "continual", "continuation", "continue",
    "continuity", "continuous", "contour", "contract", "contraction", "contractor", "contradiction", "contrary",
    "contrast", "contribution", "contributor", "control", "controller", "controversy", "convenience", "convenient",
    "convent", "convention", "conventional", "conversation", "conversion", "convert", "convex", "convey",
    "conveyance", "convict", "conviction", "convince", "cook", "cooker", "cool", "coolness",
    "cooperation", "cooperative", "coordinate", "cop", "cope", "copper", "copy", "copyright",
    "cord", "core", "cork", "corn", "corner", "coronation", "corporal", "corporate",
    "corporation", "corps", "corpse", "corpus", "correction", "correspond", "correspondence", "correspondent",
    "corridor", "corruption", "cost", "costume", "cot", "cottage", "cotton", "couch",
    "cough", "could", "council", "councilor", "counsel", "counselor", "count", "counter",
    "countess", "country", "countryside", "county", "couple", "courage", "courageous", "course",
    "court", "courteous", "courtesy", "courtyard", "cousin", "cove", "cover", "coverage",
    "covering", "cow", "coward", "cowardice", "crab", "crack", "cradle", "craft",
    "craftsman", "crag", "cram", "cramp", "crane", "crash", "crater", "cravat",
    "crave", "crawl", "crayon", "crazy", "cream", "create", "creation", "creative",
    "creator", "creature", "credence", "credential", "credit", "creditor", "creed", "creek",
    "creep", "creeper", "cremate", "crepe", "crescent", "crest", "crevice", "crew",
    "crib", "cricket", "cried", "crier", "crime", "criminal", "crimson", "cripple",
    "crisis", "crisp", "criterion", "critic", "critical", "criticism", "criticize", "croak",
    "crock", "crockery", "crocodile", "crocus", "crony", "crook", "crooked", "crop",
    "cross", "crossing", "crossroad", "crossword", "crouch", "crow", "crowd", "crown",
    "crucial", "crucible", "crucifix", "crucifixion", "crude", "cruel", "cruelty", "cruise",
    "cruiser", "crumb", "crumble", "crumple", "crusade", "crush", "crust", "crutch",
    "cry", "crystal", "cub", "cube", "cubic", "cuckoo", "cucumber", "cud",
    "cuff", "cult", "cultivate", "cultivation", "cultivator", "cultural", "culture", "culvert",
    "cumbrous", "cunning", "cup", "cupboard", "curable", "curate", "curator", "curb",
    "curd", "cure", "curfew", "curiosity", "curious", "curl", "curly", "currant",
    "currency", "current", "curriculum", "curry", "curse", "curt", "curtail", "curtain",
    "curve", "cushion", "custard", "custody", "custom", "customary", "customer", "cut",
    "cute", "cutter", "cutting", "cycle", "cyclist", "cyclone", "cylinder", "cynic",
)


def _build_default_tags() -> dict[str, list[str]]:
    """Merge section tags across sections, then heuristically tag the pool (#2)."""
    tags: dict[str, list[str]] = {}
    for section_tags, words in DEFAULT_SECTIONS:
        for w in words:
            merged = tags.setdefault(w, [])
            for t in section_tags:
                if t not in merged:
                    merged.append(t)
    for w in EXTENDED_POOL:
        if w in tags:
            continue  # curated sections win over heuristics
        tags[w] = suggest_tags(w)
    return tags


DEFAULT_TAGS: dict[str, list[str]] = _build_default_tags()

# Deduped flat search pool (#1): first occurrence wins, order preserved.
DEFAULT_LIBRARY: list[str] = list(dict.fromkeys(
    [w for _, words in DEFAULT_SECTIONS for w in words] + list(EXTENDED_POOL)
))

SAVE_FILE = Path(__file__).with_name("language_engine_save.json")
SAVE_VERSION = 6

# --------------------------------------------------------------------------
# Synapses (Neural Map phase 1): bounded Hebbian word-word wiring
# --------------------------------------------------------------------------

LEARNING_RATE = 0.1        # one verdict moves a fresh bond by 0.1 at most
SYNAPSE_DECAY = 0.995      # applied on every save - unconfirmed wiring fades
WIRE_DISTANCE = 2          # adjacent pairs full strength, distance-2 half
SYNAPSE_FLOOR = 0.001      # dead bonds are pruned on save
EPISODE_CAP = 200          # episodic memory: judged sentences kept for replay

# Graphviz node colors per leading category (export, phase 5)
CATEGORY_COLORS = {
    "noun": "#aef0aa", "verb": "#aec7f0", "adjective": "#f0dfa0",
    "adverb": "#e0c7f0", "pronoun": "#f0c7c7", "preposition": "#c7f0e0",
    "conjunction": "#f0e0c7", "articles": "#c7e0f0", "other": "#d9d9d9",
}

# Trust ladder (phase 6): [O]utomate unlocks when the AI judge has proven itself
AUTOMATE_TRUST = 0.70            # Wilson lower bound required
AUTOMATE_MIN_VOTES = 15          # joint side-by-side votes required
AUTOMATE_MIN_VOTES_WINDOW = 20   # rolling window trust is computed over

# --------------------------------------------------------------------------
# Ollama advisory judge: zero-dependency, stdlib urllib only.
# Prints a recommendation; never applies a verdict itself.
# --------------------------------------------------------------------------

OLLAMA_URL = os.environ.get("LEMMY_OLLAMA_URL", "http://localhost:11434/api/generate")
OLLAMA_MODEL = os.environ.get("LEMMY_OLLAMA_MODEL", "qwen2.5:1.5b")
OLLAMA_TIMEOUT = float(os.environ.get("LEMMY_OLLAMA_TIMEOUT", "3"))

JUDGE_PROMPT = (
    "Judge this sentence for a word game. Reply with EXACTLY ONE word:\n"
    "- correct: grammar OK and meaning OK\n"
    "- jumbled: grammar OK but meaning is nonsense\n"
    "- wrong: grammar broken\n"
    "Examples:\n"
    '  "The cat sleeps." -> correct\n'
    '  "The dog barks at the mailman." -> correct\n'
    '  "The bed flies." -> jumbled\n'
    '  "The stone sneezes loudly." -> jumbled\n'
    '  "The cat the sleeps." -> wrong\n'
    '  "Sleeps the cat." -> wrong\n'
    '  "The cats is sleeping." -> wrong\n'
    "Sentence: {sentence}\n"
    "Judgment:"
)

# Map AI recommendation -> our verdict letters
RECOGNITION_TO_VERDICT = {"correct": "y", "jumbled": "s", "wrong": "n"}
VERDICT_LABELS = {"y": "correct", "s": "jumbled", "n": "wrong"}


def ask_ollama(
    sentence: str,
    model: str | None = None,
    url: str = OLLAMA_URL,
    timeout: float = OLLAMA_TIMEOUT,
    examples: list[tuple[str, str]] | None = None,
) -> str | None:
    """Ask the local Ollama model to judge a sentence.

    Returns 'correct' | 'jumbled' | 'wrong', or None when the server is
    unreachable, times out, or answers something unrecognizable.

    examples: recent (sentence, verdict) pairs injected as few-shot context,
    so the judge conditions on the user's taste instead of frozen weights.
    """
    prompt = JUDGE_PROMPT.format(sentence=sentence)
    if examples:
        block = "\n".join(
            f'  "{text}" -> {VERDICT_LABELS.get(v, v)}' for text, v in examples
        )
        prompt = (
            "The user has recently judged these sentences:\n"
            f"{block}\n\nJudge the next one the same way.\n" + prompt
        )
    payload = {
        "model": model or OLLAMA_MODEL,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": 0, "num_predict": 8},
    }
    try:
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, OSError, ValueError, json.JSONDecodeError, TimeoutError):
        return None
    text = str(data.get("response", "")).strip().lower()
    if not text:
        return None
    # prefer the first word (models asked for exactly one word), then scan
    first = text.split()[0].strip(".,:;!?\"'")
    if first in RECOGNITION_TO_VERDICT:
        return first
    for word in RECOGNITION_TO_VERDICT:
        if word in text:
            return word
    return None


def ollama_online(timeout: float = 0.5, url: str | None = None) -> bool:
    """Cheap health check for the status banner - /api/tags, no generation."""
    full = url or OLLAMA_URL
    root = full.split("/api/")[0] if "/api/" in full else full.rsplit("/", 1)[0]
    try:
        with urllib.request.urlopen(root + "/api/tags", timeout=timeout) as resp:
            return getattr(resp, "status", 200) == 200
    except (urllib.error.URLError, OSError, ValueError, TimeoutError):
        return False

# --------------------------------------------------------------------------
# Morphology: noun plurality and subject-verb agreement (#15)
# --------------------------------------------------------------------------

CORE_BASE_VERBS: frozenset[str] = frozenset(
    next(words for tags, words in DEFAULT_SECTIONS if "run" in words)
)

# Base forms safe to inflect with -s / strip -s (aux + irregular-base words).
BASE_FORM_VERBS: frozenset[str] = CORE_BASE_VERBS | frozenset({
    "do", "have", "be", "go", "see", "make", "get", "know", "take", "come",
    "think", "give", "find", "say", "tell", "cure", "cost", "end", "change",
})

# Auxiliary/be forms -> number they encode
AUX_NUMBER: dict[str, str] = {
    "is": "s", "am": "s", "are": "p", "was": "s", "were": "p",
    "has": "s", "have": "p", "does": "s", "do": "p",
}
AUX_SWAP: dict[str, str] = {
    "is": "are", "are": "is", "am": "are", "was": "were", "were": "was",
    "has": "have", "have": "has", "does": "do", "do": "does",
}

# Pronouns that take plural verb agreement ("you run", "they are")
PLURAL_PRONOUNS: frozenset[str] = frozenset({
    "i", "you", "we", "they", "them", "us", "these", "those",
})

IRREGULAR_PLURALS: dict[str, str] = {
    "person": "people", "people": "people", "man": "men", "woman": "women",
    "child": "children", "life": "lives", "leaf": "leaves",
    "knife": "knives", "foot": "feet", "tooth": "teeth", "mouse": "mice",
    "goose": "geese", "ox": "oxen", "others": "others",
}


def _add_s(verb: str) -> str:
    """Third-person singular present: run->runs, watch->watches, fly->flies."""
    if verb.endswith(("s", "x", "z", "ch", "sh")):
        return verb + "es"
    if len(verb) > 1 and verb[-1] == "y" and verb[-2] not in VOWELS:
        return verb[:-1] + "ies"
    return verb + "s"


def _to_base(verb: str) -> str | None:
    """Inverse of -s inflection; None when no base form can be derived."""
    if verb in AUX_SWAP:
        return AUX_SWAP[verb]
    if not verb.endswith("s"):
        return None
    candidates: list[str] = []
    if verb.endswith("ies") and len(verb) > 3:
        candidates.append(verb[:-3] + "y")
    if verb.endswith("es"):
        candidates.append(verb[:-2])
    candidates.append(verb[:-1])
    for c in candidates:
        if c in BASE_FORM_VERBS:
            return c
    return None


def agree_verb(verb: str, subject: str, subject_plural: bool | None) -> str:
    """Inflect *verb* to agree with *subject*.

    subject_plural None means "unknown number" -> leave the verb untouched.
    """
    if subject_plural is None:
        return verb
    if verb in AUX_NUMBER:
        if subject == "i" and verb in ("is", "am", "are", "was", "were"):
            return "am"
        want = "p" if subject_plural else "s"
        if AUX_NUMBER[verb] == want:
            return verb
        return AUX_SWAP[verb]
    if subject_plural:
        return _to_base(verb) or verb
    if verb in BASE_FORM_VERBS:
        return _add_s(verb)
    return verb


def pluralize_noun(noun: str) -> str:
    """Basic English pluralization with an irregulars table."""
    if noun in IRREGULAR_PLURALS:
        return IRREGULAR_PLURALS[noun]
    if noun.endswith("ss"):
        return noun + "es"
    if noun.endswith("s"):
        return noun  # already plural / uncountable
    if noun.endswith(("x", "z", "ch", "sh")):
        return noun + "es"
    if len(noun) > 1 and noun[-1] == "y" and noun[-2] not in VOWELS:
        return noun[:-1] + "ies"
    return noun + "s"


def _wilson_lower_bound(wins: int, total: int, z: float = 1.96) -> float:
    """Wilson score interval lower bound - ranks small samples conservatively (#9)."""
    if total <= 0:
        return 0.0
    p = wins / total
    denom = 1.0 + z * z / total
    center = p + z * z / (2.0 * total)
    margin = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * total)) / total)
    return (center - margin) / denom


def _suppress_overlaps(words: list[str]) -> list[str]:
    """Keep longest matches; drop words contained in a longer kept word (#10)."""
    kept: list[str] = []
    for w in sorted(set(words), key=len, reverse=True):
        if not any(w in k for k in kept):
            kept.append(w)
    return sorted(kept)


PLURAL_CHANCE = 0.35
EXPLORE_FLOOR = 0.05
EXPLORE_HALF_LIFE = 10.0  # feedback points until exploration halves
MIN_STRUCTURE_RATE = 0.7


@dataclass
class Concept:
    # Soft category priors in [0, 1] (phase 3) - usage in judged sentences
    # shifts them, so words migrate toward the slots where they've succeeded.
    categories: dict[str, float] = field(default_factory=dict)
    times_seen: int = 1

    def members(self, threshold: float = 0.5) -> list[str]:
        """Categories this word currently belongs to (soft membership).

        A prior >= threshold counts as membership. Never orphan a word: if
        every prior has been eroded below threshold, fall back to the best
        one so the word stays fillable somewhere.
        """
        if not self.categories:
            return []
        strong = [c for c, w in self.categories.items() if w >= threshold]
        if strong:
            return strong
        return [max(self.categories, key=self.categories.get)]


@dataclass
class MegaScanningEngine:
    search_library: set[str] = field(default_factory=lambda: set(DEFAULT_LIBRARY))
    vocabulary: dict[str, Concept] = field(default_factory=dict)
    grammar_weights: dict[tuple[str, ...], tuple[int, int]] = field(default_factory=dict)
    min_word_length: int = 2
    max_attempts: int = 2000
    rng: random.Random = field(default_factory=random.Random)
    # Code-derived auto tags; scanned library words learn without prompting (#2)
    auto_tags: dict[str, list[str]] = field(default_factory=lambda: dict(DEFAULT_TAGS))
    # Session-only history powering the undo command (#13)
    # entries: (structure, verdict, tokens, previous_weights, previous_cats)
    feedback_log: list[
        tuple[tuple[str, ...], str, list[str], dict[tuple[str, str], float], dict[str, dict[str, float]]]
    ] = field(default_factory=list)
    # Neural Map: symmetric word-word association weights in [-1, 1]
    synapses: dict[tuple[str, str], float] = field(default_factory=dict)
    learning_rate: float = LEARNING_RATE
    # Rolling AI-vs-human agreement telemetry (session only)
    judge_agreement: list[bool] = field(default_factory=list)
    # Trust ladder (phase 6): 'advisory' | 'assist' | 'auto' (session only)
    judge_mode: str = "advisory"
    auto_runs: int = 0
    # Spreading activation (phase 2): rebuilt per sentence, never persisted
    activation: dict[str, float] = field(default_factory=dict)
    # Episodic memory (phase 4): (sentence, structure, verdict), persisted
    episodes: list[tuple[str, tuple[str, ...], str]] = field(default_factory=list)

    # ---------------- scanning ----------------

    def generate_and_scan(self, length: int = 40) -> tuple[str, list[str]] | None:
        """Generate a random letter matrix and extract non-overlapping words.

        Uses the persisted RNG only (#4) and is the single scan implementation
        (the old duplicated inline logic in main() is gone, #7).
        """
        letters = string.ascii_lowercase
        candidates = [w for w in sorted(self.search_library) if len(w) >= self.min_word_length]
        if not candidates:
            return None
        for _ in range(self.max_attempts):
            rand_str = "".join(self.rng.choice(letters) for _ in range(length))
            found = [w for w in candidates if w in rand_str]
            if found:
                return rand_str, _suppress_overlaps(found)
        return None

    def learn_word(self, word: str) -> str:
        """Integrate a scanned word. Returns 'known', 'auto', or 'needs_tags'."""
        concept = self.vocabulary.get(word)
        if concept is not None:
            concept.times_seen += 1
            return "known"
        tags = self.auto_tags.get(word)
        if tags:
            self.vocabulary[word] = Concept(categories={t: 1.0 for t in tags})
            return "auto"
        return "needs_tags"

    def assign_tags(self, word: str, tags: list[str]) -> None:
        verified = [t for t in tags if t in CATEGORIES] or ["other"]
        self.vocabulary[word] = Concept(categories={t: 1.0 for t in verified})

    def add_custom_word(self, word: str) -> bool:
        word = word.strip().lower()
        if not word.isalpha() or not (1 < len(word) <= 20):
            return False
        self.search_library.add(word)
        return True

    # ---------------- feedback ----------------

    def record_feedback(
        self,
        structure: tuple[str, ...],
        valid: bool | str,
        tokens: list[str] | None = None,
        sentence: str | None = None,
        scale: float = 1.0,
        source: str = "human",
    ) -> None:
        """Record a verdict and wire the sentence's words together.

        valid: True/False (legacy tests) or 'y' / 's' / 'n':
          y -> structure win, pairs pulled toward +1
          s -> structure win, pairs pushed toward -1 (words were jumbled)
          n -> structure loss, pairs pushed toward -1
        scale: multiplies the wiring/prior step (AI verdicts use trust).
        source: 'human' or 'ollama' - stored with the episode for review.
        """
        verdict = ("y" if valid else "n") if isinstance(valid, bool) else valid
        if verdict not in ("y", "s", "n"):
            return
        wins, total = self.grammar_weights.get(structure, (0, 0))
        self.grammar_weights[structure] = (wins + int(verdict in ("y", "s")), total + 1)

        base = [self._base_form(t) for t in tokens] if tokens else []
        previous = (
            self._wire(base, reinforce=(verdict == "y"), scale=scale) if base else {}
        )
        previous_cats = self._shift_categories(base, structure, verdict, scale)
        self.feedback_log.append((structure, verdict, base, previous, previous_cats))
        if len(self.feedback_log) > 100:
            del self.feedback_log[:-100]

        # episodic memory (phase 4): the sentence as it was judged.
        # always appended (even blank) so undo pops stay aligned with the log
        text = sentence or (" ".join(base).capitalize() + "." if base else "")
        self.episodes.append((text, structure, verdict, source))
        if len(self.episodes) > EPISODE_CAP:
            del self.episodes[:-EPISODE_CAP]

    def consolidate(self) -> tuple[int, int, int]:
        """Replay every episode through the wiring rule - 'sleep' (phase 4).

        Good episodes re-strengthen their bonds, bad ones re-weaken them.
        Bounded updates mean replay converges instead of running away, and
        recent judgments dominate because they were applied most recently.
        Returns (episodes, good, bad).
        """
        good = bad = 0
        for text, _structure, verdict, _source in self.episodes:
            tokens = [self._base_form(t) for t in text.rstrip(".").lower().split()]
            if len(tokens) < 2:
                continue
            self._wire(tokens, reinforce=(verdict == "y"))
            if verdict == "y":
                good += 1
            else:
                bad += 1
        return len(self.episodes), good, bad

    def _base_form(self, token: str) -> str:
        """Resolve an inflected sentence token to its vocabulary base form.

        "cats" -> "cat", "runs" -> "run" when the base is known; otherwise the
        token passes through unchanged. Keeps synapse keys and category shifts
        keyed on the same words the slot filler picks from.
        """
        if token in self.vocabulary:
            return token
        if len(token) > 2 and token.endswith("s"):
            singular = token[:-1]
            if singular in self.vocabulary:
                return singular
        return token

    def _shift_categories(
        self, tokens: list[str], structure: tuple[str, ...], verdict: str,
        scale: float = 1.0,
    ) -> dict[str, dict[str, float]]:
        """Soft tags (phase 3): usage shifts each word's category priors.

        y/s -> pull the slot the word appeared in toward 1.0 (it worked there)
        n   -> push that slot's prior toward 0.0 (the word migrates away)
        Returns the priors as they were BEFORE the shift, for undo.
        """
        target = 1.0 if verdict in ("y", "s") else 0.0
        previous: dict[str, dict[str, float]] = {}
        for tok, cat in zip(tokens, structure):
            concept = self.vocabulary.get(tok)
            if concept is None or cat not in CATEGORIES:
                continue
            if tok not in previous:
                previous[tok] = dict(concept.categories)
            old = concept.categories.get(cat, 0.5)
            new = old + self.learning_rate * scale * (target - old)
            concept.categories[cat] = round(max(0.0, min(1.0, new)), 6)
        return previous

    def _wire(
        self, tokens: list[str], reinforce: bool, scale: float = 1.0
    ) -> dict[tuple[str, str], float]:
        """Bounded Hebbian update between the sentence's words.

        Returns the weights as they were BEFORE the update (for undo).
        Bounded: w += lr * scale * factor * (target - w), so one verdict can
        only move a bond by at most lr * scale - repeated confirmation is
        required to matter. AI verdicts pass scale=trust (< 1).
        """
        target = 1.0 if reinforce else -1.0
        previous: dict[tuple[str, str], float] = {}
        n = len(tokens)
        for i in range(n):
            for j in range(i + 1, min(n, i + WIRE_DISTANCE + 1)):
                a, b = tokens[i], tokens[j]
                if a == b:
                    continue
                key = (a, b) if a < b else (b, a)
                if key in previous:
                    continue  # already updated within this sentence
                old = self.synapses.get(key, 0.0)
                previous[key] = old
                factor = 1.0 if j - i == 1 else 0.5
                new = old + self.learning_rate * scale * factor * (target - old)
                self.synapses[key] = max(-1.0, min(1.0, new))
        return previous

    def wire_between(
        self, left: list[str], right: list[str], reinforce: bool = True,
        scale: float = 1.0,
    ) -> int:
        """Wire every left word to every right word (conversation, phase 7).

        Chat teaches the graph: what you said gets bonded to what LEMMY said
        back, under the same bounded Hebbian rule verdicts use. Returns the
        number of pairs touched.
        """
        target = 1.0 if reinforce else -1.0
        touched = 0
        for a in dict.fromkeys(left):
            for b in dict.fromkeys(right):
                if a == b:
                    continue
                key = (a, b) if a < b else (b, a)
                old = self.synapses.get(key, 0.0)
                new = old + self.learning_rate * scale * (target - old)
                self.synapses[key] = max(-1.0, min(1.0, new))
                touched += 1
        return touched

    def undo_last_feedback(self) -> tuple[tuple[str, ...], str] | None:
        """Revert the most recent verdict: structure vote, wiring AND priors."""
        if not self.feedback_log:
            return None
        structure, verdict, _tokens, previous, previous_cats = self.feedback_log.pop()
        wins, total = self.grammar_weights.get(structure, (0, 0))
        new_total = max(0, total - 1)
        new_wins = max(0, wins - int(verdict in ("y", "s")))
        if new_total == 0:
            self.grammar_weights.pop(structure, None)
        else:
            self.grammar_weights[structure] = (new_wins, new_total)
        for key, old in previous.items():
            if old == 0.0:
                self.synapses.pop(key, None)
            else:
                self.synapses[key] = old
        for word, cats in previous_cats.items():
            concept = self.vocabulary.get(word)
            if concept is not None:
                concept.categories = cats
        # tails of feedback_log and episodes stay aligned (both append per
        # verdict, both trim oldest-first), so popping both reverts the event
        if self.episodes:
            self.episodes.pop()
        return structure, verdict

    def export_graph(self, json_path: Path, dot_path: Path) -> tuple[int, int]:
        """Dump the neural map to JSON (data) and Graphviz DOT (visual).

        Edge thickness = |weight|, green = wired by 'makes sense', red = pushed
        apart; node fill = the word's leading category. Returns (nodes, edges).
        """
        nodes: list[dict[str, object]] = []
        seen: set[str] = set()
        for word, concept in sorted(self.vocabulary.items()):
            seen.add(word)
            nodes.append({
                "word": word,
                "categories": dict(concept.categories),
                "times_seen": concept.times_seen,
            })
        edges: list[dict[str, object]] = []
        for (a, b), weight in sorted(
            self.synapses.items(), key=lambda kv: abs(kv[1]), reverse=True
        ):
            edges.append({"source": a, "target": b, "weight": round(weight, 6)})
            for w in (a, b):  # wired tokens may not be vocabulary concepts
                if w not in seen:
                    seen.add(w)
                    nodes.append({"word": w, "categories": {}, "times_seen": 0})

        json_path.write_text(
            json.dumps(
                {"nodes": nodes, "edges": edges, "episodes": len(self.episodes)},
                indent=2,
            ),
            encoding="utf-8",
        )

        lines = ["graph neural_map {", '  graph [overlap="false", splines="true"];',
                 '  node [shape="box", style="rounded,filled", fontname="Helvetica"];',
                 '  edge [fontname="Helvetica"];']
        for node in nodes:
            cats = node["categories"]
            if cats:
                best = max(cats, key=cats.get)
                label = f"{node['word']}\\n{best}"
                color = CATEGORY_COLORS.get(best, "#d0d0d0")
            else:
                label = str(node["word"])
                color = "#f0f0f0"
            lines.append(f'  "{node["word"]}" [label="{label}", fillcolor="{color}"];')
        for edge in edges:
            w = float(edge["weight"])
            hue = "#2eb82e" if w >= 0 else "#e03131"
            width = 1.0 + abs(w) * 5.0
            lines.append(
                f'  "{edge["source"]}" -- "{edge["target"]}" '
                f'[color="{hue}", penwidth={width:.2f}, label="{w:+.2f}"];'
            )
        lines.append("}")
        dot_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return len(nodes), len(edges)

    def neighbors(self, word: str, limit: int = 8) -> list[tuple[str, float]]:
        """Strongest bonds (by |weight|) attached to *word*."""
        word = word.strip().lower()
        bonds: list[tuple[str, float]] = []
        for (a, b), w in self.synapses.items():
            if a == word:
                bonds.append((b, w))
            elif b == word:
                bonds.append((a, w))
        bonds.sort(key=lambda t: abs(t[1]), reverse=True)
        return bonds[:limit]

    def spread_activation(self, seed: str | None = None) -> dict[str, float]:
        """Spread activation from a seed word across synapses (two hops).

        Positive bonds excite neighbours, negative bonds inhibit them, each hop
        decays by 0.5. The seed itself starts at 1.0.
        """
        if not self.vocabulary:
            return {}
        if seed is None:
            seed = self.rng.choice(sorted(self.vocabulary))
        activation: dict[str, float] = {seed: 1.0}
        frontier: dict[str, float] = {seed: 1.0}
        for _ in range(2):
            nxt: dict[str, float] = {}
            for (a, b), w in self.synapses.items():
                if a in frontier:
                    nxt[b] = nxt.get(b, 0.0) + w * frontier[a]
                if b in frontier:
                    nxt[a] = nxt.get(a, 0.0) + w * frontier[b]
            for node, value in nxt.items():
                activation[node] = activation.get(node, 0.0) + 0.5 * value
            frontier = nxt
        self.activation = activation
        return activation

    def spread_from(self, seeds: list[str]) -> dict[str, float]:
        """Spread activation from several seeds at once (conversation, phase 7).

        Each seed spreads independently; the merged map keeps the strongest
        value per node, so your message lights up its own little cascade and
        _fill_slots can walk it like any other activation field.
        """
        merged: dict[str, float] = {}
        for seed in dict.fromkeys(seeds):
            for node, value in self.spread_activation(seed).items():
                merged[node] = max(merged.get(node, 0.0), value)
        self.activation = merged
        return merged

    def synapse_stats(self) -> dict[str, object]:
        """Aggregate view of the wiring: count, density, strongest bonds."""
        pairs = sorted(self.synapses.items(), key=lambda kv: abs(kv[1]), reverse=True)
        n = len(self.vocabulary)
        possible = n * (n - 1) // 2 if n > 1 else 1
        strongest = [(f"{a} <-> {b}", w) for (a, b), w in pairs[:5]]
        weakest = [(f"{a} <-> {b}", w) for (a, b), w in sorted(
            self.synapses.items(), key=lambda kv: kv[1]
        )[:5]]
        return {
            "count": len(self.synapses),
            "density": len(self.synapses) / possible,
            "strongest": strongest,
            "weakest": weakest,
        }

    def explore_probability(self) -> float:
        """Random-structure exploration that decays as feedback accumulates (#8)."""
        total = sum(t for _, t in self.grammar_weights.values())
        return max(EXPLORE_FLOOR, 1.0 / (1.0 + total / EXPLORE_HALF_LIFE))

    # ---------------- judge trust (phase 6) ----------------

    def trust_score(self) -> float:
        """Wilson lower bound of AI-vs-human agreement over the last 20 votes.

        Wilson keeps small samples honest: 3/3 agreement scores ~0.44, so a
        few lucky matches can't unlock automation - the brain learns how much
        to trust its own teacher, slowly.
        """
        recent = self.judge_agreement[-20:]
        if not recent:
            return 0.0
        return _wilson_lower_bound(sum(recent), len(recent))

    def automation_ready(self) -> bool:
        """[O]utomate unlocks at trust >= 0.70 over >= 15 joint votes."""
        recent = self.judge_agreement[-AUTOMATE_MIN_VOTES_WINDOW:]
        return (
            len(recent) >= AUTOMATE_MIN_VOTES
            and _wilson_lower_bound(sum(recent), len(recent)) >= AUTOMATE_TRUST
        )

    def recent_examples(self, limit: int = 8) -> list[tuple[str, str]]:
        """Latest judged sentences - few-shot conditioning for the AI judge.

        The episodes ARE the training data: Ollama doesn't learn weights, it
        conditions on your track record in the prompt, in real time.
        """
        return [
            (text, verdict)
            for text, _struct, verdict, _source in self.episodes[-limit:]
            if text
        ]

    def quiz_interval(self) -> int:
        """Sentences between pop quizzes while auto-judging.

        Scales up with trust: every 5th at 0.70, every 20th at 0.95. Ground
        truth never goes stale, and quizzes double as agreement data.
        """
        trust = self.trust_score()
        return max(5, min(20, round(5 + (trust - AUTOMATE_TRUST) * 60)))

    # ---------------- sentence generation ----------------

    def formulate_sentence(
        self, seed_words: list[str] | None = None
    ) -> tuple[str, tuple[str, ...]] | None:
        """Build a sentence; with seed_words, the walk starts from them.

        seed_words (conversation, phase 7) lets a reply be associatively
        about what you just said. Omitted/empty = fresh random walk, which
        is exactly the [L]ogic behaviour.
        """
        words = sorted(self.vocabulary)
        if len(words) < 2:
            return None

        cat_map: dict[str, list[str]] = {c: [] for c in CATEGORIES}
        for w in words:
            for category in self.vocabulary[w].members():
                if category in cat_map:
                    cat_map[category].append(w)

        # Rank learned structures by Wilson lower bound, gated on raw rate (#9)
        best: tuple[float, tuple[str, ...]] | None = None
        for struct, (wins, total) in self.grammar_weights.items():
            if total < 3 or wins / total < MIN_STRUCTURE_RATE:
                continue
            if not all(cat_map.get(cat) for cat in struct):
                continue
            score = _wilson_lower_bound(wins, total)
            if best is None or score > best[0]:
                best = (score, struct)

        if best is None or self.rng.random() < self.explore_probability():
            available = [c for c in CATEGORIES if cat_map[c]]
            if not available:
                return None
            # sampling WITH replacement so repeated-category structures can emerge
            n_slots = self.rng.randint(2, 5)
            structure = tuple(self.rng.choice(available) for _ in range(n_slots))
        else:
            structure = best[1]

        chosen, slots = self._fill_slots(structure, cat_map, seed_words)
        if not chosen:
            return None
        sentence = " ".join(chosen).capitalize() + "."
        return sentence, structure

    def _fill_slots(
        self,
        structure: tuple[str, ...],
        cat_map: dict[str, list[str]],
        seed_words: list[str] | None = None,
    ) -> tuple[list[str], list[tuple[str, bool]]]:
        """Pick one word per slot with dedupe, a/an lookahead, agreement, plurality."""
        if seed_words:
            self.spread_from(seed_words)   # phase 7: reply walks YOUR cascade
        else:
            self.spread_activation()  # phase 2: associative walk, fresh per sentence
        chosen: list[str] = []            # final tokens for output
        slots: list[tuple[str, bool]] = []  # (category, is_plural)
        used: set[str] = set()            # BASE forms, so inflection can't break dedupe
        i = 0
        while i < len(structure):
            cat = structure[i]

            # Article + noun pair: peek the noun so a/an agrees with it (#6)
            if (
                cat == "articles"
                and i + 1 < len(structure)
                and structure[i + 1] == "noun"
                and cat_map["noun"]
                and cat_map["articles"]
            ):
                articles = cat_map["articles"]
                fresh = [a for a in articles if a not in used] or articles
                noun = self._pick_unused(cat_map["noun"], used)
                # if only one of a/an is still unused, prefer a noun it fits
                if ("a" in fresh) != ("an" in fresh):
                    want_vowel = "an" in fresh
                    fits = [
                        n for n in cat_map["noun"]
                        if n not in used and (n[0].lower() in VOWELS) == want_vowel
                    ]
                    if fits:
                        noun = self.rng.choice(fits)
                used.add(noun)
                plural = False
                if "the" in articles and "the" not in used and self.rng.random() < PLURAL_CHANCE:
                    p = pluralize_noun(noun)
                    if p != noun and p not in used:
                        noun, plural = p, True
                article = "the" if plural else self._pick_article(articles, noun, used)
                used.add(article)
                used.add(noun)  # final (possibly plural) token
                chosen.extend([article, noun])
                slots.extend([("articles", False), ("noun", plural)])
                i += 2
                continue

            options = cat_map[cat]
            if not options:
                return [], []
            if cat == "articles" and "the" in options and "the" not in used:
                # no noun lookahead available -> the is always safe
                base = "the"
            else:
                base = self._pick_unused(options, used)

            # inflect, retrying with another base if the final form would collide
            tried: set[str] = {base}
            word, plural = base, False
            for _ in range(len(options) + 1):
                word, plural = base, False
                if cat == "noun":
                    if self.rng.random() < PLURAL_CHANCE:
                        p = pluralize_noun(word)
                        if p != word:
                            word, plural = p, True
                elif cat == "verb" and slots and slots[-1][0] in ("noun", "pronoun"):
                    subject = chosen[-1]
                    word = agree_verb(word, subject, self._subject_is_plural(subject, slots[-1]))
                if word == base or word not in used:
                    break
                tried.add(base)
                base = self._pick_unused(options, used | tried)

            used.add(base)
            used.add(word)  # final (possibly inflected) token
            chosen.append(word)
            slots.append((cat, plural))
            i += 1
        return chosen, slots

    def _pick_unused(self, options: list[str], used: set[str]) -> str:
        """Pick a word not already used (by base form) in this sentence.

        Phase 2: biased by spreading activation - bonds steer word choice,
        but a permanent noise floor (EXPLORE_FLOOR) keeps alternatives alive,
        and the distribution sharpens only as feedback accumulates.
        """
        unused = [w for w in options if w not in used] or options
        acts = [max(self.activation.get(w, 0.0), 0.0) for w in unused]
        total = sum(acts)
        if total <= 0.0 or self.rng.random() < EXPLORE_FLOOR:
            return self.rng.choice(unused)  # noise floor: bonds never dictate
        # temperature tied to exploration decay: early = flat, later = sharp
        beta = 1.0 + (1.0 - self.explore_probability()) * 4.0
        weights = [a ** beta for a in acts]
        if sum(weights) <= 0.0:
            return self.rng.choice(unused)
        return self.rng.choices(unused, weights=weights, k=1)[0]

    def _pick_article(self, articles: list[str], noun: str, used: set[str]) -> str:
        """Choose 'the' sometimes, otherwise a/an matching the noun's sound.

        Avoids articles already used in this sentence when possible.
        """
        fresh = [a for a in articles if a not in used] or articles
        if "the" in fresh and self.rng.random() < 0.5:
            return "the"
        match = "an" if noun[0].lower() in VOWELS else "a"
        if match in fresh:
            return match
        # matching a/an already used -> 'the', then any fresh article (no dup)
        if "the" in fresh:
            return "the"
        return fresh[0]

    @staticmethod
    def _subject_is_plural(word: str, slot: tuple[str, bool]) -> bool | None:
        cat, flag = slot
        if cat == "pronoun":
            return word in PLURAL_PRONOUNS
        if cat == "noun":
            return flag
        return None

    # ---------------- persistence ----------------

    def _prune_grammar_weights(self, cap: int = 500) -> None:
        """Trim clear losers and, over the cap, the least-informed entries (#11)."""
        losers = [s for s, (w, t) in self.grammar_weights.items() if t >= 10 and w / t < 0.3]
        for s in losers:
            del self.grammar_weights[s]
        overflow = len(self.grammar_weights) - cap
        if overflow > 0:
            least = sorted(self.grammar_weights, key=lambda s: self.grammar_weights[s][1])
            for s in least[:overflow]:
                del self.grammar_weights[s]

    def _decay_synapses(self) -> None:
        """Fade unconfirmed wiring on every save, then prune dead bonds."""
        for key in list(self.synapses):
            w = self.synapses[key] * SYNAPSE_DECAY
            if abs(w) < SYNAPSE_FLOOR:
                del self.synapses[key]
            else:
                self.synapses[key] = round(w, 6)

    def save(self, path: Path | str = SAVE_FILE) -> None:
        path = Path(path)
        self._prune_grammar_weights()
        self._decay_synapses()
        state = self.rng.getstate()
        data = {
            "version": SAVE_VERSION,
            "min_word_length": self.min_word_length,
            "max_attempts": self.max_attempts,
            "learning_rate": self.learning_rate,
            "rng_state": [state[0], list(state[1]), state[2]],
            "search_library": sorted(self.search_library),
            "vocabulary": {w: asdict(c) for w, c in self.vocabulary.items()},
            "grammar_weights": {
                "\t".join(struct): [wins, total]
                for struct, (wins, total) in self.grammar_weights.items()
            },
            "synapses": {
                "\t".join(key): weight for key, weight in self.synapses.items()
            },
            "episodes": [
                [text, list(struct), verdict, source]
                for text, struct, verdict, source in self.episodes
            ],
        }
        # Atomic write + .bak backup so a crash can never corrupt the save (#5)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
        if path.exists():
            path.with_suffix(path.suffix + ".bak").write_bytes(path.read_bytes())
        tmp.replace(path)

    @classmethod
    def load(cls, path: Path | str = SAVE_FILE) -> "MegaScanningEngine":
        path = Path(path)
        engine = cls()
        if not path.exists():
            engine.vocabulary["a"] = Concept(categories={"articles": 1.0}, times_seen=1)
            engine.vocabulary["an"] = Concept(categories={"articles": 1.0}, times_seen=1)
            return engine
        data = json.loads(path.read_text(encoding="utf-8"))

        engine.search_library = set(data.get("search_library") or DEFAULT_LIBRARY)
        engine.min_word_length = int(data.get("min_word_length", engine.min_word_length))
        engine.max_attempts = int(data.get("max_attempts", engine.max_attempts))
        engine.learning_rate = float(data.get("learning_rate", engine.learning_rate))

        # synapse graph (v5 saves have none -> empty wiring)
        engine.synapses = {}
        for key, weight in data.get("synapses", {}).items():
            parts = key.split("\t")
            if len(parts) == 2:
                engine.synapses[(parts[0], parts[1])] = float(weight)

        # episodic memory (v5 saves have none; v6.0 early saves are 3-tuples)
        engine.episodes = []
        for item in data.get("episodes", []):
            if isinstance(item, list) and len(item) in (3, 4):
                engine.episodes.append(
                    (
                        str(item[0]),
                        tuple(str(s) for s in item[1]),
                        str(item[2]),
                        str(item[3]) if len(item) == 4 else "human",
                    )
                )
        if len(engine.episodes) > EPISODE_CAP:
            del engine.episodes[:-EPISODE_CAP]

        rng_state = data.get("rng_state")
        if isinstance(rng_state, list) and len(rng_state) == 3:
            try:
                engine.rng.setstate(
                    (int(rng_state[0]), tuple(int(x) for x in rng_state[1]), rng_state[2])
                )
            except (ValueError, TypeError):
                pass  # corrupt state -> keep entropy-seeded rng

        parsed: dict[str, Concept] = {}
        for w, c in data.get("vocabulary", {}).items():
            if "category" in c:  # legacy single-category save migration
                raw = [c["category"]]
            else:
                raw = c.get("categories", [])
            if isinstance(raw, dict):  # v6 soft priors pass straight through
                cats = {str(k): float(v) for k, v in raw.items()}
            else:  # v4/v5 hard tag lists -> priors seeded at 1.0
                cats = {t: 1.0 for t in raw if t in CATEGORIES} or {"other": 1.0}
            parsed[w] = Concept(categories=cats, times_seen=c.get("times_seen", 1))
        # a and an are ALWAYS hard-coded alive in the brain map
        parsed.setdefault("a", Concept(categories={"articles": 1.0}, times_seen=1))
        parsed.setdefault("an", Concept(categories={"articles": 1.0}, times_seen=1))
        engine.vocabulary = parsed

        engine.grammar_weights = {
            tuple(key.split("\t")): (int(value[0]), int(value[1]))
            for key, value in data.get("grammar_weights", {}).items()
        }
        return engine


# --------------------------------------------------------------------------
# Interactive CLI
# --------------------------------------------------------------------------

# --------------------------------------------------------------------------
# Terminal styling (v6.1): cobalt chrome + gold voice.
# Degrades cleanly: 24-bit truecolor -> basic 16 -> plain text, so pipes,
# tests and NO_COLOR terminals never see an escape byte.
# --------------------------------------------------------------------------

_TRUE_COLORS: dict[str, str] = {
    "cobalt": "\033[38;2;64;112;255m",
    "gold": "\033[38;2;255;216;0m",
    "green": "\033[38;2;96;224;128m",
    "red": "\033[38;2;255;88;88m",
    "white": "\033[38;2;232;232;232m",
}
_BASIC_COLORS: dict[str, str] = {
    "cobalt": "\033[94m",   # bright blue
    "gold": "\033[93m",     # bright yellow
    "green": "\033[32m",
    "red": "\033[31m",
    "white": "\033[37m",
}
_DIM_SEQ = "\033[2m"
_BOLD_SEQ = "\033[1m"
_RESET = "\033[0m"

_COLOR_MODE: str | None = None  # decided once per process


def color_mode() -> str:
    """'true' (24-bit), 'basic' (16 colors) or 'none' (plain text).

    Plain text whenever output is not an interactive terminal, NO_COLOR is
    set, or TERM says dumb - pipes and unit tests get zero escape bytes.
    """
    global _COLOR_MODE
    if _COLOR_MODE is None:
        tty = hasattr(sys.stdout, "isatty") and sys.stdout.isatty()
        if (
            not tty
            or os.environ.get("NO_COLOR") is not None
            or os.environ.get("TERM") == "dumb"
        ):
            _COLOR_MODE = "none"
        elif os.environ.get("COLORTERM") in ("truecolor", "24bit") or os.name == "nt":
            _COLOR_MODE = "true"   # Win10+ conhost & Windows Terminal: 24-bit OK
        else:
            _COLOR_MODE = "basic"  # conservative default elsewhere
        if os.name == "nt" and _COLOR_MODE != "none":
            os.system("")  # switch on VT processing in legacy conhost (once)
    return _COLOR_MODE


def paint(text: str, color: str = "white", *, bold: bool = False, dim: bool = False) -> str:
    """Wrap *text* in ANSI color; returns it untouched when colors are off."""
    if color_mode() == "none":
        return text
    palette = _TRUE_COLORS if color_mode() == "true" else _BASIC_COLORS
    prefix = (_BOLD_SEQ if bold else "") + (_DIM_SEQ if dim else "")
    return f"{prefix}{palette.get(color, palette['white'])}{text}{_RESET}"


def cobalt(text: str, **kw) -> str:
    return paint(text, "cobalt", **kw)


def gold(text: str, **kw) -> str:
    return paint(text, "gold", **kw)


def green(text: str, **kw) -> str:
    return paint(text, "green", **kw)


def red(text: str, **kw) -> str:
    return paint(text, "red", **kw)


def white(text: str, **kw) -> str:
    return paint(text, "white", **kw)


def dim(text: str) -> str:
    return paint(text, dim=True)


def warn(text: str) -> str:
    """One consistent warning style for the whole CLI."""
    return paint(f"⚠ {text}", "gold", bold=True)


# Verdict semantics: gold = best, cobalt = middle, red = worst.
VERDICT_COLORS: dict[str, str] = {"correct": "gold", "jumbled": "cobalt", "wrong": "red"}


def verdict_text(label: str) -> str:
    return paint(label, VERDICT_COLORS.get(label, "white"))


def menu_item(letter: str, label: str) -> str:
    """One menu entry: [X]label with the hotkey in gold."""
    return (
        paint("[", "cobalt") + paint(letter, "gold", bold=True)
        + paint("]", "cobalt") + paint(label, "white")
    )


def heading(text: str) -> str:
    # total visible width 60, matching the banner box
    return (paint(f"── {text} ", "cobalt", bold=True)
            + cobalt("─" * max(4, 56 - len(text))))


def trust_bar(value: float, target: float = AUTOMATE_TRUST, width: int = 14) -> str:
    filled = max(0, min(width, int(round(value * width))))
    bar = (
        paint("▓" * filled, "cobalt")
        + paint("░" * (width - filled), dim=True)
    )
    return f"{bar} {value:.2f} {paint('→', 'white')} {target:.2f}"


def _ask_categories(word: str, valid: list[str], default: list[str] | None = None) -> list[str]:
    """Prompt for tags; Enter accepts the heuristic/default suggestion (#12)."""
    suggestion = [t for t in (default if default is not None else suggest_tags(word)) if t in valid]
    if not suggestion:
        suggestion = ["other"]

    print(f"\n  {cobalt('new token')} {gold(word)}")
    print(dim(f"  valid labels: {', '.join(valid)}"))
    answer = input(
        f"  tags for '{word}' (comma-separated, Enter = '{', '.join(suggestion)}'): "
    ).strip().lower()

    if not answer:
        print(f"    {cobalt('->')} mapped: {word} -> {suggestion}")
        return suggestion

    assigned = [t.strip() for t in answer.split(",")]
    verified = []
    for tag in assigned:
        if tag in valid:
            verified.append(tag)
        else:
            print("    " + warn(f"unrecognized layer '{tag}' ignored."))

    if not verified:
        return ["other"]
    print(f"    {cobalt('->')} mapped: {word} -> {verified}")
    return verified


def _view_libraries(engine: MegaScanningEngine) -> None:
    stats = engine.synapse_stats()
    print()
    print(heading("SYSTEM REGISTER"))

    def row(label: str, value: str) -> None:
        print(f"  {dim(label.ljust(18))} {value}")

    row("scan pool", str(len(engine.search_library)))
    row("concepts learned", str(len(engine.vocabulary)))
    row("scan settings", f"min length {engine.min_word_length}, "
                         f"max attempts {engine.max_attempts}")
    row("exploration", f"{engine.explore_probability():.0%}")
    row("judge mode", f"{engine.judge_mode} · trust {engine.trust_score():.2f}")
    row("trust ladder", trust_bar(engine.trust_score()))
    row("synapses", f"{stats['count']} bonds (density {stats['density']:.1%})")
    if engine.judge_agreement:
        agree = sum(engine.judge_agreement) / len(engine.judge_agreement)
        row("ollama agreement", f"{agree:.0%} raw over last "
                                f"{len(engine.judge_agreement)} votes")

    if stats["strongest"]:
        print()
        print(f"  {dim('strongest synapses')}")
        for label, weight in stats["strongest"]:
            icon = green("●") if weight > 0 else red("●")
            print(f"    {icon} {white(label.ljust(28))} {weight:+.3f}")
    if stats["weakest"]:
        print()
        print(f"  {dim('most negative synapses')}")
        for label, weight in stats["weakest"]:
            print(f"    {red('●')} {white(label.ljust(28))} {weight:+.3f}")

    if engine.vocabulary:
        print()
        print(f"  {dim('brain map')}")
        for word, concept in sorted(engine.vocabulary.items()):
            seen = f", seen x{concept.times_seen}" if concept.times_seen > 1 else ""
            labels = ", ".join(
                f"{c}~{w:.2f}" if w < 0.995 else c
                for c, w in concept.categories.items()
            )
            print(f"    {gold(word)} -> [{dim(f'{labels}{seen}')}]")

    if engine.grammar_weights:
        print()
        print(f"  {dim('structural patterns (wilson-ranked)')}")
        sorted_structures = sorted(
            engine.grammar_weights.items(),
            key=lambda item: _wilson_lower_bound(*item[1]),
            reverse=True,
        )
        for struct, (wins, total) in sorted_structures:
            rate = wins / total if total > 0 else 0
            wilson = _wilson_lower_bound(wins, total)
            print(f"    {cobalt(' + '.join(struct))} {dim('->')} "
                  f"{wins}/{total} valid ({rate:.0%}, wilson {wilson:.2f})")
    print(cobalt("─" * 60))


def _logic_step(engine: MegaScanningEngine) -> None:
    result = engine.formulate_sentence()
    if result is None:
        print("\n" + warn("Engine failure: insufficient cognitive nodes - scan more words first."))
        return
    sentence, structure = result
    wins, total = engine.grammar_weights.get(structure, (0, 0))
    print()
    print(f'  {cobalt("[engine output]")} "{gold(sentence)}"')
    print(dim(f"    structure: {' + '.join(structure)}"))
    if total:
        print(dim(f"    voted {wins}/{total} valid so far ({wins / total:.0%})"))
    else:
        print(dim("    new structure - no votes recorded yet"))

    # Advisory by default; in auto mode this may judge without you (phase 6)
    recommendation = ask_ollama(sentence, examples=engine.recent_examples())
    if recommendation:
        print(f"  {dim('· ollama thinks:')} {verdict_text(recommendation)}")

    trust = engine.trust_score()
    tokens = sentence.rstrip(".").lower().split()

    # ---- L2: automate - auto mode, recommendation present, not quiz time ----
    if engine.judge_mode == "auto" and recommendation:
        engine.auto_runs += 1
        if engine.auto_runs % engine.quiz_interval() == 0:
            print(f"  {gold('Pop quiz - this one is yours to judge.')}")
        else:
            verdict = RECOGNITION_TO_VERDICT[recommendation]
            engine.record_feedback(
                structure, verdict, tokens, sentence=sentence,
                scale=trust, source="ollama",
            )
            print(f"  {cobalt('->')} Auto-judged ({verdict_text(VERDICT_LABELS[verdict])}) "
                  f"at eta x trust {trust:.2f}. {dim('[U]ndo if I got it wrong.')}")
            return

    # ---- L0/L1: human prompt (assist: Enter accepts the recommendation) ----
    joint = len(engine.judge_agreement[-AUTOMATE_MIN_VOTES_WINDOW:])
    assist = bool(recommendation) and joint >= 10
    y_key, s_key, n_key = gold("y"), cobalt("s"), red("n")
    prompt = (
        f"  Judge: ({y_key}) makes sense | ({s_key}) right structure, nonsense words "
        f"| ({n_key}) broken | skip: "
    )
    if assist:
        prompt = (
            f"  Judge: ({y_key}) makes sense | ({s_key}) jumbled | ({n_key}) broken | "
            f"Enter = accept Ollama ({joint} joint votes) | skip: "
        )
    answer = input(prompt).strip().lower()

    if not answer and assist:
        verdict = RECOGNITION_TO_VERDICT[recommendation]
        print(f"  {cobalt('->')} Accepted Ollama's call ({verdict_text(VERDICT_LABELS[verdict])}).")
    elif answer in ("y", "yes"):
        verdict = "y"
    elif answer in ("s",):
        verdict = "s"
    elif answer in ("n", "no"):
        verdict = "n"
    else:
        print(dim("  -> Feedback skipped."))
        return

    if recommendation:
        engine.judge_agreement.append(RECOGNITION_TO_VERDICT[recommendation] == verdict)
        del engine.judge_agreement[:-50]

    engine.record_feedback(structure, verdict, tokens, sentence=sentence)
    wins, total = engine.grammar_weights[structure]
    print(f"  {cobalt('->')} Recorded ({verdict_text(VERDICT_LABELS[verdict])}). "
          f"Structure score: {wins}/{total} ({wins / total:.0%})")
    if tokens:
        verb = "wired" if verdict == "y" else "weakened"
        print(dim(f"  -> Synapses {verb}: {len(engine.feedback_log[-1][3])} pairs touched. "
                  f"Try [N]eighbors to inspect."))

    # ---- self-demotion: trust is live, repeated overrides push it down ----
    if engine.judge_mode == "auto" and engine.judge_agreement:
        trust = engine.trust_score()
        if trust < AUTOMATE_TRUST:
            engine.judge_mode = "advisory"
            print("  " + warn(f"Ollama lost the plot - trust {trust:.2f}. Back to advisory."))


# --------------------------------------------------------------------------
# Conversation (phase 7): LEMMY speaks for itself, and every turn teaches it.
# Pure toy: no Ollama in this loop, zero deps, works offline always.
# --------------------------------------------------------------------------

CHAT_TOP_N = 6      # brain-state concepts shown per turn
CHAT_WIRE_CAP = 8   # unique words per side wired per turn (bounds the cost)


def _chat_step(engine: MegaScanningEngine) -> None:
    """[C]onverse: you talk, the brain answers from its own grammar.

    Per turn: your words seed activation -> the cascade is shown as the
    brain state -> LEMMY replies by walking that cascade -> your words and
    its reply are Hebbian-wired together. An optional y/s/n rates the
    structure it used (same Wilson voting as the [L] loop). Unknown words
    are collected and offered for learning once, at exit.
    """
    print()
    print(heading("conversation"))
    print(dim("  talk to LEMMY · empty line = let it think first · /quit to leave"))
    unknown: dict[str, int] = {}
    turns = 0

    while True:
        try:
            raw = input(f"  {gold('you')}{dim(':')} ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if raw.lower() in ("/quit", "/q", "/exit", "/bye"):
            break

        # --- tokenize: lowercase, strip punctuation, map to base forms ---
        tokens = [
            t.strip(string.punctuation).lower()
            for t in raw.split()
        ]
        tokens = [t for t in tokens if t.isalpha() and len(t) >= 2]
        known: list[str] = []
        for t in tokens:
            base = engine._base_form(t)
            if base in engine.vocabulary:
                known.append(base)
            elif len(t) >= engine.min_word_length:
                unknown[t] = unknown.get(t, 0) + 1

        # --- brain state: your words light up the cascade ---
        if known:
            activation = engine.spread_from(known)
        else:
            activation = engine.spread_activation()  # empty input: its own thought
        top = sorted(
            ((w, v) for w, v in activation.items() if w in engine.vocabulary),
            key=lambda kv: -kv[1],
        )[:CHAT_TOP_N]
        if top:
            lit = " · ".join(f"{w} {v:.2f}" for w, v in top)
            print(f"    {cobalt('· brain')}  {dim(lit)}")

        # --- reply: a sentence walked over YOUR activation field ---
        result = engine.formulate_sentence(
            seed_words=known if known else None
        )
        if result is None:
            print(dim("    LEMMY does not know enough words yet - scan some first."))
            continue
        sentence, structure = result
        turns += 1
        print(f"  {gold('lemmy')}{dim(':')} {gold(sentence, bold=True)}")

        # --- teaching part 1 (automatic): wire what you said to what it said ---
        reply_words = [
            engine._base_form(t)
            for t in sentence.rstrip(".").lower().split()
        ]
        left = [w for w in dict.fromkeys(known) if w in engine.vocabulary][:CHAT_WIRE_CAP]
        right = [w for w in dict.fromkeys(reply_words) if w in engine.vocabulary][:CHAT_WIRE_CAP]
        wired = engine.wire_between(left, right)
        if wired:
            print(dim(f"    · +{wired} pairs wired"))

        # --- teaching part 2 (optional): rate the structure it used ---
        answer = input(f"    {dim('teach? (Enter=skip · y/s/n)')} ").strip().lower()
        if answer in ("y", "yes", "s", "n", "no"):
            verdict = {"y": "y", "yes": "y", "s": "s", "n": "n", "no": "n"}[answer]
            engine.record_feedback(
                structure, verdict,
                sentence.rstrip(".").lower().split(),
                sentence=sentence,
            )
            wins, total = engine.grammar_weights[structure]
            print(
                f"    {cobalt('->')} {verdict_text(VERDICT_LABELS[verdict])} · "
                f"structure {wins}/{total} ({wins / total:.0%})"
            )
        else:
            print(dim("    · rated: skip"))

    # --- exit: offer to learn the words it did not know ---
    if unknown:
        words = sorted(unknown)
        listed = ", ".join(gold(w) for w in words)
        print(dim(f"\n  new words seen: {listed}"))
        if input(dim("  learn them? (y/n) ")).strip().lower() in ("y", "yes"):
            for w in words:
                status = engine.learn_word(w)
                if status == "auto":
                    tags = engine.vocabulary[w].categories
                    print(f"    {green('✓')} {w} -> [{', '.join(tags)}]")
                elif status == "needs_tags":
                    engine.assign_tags(w, _ask_categories(w, list(CATEGORIES)))
        else:
            print(dim("  -> left unlearned (they stay unknown next time)."))
    print(dim(f"  conversation closed · {turns} turns · wiring persists on save."))


def _scan_step(engine: MegaScanningEngine) -> None:
    print(dim("\n  generating matrix..."))
    result = engine.generate_and_scan()
    if result is None:
        print(dim("  no library words found in any generated sector."))
        return
    rand_str, found = result
    print(f"\n  {cobalt('matrix')}    [ {gold(rand_str)} ]")
    print(dim("  scanning for words..."))

    for word in found:
        status = engine.learn_word(word)
        if status == "auto":
            tags = engine.vocabulary[word].categories
            print(f"    {green('✓')} {word} auto-tagged -> [{', '.join(tags)}]")
        elif status == "needs_tags":
            engine.assign_tags(word, _ask_categories(word, list(CATEGORIES)))

    print(f"\n  {cobalt('decoded')}    [ {rand_str} ]")
    print(dim(f"  parsed: {', '.join(found)}"))


def _add_step(engine: MegaScanningEngine) -> None:
    word = input(f"  {cobalt('word')} {dim('to add to the scan pool: ')}")
    if not engine.add_custom_word(word):
        print("  " + warn("invalid input: use 2-20 alphabetic characters."))
        return
    clean = word.strip().lower()
    print(f"  {cobalt('->')} '{gold(clean)}' added.")
    if clean in engine.vocabulary:
        print(dim("    already known - tags unchanged."))
    else:
        engine.assign_tags(clean, _ask_categories(clean, list(CATEGORIES)))


def _remove_step(engine: MegaScanningEngine) -> None:
    word = input(f"  {cobalt('remove')} {dim('from the brain map: ')}").strip().lower()
    if word not in engine.vocabulary:
        print(dim(f"  '{word}' is not in the brain map."))
        return
    del engine.vocabulary[word]
    print(f"  {cobalt('->')} '{gold(word)}' removed from vocabulary.")
    if input(dim("    also remove from scan pool? (y/n): ")).strip().lower() in ("y", "yes"):
        engine.search_library.discard(word)
        print(dim(f"    '{word}' removed from scan pool."))


def _retag_step(engine: MegaScanningEngine) -> None:
    word = input(f"  {cobalt('re-tag')} {dim('which word: ')}").strip().lower()
    if word not in engine.vocabulary:
        print(dim(f"  '{word}' is not in the brain map yet - scan it first."))
        return
    current = engine.vocabulary[word].categories
    print(f"    current tags: [{dim(', '.join(current))}]")
    engine.assign_tags(word, _ask_categories(word, list(CATEGORIES), default=current))


def _undo_step(engine: MegaScanningEngine) -> None:
    result = engine.undo_last_feedback()
    if result is None:
        print(dim("  nothing to undo."))
        return
    structure, verdict = result
    label = VERDICT_LABELS.get(verdict, str(verdict))
    print(f"  {cobalt('->')} reverted vote ({verdict_text(label)}) on "
          f"{cobalt(' + '.join(structure))} - wiring rolled back too.")


def _automate_step(engine: MegaScanningEngine) -> None:
    """Toggle the trust ladder: advisory <-> auto (phase 6)."""
    if engine.judge_mode == "auto":
        engine.judge_mode = "advisory"
        print(f"  {cobalt('->')} [O]utomate OFF - back to advisory. You key every verdict.")
        return
    trust = engine.trust_score()
    votes = len(engine.judge_agreement[-AUTOMATE_MIN_VOTES_WINDOW:])
    if engine.automation_ready():
        engine.judge_mode = "auto"
        engine.auto_runs = 0
        print(f"  {green('✓')} [O]utomate ON - {trust_bar(trust)} over {votes} joint votes.")
        print(dim(f"    Ollama judges at eta x trust; every {engine.quiz_interval()}th "
                  "sentence is a pop quiz for you."))
        print(dim("    Every auto-verdict is tagged in memory - [U]ndo or [Z] to review."))
    else:
        print(f"  {cobalt('locked')} {trust_bar(trust)} over {votes} joint votes")
        print(dim(f"    needs trust >= {AUTOMATE_TRUST:.2f} over >= "
                  f"{AUTOMATE_MIN_VOTES} joint votes."))
        print(dim("    Judge side-by-side for a while - Enter accepts Ollama's call."))


def _export_step(engine: MegaScanningEngine) -> None:
    json_path = SAVE_FILE.with_name("lemmy_graph.json")
    dot_path = SAVE_FILE.with_name("lemmy_graph.dot")
    nodes, edges = engine.export_graph(json_path, dot_path)
    print(f"  {cobalt('->')} exported {nodes} nodes, {edges} edges.")
    print(dim(f"    {json_path.name} (raw data) | {dot_path.name} (Graphviz: "
              "dot -Tpng lemmy_graph.dot -o brain.png)"))


def _consolidate_step(engine: MegaScanningEngine) -> None:
    """Replay episodic memory through the wiring rule - 'sleep' (phase 4)."""
    if not engine.episodes:
        print(dim("  no episodes yet - judge some sentences first."))
        return
    total, good, bad = engine.consolidate()
    print(f"  {cobalt('->')} consolidated {total} episodes "
          f"({green(str(good))} good, {red(str(bad))} bad) - synapses re-strengthened.")


def _neighbors_step(engine: MegaScanningEngine) -> None:
    word = input(f"  {cobalt('whose bonds?')} ").strip().lower()
    bonds = engine.neighbors(word)
    if not bonds:
        print(dim(f"  '{word}' has no synapses yet (or no vocabulary entry). "
                  "Judge some sentences involving it first."))
        return
    status = "known" if word in engine.vocabulary else "not in vocabulary"
    print(f"\n  {cobalt('synapses')} {gold(word)} {dim(f'({status}, {len(bonds)} shown)')}")
    for other, weight in bonds:
        bar = "█" * max(1, int(abs(weight) * 10))
        colored_bar = cobalt(bar) if weight > 0 else red(bar)
        icon = green("●") if weight > 0 else red("●")
        print(f"    {icon} {white(other.ljust(16))} {weight:+.3f} {colored_bar}")
    print(dim("  positive = wired by 'makes sense', negative = pushed apart"))


def _print_banner(engine: MegaScanningEngine, online: bool) -> None:
    """Cobalt box: wordmark row + live brain stats row (phase 7 styling)."""
    width = 60

    def row(inner: str, visible: int) -> None:
        pad = max(1, width - visible - 2)
        print(cobalt("│") + inner + " " * pad + cobalt("│"))

    row1 = (f" {gold('LEMMY', bold=True)} {dim('· LANGUAGE EVOLUTION ENGINE')} "
            f"{dim('v6.0')}")
    visible1 = len(" LEMMY · LANGUAGE EVOLUTION ENGINE v6.0")
    if online:
        status = f"{green('●')} {white('judge on')}"
        status_len = len("● judge on")
    else:
        status = f"{dim('○')} {dim('judge off')}"
        status_len = len("○ judge off")
    body2 = (f"{len(engine.vocabulary)} concepts · {len(engine.synapses)} synapses · "
             f"{OLLAMA_MODEL} · ")
    row2 = (f" {white(str(len(engine.vocabulary)))} concepts {dim('·')} "
            f"{white(str(len(engine.synapses)))} synapses {dim('·')} "
            f"{dim(OLLAMA_MODEL)} {dim('·')} {status}")
    visible2 = 1 + len(body2) + status_len

    print(cobalt("╭" + "─" * (width - 2) + "╮"))
    row(row1, visible1)
    row(row2, visible2)
    print(cobalt("╰" + "─" * (width - 2) + "╯"))


def _print_menu() -> None:
    print()
    rows = (
        ("S", "can", "L", "ogic", "A", "dd word", "V", "iew", "R", "emove"),
        ("T", "ag", "U", "ndo", "N", "eighbors", "Z", "consolidate", "E", "xport"),
        ("O", "automate", "C", "onverse", "Q", "uit"),
    )
    for row in rows:
        items = [menu_item(row[i], row[i + 1]) for i in range(0, len(row), 2)]
        print("  " + "   ".join(items))


def main() -> None:
    engine = MegaScanningEngine.load()
    online = ollama_online()
    _print_banner(engine, online)
    if engine.vocabulary:
        print(dim(f"   resumed: {len(engine.vocabulary)} concepts, "
                  f"{len(engine.synapses)} synapses loaded."))

    try:
        while True:
            _print_menu()
            choice = input(f"  {gold('❯')} ").strip().lower()

            if choice == "s":
                _scan_step(engine)
            elif choice == "l":
                _logic_step(engine)
            elif choice == "a":
                _add_step(engine)
            elif choice == "v":
                _view_libraries(engine)
            elif choice == "r":
                _remove_step(engine)
            elif choice == "t":
                _retag_step(engine)
            elif choice == "u":
                _undo_step(engine)
            elif choice == "n":
                _neighbors_step(engine)
            elif choice == "z":
                _consolidate_step(engine)
            elif choice == "e":
                _export_step(engine)
            elif choice == "o":
                _automate_step(engine)
            elif choice == "c":
                _chat_step(engine)
            elif choice == "q":
                break
            else:
                print("  " + warn(f"unrecognized toggle: '{choice}'"))

    except (KeyboardInterrupt, EOFError):
        print(dim("\n[!] system halted."))

    finally:
        engine.save()
        print(dim("progress saved. goodbye."))


if __name__ == "__main__":
    main()
