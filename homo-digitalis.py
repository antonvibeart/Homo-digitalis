
from __future__ import annotations
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Optional, Iterable, Tuple
import re, json, time, hmac, hashlib, os, sys
import numpy as np

# Dependencies:
#   pip install openai sentence-transformers numpy nltk
# (install torch for sentence-transformers if needed)

try:
    from openai import OpenAI
    from sentence_transformers import SentenceTransformer
    import nltk
    from nltk.corpus import stopwords
    nltk.download('stopwords', quiet=True)
except ImportError:
    print("Required libraries not found. Install with: 'pip install openai sentence-transformers numpy nltk'.")
    sys.exit(1)

# -----------------------------
# 1) TRACE CAPTURE
# -----------------------------
@dataclass
class Trace:
    """A single observed 'human trace' event."""
    kind: str
    text: str
    meta: Dict[str, str] = field(default_factory=dict)
    ts: float = field(default_factory=lambda: time.time())

@dataclass
class TextTrace(Trace):
    def __init__(self, text: str, **meta):
        super().__init__(kind="text", text=text, meta=meta)

@dataclass
class EventTrace(Trace):
    def __init__(self, text: str, **meta):
        super().__init__(kind="event", text=text, meta=meta)

# -----------------------------
# 2) SEMANTIC DISTILLATION
# -----------------------------
class TransformerEmbedder:
    def __init__(self, model_name: str = "intfloat/multilingual-e5-large"):
        self.model = SentenceTransformer(model_name)
        self.dim = self.model.get_sentence_embedding_dimension()

    @staticmethod
    def _l2(v: np.ndarray) -> np.ndarray:
        """L2-normalize a vector."""
        n = np.linalg.norm(v)
        return v / (n + 1e-9)

    def embed(self, text: str) -> np.ndarray:
        """Create a normalized embedding for a single text."""
        v = self.model.encode(text, convert_to_numpy=True)
        return self._l2(v)

    def embed_many(self, texts: Iterable[str]) -> np.ndarray:
        """Create a normalized averaged embedding for a list of texts."""
        texts = list(texts)
        if not texts:
            return np.zeros(self.dim, dtype=np.float32)
        M = self.model.encode(texts, convert_to_numpy=True)
        mean = np.mean(M, axis=0)
        return self._l2(mean)

@dataclass
class DistilledPersona:
    embedding: np.ndarray
    style_anchors: List[str]
    value_tags: List[str]
    temperament: Dict[str, float]

class Distiller:
    def __init__(self, embedder: TransformerEmbedder, lm: RealLM):
        self.embedder = embedder
        self.lm = lm
        self.stop_words = set(stopwords.words('english'))

    def _top_tokens(self, texts: List[str], k: int = 20) -> List[str]:
        """Extract k most frequent tokens, excluding stop-words."""
        freq: Dict[str, int] = {}
        # Changed regex to handle words without underscores, which is more common
        for t in texts:
            for tok in re.findall(r"\b[a-zA-Z0-9]+\b", t.lower()):
                if tok in self.stop_words:
                    continue
                freq[tok] = freq.get(tok, 0) + 1
        return [w for w, _ in sorted(freq.items(), key=lambda x: x[1], reverse=True)[:k]]

    def distill(self, traces: List[Trace], value_tags: Optional[List[str]] = None) -> DistilledPersona:
        texts = [t.text for t in traces if t.kind in ("text", "event")]
        emb = self.embedder.embed_many(texts)
        anchors = self._top_tokens(texts, k=20)
        temperament = self._infer_temperament_via_llm(texts)
        return DistilledPersona(embedding=emb, style_anchors=anchors, value_tags=value_tags or [], temperament=temperament)

    def _infer_temperament_via_llm(self, texts: List[str]) -> Dict[str, float]:
        """Estimates temperament by using an LLM classifier."""
        txt = " ".join(texts)
        prompt = f"""
        Analyze the following text and rate the personality traits on a scale from 0 to 1.
        
        Text to analyze:
        ---
        {txt}
        ---

        Return the result as a JSON object with the following keys: "direct", "playful", "reflective", "empathic". 
        Do not add any other text or explanation.
        """
        
        try:
            # We use a simple generation here to get the JSON output
            raw_output = self.lm.client.chat.completions.create(
                model=self.lm.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,  # Use 0.0 for consistent classification
                max_tokens=100,
            ).choices[0].message.content.strip()

            # Attempt to parse the JSON output
            temperament = json.loads(raw_output)
            # Ensure the keys are correct and values are floats
            for k in ["direct", "playful", "reflective", "empathic"]:
                temperament[k] = float(temperament.get(k, 0.0))
            return temperament
        
        except (json.JSONDecodeError, KeyError, ValueError) as e:
            # Fallback to a simple heuristic if the LLM fails to return valid JSON
            print(f"LLM temperament analysis failed, falling back to heuristic: {e}")
            return self._infer_temperament_heuristic(texts)

    @staticmethod
    def _infer_temperament_heuristic(texts: List[str]) -> Dict[str, float]:
        """Fallback heuristic temperament estimation."""
        txt = " ".join(texts).lower()
        scores = {
            "direct": float(len(re.findall(r"\b(must|need|should)\b", txt)) > 0),
            "playful": float(len(re.findall(r"[)😂😊😉]+", txt)) > 0),
            "reflective": float(txt.count("?") > 2),
            "empathic": float(len(re.findall(r"\b(love|care|compassion)\w*\b", txt)) > 0),
        }
        return {k: min(1.0, v * 0.7 + 0.3) for k, v in scores.items()}

# -----------------------------
# 3) PERSONA MODEL
# -----------------------------
@dataclass
class MemoryEpisode:
    text: str
    embedding: np.ndarray
    meta: Dict[str, str]
    ts: float

class MemoryStore:
    def __init__(self, dim: int):
        self.dim = dim
        self.episodes: List[MemoryEpisode] = []

    def add(self, text: str, embedding: np.ndarray, meta: Optional[Dict[str, str]] = None):
        self.episodes.append(MemoryEpisode(text=text, embedding=embedding, meta=meta or {}, ts=time.time()))

    def search(self, query_emb: np.ndarray, topk: int = 5) -> List[MemoryEpisode]:
        if not self.episodes:
            return []
        embs = np.stack([e.embedding for e in self.episodes], axis=0)
        sims = embs @ query_emb
        idx = np.argsort(-sims)[:topk]
        return [self.episodes[i] for i in idx]

class RealLM:
    def __init__(self, model_name: str = "gpt-4o-mini", temperature: float = 0.7, max_tokens: int = 256):
        self.client = OpenAI()
        self.model = model_name
        self.temperature = temperature
        self.max_tokens = max_tokens

    def generate(self, prompt: str, anchors: List[str], tone: Dict[str, float]) -> str:
        style_prompt = f"""
        You are a human digital twin. Your task is to answer in a style that reflects the person's identity.
        Use the provided style anchors: {', '.join(anchors[:12])}.
        Tone: {json.dumps(tone, ensure_ascii=False)}. Answer concisely, clearly, and consistently.
        If context is provided, use it to shape the answer.
        """
        try:
            resp = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": style_prompt.strip()},
                    {"role": "user", "content": prompt}
                ],
                temperature=self.temperature,
                max_tokens=self.max_tokens,
            )
            return resp.choices[0].message.content.strip()
        except Exception as e:
            return f"Error when calling OpenAI API: {e}"

@dataclass
class Persona:
    name: str
    distillate: DistilledPersona
    memory: MemoryStore
    embedder: TransformerEmbedder
    lm: RealLM

    def ingest(self, trace: Trace):
        emb = self.embedder.embed(trace.text)
        self.memory.add(trace.text, emb, meta=trace.meta)

    def recall(self, query: str, topk: int = 5) -> List[MemoryEpisode]:
        q = self.embedder.embed(query)
        return self.memory.search(q, topk=topk)

    def respond(self, prompt: str, topk: int = 3, max_chars: int = 600) -> str:
        ctx_eps = self.recall(prompt, topk=topk)
        buff, used = [], 0
        for e in ctx_eps:
            t = e.text.strip().replace("\n", " ")
            if used + len(t) > max_chars:
                break
            buff.append(t)
            used += len(t)
        preface = "\n".join([f"Context: {t}" for t in buff])

        anchors = self.distillate.style_anchors
        tone = self.distillate.temperament
        full_prompt = f"Context for the answer:\n{preface}\n\nQuery: {prompt}" if preface else prompt
        return self.lm.generate(full_prompt, anchors=anchors, tone=tone)
        
    def to_json(self) -> str:
        """Serialize persona state to JSON."""
        return json.dumps({
            "name": self.name,
            "distillate": {
                "embedding": self.distillate.embedding.tolist(),
                "style_anchors": self.distillate.style_anchors,
                "value_tags": self.distillate.value_tags,
                "temperament": self.distillate.temperament,
            },
            "memory": [{
                "text": e.text,
                "embedding": e.embedding.tolist(),
                "meta": e.get("meta", {}),
                "ts": e.get("ts", time.time()),
            } for e in self.memory.episodes],
        }, ensure_ascii=False, indent=2)

    @staticmethod
    def from_json(data: str, embedder: TransformerEmbedder, lm: RealLM) -> Persona:
        """Load persona state from JSON, preserving timestamps and normalizing vectors."""
        d = json.loads(data)

        emb = np.array(d["distillate"]["embedding"], dtype=np.float32)
        n = float(np.linalg.norm(emb))
        emb = emb / (n + 1e-9)

        distillate = DistilledPersona(
            embedding=emb,
            style_anchors=d["distillate"]["style_anchors"],
            value_tags=d["distillate"]["value_tags"],
            temperament=d["distillate"]["temperament"],
        )

        memory = MemoryStore(dim=embedder.dim)
        for e in d["memory"]:
            v = np.array(e["embedding"], dtype=np.float32)
            vn = v / (float(np.linalg.norm(v)) + 1e-9)
            memory.episodes.append(MemoryEpisode(
                text=e["text"],
                embedding=vn,
                meta=e.get("meta", {}),
                ts=e.get("ts", time.time())
            ))

        return Persona(name=d["name"], distillate=distillate, memory=memory, embedder=embedder, lm=lm)

# -----------------------------
# 4) PREFERENCE LOOP
# -----------------------------
class FeedbackEngine:
    def __init__(self, persona: Persona):
        self.p = persona
        self._anchor_strength: Dict[str, float] = {a: 1.0 for a in self.p.distillate.style_anchors}

    def like(self, reason: str = ""):
        for a in self._anchor_strength:
            self._anchor_strength[a] *= 1.05
        self._renormalize()

    def dislike(self, reason: str = ""):
        for a in sorted(self._anchor_strength, key=lambda x: (-len(x), x))[:5]:
            self._anchor_strength[a] *= 0.85
        self._renormalize()

    def _renormalize(self):
        s = sum(self._anchor_strength.values()) + 1e-9
        weights = {k: v / s for k, v in self._anchor_strength.items()}
        self.p.distillate.style_anchors = [k for k, _ in sorted(weights.items(), key=lambda x: -x[1])]

# -----------------------------
# 5) CONTINUITY TESTS
# -----------------------------
def cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(a @ b)

class ContinuitySuite:
    def __init__(self, embedder: TransformerEmbedder):
        self.embedder = embedder

    def loved_ones_test(self, reference_texts: List[str], sample_texts: List[str]) -> float:
        ref = self.embedder.embed_many(reference_texts)
        sam = self.embedder.embed_many(sample_texts)
        return cosine(ref, sam)

    def consistency_test(self, prompts: List[str], persona: Persona) -> Tuple[float, float]:
        embs = []
        for p in prompts:
            out = persona.respond(p)
            embs.append(persona.embedder.embed(out))
        if len(embs) < 2:
            return 0.0, 0.0
        M = np.stack(embs)
        sims = M @ M.T
        iu = np.triu_indices(sims.shape[0], k=1)
        vals = sims[iu]
        
        mean_sim = np.mean(vals)
        std_inv = 1.0 / (np.std(vals) + 1e-6)
        
        return float(mean_sim), float(std_inv)

    def blind_diff_test(self, human_samples: List[str], generic_samples: List[str]) -> float:
        h = self.embedder.embed_many(human_samples)
        g = self.embedder.embed_many(generic_samples)
        return float(max(0.0, (1.0 - cosine(h, g))))

# -----------------------------
# 6) IDENTITY WALLET
# -----------------------------
@dataclass
class IdentityWallet:
    subject: str
    consents: List[str]
    licenses: Dict[str, str]
    personality_will: Dict[str, str]
    allowed_actions: List[str]
    created_at: float = field(default_factory=lambda: time.time())
    signature: Optional[str] = None

    def to_json(self, include_signature: bool = True) -> str:
        d = asdict(self)
        if not include_signature:
            d.pop("signature", None)
        return json.dumps(d, ensure_ascii=False, indent=2)

    def sign(self, secret: str):
        blob = self.to_json(include_signature=False).encode("utf-8")
        self.signature = hmac.new(secret.encode("utf-8"), blob, hashlib.sha256).hexdigest()

    def verify(self, secret: str) -> bool:
        if not self.signature:
            return False
        blob = self.to_json(include_signature=False).encode("utf-8")
        sig = hmac.new(secret.encode("utf-8"), blob, hashlib.sha256).hexdigest()
        return hmac.compare_digest(sig, self.signature)

# -----------------------------
# 7) DEMO / CLI
# -----------------------------
def build_persona(name: str, seed_texts: List[str], traces: List[Trace]) -> Persona:
    # We need to initialize the LM first so we can pass it to the Distiller
    lm = RealLM()
    embedder = TransformerEmbedder()
    distiller = Distiller(embedder, lm)
    seed_traces = [TextTrace(t, source="seed") for t in seed_texts]
    distilled = distiller.distill(seed_traces + traces, value_tags=["curiosity", "responsibility"])
    memory = MemoryStore(dim=embedder.dim)
    p = Persona(name=name, distillate=distilled, memory=memory, embedder=embedder, lm=lm)
    for tr in (seed_traces + traces):
        p.ingest(tr)
    return p

def _demo():
    if not os.getenv("OPENAI_API_KEY"):
        print("ERROR: environment variable OPENAI_API_KEY is not set. Please set it.")
        return

    # 1) Seed data
    seed = [
        "I value clarity, empathy, and strategic thinking. I prefer concise yet deep answers.",
        "My creative voice is thoughtful but practical; I enjoy building reliable systems.",
        "For me, not only the goal matters, but also the path we take to reach it.",
    ]
    traces = [
        TextTrace("Let's record decisions and review assumptions weekly.", tag="work"),
        TextTrace("Beauty emerges when constraints guide inventiveness.", tag="motto"),
        EventTrace("Accepted a meeting with the robotics team on Friday.", tag="calendar"),
    ]
    
    # 2) Build and use persona
    print("Creating the digital persona...")
    persona = build_persona("HomoDigitalis-Av", seed_texts=seed, traces=traces)
    print("Persona created successfully.")

    print("\n--- PERSONA RESPONSE ---")
    response_text = persona.respond("Write a short answer about digital identity and consent.")
    print(response_text)

    # 3) Save & load
    persona_json = persona.to_json()
    print("\n--- SAVE ---")
    print("Persona state saved to JSON.")
    
    print("\n--- LOAD ---")
    # To load the persona, we need to re-initialize the embedder and LLM
    loaded_persona = Persona.from_json(persona_json, persona.embedder, persona.lm)
    print("Persona loaded successfully.")
    print("\n--- RESPONSE FROM LOADED PERSONA ---")
    print(loaded_persona.respond("How did our meeting go?"))

    # 4) Feedback
    print("\n--- FEEDBACK ---")
    fb = FeedbackEngine(loaded_persona)
    fb.like("good tone")
    print(f"New anchors after like: {loaded_persona.distillate.style_anchors[:10]}")

    # 5) Continuity tests
    print("\n--- CONTINUITY TESTS ---")
    suite = ContinuitySuite(loaded_persona.embedder)
    loved = suite.loved_ones_test(seed, [loaded_persona.respond("Describe your values.")])
    print(f"Loved-ones test (similarity to seed): {loved:.3f}")
    
    cons_prompts = ["What is meaning?", "How do we make decisions?", "What do we optimize?", "Describe your task."]
    mean_sim, std_inv = suite.consistency_test(cons_prompts, loaded_persona)
    print("Consistency test:")
    print(f"  - Mean similarity between answers: {mean_sim:.3f}")
    print(f"  - Stability (inverse std): {std_inv:.3f}")

    generic_samples = ["This is a generic answer about life.", "As a language model, I can help with that."]
    diff = suite.blind_diff_test(seed, generic_samples)
    print(f"Uniqueness test (difference from 'generic' answers): {diff:.3f}")

if __name__ == "__main__":
    _demo()
```