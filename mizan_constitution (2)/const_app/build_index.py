"""Step 'training': builds the search index from data/constitution.json (about 10 seconds)."""
import time
from local_engine import KnowledgeBase
t = time.time()
kb = KnowledgeBase(rebuild=True)
s = kb.stats()
print("Index built and saved to data/index.pkl")
print(f"  Articles: {s['articles']} | Search chunks: {s['chunks']} | Schedules/Annex: {s['schedules']} | Vocabulary: {s['vocabulary']} terms")
print(f"  Time: {time.time() - t:.1f} s")
