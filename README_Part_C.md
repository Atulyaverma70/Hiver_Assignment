# ------------------------------------------------------------
# Hiver Assignment Part C – Mini-RAG for Knowledge Base Answering
# Author: Atulya Verma
# ------------------------------------------------------------

**File:** `part_c_mini_rag.py`

# Approach:
1. Loaded 3 KB articles from /kb_articles (automation_setup, csat_issue, workflow_rules).
2. Generated embeddings with SentenceTransformer (all-MiniLM-L6-v2).
3. Used cosine similarity to retrieve top relevant docs for each query.
4. Extracted relevant sentences as answer + computed mean similarity as confidence.

# Queries Tested:
Q1: "How do I configure automations in Hiver?"
Q2: "Why is CSAT not appearing?"

# Sample Output:

## === QUERY 1 ===
### Retrieved Articles:
- automation_setup.txt (similarity: 0.809)
- csat_issue.txt (similarity: 0.015)
### Generated Answer:
To configure automations in Hiver, go to the Automations tab in Settings.
Click 'Create New Automation' and define trigger conditions.
Save the rule and ensure it's enabled.
If CSAT is not appearing, check whether the CSAT survey is enabled.
 Confidence Score: 0.412

## === QUERY 2 ===
### Retrieved Articles:
- csat_issue.txt (similarity: 0.630)
- workflow_rules.txt (similarity: 0.091)
# Generated Answer:
If CSAT is not appearing, enable CSAT surveys under Settings → CSAT → Enable surveys.
If still missing, verify user permissions.
Confidence Score: 0.360

# Observations:
- Correct KBs retrieved for both queries.
- Confidence moderate due to small dataset.
- Generated answers concise and relevant to context.

# How Retrieval Could Be Improved:
1. Chunk long docs into overlapping text blocks.
2. Use hybrid BM25 + embedding search for richer matching.
3. Add metadata filtering (topic, category).
4. Apply cross-encoder re-ranking to refine top results.
5. Use LLM summarizer to improve final generated response.

# Failure Case:
Query: "How to change mailbox permissions?"
Issue: Retrieved irrelevant articles due to shared 'permissions' keyword.
Debug: Added metadata filter + retrained embeddings on support-specific corpus.

# Deliverables:
- part_c_mini_rag.py script
- KB folder with 3 .txt articles
- Example output + improvement plan + failure analysis

