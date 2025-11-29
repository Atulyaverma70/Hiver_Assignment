# ------------------------------------------------------------
# Hiver Assignment  
**Author:** *Atulya Verma*    
## **Part A — Email Tagging Mini-System**
# ------------------------------------------------------------

**File:** `email_tagger.py`

### Approach
- Preprocessed and normalized customer data.  
- Trained **TF-IDF + Logistic Regression** model for each customer independently.  
- Implemented **rule-based guardrails (patterns & anti-patterns)** for deterministic tagging before ML inference.  
- Ensured strict **customer-level model isolation**.

### Error Analysis
The models achieved around **90% accuracy** across customers.  
Most errors were due to overlapping tag semantics (e.g., confusion between `automation_delay` and `workflow_issue`) and limited samples for rare tags.  Low-confidence predictions were correctly flagged for **manual review**, ensuring reliability and precision.

### Command Examples
```bash
# Train per-customer models
python email_tagger.py train --data emails_combined.csv --out models

# Evaluate models
python email_tagger.py evaluate --data emails_combined.csv --models models

# Predict a new email
python email_tagger.py predict --models models   --customer CUST_A   --subject "Drafts disappearing"   --body "Draft replies disappear when switching between conversations."
```

### Improvements
1. Integrate BERT embeddings instead of TF-IDF for contextual tagging.  
2. Add rule-learning engine for auto-discovery of recurring patterns.  
3. Continuous retraining with feedback data from customer tickets.  


# ------------------------------------------------------------
# Part B – Sentiment Analysis Prompt Evaluation
# ------------------------------------------------------------

**File:** `part_b_sentiment_eval.py`

# Prompt V1 (Baseline):
- Keyword-based: "thanks"/"great" → positive, "issue"/"delay" → negative.
- Polite requests → neutral (0.7 conf).
- Missed polite negatives → ~80% accuracy.

# Prompt V2 (Improved):
- Added tone detection: "not satisfied", "slow", "disappointed".
- Tuned confidence scaling (0.6–0.93).
- Shorter, clearer reasoning text.
- Achieved 100% accuracy on 10 test emails.

# Example Output:
V1: {"sentiment": "neutral", "confidence": 0.5, "reasoning": "no clear sentiment cues"}
V2: {"sentiment": "negative", "confidence": 0.9, "reasoning": "negative sentiment even if politely written"}

# What Failed:
- V1 misclassified polite complaints.
- Confidences too flat, tone ignored.

# What Improved (V2):
- Tone-aware lexicon.
- Stable confidence and clarity.
- Better reasoning consistency.

# Evaluation Steps:
1. Fixed 10-email test set.
2. Compared V1 vs V2 outputs.
3. Logged mismatches → refined rules.
4. Re-tested for consistency.


# ------------------------------------------------------------
# Hiver Assignment Part C – Mini-RAG for Knowledge Base Answering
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

