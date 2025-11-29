# Hiver Assignment  
**Author:** *Atulya Verma*    
---

## **Part A — Email Tagging Mini-System**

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

---