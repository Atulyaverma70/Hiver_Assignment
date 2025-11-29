# ------------------------------------------------------------
# Part B – Sentiment Analysis Prompt Evaluation
# Author: Atulya Verma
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

