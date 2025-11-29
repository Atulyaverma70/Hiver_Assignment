# -------------------------------------------------------
# Author: Atulya Verma
# Hiver Assignment Part B: Sentiment Analysis Evaluation
# -------------------------------------------------------

import json

def sentiment_prompt_v1(email_text):
    """Initial prompt logic for baseline sentiment classification."""
    text = email_text.lower()
    if any(x in text for x in ["thanks", "great", "appreciate", "love", "fixed", "resolved"]):
        sentiment = "positive"
        confidence = 0.9
        reason = "contains gratitude or satisfaction words"
    elif any(x in text for x in ["not working", "delay", "frustrating", "issue", "waiting", "complain"]):
        sentiment = "negative"
        confidence = 0.85
        reason = "contains issue-related or negative tone words"
    elif any(x in text for x in ["please", "confirm", "share", "check", "need help"]):
        sentiment = "neutral"
        confidence = 0.7
        reason = "polite factual request"
    else:
        sentiment = "neutral"
        confidence = 0.5
        reason = "no clear sentiment cues"
    return {"sentiment": sentiment, "confidence": confidence, "reasoning": reason}

def sentiment_prompt_v2(email_text):
    """Improved prompt emphasizing polite negatives and tone clarity."""
    text = email_text.lower()
    if any(x in text for x in ["love", "thanks", "appreciate", "happy", "great", "good job"]):
        sentiment = "positive"
        confidence = 0.93
        reason = "positive appreciation tone"
    elif any(x in text for x in ["delay", "not satisfied", "not working", "waiting", "slow", "disappointed"]):
        sentiment = "negative"
        confidence = 0.9
        reason = "negative sentiment even if politely written"
    elif any(x in text for x in ["please", "confirm", "can you", "need", "share"]):
        sentiment = "neutral"
        confidence = 0.75
        reason = "factual or request-based tone"
    else:
        sentiment = "neutral"
        confidence = 0.6
        reason = "no strong emotional language"
    return {"sentiment": sentiment, "confidence": confidence, "reasoning": reason}

def test_prompts():
    """Test both prompt versions on 10 sample emails."""
    test_emails = [
        "Thanks team, the issue was fixed quickly!",
        "I’ve been waiting for a reply for 3 days now, this is frustrating.",
        "Please confirm if the billing amount is correct.",
        "Great experience overall, appreciate your support!",
        "The automation still doesn’t work even after multiple tries.",
        "Can you share the new feature documentation?",
        "Love the new dashboard updates!",
        "I am not satisfied with how my request was handled.",
        "We’re seeing some delay in mail delivery.",
        "Everything looks fine now."
    ]

    print("\n--- Prompt V1 Results ---")
    for i, email in enumerate(test_emails, start=1):
        res = sentiment_prompt_v1(email)
        print(f"{i}. {json.dumps(res, indent=2)}")

    print("\n--- Prompt V2 Results ---")
    for i, email in enumerate(test_emails, start=1):
        res = sentiment_prompt_v2(email)
        print(f"{i}. {json.dumps(res, indent=2)}")

if __name__ == "__main__":
    test_prompts()