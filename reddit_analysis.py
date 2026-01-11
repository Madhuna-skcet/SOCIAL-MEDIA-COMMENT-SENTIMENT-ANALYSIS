import pandas as pd
import matplotlib.pyplot as plt
from transformers import pipeline
import praw

# Step 3.1: Initialize Reddit API with PRAW
reddit = praw.Reddit(
    client_id='c0-SQVGc-2tI4E5SyjNIZg',
    client_secret='PmyCSNgLgsnsh17cp0SWpUs5qORyYg',
    user_agent='my_agent'
)

# Step 3.2: Initialize sentiment and emotion models from transformers
sentiment_model = pipeline("sentiment-analysis",model="distilbert-base-uncased-finetuned-sst-2-english")
emotion_model = pipeline("text-classification", model="SamLowe/roberta-base-go_emotions")

# Step 3.3: Helper function for sentiment analysis using BERT
def get_sentiment_transformer(text):
    sentiment = sentiment_model(text)[0]
    return sentiment['label'].lower()

# Step 3.4: Helper function for emotion analysis using fine-tuned emotion model
def get_emotions_transformer(text):
    emotions = emotion_model(text)
    emotion_dict = {emo['label']: emo['score'] for emo in emotions}
    return emotion_dict

# Step 3.5: Optimized Reddit comment collection and analysis
def analyze_reddit_comments(subreddit_name, limit=10):
    comments_data = []
    subreddit = reddit.subreddit(subreddit_name)

    print(f"Collecting data from r/{subreddit_name}...\n")
    
    for comment in subreddit.comments(limit=limit):
        try:
            text = comment.body
            sentiment = get_sentiment_transformer(text)
            emotions = get_emotions_transformer(text)

            # Store each comment's analysis
            comments_data.append({
                "Comment": text,
                "Sentiment": sentiment,
                "Emotions": emotions
            })

        except Exception as e:
            print(f"Error processing comment: {e}")

    # Convert to DataFrame for further analysis
    return pd.DataFrame(comments_data)

# Step 4: Run the analysis and visualize
subreddit_name = "apple"  # Change this to any subreddit you want to analyze
df = analyze_reddit_comments(subreddit_name)

if not df.empty:
    print("\nFinal Analysis:")
    print(df)

    # Step 4.1: Plot sentiment distribution
    plt.figure(figsize=(10, 5))
    df['Sentiment'].value_counts().plot(kind='bar', color=['green', 'blue', 'red'], title='Sentiment Distribution')
    plt.xlabel('Sentiment')
    plt.ylabel('Count')
    plt.show()

    # Step 4.2: Plot emotion distribution
    emotion_df = pd.DataFrame(df['Emotions'].tolist()).sum()
    emotion_df.plot(kind='bar', title='Emotion Distribution', color='purple')
    plt.xlabel('Emotion')
    plt.ylabel('Frequency')
    plt.show()
else:
    print("No comments were processed or comments data is empty. Please check if the subreddit has active comments.")