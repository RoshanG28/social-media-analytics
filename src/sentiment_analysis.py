"""
Sentiment Analysis Module
Author: Cyril Anand
Description: Advanced sentiment analysis with multiple approaches
"""

import pandas as pd
import numpy as np
from typing import Dict, List
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import LatentDirichletAllocation
from collections import Counter
import warnings
warnings.filterwarnings('ignore')


class SentimentAnalyzer:
    """
    Advanced sentiment analysis with visualization and topic modeling
    """
    
    def __init__(self, data: pd.DataFrame):
        """Initialize analyzer with processed data"""
        self.data = data
        self.sentiment_metrics = {}
    
    def calculate_sentiment_metrics(self) -> Dict:
        """Calculate comprehensive sentiment metrics"""
        
        metrics = {
            'total_posts': len(self.data),
            'sentiment_distribution': self.data['final_sentiment'].value_counts().to_dict(),
            'avg_sentiment_score': self.data['sentiment_score'].mean(),
            'sentiment_volatility': self.data['sentiment_score'].std(),
        }
        
        # Calculate percentage distribution
        total = metrics['total_posts']
        metrics['sentiment_percentages'] = {
            k: (v/total)*100 for k, v in metrics['sentiment_distribution'].items()
        }
        
        # Engagement by sentiment
        if 'total_engagement' in self.data.columns:
            metrics['avg_engagement_by_sentiment'] = (
                self.data.groupby('final_sentiment')['total_engagement'].mean().to_dict()
            )
        
        self.sentiment_metrics = metrics
        return metrics
    
    def perform_topic_modeling(self, n_topics: int = 5) -> Dict:
        """
        Perform topic modeling using LDA
        
        Args:
            n_topics: Number of topics to extract
            
        Returns:
            Dictionary with topics and keywords
        """
        # Prepare text data
        texts = self.data['clean_text'].values
        
        # Create TF-IDF matrix
        vectorizer = TfidfVectorizer(
            max_features=1000,
            min_df=5,
            max_df=0.8,
            ngram_range=(1, 2)
        )
        
        tfidf_matrix = vectorizer.fit_transform(texts)
        feature_names = vectorizer.get_feature_names_out()
        
        # Apply LDA
        lda = LatentDirichletAllocation(
            n_components=n_topics,
            random_state=42,
            max_iter=20
        )
        
        lda.fit(tfidf_matrix)
        
        # Extract topics
        topics = {}
        for idx, topic in enumerate(lda.components_):
            top_indices = topic.argsort()[-10:][::-1]
            top_words = [feature_names[i] for i in top_indices]
            topics[f'Topic_{idx+1}'] = top_words
        
        return topics
    
    def extract_keywords(self, top_n: int = 20) -> Dict[str, List[str]]:
        """
        Extract top keywords by sentiment
        
        Args:
            top_n: Number of top keywords to extract
            
        Returns:
            Dictionary of keywords by sentiment
        """
        keywords_by_sentiment = {}
        
        for sentiment in ['positive', 'negative', 'neutral']:
            # Filter data by sentiment
            sentiment_data = self.data[
                self.data['final_sentiment'] == sentiment
            ]
            
            # Combine all tokens
            all_tokens = []
            for tokens in sentiment_data['tokens']:
                all_tokens.extend(tokens)
            
            # Count and get top keywords
            word_freq = Counter(all_tokens)
            top_keywords = [word for word, _ in word_freq.most_common(top_n)]
            
            keywords_by_sentiment[sentiment] = top_keywords
        
        return keywords_by_sentiment
    
    def analyze_temporal_trends(self) -> pd.DataFrame:
        """
        Analyze sentiment trends over time
        
        Returns:
            DataFrame with temporal sentiment metrics
        """
        if 'timestamp' not in self.data.columns:
            return pd.DataFrame()
        
        # Group by date
        self.data['date'] = pd.to_datetime(self.data['timestamp']).dt.date
        
        temporal_analysis = self.data.groupby('date').agg({
            'sentiment_score': ['mean', 'std', 'count'],
            'vader_compound': 'mean',
            'textblob_polarity': 'mean'
        }).reset_index()
        
        return temporal_analysis
    
    def generate_visualizations(self, output_dir: str = 'visualizations'):
        """
        Generate comprehensive visualizations
        
        Args:
            output_dir: Directory to save visualizations
        """
        import os
        os.makedirs(output_dir, exist_ok=True)
        
        # Set style
        sns.set_style('whitegrid')
        plt.rcParams['figure.figsize'] = (12, 6)
        
        # 1. Sentiment Distribution
        plt.figure(figsize=(10, 6))
        sentiment_counts = self.data['final_sentiment'].value_counts()
        colors = ['#2ecc71', '#e74c3c', '#95a5a6']
        plt.pie(sentiment_counts.values, labels=sentiment_counts.index,
                autopct='%1.1f%%', colors=colors, startangle=90)
        plt.title('Sentiment Distribution', fontsize=16, fontweight='bold')
        plt.savefig(f'{output_dir}/sentiment_distribution.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # 2. Sentiment Score Distribution
        plt.figure(figsize=(12, 6))
        plt.hist(self.data['sentiment_score'], bins=50, color='#3498db', alpha=0.7, edgecolor='black')
        plt.xlabel('Sentiment Score', fontsize=12)
        plt.ylabel('Frequency', fontsize=12)
        plt.title('Sentiment Score Distribution', fontsize=16, fontweight='bold')
        plt.axvline(x=0, color='red', linestyle='--', label='Neutral')
        plt.legend()
        plt.savefig(f'{output_dir}/sentiment_score_distribution.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # 3. VADER vs TextBlob Comparison
        plt.figure(figsize=(10, 6))
        plt.scatter(self.data['vader_compound'], self.data['textblob_polarity'],
                   alpha=0.5, c=self.data['sentiment_score'], cmap='RdYlGn')
        plt.xlabel('VADER Compound Score', fontsize=12)
        plt.ylabel('TextBlob Polarity', fontsize=12)
        plt.title('VADER vs TextBlob Sentiment Analysis', fontsize=16, fontweight='bold')
        plt.colorbar(label='Combined Sentiment Score')
        plt.savefig(f'{output_dir}/vader_vs_textblob.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # 4. Engagement by Sentiment
        if 'total_engagement' in self.data.columns:
            plt.figure(figsize=(10, 6))
            engagement_by_sentiment = self.data.groupby('final_sentiment')['total_engagement'].mean()
            colors_map = {'positive': '#2ecc71', 'negative': '#e74c3c', 'neutral': '#95a5a6'}
            bars = plt.bar(engagement_by_sentiment.index, engagement_by_sentiment.values,
                          color=[colors_map[x] for x in engagement_by_sentiment.index])
            plt.xlabel('Sentiment', fontsize=12)
            plt.ylabel('Average Engagement', fontsize=12)
            plt.title('Average Engagement by Sentiment', fontsize=16, fontweight='bold')
            
            # Add value labels
            for bar in bars:
                height = bar.get_height()
                plt.text(bar.get_x() + bar.get_width()/2., height,
                        f'{height:.0f}',
                        ha='center', va='bottom', fontsize=10)
            
            plt.savefig(f'{output_dir}/engagement_by_sentiment.png', dpi=300, bbox_inches='tight')
            plt.close()
        
        print(f"Visualizations saved to {output_dir}/")
    
    def generate_report(self, output_file: str = 'sentiment_analysis_report.txt'):
        """
        Generate comprehensive analysis report
        
        Args:
            output_file: Path to save report
        """
        metrics = self.calculate_sentiment_metrics()
        keywords = self.extract_keywords(top_n=15)
        topics = self.perform_topic_modeling(n_topics=5)
        
        with open(output_file, 'w') as f:
            f.write("=" * 70 + "\n")
            f.write("SENTIMENT ANALYSIS REPORT\n")
            f.write("=" * 70 + "\n\n")
            
            # Overall Metrics
            f.write("OVERALL METRICS\n")
            f.write("-" * 70 + "\n")
            f.write(f"Total Posts Analyzed: {metrics['total_posts']:,}\n")
            f.write(f"Average Sentiment Score: {metrics['avg_sentiment_score']:.3f}\n")
            f.write(f"Sentiment Volatility (Std Dev): {metrics['sentiment_volatility']:.3f}\n\n")
            
            # Sentiment Distribution
            f.write("SENTIMENT DISTRIBUTION\n")
            f.write("-" * 70 + "\n")
            for sentiment, percentage in metrics['sentiment_percentages'].items():
                count = metrics['sentiment_distribution'][sentiment]
                f.write(f"{sentiment.capitalize()}: {count:,} posts ({percentage:.2f}%)\n")
            f.write("\n")
            
            # Top Keywords
            f.write("TOP KEYWORDS BY SENTIMENT\n")
            f.write("-" * 70 + "\n")
            for sentiment, words in keywords.items():
                f.write(f"\n{sentiment.capitalize()}:\n")
                f.write(f"  {', '.join(words[:15])}\n")
            f.write("\n")
            
            # Topics
            f.write("DISCOVERED TOPICS\n")
            f.write("-" * 70 + "\n")
            for topic_name, words in topics.items():
                f.write(f"\n{topic_name}:\n")
                f.write(f"  {', '.join(words)}\n")
            f.write("\n")
            
            # Engagement Analysis
            if 'avg_engagement_by_sentiment' in metrics:
                f.write("ENGAGEMENT ANALYSIS\n")
                f.write("-" * 70 + "\n")
                for sentiment, engagement in metrics['avg_engagement_by_sentiment'].items():
                    f.write(f"{sentiment.capitalize()}: {engagement:.2f} avg engagement\n")
            
            f.write("\n" + "=" * 70 + "\n")
            f.write("END OF REPORT\n")
            f.write("=" * 70 + "\n")
        
        print(f"Report generated: {output_file}")


def main():
    """Main execution"""
    # Load processed data
    data = pd.read_csv('data/processed/social_media_processed.csv')
    
    # Initialize analyzer
    analyzer = SentimentAnalyzer(data)
    
    # Generate analysis
    metrics = analyzer.calculate_sentiment_metrics()
    print("Sentiment Metrics:")
    for key, value in metrics.items():
        print(f"{key}: {value}")
    
    # Generate visualizations
    analyzer.generate_visualizations()
    
    # Generate report
    analyzer.generate_report()


if __name__ == "__main__":
    main()
