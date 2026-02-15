"""
Social Media Analytics - ETL Pipeline
Author: Cyril Anand
Description: Main ETL pipeline for processing social media data with data cleansing,
             transformation, and sentiment analysis
"""

import pandas as pd
import numpy as np
from datetime import datetime
import logging
from typing import Dict, List, Tuple
import re
from pathlib import Path

# NLP Libraries
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from textblob import TextBlob
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Download required NLTK data
nltk.download('punkt', quiet=True)
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class SocialMediaETL:
    """
    ETL Pipeline for Social Media Data Processing
    
    Features:
    - Data extraction from multiple sources
    - Advanced data cleansing and validation
    - Text preprocessing and normalization
    - Sentiment analysis using VADER and TextBlob
    - Feature engineering for analytics
    """
    
    def __init__(self, config: Dict = None):
        """Initialize ETL pipeline with configuration"""
        self.config = config or {}
        self.vader_analyzer = SentimentIntensityAnalyzer()
        self.lemmatizer = WordNetLemmatizer()
        self.stop_words = set(stopwords.words('english'))
        
        # Performance metrics
        self.records_processed = 0
        self.records_failed = 0
        self.data_quality_score = 0.0
        
        logger.info("ETL Pipeline initialized successfully")
    
    def extract_data(self, file_path: str) -> pd.DataFrame:
        """
        Extract data from CSV file
        
        Args:
            file_path: Path to source data file
            
        Returns:
            DataFrame with raw social media data
        """
        logger.info(f"Extracting data from {file_path}")
        
        try:
            df = pd.read_csv(file_path, encoding='utf-8')
            logger.info(f"Successfully extracted {len(df)} records")
            return df
        except Exception as e:
            logger.error(f"Data extraction failed: {str(e)}")
            raise
    
    def clean_text(self, text: str) -> str:
        """
        Clean and normalize text data
        
        Args:
            text: Raw text string
            
        Returns:
            Cleaned text string
        """
        if pd.isna(text):
            return ""
        
        # Convert to lowercase
        text = str(text).lower()
        
        # Remove URLs
        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
        
        # Remove mentions and hashtags (keep text)
        text = re.sub(r'@\w+', '', text)
        text = re.sub(r'#(\w+)', r'\1', text)
        
        # Remove special characters and numbers
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        
        return text
    
    def tokenize_and_lemmatize(self, text: str) -> List[str]:
        """
        Tokenize and lemmatize text
        
        Args:
            text: Cleaned text string
            
        Returns:
            List of lemmatized tokens
        """
        tokens = word_tokenize(text)
        
        # Remove stopwords and lemmatize
        lemmatized = [
            self.lemmatizer.lemmatize(token)
            for token in tokens
            if token not in self.stop_words and len(token) > 2
        ]
        
        return lemmatized
    
    def analyze_sentiment_vader(self, text: str) -> Dict[str, float]:
        """
        Analyze sentiment using VADER
        
        Args:
            text: Text to analyze
            
        Returns:
            Dictionary with sentiment scores
        """
        scores = self.vader_analyzer.polarity_scores(text)
        
        # Classify sentiment
        if scores['compound'] >= 0.05:
            sentiment = 'positive'
        elif scores['compound'] <= -0.05:
            sentiment = 'negative'
        else:
            sentiment = 'neutral'
        
        return {
            'vader_positive': scores['pos'],
            'vader_negative': scores['neg'],
            'vader_neutral': scores['neu'],
            'vader_compound': scores['compound'],
            'vader_sentiment': sentiment
        }
    
    def analyze_sentiment_textblob(self, text: str) -> Dict[str, float]:
        """
        Analyze sentiment using TextBlob
        
        Args:
            text: Text to analyze
            
        Returns:
            Dictionary with polarity and subjectivity
        """
        blob = TextBlob(text)
        
        # Classify sentiment based on polarity
        if blob.sentiment.polarity > 0.1:
            sentiment = 'positive'
        elif blob.sentiment.polarity < -0.1:
            sentiment = 'negative'
        else:
            sentiment = 'neutral'
        
        return {
            'textblob_polarity': blob.sentiment.polarity,
            'textblob_subjectivity': blob.sentiment.subjectivity,
            'textblob_sentiment': sentiment
        }
    
    def engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Engineer additional features for analytics
        
        Args:
            df: DataFrame with basic features
            
        Returns:
            DataFrame with engineered features
        """
        logger.info("Engineering features...")
        
        # Text-based features
        df['text_length'] = df['clean_text'].str.len()
        df['word_count'] = df['clean_text'].str.split().str.len()
        df['avg_word_length'] = df['text_length'] / (df['word_count'] + 1)
        
        # Engagement features
        if 'likes' in df.columns and 'comments' in df.columns and 'shares' in df.columns:
            df['total_engagement'] = df['likes'] + df['comments'] + df['shares']
            df['engagement_rate'] = df['total_engagement'] / (df['followers'] + 1)
        
        # Time-based features
        if 'timestamp' in df.columns:
            df['timestamp'] = pd.to_datetime(df['timestamp'])
            df['hour'] = df['timestamp'].dt.hour
            df['day_of_week'] = df['timestamp'].dt.dayofweek
            df['is_weekend'] = df['day_of_week'].isin([5, 6]).astype(int)
        
        # Ensemble sentiment (combining VADER and TextBlob)
        df['sentiment_score'] = (df['vader_compound'] + df['textblob_polarity']) / 2
        
        # Final sentiment classification
        conditions = [
            df['sentiment_score'] > 0.1,
            df['sentiment_score'] < -0.1
        ]
        choices = ['positive', 'negative']
        df['final_sentiment'] = np.select(conditions, choices, default='neutral')
        
        logger.info("Feature engineering completed")
        return df
    
    def validate_data_quality(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, float]:
        """
        Validate data quality and calculate quality score
        
        Args:
            df: DataFrame to validate
            
        Returns:
            Tuple of (cleaned DataFrame, quality score)
        """
        logger.info("Validating data quality...")
        
        initial_count = len(df)
        
        # Remove duplicates
        df = df.drop_duplicates(subset=['text'], keep='first')
        
        # Remove records with missing critical fields
        critical_fields = ['text', 'clean_text']
        df = df.dropna(subset=critical_fields)
        
        # Remove records with very short text
        df = df[df['word_count'] >= 3]
        
        # Calculate quality metrics
        final_count = len(df)
        quality_score = (final_count / initial_count) * 100 if initial_count > 0 else 0
        
        logger.info(f"Data quality score: {quality_score:.2f}%")
        logger.info(f"Records retained: {final_count}/{initial_count}")
        
        return df, quality_score
    
    def transform_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Main transformation pipeline
        
        Args:
            df: Raw DataFrame
            
        Returns:
            Transformed DataFrame ready for analysis
        """
        logger.info("Starting data transformation...")
        
        # Data cleansing
        logger.info("Cleaning text data...")
        df['clean_text'] = df['text'].apply(self.clean_text)
        
        # Tokenization
        logger.info("Tokenizing text...")
        df['tokens'] = df['clean_text'].apply(self.tokenize_and_lemmatize)
        
        # Sentiment analysis
        logger.info("Performing sentiment analysis...")
        
        # VADER sentiment
        vader_results = df['clean_text'].apply(self.analyze_sentiment_vader)
        vader_df = pd.DataFrame(vader_results.tolist())
        
        # TextBlob sentiment
        textblob_results = df['clean_text'].apply(self.analyze_sentiment_textblob)
        textblob_df = pd.DataFrame(textblob_results.tolist())
        
        # Combine results
        df = pd.concat([df, vader_df, textblob_df], axis=1)
        
        # Feature engineering
        df = self.engineer_features(df)
        
        # Data quality validation
        df, quality_score = self.validate_data_quality(df)
        self.data_quality_score = quality_score
        
        logger.info("Data transformation completed successfully")
        return df
    
    def load_data(self, df: pd.DataFrame, output_path: str):
        """
        Load transformed data to output file
        
        Args:
            df: Transformed DataFrame
            output_path: Path to save processed data
        """
        logger.info(f"Loading data to {output_path}")
        
        try:
            # Ensure output directory exists
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            
            # Save to CSV
            df.to_csv(output_path, index=False, encoding='utf-8')
            
            # Also save a summary
            summary_path = output_path.replace('.csv', '_summary.txt')
            with open(summary_path, 'w') as f:
                f.write(f"ETL Pipeline Summary\n")
                f.write(f"=" * 50 + "\n")
                f.write(f"Execution Time: {datetime.now()}\n")
                f.write(f"Records Processed: {len(df)}\n")
                f.write(f"Data Quality Score: {self.data_quality_score:.2f}%\n")
                f.write(f"\nSentiment Distribution:\n")
                f.write(df['final_sentiment'].value_counts().to_string())
            
            logger.info(f"Data loaded successfully: {len(df)} records")
            
        except Exception as e:
            logger.error(f"Data loading failed: {str(e)}")
            raise
    
    def run_pipeline(self, input_path: str, output_path: str):
        """
        Execute complete ETL pipeline
        
        Args:
            input_path: Path to source data
            output_path: Path to save processed data
        """
        logger.info("=" * 60)
        logger.info("STARTING ETL PIPELINE EXECUTION")
        logger.info("=" * 60)
        
        start_time = datetime.now()
        
        try:
            # Extract
            df = self.extract_data(input_path)
            
            # Transform
            df = self.transform_data(df)
            
            # Load
            self.load_data(df, output_path)
            
            # Calculate execution time
            execution_time = (datetime.now() - start_time).total_seconds()
            
            logger.info("=" * 60)
            logger.info("ETL PIPELINE COMPLETED SUCCESSFULLY")
            logger.info(f"Execution Time: {execution_time:.2f} seconds")
            logger.info(f"Records Processed: {len(df)}")
            logger.info(f"Data Quality Score: {self.data_quality_score:.2f}%")
            logger.info("=" * 60)
            
        except Exception as e:
            logger.error(f"ETL Pipeline failed: {str(e)}")
            raise


def main():
    """Main execution function"""
    
    # Configuration
    config = {
        'input_file': 'data/raw/social_media_data.csv',
        'output_file': 'data/processed/social_media_processed.csv'
    }
    
    # Initialize and run pipeline
    etl = SocialMediaETL(config)
    etl.run_pipeline(
        input_path=config['input_file'],
        output_path=config['output_file']
    )


if __name__ == "__main__":
    main()
