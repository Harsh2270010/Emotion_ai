"""
Emotion-Aware Multilingual Conversational AI with Code-Switch Support
Focuses on Indian Languages (Hindi, Tamil, Telugu, Kannada, Bengali, etc.)
"""

import os
import csv
import json
from datetime import datetime
from typing import Dict, Tuple, List
import warnings

warnings.filterwarnings('ignore')

# NLP and ML Libraries
try:
    from textblob import TextBlob
except ImportError:
    print("Installing textblob...")
    os.system("pip install textblob --break-system-packages")
    from textblob import TextBlob

try:
    import nltk
    from nltk import download
except ImportError:
    print("Installing nltk...")
    os.system("pip install nltk --break-system-packages")
    import nltk
    from nltk import download

try:
    from transformers import pipeline
    import torch
except ImportError:
    print("Installing transformers and torch...")
    os.system("pip install transformers torch --break-system-packages")
    from transformers import pipeline
    import torch

try:
    from googletrans import Translator
except ImportError:
    print("Installing googletrans-new...")
    os.system("pip install googletrans-new --break-system-packages")
    from googletrans import Translator

try:
    import langdetect
except ImportError:
    print("Installing langdetect...")
    os.system("pip install langdetect --break-system-packages")
    import langdetect

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    download('punkt')
    download('averaged_perceptron_tagger')


class IndianLanguageDetector:
    """Detects Indian languages and code-switching patterns"""
    
    def __init__(self):
        self.translator = Translator()
        self.language_map = {
            'hi': 'Hindi',
            'ta': 'Tamil',
            'te': 'Telugu',
            'kn': 'Kannada',
            'bn': 'Bengali',
            'gu': 'Gujarati',
            'mr': 'Marathi',
            'pa': 'Punjabi',
            'ml': 'Malayalam',
            'or': 'Odia',
            'en': 'English'
        }
    
    def detect_language(self, text: str) -> Tuple[str, str, float]:
        """
        Detect language in text
        Returns: (language_code, language_name, confidence)
        """
        try:
            detected = langdetect.detect(text)
            confidence = langdetect.detect_langs(text)[0].prob
            language_name = self.language_map.get(detected, 'Unknown')
            return detected, language_name, confidence
        except Exception as e:
            print(f"Language detection error: {e}")
            return 'en', 'English', 0.5
    
    def detect_code_switching(self, text: str) -> Tuple[bool, List[str]]:
        """
        Detect if text contains code-switching
        Returns: (is_code_switched, list_of_languages)
        """
        words = text.split()
        languages = set()
        
        for word in words:
            if len(word) > 2:
                try:
                    lang, _, conf = self.detect_language(word)
                    if conf > 0.3:
                        languages.add(lang)
                except:
                    pass
        
        is_switched = len(languages) > 1
        return is_switched, list(languages)
    
    def translate_to_english(self, text: str, source_lang: str) -> str:
        """Translate text to English"""
        try:
            if source_lang == 'en':
                return text
            
            translation = self.translator.translate(text, src_lang=source_lang, dest_lang='en')
            return translation.text
        except Exception as e:
            print(f"Translation error: {e}")
            return text
    
    def translate_from_english(self, text: str, target_lang: str) -> str:
        """Translate English text to target language"""
        try:
            if target_lang == 'en':
                return text
            
            translation = self.translator.translate(text, src_lang='en', dest_lang=target_lang)
            return translation.text
        except Exception as e:
            print(f"Reverse translation error: {e}")
            return text


class EmotionDetectionModule:
    
    def __init__(self):
        self.emotion_classifier = None
        self._initialize_model()
    
    def _initialize_model(self):
        """Try to load emotion classifier with fallback options"""
        models_to_try = [
            "distilbert-base-uncased-finetuned-sst-2-english",  # Simpler, faster
            "bert-base-uncased",  # More compatible
        ]
        
        for model_name in models_to_try:
            try:
                print(f"Loading emotion model: {model_name}...")
                self.emotion_classifier = pipeline(
                    "sentiment-analysis",
                    model=model_name,
                    device=-1  # CPU only for compatibility
                )
                print(f"✓ Successfully loaded {model_name}")
                return
            except Exception as e:
                print(f"Could not load {model_name}: {str(e)[:100]}")
                continue
        
        print("⚠ All emotion models failed to load. Using fallback keyword detection.")
        self.emotion_classifier = None
    
    def detect_emotion(self, text: str) -> Tuple[str, float]:
        """
        Detect emotion from text
        Returns: (emotion_label, confidence_score)
        """
        if not self.emotion_classifier:
            return self._fallback_emotion_detection(text)
        
        try:
            results = self.emotion_classifier(text[:512])  # Limit text length
            
            if isinstance(results, list) and len(results) > 0:
                result = results[0]
                label = result.get('label', 'neutral').lower()
                score = result.get('score', 0.0)
                
                # Map sentiment to emotion
                if 'positive' in label or 'positive' == label:
                    emotion = 'happy'
                elif 'negative' in label or 'negative' == label:
                    emotion = 'sad'
                else:
                    emotion = 'neutral'
                
                return emotion, float(score)
            else:
                return self._fallback_emotion_detection(text)
        except Exception as e:
            print(f"Emotion detection error: {e}")
            return self._fallback_emotion_detection(text)
    
    def _fallback_emotion_detection(self, text: str) -> Tuple[str, float]:
        """Fallback emotion detection using sentiment analysis"""
        emotions = {
            'happy': ['happy', 'joy', 'glad', 'great', 'awesome', 'love', 'wonderful', 'excellent'],
            'sad': ['sad', 'unhappy', 'depressed', 'down', 'miserable', 'terrible', 'awful'],
            'angry': ['angry', 'furious', 'annoyed', 'irritated', 'mad', 'rage', 'hate'],
            'fearful': ['afraid', 'scared', 'fear', 'nervous', 'anxious', 'worried', 'concerned'],
            'neutral': ['ok', 'fine', 'alright', 'normal', 'regular']
        }
        
        text_lower = text.lower()
        
        for emotion, keywords in emotions.items():
            for keyword in keywords:
                if keyword in text_lower:
                    return emotion, 0.75
        
        return 'neutral', 0.5


class EmpathicResponseGenerator:
    """Generates empathetic responses based on emotion and context"""
    
    def __init__(self):
        self.empathetic_responses = {
            'happy': [
                "That's wonderful! I'm glad to hear you're feeling happy. 😊",
                "I'm so happy for you! Your joy is contagious.",
                "That sounds amazing! Tell me more about what's making you so happy.",
            ],
            'sad': [
                "I'm sorry you're feeling down. It's completely okay to feel sad sometimes. I'm here to listen.",
                "That sounds difficult. Remember, it's okay to not be okay. How can I help?",
                "I hear you. Sadness is a natural emotion. What's on your mind?",
            ],
            'angry': [
                "I understand your frustration. Your feelings are valid. Take a deep breath.",
                "It's okay to feel angry. Let's talk about what's bothering you.",
                "I can sense your frustration. I'm here to help. What happened?",
            ],
            'fearful': [
                "It's natural to feel afraid sometimes. I'm here with you through this.",
                "Fear is a normal response. Let's talk about what's worrying you.",
                "I understand you're feeling anxious. Remember, you're not alone.",
            ],
            'neutral': [
                "Hi there! How can I assist you today?",
                "Hello! What's on your mind?",
                "Hey! I'm here to chat. What would you like to talk about?",
            ]
        }
    
    def generate_response(self, emotion: str, user_message: str, language: str) -> str:
        """
        Generate empathetic response based on emotion
        """
        responses = self.empathetic_responses.get(emotion, self.empathetic_responses['neutral'])
        base_response = responses[hash(user_message) % len(responses)]
        
        context_response = self._add_context(emotion, user_message)
        
        combined_response = f"{base_response}\n\n{context_response}"
        return combined_response
    
    def _add_context(self, emotion: str, message: str) -> str:
        """Add contextual response based on the message content"""
        if emotion == 'happy':
            return "I'd love to hear more about your positive experience!"
        elif emotion == 'sad':
            return "Remember, difficult times pass. Is there anything I can help you with?"
        elif emotion == 'angry':
            return "Let's work through this together. What would help?"
        elif emotion == 'fearful':
            return "You're stronger than you think. What's your biggest concern right now?"
        else:
            return "Feel free to share anything on your mind."


class ConversationLogger:
    """Logs conversations, emotions, and user feedback to CSV"""
    
    def __init__(self, csv_file: str = '/mnt/user-data/outputs/emotion_conversation_log.csv'):
        self.csv_file = csv_file
        self.ensure_csv_exists()
    
    def ensure_csv_exists(self):
        """Create CSV file with headers if it doesn't exist"""
        if not os.path.exists(self.csv_file):
            os.makedirs(os.path.dirname(self.csv_file), exist_ok=True)
            with open(self.csv_file, 'w', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                writer.writerow([
                    'Timestamp',
                    'User_Input',
                    'Input_Language',
                    'Is_Code_Switched',
                    'Languages_Detected',
                    'Translated_Text',
                    'Detected_Emotion',
                    'Emotion_Confidence',
                    'AI_Response',
                    'User_Feedback',
                    'Feedback_Rating'
                ])
    
    def log_conversation(self, 
                        user_input: str,
                        input_language: str,
                        code_switched: bool,
                        languages: List[str],
                        translated_text: str,
                        emotion: str,
                        emotion_confidence: float,
                        ai_response: str,
                        feedback: str = '',
                        rating: int = 0):
        """Log a conversation entry"""
        with open(self.csv_file, 'a', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow([
                datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                user_input,
                input_language,
                'Yes' if code_switched else 'No',
                '|'.join(languages),
                translated_text,
                emotion,
                round(emotion_confidence, 4),
                ai_response,
                feedback,
                rating
            ])


class EmotionAwareAI:
    """Main AI system combining all modules"""
    
    def __init__(self):
        print("Initializing Emotion-Aware Multilingual AI...")
        self.language_detector = IndianLanguageDetector()
        self.emotion_detector = EmotionDetectionModule()
        self.response_generator = EmpathicResponseGenerator()
        self.logger = ConversationLogger()
        print("✓ System initialized successfully!\n")
    
    def process_message(self, user_input: str, feedback: str = '', rating: int = 0) -> Dict:
        """
        Process user input through the complete pipeline
        """
        result = {}
        
        # Step 1: Detect language and code-switching
        lang_code, language_name, lang_confidence = self.language_detector.detect_language(user_input)
        is_code_switched, languages_detected = self.language_detector.detect_code_switching(user_input)
        
        result['original_input'] = user_input
        result['detected_language'] = language_name
        result['language_code'] = lang_code
        result['language_confidence'] = lang_confidence
        result['is_code_switched'] = is_code_switched
        result['languages_detected'] = languages_detected
        
        # Step 2: Translate to English
        translated_text = self.language_detector.translate_to_english(user_input, lang_code)
        result['translated_text'] = translated_text
        
        # Step 3: Detect emotion
        emotion, emotion_confidence = self.emotion_detector.detect_emotion(translated_text)
        result['detected_emotion'] = emotion
        result['emotion_confidence'] = emotion_confidence
        
        # Step 4: Generate empathetic response
        ai_response = self.response_generator.generate_response(emotion, translated_text, lang_code)
        result['ai_response'] = ai_response
        
        # Step 5: Translate response back to user's language if needed
        if lang_code != 'en':
            localized_response = self.language_detector.translate_from_english(ai_response, lang_code)
            result['localized_response'] = localized_response
        else:
            result['localized_response'] = ai_response
        
        # Step 6: Log conversation
        self.logger.log_conversation(
            user_input=user_input,
            input_language=language_name,
            code_switched=is_code_switched,
            languages=languages_detected,
            translated_text=translated_text,
            emotion=emotion,
            emotion_confidence=emotion_confidence,
            ai_response=ai_response,
            feedback=feedback,
            rating=rating
        )
        
        return result
    
    def display_result(self, result: Dict):
        """Display results in a formatted manner"""
        print("\n" + "="*60)
        print("EMOTION-AWARE AI RESPONSE")
        print("="*60)
        print(f"📝 Input: {result['original_input']}")
        print(f"🌐 Language: {result['detected_language']} (Confidence: {result['language_confidence']:.2%})")
        
        if result['is_code_switched']:
            print(f"🔄 Code-Switching Detected: {', '.join(result['languages_detected'])}")
        
        print(f"📋 Translated: {result['translated_text']}")
        print(f"😊 Emotion: {result['detected_emotion'].upper()} (Score: {result['emotion_confidence']:.2%})")
        print("\n💬 Response:")
        print(f"{result['localized_response']}")
        print("="*60 + "\n")


def main():
    """Main interactive loop"""
    ai = EmotionAwareAI()
    
    print("🌍 Welcome to Emotion-Aware Multilingual Conversational AI")
    print("📍 Supporting Indian Languages with Code-Switch Detection")
    print("\nType 'quit' to exit, 'help' for commands\n")
    
    conversation_count = 0
    
    while True:
        try:
            user_input = input("You: ").strip()
            
            if user_input.lower() == 'quit':
                print("\n👋 Thank you for chatting! Conversation logged successfully.")
                break
            
            if user_input.lower() == 'help':
                print("""
Commands:
  'quit' - Exit the program
  'help' - Show this help message
  'feedback' - Provide feedback on last response
  'stats' - Show conversation statistics
                """)
                continue
            
            if not user_input:
                continue
            
            # Process message
            result = ai.process_message(user_input)
            ai.display_result(result)
            
            # Ask for feedback
            feedback = input("Was this response helpful? (yes/no/any feedback): ").strip()
            rating = 1 if feedback.lower() == 'yes' else (0 if feedback.lower() == 'no' else 0)
            
            if feedback.lower() not in ['yes', 'no']:
                rating = 0
            
            # Log feedback
            ai.logger.log_conversation(
                user_input=user_input,
                input_language=result['detected_language'],
                code_switched=result['is_code_switched'],
                languages=result['languages_detected'],
                translated_text=result['translated_text'],
                emotion=result['detected_emotion'],
                emotion_confidence=result['emotion_confidence'],
                ai_response=result['ai_response'],
                feedback=feedback,
                rating=rating
            )
            
            conversation_count += 1
            
        except KeyboardInterrupt:
            print("\n\n👋 Goodbye! Conversation data saved.")
            break
        except Exception as e:
            print(f"❌ Error: {e}")
            continue


if __name__ == "__main__":
    main()