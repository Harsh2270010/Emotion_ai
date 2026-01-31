"""
Flask Web Interface for Emotion-Aware Multilingual AI
Provides REST API and web dashboard
"""

from flask import Flask, render_template, request, jsonify, send_from_directory
from flask_cors import CORS
import json
import os
import sys

# Add the parent directory to path to import our modules
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, current_dir)

from emotion_aware_ai import (
    EmotionAwareAI,
    ConversationLogger
)

# Setup Flask with correct template directory
template_dir = os.path.join(current_dir, 'templates')
app = Flask(__name__, template_folder=template_dir)
CORS(app)

# Initialize AI system
try:
    ai_system = EmotionAwareAI()
except Exception as e:
    print(f"Error initializing AI system: {e}")
    ai_system = None


def serve_fallback_ui():
    """Fallback HTML if template not found"""
    return """
    <!DOCTYPE html>
    <html>
    <head>
        <title>Emotion-Aware AI</title>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <style>
            body { font-family: Arial; text-align: center; padding: 50px; background: #f0f0f0; }
            .container { background: white; padding: 30px; border-radius: 10px; max-width: 500px; margin: 0 auto; }
            h1 { color: #667eea; }
            p { color: #666; }
            .error { color: red; }
            .success { color: green; }
        </style>
    </head>
    <body>
        <div class="container">
            <h1>🌍 Emotion-Aware AI</h1>
            <p>Web interface is loading...</p>
            <p>If you see this, the template file may be missing.</p>
            <p class="error">Solution: Ensure templates/index.html exists in the same directory as app.py</p>
            <hr>
            <h3>Use API Instead:</h3>
            <p>POST to: <code>/api/process</code></p>
            <p>Example: <code>{"message": "I'm happy"}</code></p>
        </div>
    </body>
    </html>
    """


@app.route('/', methods=['GET'])
def index():
    """Serve the web interface"""
    try:
        return render_template('index.html')
    except Exception as e:
        # Fallback: Serve inline HTML if template not found
        print(f"Template error: {e}")
        print(f"Looking for templates in: {template_dir}")
        print(f"Files in that directory: {os.listdir(template_dir) if os.path.exists(template_dir) else 'Directory not found'}")
        return serve_fallback_ui()


@app.route('/api/process', methods=['POST'])
def process_message():
    """API endpoint to process user messages"""
    try:
        data = request.json
        user_input = data.get('message', '').strip()
        
        if not user_input:
            return jsonify({'error': 'Empty message'}), 400
        
        if not ai_system:
            return jsonify({'error': 'AI system not initialized'}), 500
        
        # Process the message
        result = ai_system.process_message(user_input)
        
        return jsonify({
            'success': True,
            'original_input': result['original_input'],
            'detected_language': result['detected_language'],
            'language_code': result['language_code'],
            'is_code_switched': result['is_code_switched'],
            'languages_detected': result['languages_detected'],
            'translated_text': result['translated_text'],
            'detected_emotion': result['detected_emotion'],
            'emotion_confidence': round(result['emotion_confidence'], 4),
            'ai_response': result['localized_response'],
            'message_id': f"msg_{id(result)}"
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/feedback', methods=['POST'])
def submit_feedback():
    """API endpoint to submit feedback"""
    try:
        data = request.json
        
        if not ai_system:
            return jsonify({'error': 'AI system not initialized'}), 500
        
        # Log feedback
        ai_system.logger.log_conversation(
            user_input=data.get('user_input', ''),
            input_language=data.get('language', ''),
            code_switched=data.get('code_switched', False),
            languages=data.get('languages_detected', []),
            translated_text=data.get('translated_text', ''),
            emotion=data.get('emotion', ''),
            emotion_confidence=float(data.get('emotion_confidence', 0)),
            ai_response=data.get('ai_response', ''),
            feedback=data.get('feedback', ''),
            rating=int(data.get('rating', 0))
        )
        
        return jsonify({'success': True, 'message': 'Feedback recorded'})
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/statistics', methods=['GET'])
def get_statistics():
    """API endpoint to get conversation statistics"""
    try:
        csv_file = ai_system.logger.csv_file
        
        if not os.path.exists(csv_file):
            return jsonify({'error': 'No conversation data yet'}), 404
        
        import pandas as pd
        
        df = pd.read_csv(csv_file)
        
        stats = {
            'total_conversations': len(df),
            'unique_languages': df['Input_Language'].nunique() if len(df) > 0 else 0,
            'code_switched_count': len(df[df['Is_Code_Switched'] == 'Yes']) if len(df) > 0 else 0,
            'emotion_distribution': df['Detected_Emotion'].value_counts().to_dict() if len(df) > 0 else {},
            'average_emotion_confidence': round(df['Emotion_Confidence'].mean(), 4) if len(df) > 0 else 0,
        }
        
        return jsonify({'success': True, 'statistics': stats})
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/logs', methods=['GET'])
def get_logs():
    """API endpoint to get conversation logs"""
    try:
        csv_file = ai_system.logger.csv_file
        
        if not os.path.exists(csv_file):
            return jsonify({'error': 'No conversation data yet'}), 404
        
        import pandas as pd
        
        df = pd.read_csv(csv_file)
        logs = df.tail(20).to_dict('records')  # Get last 20 conversations
        
        return jsonify({'success': True, 'logs': logs})
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/download-logs', methods=['GET'])
def download_logs():
    """API endpoint to download conversation logs"""
    try:
        csv_file = ai_system.logger.csv_file
        
        if not os.path.exists(csv_file):
            return jsonify({'error': 'No conversation data yet'}), 404
        
        from flask import send_file
        return send_file(csv_file, as_attachment=True, download_name='emotion_conversation_log.csv')
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({'status': 'healthy', 'ai_system': 'initialized' if ai_system else 'not_initialized'})


if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)