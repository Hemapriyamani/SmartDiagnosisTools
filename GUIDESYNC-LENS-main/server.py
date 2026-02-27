import os
from flask import Flask, request, jsonify, send_file, send_from_directory
from flask_cors import CORS
import requests

app = Flask(__name__)
CORS(app)  # Enable CORS for all routes

# The URL of your Ollama server
OLLAMA_URL = "http://localhost:11434"

@app.route('/api/chat', methods=['POST'])
def chat_completion():
    try:
        data = request.json
        print("Received request:", data)
        
        # Forward the request to Ollama
        response = requests.post(
            f"{OLLAMA_URL}/api/chat",
            json=data
        )
        
        if not response.ok:
            print(f"Ollama API Error: {response.status_code}")
            print(f"Response: {response.text}")
            return jsonify({"error": f"Ollama API Error: {response.status_code}"}), 500
        
        # Get the response from Ollama
        ollama_data = response.json()
        print("Ollama response:", ollama_data)
        
        # Return the response to the client
        return jsonify(ollama_data)
    
    except Exception as e:
        print(f"Error in proxy: {e}")
        return jsonify({"error": str(e)}), 500

@app.route('/api/health', methods=['GET'])
def health_check():
    try:
        # Check if Ollama is running
        response = requests.get(f"{OLLAMA_URL}/api/tags")
        if response.ok:
            return jsonify({"status": "healthy", "message": "Ollama is available"})
        else:
            return jsonify({"status": "unhealthy", "message": f"Ollama returned status code {response.status_code}"}), 503
    except Exception as e:
        return jsonify({"status": "unhealthy", "message": f"Error connecting to Ollama: {str(e)}"}), 503

@app.route('/chat', methods=['GET'])
def serve_chat_interface():
    return send_file('deepseek_small_interface.html')

@app.route('/custom-images/<path:filename>')
def custom_images(filename):
    return send_from_directory('guidesync-lens/front/images', filename)

@app.route('/', methods=['GET'])
def index():
    return """
    <html>
        <head>
            <title>DeepSeek R1 Proxy for Ollama</title>
            <style>
                body { font-family: Arial, sans-serif; margin: 40px; line-height: 1.6; }
                h1 { color: #333; }
                .container { max-width: 800px; margin: 0 auto; }
                pre { background: #f4f4f4; padding: 10px; border-radius: 5px; overflow-x: auto; }
                .success { color: green; }
                .error { color: red; }
            </style>
        </head>
        <body>
            <div class="container">
                <h1>DeepSeek R1 Proxy for Ollama</h1>
                <p>This server acts as a proxy between your frontend and Ollama running DeepSeek R1.</p>
                <h2>API Endpoints:</h2>
                <ul>
                    <li><strong>/api/chat</strong> - Forward chat requests to Ollama</li>
                    <li><strong>/api/health</strong> - Check if Ollama is running</li>
                </ul>
                <h2>Usage:</h2>
                <p>To use this with the Guidesync Lens interface:</p>
                <ol>
                    <li>Make sure Ollama is running with: <pre>ollama run deepseek-r1:8b</pre></li>
                    <li>Keep this proxy server running</li>
                    <li>Open the test-interface.html file in your browser</li>
                    <li>Edit test-interface.html to set: <pre>const USE_FALLBACK_MODE = false;</pre></li>
                </ol>
                <p>Your browser will connect to this proxy, which will forward requests to Ollama.</p>
                <div id="status">Checking Ollama status...</div>
            </div>
            <script>
                fetch('/api/health')
                    .then(response => response.json())
                    .then(data => {
                        const statusDiv = document.getElementById('status');
                        if (data.status === 'healthy') {
                            statusDiv.innerHTML = `<p class="success">✅ ${data.message}</p>`;
                        } else {
                            statusDiv.innerHTML = `<p class="error">❌ ${data.message}</p>`;
                        }
                    })
                    .catch(error => {
                        document.getElementById('status').innerHTML = 
                            `<p class="error">❌ Error checking status: ${error.message}</p>`;
                    });
            </script>
        </body>
    </html>
    """

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    print(f"Starting proxy server on port {port}...")
    print(f"This server will forward requests to Ollama at: {OLLAMA_URL}")
    print("\nTo use this with the test interface:")
    print("1. Make sure Ollama is running with:")
    print("   ollama run deepseek-r1:8b")
    print("2. Edit test-interface.html to set:")
    print("   const USE_FALLBACK_MODE = false;")
    print("   const OLLAMA_PORT = 5000;")
    print("3. Open test-interface.html in your browser")
    print(f"\nOpen the chatbot web interface at: http://localhost:{port}/chat\n")
    app.run(debug=True, host='0.0.0.0', port=port) 