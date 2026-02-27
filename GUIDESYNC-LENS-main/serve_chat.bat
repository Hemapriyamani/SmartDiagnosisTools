@echo off
echo ======================================
echo DeepSeek R1 1.5B Chatbot
echo ======================================
echo.

REM Set environment variables for CPU mode
set OLLAMA_CUDA=0
set OLLAMA_GPU=0

echo Step 1: Starting Ollama with DeepSeek R1 1.5B model...
start cmd /k "ollama run deepseek-r1:1.5b"

echo Step 2: Checking for Python...
python --version > nul 2>&1
if %ERRORLEVEL% NEQ 0 (
  echo Python is not installed. Please install Python to use the local server.
  echo You can download it from https://www.python.org/downloads/
  echo.
  echo As an alternative, you can try opening the HTML file directly in Chrome with Web Security disabled.
  pause
  exit /b
)

echo Step 3: Starting local HTTP server...
start cmd /k "python -m http.server 8000"

echo Step 4: Waiting for servers to start...
timeout /t 5 /nobreak > nul

echo Step 5: Opening browser...
start http://localhost:8000/deepseek_small_interface.html

echo.
echo ======================================
echo DeepSeek Chat is now running!
echo.
echo You should see:
echo 1. A command window running the DeepSeek model
echo 2. A command window running the Python web server
echo 3. Your browser with the chat interface
echo.
echo If the interface doesn't connect right away, wait
echo a few more seconds and then refresh the page.
echo ======================================
echo. 