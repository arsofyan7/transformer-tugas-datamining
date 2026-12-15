@echo off
cd /d "%~dp0"
echo ========================================================
echo  Menjalankan AI Document Q&A (Transformer RAG)
echo ========================================================
.\venv\Scripts\streamlit.exe run app\app.py --server.port 8502
pause
