# reimagined-fortnight
Voice-based Agents

# Setup Environment
This guide will help you set up your development environment.

1. Clone the Repository
```bash
git clone https://github.com/zhengsen-hub/reimagined-fortnight
cd reimagined-fortnight
```

2. Create a Virtual Environment
```bash
python -m venv .venv-refort
```

3. Activate the Virtual Environment
```bash
source .venv-refort/bin/activate
```

4. Install Ffmpeg
```bash
# Mac Install
brew install ffmpeg

# Sett this to Bypass Torcodec Ffmpeg Conflict
export DYLD_FALLBACK_LIBRARY_PATH=/opt/homebrew/lib

# Ubuntu Install
sudo apt get ffmpeg
```

5. Install Dependencies
```bash
pip install -r requirements.txt
```

6. Install Dependencies (Backup if Step 4 Fails)
```bash
pip install --upgrade pip
pip install --upgrade transformers accelerate torchaudio
pip install "punctuators==0.0.5"
pip install "pyannote.audio"
pip install git+https://github.com/huggingface/diarizers.git
```

7. HuggingFace Login
```bash
# Create a HuggingFace Token in the UI

# Authenticate
hf auth login
```