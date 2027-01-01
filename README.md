# AelosKG

Local robot dialogue and personalized graph memory experiments. See dialogue/ for Aelos and EM entry points, memory/ for storage and retrieval, and experiments/ for evaluation. Configure robot addresses before running. Runtime data and logs are excluded.

Includes modified [Smalltalk-KG](https://github.com/hcr-lab/Smalltalk-KG) sources based on fe67c97005aca0756484d9188e61c491c83fd038. See third_party/Smalltalk-KG/LICENSE.

## Windows x64 / EM
Install Python 3.11 with py launcher, OpenSSH Client, Ollama (running), and a Chinese Windows System.Speech/SAPI voice. Connect to the robot LAN. In PowerShell from this folder run ` .\windows-em.cmd sunrise@ROBOT_IP ` with the actual address. Verify the SSH host fingerprint on first connection. SSH checks and the Python client may each request the robot password. The first run downloads dependencies, Qwen3.5 4B and faster-whisper small. Use Enter to speak, q to quit and Ctrl+C in the memory window to stop the server. Close the memory server before relaunching. Set $env:AELOS_LANG="en" for English. Local memory begins empty. No robot motion or robot-side installation.
