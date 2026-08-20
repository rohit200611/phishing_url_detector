import os
import sys
import socket
import subprocess

def run_streamlit_app():
    import predict
    predict.main()

def clear_screen():
    # Clears screen on both Windows and Ubuntu
    os.system('cls' if os.name == 'nt' else 'clear')

def find_free_port():
    # Create a socket and bind strictly to 127.0.0.1 (localhost) to prevent exposure during probing
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.bind(('127.0.0.1', 0))
    port = s.getsockname()[1]
    s.close()
    return port

def main():
    # Check if running within Streamlit runtime (e.g. when launched via `streamlit run launcher.py` in cloud deployment)
    try:
        import streamlit as st
        if st.runtime.exists():
            run_streamlit_app()
            return
    except Exception:
        pass

    clear_screen()
    
    # ANSI escape code for green text banner
    print("\033[92m==========================================================================================")
    print("||                                                                                      ||")
    print("||           NVIDIA INTERNSHIP PROJECT: PHISHING URL DETECTOR MODEL BY ROHIT            ||")
    print("||                                                                                      ||")
    print("==========================================================================================\033[0m\n")
    
    # Securing the random port
    port = find_free_port()
    
    # Enforcing the Streamlit Local-Only rule and formatting command string exactly as requested
    command_str = f"streamlit run predict.py --server.port {port} --server.address 127.0.0.1"
    print(f"Launching subprocess with exact command:")
    print(f"  {command_str}\n")
    
    # Build subprocess list using sys.executable for compatibility across OS platforms (Windows / Ubuntu)
    script_dir = os.path.dirname(os.path.abspath(__file__))
    predict_script = os.path.join(script_dir, "predict.py")
    
    cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        predict_script,
        "--server.port",
        str(port),
        "--server.address",
        "127.0.0.1"
    ]
    
    try:
        # Run background server subprocess
        subprocess.run(cmd)
    except KeyboardInterrupt:
        print("\nLauncher process terminated by user.")
    except Exception as e:
        print(f"\nError executing launcher: {e}")

if __name__ == '__main__':
    main()
