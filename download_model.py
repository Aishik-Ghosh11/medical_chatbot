"""Download the quantised Llama-2 chat model used by the app."""
from huggingface_hub import hf_hub_download

REPO_ID = "TheBloke/Llama-2-7B-Chat-GGML"
FILENAME = "llama-2-7b-chat.ggmlv3.q4_0.bin"
MODEL_DIR = "model"


def main():
    path = hf_hub_download(repo_id=REPO_ID, filename=FILENAME, local_dir=MODEL_DIR)
    print(f"Model available at {path}")


if __name__ == "__main__":
    main()
