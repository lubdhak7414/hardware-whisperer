"""Gradio demo: green-on-black CRT terminal, prompt in, fake 8086 out."""

from __future__ import annotations

import argparse

import torch
from tokenizers import Tokenizer

try:
    import gradio as gr
except ImportError as exc:
    raise ImportError(
        "gradio is required for the demo UI. Install it with: "
        "\"pip install -e '.[demo]'\" (or `pip install gradio`)."
    ) from exc

from hardware_whisperer.model import GPT
from hardware_whisperer.sample import load_checkpoint_and_tokenizer, sample_response

# green phosphor on black, monospace, faint scanlines
CRT_CSS = """
body, .gradio-container {
    background: #050805 !important;
}
.gradio-container * {
    font-family: "Courier New", ui-monospace, monospace !important;
}
#crt-title h1 {
    color: #33ff66;
    text-shadow: 0 0 6px #33ff66aa;
}
#crt-title p {
    color: #1fae4a;
}
textarea, input {
    background: #020402 !important;
    color: #39ff6a !important;
    border: 1px solid #1fae4a !important;
}
#crt-output textarea {
    background: repeating-linear-gradient(
        180deg, #020402, #020402 2px, #041004 3px, #020402 4px
    ) !important;
    color: #39ff6a !important;
    text-shadow: 0 0 4px #39ff6a88;
}
button {
    background: #0b2f14 !important;
    color: #39ff6a !important;
    border: 1px solid #39ff6a !important;
}
button:hover {
    background: #144d21 !important;
}
label span {
    color: #33ff66 !important;
}
"""

EXAMPLE_PROMPTS = [
    "How do I make a cup of tea?",
    "Tell me a story about a brave knight.",
    "Why is the sky blue?",
    "What should I do when I feel nervous before a test?",
    "A little girl named Ana wanted to bake a cake for her grandma.",
]


def build_app(model: GPT, tokenizer: Tokenizer, device: str) -> "gr.Blocks":
    def generate(prompt: str, temperature: float) -> str:
        if not prompt.strip():
            return "; enter a prompt above and press RUN"
        return sample_response(model, tokenizer, prompt.strip(), device, temperature)

    with gr.Blocks(title="Hardware Whisperer") as demo:
        with gr.Column(elem_id="crt-title"):
            gr.Markdown(
                "# HARDWARE WHISPERER\n"
                "The Low-Level Oracle. Every prompt, answered as 8086 assembly."
            )
        with gr.Row():
            with gr.Column(scale=1):
                prompt = gr.Textbox(
                    label="PROMPT>",
                    placeholder="How do I make a cup of tea?",
                    lines=3,
                )
                temperature = gr.Slider(
                    minimum=0.1, maximum=1.5, value=0.8, step=0.05,
                    label="TEMPERATURE",
                )
                run_btn = gr.Button("RUN", variant="primary")
                gr.Examples(examples=EXAMPLE_PROMPTS, inputs=prompt)
            with gr.Column(scale=1, elem_id="crt-output"):
                output = gr.Textbox(
                    label="OUTPUT>",
                    lines=14,
                    interactive=False,
                    elem_id="crt-output",
                )

        run_btn.click(generate, inputs=[prompt, temperature], outputs=output)
        prompt.submit(generate, inputs=[prompt, temperature], outputs=output)

    return demo


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="checkpoints/model.pt")
    parser.add_argument(
        "--tokenizer", default=None,
        help="tokenizer.json path (optional: checkpoints embed their tokenizer)",
    )
    parser.add_argument("--device", default=None, help="cpu, cuda, or mps (auto-detected if omitted)")
    parser.add_argument("--share", action="store_true", help="create a public Gradio link")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()

    device = args.device or (
        "cuda" if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available()
        else "cpu"
    )

    print(f"loading model from {args.checkpoint} (device={device})")
    model, tokenizer = load_checkpoint_and_tokenizer(args.checkpoint, args.tokenizer, device)
    print(f"model loaded: {model.num_params() / 1e6:.1f}M params, vocab={tokenizer.get_vocab_size()}")

    demo = build_app(model, tokenizer, device)
    demo.launch(server_port=args.port, share=args.share, css=CRT_CSS)


if __name__ == "__main__":
    main()
