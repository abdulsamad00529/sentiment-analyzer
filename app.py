# Deploy to HuggingFace Spaces: set share=True or push to HF Spaces
"""
Real-Time Sentiment Analyzer — Gradio web app.
Tabs: Single Text analysis and Batch CSV processing.
"""

import tempfile

import gradio as gr
import matplotlib
import pandas as pd

matplotlib.use("Agg")  # Must precede pyplot import
import matplotlib.pyplot as plt  # noqa: E402

from model import analyze_text, analyze_batch


EXAMPLES = [
    [
        "This product is absolutely amazing! Best purchase I've made "
        "all year. Completely exceeded my expectations!"
    ],
    [
        "Terrible quality. Broke after two days of use. Complete waste "
        "of money. Very disappointed."
    ],
    [
        "It arrived on time and looks exactly like the photos. "
        "Not sure if I'll buy again though."
    ],
]


def single_text_analyze(text: str):
    """
    Run sentiment analysis on a single text and return display outputs.

    Args:
        text: Raw user input from the Gradio textbox.

    Returns:
        Tuple of (label_html, confidence_val, confidence_txt):
            label_html (str): Styled HTML with emoji + label + color
            confidence_val (float): Confidence percentage (0-100)
            confidence_txt (str): Human-readable confidence string
    """
    result = analyze_text(text)

    if result.get("error"):
        error_html = (
            "<div style='text-align:center; padding:20px;'>"
            "<div style='font-size:2.5em;'>⚠️</div>"
            "<div style='font-size:1.1em; color:#c0392b;'>"
            f"{result['error']}</div>"
            "</div>"
        )
        return error_html, 0.0, "—"

    label = result["label"]
    score = result["score"]
    emoji = result["emoji"]
    pct = score * 100
    color = "#27ae60" if label == "POSITIVE" else "#c0392b"

    label_html = (
        "<div style='text-align:center; padding:24px; "
        "border-radius:12px; "
        f"background:linear-gradient(135deg,{color}18,{color}08);"
        f" border:2px solid {color}40;'>"
        f"<div style='font-size:4em; line-height:1.1;'>{emoji}</div>"
        f"<div style='font-size:2.2em; font-weight:700; color:{color};"
        f" letter-spacing:2px;'>{label}</div>"
        "<div style='font-size:1em; color:#555; margin-top:6px;'>"
        f"Confidence: {pct:.1f}%</div>"
        "</div>"
    )

    return label_html, pct, f"{pct:.1f}% confidence"


def batch_csv_process(file):
    """
    Read an uploaded CSV, run batch sentiment analysis, return results.

    The CSV must contain a column named 'text'. All other columns are
    preserved in the output.

    Args:
        file: Gradio file object or str path from the File component.
              Gradio 5.x passes a str; Gradio 4.x passes an object
              with a .name attribute.

    Returns:
        Tuple of (results_df, csv_path, fig, stats_md):
            results_df (pd.DataFrame | None): Analysis results table
            csv_path (str | None): Path to downloadable results CSV
            fig (Figure | None): Sentiment distribution bar chart
            stats_md (str): Markdown summary statistics block
    """
    if file is None:
        return None, None, None, "⚠️ Please upload a CSV file first."

    file_path = file if isinstance(file, str) else file.name

    try:
        df = pd.read_csv(file_path)
    except Exception as exc:
        return None, None, None, f"⚠️ Could not read CSV file: {exc}"

    if "text" not in df.columns:
        cols = ", ".join(f"`{c}`" for c in df.columns)
        return (
            None,
            None,
            None,
            f"⚠️ CSV must have a **`text`** column. Found: {cols}",
        )

    texts = df["text"].tolist()
    results = analyze_batch(texts)

    df["sentiment"] = [r["label"] for r in results]
    df["confidence"] = [f"{r['score'] * 100:.1f}%" for r in results]
    df["emoji"] = [r["emoji"] for r in results]

    # ---- Downloadable CSV ----
    tmp = tempfile.NamedTemporaryFile(
        delete=False, suffix=".csv", prefix="sentiment_results_"
    )
    df.to_csv(tmp.name, index=False)
    tmp.close()

    # ---- Bar chart ----
    counts = df["sentiment"].value_counts()
    bar_colors = []
    for lbl in counts.index:
        if lbl == "POSITIVE":
            bar_colors.append("#27ae60")
        elif lbl == "NEGATIVE":
            bar_colors.append("#c0392b")
        else:
            bar_colors.append("#95a5a6")

    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(
        counts.index,
        counts.values,
        color=bar_colors,
        edgecolor="white",
        linewidth=2,
        width=0.5,
    )
    ax.set_title(
        "Sentiment Distribution",
        fontsize=15,
        fontweight="bold",
        pad=16,
    )
    ax.set_ylabel("Count", fontsize=12)
    ax.set_xlabel("Sentiment", fontsize=12)

    for bar, val in zip(bars, counts.values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.12,
            str(val),
            ha="center",
            va="bottom",
            fontweight="bold",
            fontsize=13,
        )

    ax.set_ylim(0, max(counts.values) * 1.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()

    # ---- Stats ----
    total = len(df)
    pos = int((df["sentiment"] == "POSITIVE").sum())
    neg = int((df["sentiment"] == "NEGATIVE").sum())
    skipped = int((df["sentiment"].isin(["SKIPPED", "ERROR"])).sum())
    pos_pct = pos / total * 100 if total else 0
    neg_pct = neg / total * 100 if total else 0

    stats_md = (
        "### 📊 Batch Analysis Summary\n\n"
        "| Metric | Value |\n"
        "|--------|-------|\n"
        f"| **Total Texts** | {total} |\n"
        f"| **Positive** 😊 | {pos} ({pos_pct:.1f}%) |\n"
        f"| **Negative** 😞 | {neg} ({neg_pct:.1f}%) |\n"
    )
    if skipped:
        stats_md += f"| **Skipped / Error** | {skipped} |\n"

    display_df = df[
        ["text", "sentiment", "confidence", "emoji"]
    ].copy()

    return display_df, tmp.name, fig, stats_md


# ---------------------------------------------------------------------------
# Gradio UI
# ---------------------------------------------------------------------------

with gr.Blocks(title="Real-Time Sentiment Analyzer") as demo:

    gr.Markdown(
        "# 🔍 Real-Time Sentiment Analyzer\n"
        "### Powered by DistilBERT · "
        "Instant AI sentiment classification · No API key needed"
    )

    with gr.Tabs():

        # ---------------------------------------------------------------- #
        # Tab 1 — Single Text                                              #
        # ---------------------------------------------------------------- #
        with gr.Tab("📝 Single Text"):
            with gr.Row():
                with gr.Column(scale=1):
                    text_input = gr.Textbox(
                        label="Enter text to analyze",
                        placeholder=(
                            "Paste a review, tweet, comment, "
                            "or any text here…"
                        ),
                        lines=6,
                    )
                    analyze_btn = gr.Button(
                        "🔍 Analyze Sentiment",
                        variant="primary",
                        size="lg",
                    )
                    gr.Examples(
                        examples=EXAMPLES,
                        inputs=text_input,
                        label="💡 Click an example to load it",
                    )

                with gr.Column(scale=1):
                    label_output = gr.HTML(label="Result")
                    confidence_bar = gr.Slider(
                        label="Confidence Score",
                        minimum=0,
                        maximum=100,
                        step=0.1,
                        interactive=False,
                        value=0,
                    )
                    confidence_txt = gr.Textbox(
                        label="Confidence",
                        interactive=False,
                        max_lines=1,
                    )

            analyze_btn.click(
                fn=single_text_analyze,
                inputs=text_input,
                outputs=[
                    label_output,
                    confidence_bar,
                    confidence_txt,
                ],
            )

        # ---------------------------------------------------------------- #
        # Tab 2 — Batch CSV                                                #
        # ---------------------------------------------------------------- #
        with gr.Tab("📊 Batch CSV"):
            with gr.Row():
                with gr.Column(scale=1):
                    csv_input = gr.File(
                        label=(
                            "Upload CSV "
                            "(must have a 'text' column)"
                        ),
                        file_types=[".csv"],
                    )
                    process_btn = gr.Button(
                        "⚙️ Process Batch",
                        variant="primary",
                        size="lg",
                    )

                with gr.Column(scale=1):
                    stats_output = gr.Markdown(
                        value=(
                            "*Upload a CSV file and click "
                            "Process Batch.*"
                        )
                    )

            with gr.Row():
                with gr.Column(scale=2):
                    results_df = gr.Dataframe(
                        label="Analysis Results",
                        wrap=True,
                    )
                with gr.Column(scale=1):
                    chart_output = gr.Plot(
                        label="Sentiment Distribution"
                    )

            with gr.Row():
                csv_output = gr.File(
                    label="⬇️ Download Results CSV"
                )

            process_btn.click(
                fn=batch_csv_process,
                inputs=csv_input,
                outputs=[
                    results_df,
                    csv_output,
                    chart_output,
                    stats_output,
                ],
            )

    gr.Markdown(
        "*Model: `distilbert-base-uncased-finetuned-sst-2-english` "
        "via 🤗 HuggingFace Transformers · Runs on CPU*"
    )


if __name__ == "__main__":
    # Set share=True for a public link / HuggingFace Spaces deployment
    demo.launch(share=False, theme=gr.themes.Soft())
