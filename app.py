import gradio as gr
from transformers import pipeline
import time

# Load the summarization pipeline once at startup
print("Loading summarization model...")
summarizer = pipeline("summarization", model="facebook/bart-large-cnn")
print("Model loaded successfully!")


def summarize_article(article_text, max_length, min_length, length_penalty, num_beams):
    """
    Summarize an article using facebook/bart-large-cnn model.
    
    Args:
        article_text (str): The input article to summarize
        max_length (int): Maximum length of the generated summary
        min_length (int): Minimum length of the generated summary
        length_penalty (float): Exponential penalty for length; >1 favors longer summaries
        num_beams (int): Number of beams for beam search decoding
    
    Returns:
        tuple: (summary_text, stats_text)
    """
    if not article_text or not article_text.strip():
        return "⚠️ Please enter an article to summarize.", ""

    word_count = len(article_text.split())
    if word_count < 50:
        return "⚠️ Article is too short. Please provide at least 50 words for a meaningful summary.", ""

    if min_length >= max_length:
        return "⚠️ min_length must be less than max_length. Please adjust the sliders.", ""

    try:
        start_time = time.time()

        result = summarizer(
            article_text,
            max_length=int(max_length),
            min_length=int(min_length),
            length_penalty=float(length_penalty),
            num_beams=int(num_beams),
            do_sample=False
        )

        elapsed = time.time() - start_time
        summary = result[0]["summary_text"]

        summary_word_count = len(summary.split())
        compression_ratio = round((1 - summary_word_count / word_count) * 100, 1)

        stats = (
            f"📊 **Statistics**\n"
            f"- Original length: **{word_count} words**\n"
            f"- Summary length: **{summary_word_count} words**\n"
            f"- Compression ratio: **{compression_ratio}% shorter**\n"
            f"- Processing time: **{elapsed:.2f}s**\n"
            f"- Model: `facebook/bart-large-cnn`\n"
            f"- Beams: `{num_beams}` | Length penalty: `{length_penalty}`"
        )

        return summary, stats

    except Exception as e:
        return f"❌ Error during summarization: {str(e)}", ""


# ── Sample articles for quick testing ──────────────────────────────────────────
SAMPLE_ARTICLES = {
    "🤖 AI Research": """
Artificial intelligence has made remarkable strides in recent years, transforming industries and reshaping how we interact with technology. Large language models, trained on vast datasets of text, have demonstrated surprising capabilities in natural language understanding, code generation, and creative writing. Companies like OpenAI, Google DeepMind, and Anthropic are racing to develop ever more powerful systems, raising both excitement and concern among researchers and policymakers alike.

The development of transformer architectures, first introduced in the seminal 2017 paper "Attention Is All You Need," laid the groundwork for modern language models. These models learn statistical patterns from billions of documents, enabling them to generate coherent text, answer questions, and even reason through complex problems. GPT-4, Claude, and Gemini represent the current frontier, capable of passing professional examinations and assisting with sophisticated tasks.

However, these advances come with significant challenges. Researchers have documented issues with hallucination—when models confidently produce false information—as well as biases inherited from training data. The environmental cost of training large models is substantial, with a single training run sometimes consuming as much energy as hundreds of transatlantic flights. Alignment researchers work to ensure that as AI systems grow more capable, they remain safe and beneficial to humanity.

Regulatory frameworks are struggling to keep pace. The European Union's AI Act represents the world's first comprehensive AI legislation, categorizing systems by risk level and imposing requirements on high-risk applications. Meanwhile, debates continue about the pace of development, with some calling for a moratorium on frontier AI research and others arguing that safety is better achieved through open development and collaboration. The next decade will likely define whether AI becomes humanity's greatest tool or most pressing existential risk.
""",

    "🌍 Climate Change": """
Climate change represents one of the most complex and urgent challenges facing humanity in the 21st century. The Intergovernmental Panel on Climate Change (IPCC) has consistently warned that global average temperatures have already risen by approximately 1.1 degrees Celsius above pre-industrial levels, primarily due to the burning of fossil fuels, deforestation, and industrial activities that release greenhouse gases into the atmosphere.

The consequences of warming are already visible across the planet. Arctic sea ice is declining at an accelerating rate, with summer minimums shrinking dramatically compared to historical averages. Glaciers in the Himalayas, Andes, and Alps are retreating, threatening the freshwater supplies of hundreds of millions of people who depend on glacial meltwater. Extreme weather events—hurricanes, floods, droughts, and wildfires—are becoming more frequent and intense, causing billions of dollars in damage annually and displacing communities.

Transitioning to a low-carbon economy requires unprecedented cooperation between governments, businesses, and civil society. Renewable energy technologies, particularly solar and wind power, have become dramatically cheaper over the past decade, making clean energy increasingly competitive with fossil fuels. Electric vehicles are gaining market share, and many countries have announced plans to phase out internal combustion engines. Carbon capture technologies, still in their infancy, offer potential for removing historical emissions from the atmosphere.

The Paris Agreement, signed by nearly 200 nations in 2015, set a goal of limiting warming to 1.5 degrees Celsius above pre-industrial levels. Achieving this target requires cutting global emissions roughly in half by 2030 and reaching net-zero by mid-century. Current national pledges fall far short of this trajectory, and vulnerable nations—particularly small island states and developing countries least responsible for historical emissions—face existential threats from rising seas and changing weather patterns regardless of future mitigation efforts.
""",

    "🧬 Gene Editing": """
CRISPR-Cas9 technology has revolutionized the field of genetic engineering since its development as a precise gene-editing tool in the early 2010s. Originally discovered as a bacterial immune defense mechanism, the system has been adapted by scientists to make targeted cuts in DNA sequences with unprecedented accuracy and ease. The Nobel Prize in Chemistry was awarded in 2020 to Jennifer Doudna and Emmanuelle Charpentier for their pioneering work in developing this transformative technology.

The medical applications of CRISPR are vast and rapidly expanding. Clinical trials are underway for conditions ranging from sickle cell disease and beta-thalassemia to certain forms of inherited blindness and various cancers. In 2023, the FDA approved the first CRISPR-based therapy, Casgevy, for sickle cell disease—a landmark moment that demonstrated the technology's potential to cure previously untreatable genetic conditions. Researchers are also exploring applications in HIV treatment, where CRISPR could theoretically excise the virus's genetic material from infected cells.

Beyond medicine, agricultural applications promise to address food security challenges. Scientists have developed disease-resistant crops, heat-tolerant varieties, and plants with improved nutritional profiles using CRISPR editing. Unlike traditional GMOs that introduce foreign DNA, many CRISPR modifications mimic changes that could occur naturally, raising questions about whether such crops should face the same regulatory scrutiny. Several CRISPR-edited crops have already received regulatory approval in the United States and Japan.

Ethical controversies surround certain applications of gene editing, particularly germline editing—modifications to embryos that would be inherited by future generations. In 2018, Chinese scientist He Jiankui shocked the world by announcing the birth of gene-edited babies, supposedly protected against HIV. His work was widely condemned, and he was sentenced to prison. International commissions have called for a moratorium on heritable genome editing until scientific, ethical, and societal questions can be adequately addressed, though enforcement mechanisms remain limited.
"""
}


# ── Build the Gradio interface ──────────────────────────────────────────────────
with gr.Blocks(
    theme=gr.themes.Soft(
        primary_hue="indigo",
        secondary_hue="blue",
        neutral_hue="slate",
        font=[gr.themes.GoogleFont("Inter"), "ui-sans-serif", "system-ui"],
    ),
    title="📰 Article Summarizer",
    css="""
        .main-header { text-align: center; padding: 20px 0 10px 0; }
        .main-header h1 { font-size: 2.4em; font-weight: 800; 
            background: linear-gradient(135deg, #6366f1, #3b82f6);
            -webkit-background-clip: text; -webkit-text-fill-color: transparent; }
        .stat-box { background: #f1f5f9; border-radius: 8px; padding: 12px; 
            border-left: 4px solid #6366f1; margin-top: 8px; }
        .footer { text-align: center; color: #64748b; font-size: 0.85em; padding: 16px 0 0 0; }
        #summarize-btn { background: linear-gradient(135deg, #6366f1, #3b82f6) !important;
            font-size: 1.1em !important; font-weight: 700 !important; }
    """
) as demo:

    gr.HTML("""
        <div class="main-header">
            <h1>📰 AI Article Summarizer</h1>
            <p style="color:#64748b; font-size:1.05em;">
                Powered by <strong>facebook/bart-large-cnn</strong> via HuggingFace Transformers
            </p>
        </div>
    """)

    with gr.Row():
        # ── Left column: input + controls ──────────────────────────────────────
        with gr.Column(scale=3):
            gr.Markdown("### 📝 Input Article")

            with gr.Row():
                sample_dropdown = gr.Dropdown(
                    choices=list(SAMPLE_ARTICLES.keys()),
                    label="Load a sample article",
                    value=None,
                    interactive=True,
                )
                load_btn = gr.Button("Load Sample", variant="secondary", size="sm")

            article_input = gr.Textbox(
                label="Paste your article here",
                placeholder="Paste a long article (at least 50 words) to summarize…",
                lines=14,
                max_lines=30,
            )

            word_count_display = gr.Markdown("*Word count: 0*")

            gr.Markdown("### ⚙️ Summary Controls")

            with gr.Row():
                max_length = gr.Slider(
                    minimum=50, maximum=500, value=150, step=10,
                    label="max_length — upper bound on summary tokens",
                    info="Higher = longer summary"
                )
                min_length = gr.Slider(
                    minimum=20, maximum=200, value=50, step=5,
                    label="min_length — lower bound on summary tokens",
                    info="Higher = avoids too-short summaries"
                )

            with gr.Row():
                length_penalty = gr.Slider(
                    minimum=0.5, maximum=3.0, value=1.0, step=0.1,
                    label="length_penalty",
                    info=">1 favors longer output, <1 favors shorter"
                )
                num_beams = gr.Slider(
                    minimum=1, maximum=8, value=4, step=1,
                    label="num_beams (beam search)",
                    info="More beams = higher quality but slower"
                )

            summarize_btn = gr.Button(
                "✨ Summarize Article", variant="primary",
                size="lg", elem_id="summarize-btn"
            )

        # ── Right column: output ────────────────────────────────────────────────
        with gr.Column(scale=2):
            gr.Markdown("### 📋 Generated Summary")
            summary_output = gr.Textbox(
                label="Summary",
                lines=10,
                max_lines=20,
                show_copy_button=True,
                interactive=False,
            )
            stats_output = gr.Markdown(elem_classes=["stat-box"])

    gr.HTML("<hr style='border-color:#e2e8f0; margin:16px 0;'>")

    # ── How it works accordion ─────────────────────────────────────────────────
    with gr.Accordion("ℹ️ How It Works & Parameter Guide", open=False):
        gr.Markdown("""
        ### Model: `facebook/bart-large-cnn`
        BART (Bidirectional and Auto-Regressive Transformer) was fine-tuned on the CNN/DailyMail 
        news summarization dataset. It uses an encoder-decoder architecture — the encoder reads 
        the full article, and the decoder generates a concise abstractive summary.

        ### Parameter Guide
        | Parameter | Effect | Recommended Range |
        |-----------|--------|-------------------|
        | `max_length` | Hard cap on output tokens | 100–200 for news, 200–400 for long articles |
        | `min_length` | Prevents overly short outputs | 30–80 |
        | `length_penalty` | Shapes length distribution | 1.0 neutral, 2.0 for longer, 0.7 for shorter |
        | `num_beams` | Beam search width (quality vs speed) | 4 is a good default; 1 = greedy |

        ### Tips
        - For **short articles** (200–500 words): `max_length=100`, `min_length=30`
        - For **long articles** (1000+ words): `max_length=200–300`, `min_length=60–80`
        - Increase `num_beams` to 6–8 for better quality on important summaries
        - Increase `length_penalty` to 2.0 if the summary feels too choppy
        """)

    gr.HTML("""
        <div class="footer">
            Built with 🤗 HuggingFace Transformers + Gradio &nbsp;|&nbsp;
            Model: <code>facebook/bart-large-cnn</code> &nbsp;|&nbsp;
            <a href="https://huggingface.co/facebook/bart-large-cnn" target="_blank">Model Card</a>
        </div>
    """)

    # ── Event handlers ─────────────────────────────────────────────────────────
    def load_sample(choice):
        if choice and choice in SAMPLE_ARTICLES:
            text = SAMPLE_ARTICLES[choice].strip()
            wc = len(text.split())
            return text, f"*Word count: {wc}*"
        return "", "*Word count: 0*"

    def update_word_count(text):
        wc = len(text.split()) if text else 0
        return f"*Word count: {wc}*"

    load_btn.click(fn=load_sample, inputs=[sample_dropdown],
                   outputs=[article_input, word_count_display])

    article_input.change(fn=update_word_count, inputs=[article_input],
                         outputs=[word_count_display])

    summarize_btn.click(
        fn=summarize_article,
        inputs=[article_input, max_length, min_length, length_penalty, num_beams],
        outputs=[summary_output, stats_output],
        show_progress=True,
    )

    # Allow Enter key on textbox to trigger summarization
    article_input.submit(
        fn=summarize_article,
        inputs=[article_input, max_length, min_length, length_penalty, num_beams],
        outputs=[summary_output, stats_output],
    )


if __name__ == "__main__":
    demo.launch(share=False)
