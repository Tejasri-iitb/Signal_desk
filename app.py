
import torch
import gradio as gr
from transformers import AutoTokenizer, AutoModelForSequenceClassification

MODEL_NAME = "TejasriVanaparthi/signal-desk-distilbert"

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
model.eval()

def predict_category(abstract):

    if not abstract or not abstract.strip():
        return {}

    inputs = tokenizer(
        abstract,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=256
    )

    inputs = {
        key: value.to(device)
        for key, value in inputs.items()
    }

    with torch.no_grad():
        outputs = model(**inputs)
        probabilities = torch.softmax(outputs.logits, dim=1)[0]

    top_values, top_indices = torch.topk(probabilities, k=3)

    results = {}

    for value, index in zip(top_values, top_indices):
        label = model.config.id2label[index.item()]
        results[label] = float(value.item())

    return results


demo = gr.Interface(
    fn=predict_category,
    inputs=gr.Textbox(
        lines=10,
        label="Research Abstract",
        placeholder="Paste a research abstract here..."
    ),
    outputs=gr.Label(num_top_classes=3),
    title="The Signal Desk",
    description="Predict the primary arXiv category of a research abstract."
)

demo.launch()
