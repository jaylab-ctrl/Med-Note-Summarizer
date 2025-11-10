import pandas as pd
from transformers import T5ForConditionalGeneration, T5Tokenizer
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
import time
import nltk
import torch
from peft import LoraConfig, get_peft_model, TaskType

torch.cuda.empty_cache()

model_name = "t5-small"
model = T5ForConditionalGeneration.from_pretrained(model_name).to('cuda')
tokenizer = T5Tokenizer.from_pretrained(model_name)

# implementing lora
lora_config = LoraConfig(r=8, lora_alpha=16, lora_dropout=0.1, target_modules=["q","k","v","o"], task_type=TaskType.SEQ_2_SEQ_LM)
model = get_peft_model(model, lora_config).to('cuda')

og_med_data = pd.read_json("hf://datasets/ncbi/Open-Patients/Open-Patients.jsonl", lines=True)
og_med_data.head()
og_med_data_subset = og_med_data.iloc[0:30000,:]

def generate_t5_summary_batch(texts, batch_size=4, max_input_length=512, max_output_length=150):
    summaries = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i+batch_size]
        inputs = tokenizer(batch, truncation=True, padding=True, max_length=max_input_length, return_tensors="pt").to("cuda")
        outputs = model.generate(inputs["input_ids"], max_length=max_output_length, num_beams=4, early_stopping=True)
        decoded_batch = tokenizer.batch_decode(outputs, skip_special_tokens=True)
        summaries.extend(decoded_batch)
    return summaries

def tokenize_texts(texts):
    return [" ".join(nltk.word_tokenize(text.lower())) for text in texts]

descriptions = og_med_data_subset["description"].tolist()

def calculate_sentence_bleu(reference, generated):
    smoothing_function = SmoothingFunction().method1
    scores = [
        sentence_bleu([nltk.word_tokenize(ref)], nltk.word_tokenize(gen), smoothing_function=smoothing_function)
        for ref, gen in zip(reference, generated)
    ]
    return sum(scores) / len(scores)

start_time = time.time()
t5_summaries = generate_t5_summary_batch(descriptions, batch_size=2)
t5_time = time.time() - start_time

reference_tokenized = tokenize_texts(descriptions)
generated_tokenized = tokenize_texts(t5_summaries)

sentence_bleu_score = calculate_sentence_bleu(reference_tokenized, generated_tokenized)

print(f"t5 Summary Generation Metrics:")
print(f"  Time taken: {t5_time:.2f} seconds")
print(f"  Sentence-Level BLEU Score: {sentence_bleu_score:.4f}")

avg_rouge1, avg_rouge2, avg_rougeL = og_med_data_subset[['rouge1', 'rouge2', 'rougeL']].mean()

print(f"Average Test Rouge1 Score: {avg_rouge1:.4f}")
print(f"Average Test Rouge2 Score: {avg_rouge2:.4f}")
print(f"Average Test RougeL Score: {avg_rougeL:.4f}")
#%%
for ref, gen in zip(reference_tokenized[:5], generated_tokenized[:5]):
    print("\\n---")
    print(f"Reference: {ref}")
    print(f"Generated: {gen}")