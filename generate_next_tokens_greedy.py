
from setup_imports import *
device = t.device(
    "mps" if t.backends.mps.is_available() else "cuda" if t.cuda.is_available() else "cpu"
)
print(f"Using device: {device} \n")
model_names = ["gpt2-small", "gpt2-medium", "gpt2-large", "gpt2-xl"]

#%%
for model_name in model_names:
    model = HookedTransformer.from_pretrained(model_name, device=device, fold_ln=True)
    # Lets get the top 5 predicttion strings to complete
    # the reference_text above

    reference_text = "Chapter ONE: THE BOY WHO"
    text = reference_text
    tokens = model.to_tokens(text, prepend_bos=False).to(device)

    #Get the first next token prediction
    logits = model(tokens)
    next_token_id = logits[0, -1].topk(5).indices
    next_char = model.tokenizer.batch_decode(next_token_id.cpu().tolist())
    print("** [*] Predictions for model ", model.__class__.__name__)

    # for each of the top 5 predicted tokens, we will generate text until 
    # we hit a newline character, and print the generated text

    # t.no_grad() is a context manager that disables gradient calculation, 
    # which is useful for inference to save memory and computations. 
    with t.inference_mode():
        for each_token,each_token_id in list(zip(next_char,next_token_id.tolist())):
            tokens = model.to_tokens(reference_text, prepend_bos=False).to(device)
            tokens = t.cat([tokens, model.to_tokens(each_token,prepend_bos=False).to(device)], dim=-1)
            tokens_per = tokens
            for _ in tqdm(range(100)):
                logits = model(tokens_per)
                next_token_id = logits[0, -1].argmax(dim=-1)
                next_char = model.tokenizer.decode([next_token_id.item()])
                if "\n" in next_char:
                    break
                tokens_per = t.cat([tokens_per, (next_token_id.unsqueeze(0).unsqueeze(0)).to(device)], dim=-1)

            text = model.tokenizer.decode(tokens_per[0].tolist())
            print(f'{text}\n')
    
    print("\n\n\n")

    # Free GPU memory before loading next model
    del model
    t.cuda.empty_cache()