import os, re
import streamlit as st
import streamlit.components.v1 as components
from huggingface_hub import InferenceClient

QWEN = ["Qwen/Qwen3-4B-Instruct-2507", "Qwen/Qwen3-8B", "Qwen/Qwen3-32B"]
# Free chat models that are downloaded and run on the app server.
FREE_CHAT = {
    "Free: Qwen3 0.6B": "Qwen/Qwen3-0.6B",
    "Free: Qwen2.5 0.5B": "Qwen/Qwen2.5-0.5B-Instruct",
    "Free: SmolLM2 360M": "HuggingFaceTB/SmolLM2-360M-Instruct",
    "Free: SmolLM2 135M": "HuggingFaceTB/SmolLM2-135M-Instruct",
    "Free: TinyLlama 1.1B": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    "Big PC only: SmolLM3 3B": "HuggingFaceTB/SmolLM3-3B",
}
MODELS = {
    **FREE_CHAT,
    "Qwen3 chat": None,
    "mDeBERTa Q&A": "timpal0l/mdeberta-v3-base-squad2",
    "BERT Medium Q&A": "mrm8488/bert-medium-finetuned-squadv2",
    "BART Q&A": "valhalla/bart-large-finetuned-squadv1",
    "ViT5 (Vietnamese)": "VietAI/vit5-base",
}
st.set_page_config(page_title="SeaShell Chat", page_icon="🐚")
st.markdown("<style>[data-stale='true']{opacity:1!important}.block-container{padding:3rem 1rem 1rem;max-width:820px}</style>", unsafe_allow_html=True)
shell = components.declare_component("seashell", path=os.path.join(os.path.dirname(os.path.abspath(__file__)), "component"))
state = st.session_state
state.setdefault("history", [])
state.setdefault("reply_id", "")

name = st.sidebar.selectbox("AI model", list(MODELS))
context = st.sidebar.text_area("Source text (needed for Q&A and ViT5)", max_chars=12000)
typed = st.sidebar.text_input("Hugging Face token", type="password", help="Leave empty if HF_TOKEN is set in Secrets.")
if st.sidebar.button("Clear conversation"):
    state.history = []


@st.cache_resource(max_entries=1, show_spinner=False)
def load(model_id, kind):
    # Runs on the app server. Only one is kept in memory at a time.
    from transformers import AutoTokenizer, AutoModelForQuestionAnswering, AutoModelForSeq2SeqLM, AutoModelForCausalLM
    cls = {"seq": AutoModelForSeq2SeqLM, "qa": AutoModelForQuestionAnswering, "chat": AutoModelForCausalLM}[kind]
    return AutoTokenizer.from_pretrained(model_id), cls.from_pretrained(model_id).eval()


def local(question):
    import torch
    model_id = MODELS[name]
    if name.startswith("ViT5"):
        tok, model = load(model_id, "seq")
        x = tok(context, return_tensors="pt", truncation=True, max_length=1024)
        with torch.no_grad():
            out = model.generate(**x, max_new_tokens=200)
        return tok.decode(out[0], skip_special_tokens=True)
    tok, model = load(model_id, "qa")
    x = tok(question, context, return_tensors="pt", truncation="only_second", max_length=512)
    with torch.no_grad():
        out = model(**x)
    # Best span inside the source text, at most 60 tokens long.
    inside = torch.tensor([s == 1 for s in x.sequence_ids(0)])
    score = out.start_logits[0][:, None] + out.end_logits[0][None, :]
    valid = torch.ones_like(score).triu().tril(60).bool() & inside[:, None] & inside[None, :]
    i, j = divmod(int(score.masked_fill(~valid, -1e9).argmax()), score.shape[1])
    return tok.decode(x.input_ids[0][i:j + 1], skip_special_tokens=True).strip()


def local_chat(messages, model_id="Qwen/Qwen3-0.6B"):
    # Free fallback: a small Qwen3 that runs on the app server, with no inference credit.
    import torch
    tok, model = load(model_id, "chat")
    x = tok.apply_chat_template(messages, add_generation_prompt=True, enable_thinking=False,
                                return_tensors="pt", return_dict=True)
    with torch.no_grad():
        out = model.generate(**x, max_new_tokens=250)
    return tok.decode(out[0][x["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def get_token():
    token = typed or os.environ.get("HF_TOKEN")
    if token:
        return token
    try:
        return st.secrets["HF_TOKEN"]
    except Exception:
        return None


def qa(question):
    # Try the hosted provider first, then run the model on this server.
    token = get_token()
    if token:
        try:
            client = InferenceClient(provider="hf-inference", api_key=token, timeout=60)
            return client.question_answering(question=question, context=context, model=MODELS[name]).answer
        except Exception as exc:
            print("Provider failed, running locally:", type(exc).__name__, getattr(getattr(exc, "response", None), "status_code", ""))
    return local(question)


def qwen(question):
    token = get_token()
    prompt = f"Reference text:\n{context}\n\nQuestion: {question}" if context else question
    messages = [*state.history[-10:], {"role": "user", "content": prompt}]
    if not token:
        return local_chat(messages)
    client = InferenceClient(provider="auto", api_key=token, timeout=60)
    for model_id in QWEN:
        try:
            r = client.chat_completion(model=model_id, messages=messages, max_tokens=1200)
            text = re.sub(r"<think>.*?(</think>|$)", "", r.choices[0].message.content or "", flags=re.S).strip()
            if text:
                return text
        except Exception as exc:
            error = f"{type(exc).__name__} {getattr(getattr(exc, 'response', None), 'status_code', '')}"
    return local_chat(messages)


def explain(exc):
    status = getattr(getattr(exc, "response", None), "status_code", "no status")
    message = re.sub(r"hf_\w+", "hf_***", str(exc))  # hide any token
    return f"{type(exc).__name__} | {status} | {message[:600]}"


if st.sidebar.button("Test connections"):
    token = get_token()
    if not token:
        st.sidebar.error("No token found.")
    else:
        hello = [{"role": "user", "content": "Hello"}]
        tests = {m: ("auto", m) for m in QWEN}
        tests.update({m: ("hf-inference", m) for k, m in MODELS.items() if "Q&A" in k})
        for label, (provider, model_id) in tests.items():
            try:
                client = InferenceClient(provider=provider, api_key=token, timeout=60)
                if provider == "auto":
                    client.chat_completion(model=model_id, messages=hello, max_tokens=5)
                else:
                    client.question_answering(question="Where does Sara live?",
                                              context="Sara lives in Karachi.", model=model_id)
                st.sidebar.success(f"{label}: works")
            except Exception as exc:
                st.sidebar.error(f"{label}: {explain(exc)}")
                print(label, explain(exc))


value = shell(history=state.history, reply_id=state.reply_id, key="shell", default=None)
if value and value["id"] != state.reply_id:
    question = value["text"]
    try:
        if "SmolLM3" in name and not os.environ.get("ALLOW_LARGE_MODEL"):
            answer = "SmolLM3 3B is too large for this server. Please choose another free model."
        elif name in FREE_CHAT:
            prompt = f"Reference text:\n{context}\n\nQuestion: {question}" if context else question
            answer = local_chat([*state.history[-6:], {"role": "user", "content": prompt}], FREE_CHAT[name])
        elif name == "Qwen3 chat":
            answer = qwen(question)
        elif not context.strip():
            answer = "Paste source text in the sidebar first, then ask again."
        else:
            answer = (local if name.startswith("ViT5") else qa)(question) or "I found no answer in the source text."
    except Exception as exc:
        import traceback; traceback.print_exc()
        answer = f"That model failed to run ({type(exc).__name__}). Try Qwen3 chat."
    state.history += [{"role": "user", "content": question}, {"role": "assistant", "content": answer}]
    state.reply_id = value["id"]
    st.rerun()
