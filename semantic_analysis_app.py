"""
Semantic Analysis Web Application

Features:
- Word Sense Disambiguation (WSD) with Lesk, POS-aware Lesk, and BERT similarity
- Lightweight Semantic Role Labeling (SRL) with spaCy dependency parsing
"""

from __future__ import annotations

import os

import nltk
import numpy as np
import pandas as pd
import spacy
import streamlit as st
import torch
from nltk.corpus import wordnet as wn
from nltk.wsd import lesk
from sklearn.metrics.pairwise import cosine_similarity
from spacy import displacy
from transformers import BertModel, BertTokenizer


os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


st.set_page_config(
    page_title="语义分析系统 - WSD & SRL",
    page_icon="🔎",
    layout="wide",
)


st.markdown(
    """
    <style>
        .main-header {
            font-size: 28px;
            font-weight: 700;
            color: #1E88E5;
            margin-bottom: 20px;
        }
        .section-header {
            font-size: 18px;
            font-weight: 700;
            color: #2E7D32;
            margin-top: 15px;
            margin-bottom: 10px;
        }
        .result-card {
            background-color: #f6f8fa;
            border: 1px solid #e5e7eb;
            padding: 15px;
            border-radius: 8px;
            margin-bottom: 15px;
        }
        .highlight {
            background-color: #FFF3E0;
            padding: 2px 6px;
            border-radius: 4px;
            font-weight: 700;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner=False)
def ensure_nltk_data() -> None:
    """Download required NLTK corpora into Streamlit's writable runtime cache."""
    required_resources = {
        "corpora/wordnet": "wordnet",
        "corpora/omw-1.4": "omw-1.4",
        "tokenizers/punkt": "punkt",
    }
    for resource_path, package_name in required_resources.items():
        try:
            nltk.data.find(resource_path)
        except LookupError:
            nltk.download(package_name, quiet=True)


@st.cache_resource(show_spinner="正在加载 spaCy 模型...")
def load_spacy_model():
    return spacy.load("en_core_web_sm")


@st.cache_resource(show_spinner="正在加载 BERT 模型，首次启动可能需要一点时间...")
def load_bert_model():
    tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
    model = BertModel.from_pretrained("bert-base-uncased")
    model.eval()
    return tokenizer, model


ensure_nltk_data()
nlp = load_spacy_model()
bert_tokenizer, bert_model = load_bert_model()


def get_bert_embedding(sentence: str, target_word: str):
    """Extract the contextual BERT embedding for a target word in a sentence."""
    inputs = bert_tokenizer(
        sentence,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=512,
    )

    with torch.no_grad():
        outputs = bert_model(**inputs)

    hidden_states = outputs.last_hidden_state[0]
    tokens = bert_tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])
    target_word = target_word.lower()
    target_indices = []

    for index, token in enumerate(tokens):
        clean_token = token.replace("##", "").lower()
        if clean_token == target_word or target_word in clean_token or clean_token in target_word:
            target_indices.append(index)

    if not target_indices:
        return None, tokens, hidden_states.numpy()

    target_embeddings = hidden_states[target_indices]
    word_embedding = torch.mean(target_embeddings, dim=0).numpy()
    return word_embedding, tokens, hidden_states.numpy()


def calculate_cosine_similarity(vec1: np.ndarray, vec2: np.ndarray) -> float:
    return float(cosine_similarity(vec1.reshape(1, -1), vec2.reshape(1, -1))[0][0])


def pos_to_wn_pos(pos_tag: str | None):
    pos_map = {
        "NOUN": wn.NOUN,
        "VERB": wn.VERB,
        "ADJ": wn.ADJ,
        "ADV": wn.ADV,
    }
    return pos_map.get(pos_tag)


def lesk_with_pos(sentence: str, word: str, pos: str | None = None):
    """Run Lesk with a WordNet POS filter when spaCy can infer one."""
    wn_pos = pos_to_wn_pos(pos)
    synsets = wn.synsets(word, pos=wn_pos) if wn_pos else wn.synsets(word)

    if not synsets:
        return None, []

    result = lesk(sentence.split(), word, pos=wn_pos) if wn_pos else lesk(sentence.split(), word)
    return result, synsets


def simbow_wn_lesk(sentence: str, word: str, tokenizer: BertTokenizer, model: BertModel):
    """Compare the target-word context embedding with each WordNet definition embedding."""
    synsets = wn.synsets(word)
    if not synsets:
        return None, []

    target_emb, _, _ = get_bert_embedding(sentence, word)
    if target_emb is None:
        return None, synsets

    best_synset = None
    best_score = -1.0

    for synset in synsets:
        examples = " ".join(synset.examples())
        definition_context = f"{synset.definition()} {examples}".strip()
        if not definition_context:
            continue

        inputs = tokenizer(
            definition_context,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=128,
        )
        with torch.no_grad():
            outputs = model(**inputs)

        definition_emb = outputs.last_hidden_state[0, 0, :].numpy()
        score = calculate_cosine_similarity(target_emb, definition_emb)

        if score > best_score:
            best_score = score
            best_synset = synset

    return best_synset, synsets


def find_target_pos(doc, target_word: str) -> str | None:
    for token in doc:
        if token.text.lower() == target_word.lower():
            return token.pos_
    return None


def get_expected_bank_synset(synsets):
    for synset in synsets:
        definition = synset.definition().lower()
        if "financial institution" in definition or "depository" in synset.name():
            return synset
    return None


def wsd_tab() -> None:
    st.markdown('<p class="main-header">词义消歧 (Word Sense Disambiguation)</p>', unsafe_allow_html=True)
    st.markdown("---")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### 输入 (Input)")
        sentence1 = st.text_input(
            "句子 1（包含目标多义词）",
            value="I went to the bank to deposit my money.",
            help="输入包含目标多义词的英文句子。",
        )
        target_word = st.text_input(
            "目标词 (Target Word)",
            value="bank",
            help="需要进行词义消歧的英文单词。",
        )

    with col2:
        st.markdown("### 对比句子 (Comparison)")
        sentence2 = st.text_input(
            "句子 2（同一词的不同语境）",
            value="I sat by the river bank.",
            help="用于比较同一目标词在不同上下文中的 BERT 表示。",
        )

    if not st.button("执行词义消歧 (Run WSD)", type="primary", use_container_width=True):
        return

    if not target_word or not sentence1 or not sentence2:
        st.warning("请填写所有输入字段。")
        return

    doc1 = nlp(sentence1)
    target_pos = find_target_pos(doc1, target_word)
    synsets = wn.synsets(target_word)

    st.markdown("---")
    st.markdown("## 1. 标准 Lesk 算法 (Baseline Lesk)")
    lesk_result = None
    try:
        lesk_result = lesk(sentence1.split(), target_word)
        if lesk_result:
            st.markdown(f"**预测词义:** `{lesk_result.name()}`")
            st.markdown(f"**定义:** {lesk_result.definition()}")
        else:
            st.info("Lesk 算法未能找到合适的词义。")
    except Exception as exc:
        st.error(f"Lesk 算法错误: {exc}")

    st.markdown("---")
    st.markdown("## 2. POS 感知 Lesk 算法 (POS-aware Lesk)")
    pos_lesk_result = None
    try:
        pos_lesk_result, pos_synsets = lesk_with_pos(sentence1, target_word, target_pos)
        if target_pos:
            st.markdown(f"**目标词词性 (POS):** `{target_pos}`")

        if pos_lesk_result:
            st.markdown(f"**预测词义:** `{pos_lesk_result.name()}`")
            st.markdown(f"**定义:** {pos_lesk_result.definition()}")
        else:
            st.info("POS-aware Lesk 未能找到合适的词义。")

        st.markdown("**候选词义 (Top senses):**")
        for synset in (pos_synsets or synsets)[:8]:
            marker = ">>" if pos_lesk_result and synset.name() == pos_lesk_result.name() else "-"
            st.markdown(f"{marker} `{synset.name()}`: {synset.definition()}")
    except Exception as exc:
        st.error(f"POS-aware Lesk 错误: {exc}")

    st.markdown("---")
    st.markdown("## 3. BERT 定义相似度消歧 (BERT Definition Similarity)")
    st.markdown(
        "将目标词在句子中的上下文向量与 WordNet 各词义定义的 BERT 向量进行余弦相似度比较，"
        "选择相似度最高的词义。"
    )

    simbow_result = None
    try:
        simbow_result, _ = simbow_wn_lesk(sentence1, target_word, bert_tokenizer, bert_model)
        if simbow_result:
            st.markdown(f"**预测词义:** `{simbow_result.name()}`")
            st.markdown(f"**定义:** {simbow_result.definition()}")

            context_words = [
                token.text
                for token in doc1
                if token.pos_ in {"NOUN", "VERB", "ADJ"} and token.text.lower() != target_word.lower()
            ]
            st.markdown("**句子中的关键上下文词:**")
            st.write(", ".join(context_words[:10]) or "-")
        else:
            st.info("BERT 相似度方法未能找到合适的词义。")
    except Exception as exc:
        st.error(f"BERT 相似度消歧错误: {exc}")

    st.markdown("---")
    st.markdown("## 4. 方法对比 (Method Comparison)")
    correct_synset = get_expected_bank_synset(synsets) if target_word.lower() == "bank" else None
    comparison_data = []
    for method_name, predicted in [
        ("标准 Lesk", lesk_result),
        ("POS 感知 Lesk", pos_lesk_result),
        ("BERT 相似度", simbow_result),
    ]:
        if not predicted:
            continue
        comparison_data.append(
            {
                "方法": method_name,
                "预测词义": predicted.name(),
                "预测定义": predicted.definition(),
                "是否匹配示例答案": (
                    "YES" if correct_synset and predicted.name() == correct_synset.name() else "-"
                ),
            }
        )

    if comparison_data:
        st.dataframe(pd.DataFrame(comparison_data), use_container_width=True)
    if correct_synset:
        st.success(f"示例句中 bank 的参考答案: `{correct_synset.name()}` - {correct_synset.definition()}")

    st.markdown("---")
    st.markdown("## 5. BERT 上下文向量与余弦相似度")
    try:
        emb1, _, _ = get_bert_embedding(sentence1, target_word)
        emb2, _, _ = get_bert_embedding(sentence2, target_word)

        if emb1 is None or emb2 is None:
            st.warning("未能在两个句子中定位目标词，请检查输入。")
            return

        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown(f"**句子 1 中 `{target_word}` 的嵌入**")
            st.write(f"维度: `{emb1.shape}`")
            st.write(f"向量前 10 维: `{emb1[:10].round(4)}`")

        with col_b:
            st.markdown(f"**句子 2 中 `{target_word}` 的嵌入**")
            st.write(f"维度: `{emb2.shape}`")
            st.write(f"向量前 10 维: `{emb2[:10].round(4)}`")

        similarity = calculate_cosine_similarity(emb1, emb2)
        if similarity > 0.9:
            interpretation = "两个上下文非常相似"
            color = "#2E7D32"
        elif similarity > 0.7:
            interpretation = "两个上下文中等相似"
            color = "#F57C00"
        elif similarity > 0.5:
            interpretation = "两个上下文有明显差异"
            color = "#E64A19"
        else:
            interpretation = "两个上下文明显不同"
            color = "#C62828"

        st.markdown(
            f"""
            <div class="result-card">
                <h3>余弦相似度: <span class="highlight">{similarity:.4f}</span></h3>
                <p style="color: {color}; font-weight: 700;">{interpretation}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.info("余弦相似度反映两个上下文表示的接近程度；真正的词义预测需要与候选词义定义进一步匹配。")
    except Exception as exc:
        st.error(f"BERT 处理错误: {exc}")


def srl_tab() -> None:
    st.markdown('<p class="main-header">语义角色标注 (Semantic Role Labeling)</p>', unsafe_allow_html=True)
    st.markdown("---")

    st.markdown("### 输入句子 (Input Sentence)")
    sentence = st.text_input(
        "输入要分析的英文句子",
        value="Apple is manufacturing new smartphones in China this year.",
        help="输入英文句子进行语义角色分析。",
    )

    if not st.button("执行 SRL 提取 (Extract SRL)", type="primary", use_container_width=True):
        return

    if not sentence:
        st.warning("请输入句子。")
        return

    doc = nlp(sentence)
    predicate_token = next((token for token in doc if token.dep_ == "ROOT"), None)
    if predicate_token is None:
        predicate_token = next((token for token in doc if token.pos_ == "VERB"), None)

    roles = {
        "A0": {"text": "", "description": "施事者 (Agent)"},
        "V": {"text": predicate_token.text if predicate_token else "", "description": "谓词 (Predicate)"},
        "A1": {"text": "", "description": "受事者 (Patient)"},
        "AM-LOC": {"text": "", "description": "地点修饰语 (Location)"},
        "AM-TMP": {"text": "", "description": "时间修饰语 (Time)"},
    }

    for token in doc:
        if token.dep_ == "nsubj" and (predicate_token is None or token.head == predicate_token):
            roles["A0"]["text"] = " ".join(child.text for child in token.subtree)
            break

    for token in doc:
        if token.dep_ in {"dobj", "obj", "attr"} and (predicate_token is None or token.head == predicate_token):
            roles["A1"]["text"] = " ".join(child.text for child in token.subtree)
            break

    location_prepositions = {"in", "at", "by", "on", "near", "under", "over", "inside", "outside"}
    locations = []
    for token in doc:
        if token.dep_ == "prep" and token.text.lower() in location_prepositions:
            locations.append(" ".join(child.text for child in token.subtree))
    roles["AM-LOC"]["text"] = ", ".join(locations)

    times = [ent.text for ent in doc.ents if ent.label_ in {"DATE", "TIME"}]
    time_markers = {"this", "last", "next", "today", "yesterday", "tomorrow"}
    for token in doc:
        if token.dep_ == "npadvmod" and any(marker in token.text.lower() for marker in time_markers):
            times.append(" ".join(child.text for child in token.subtree))
    roles["AM-TMP"]["text"] = ", ".join(dict.fromkeys(times))

    st.markdown("---")
    st.markdown('<p class="section-header">语义角色结构 (Semantic Role Structure)</p>', unsafe_allow_html=True)
    table_rows = [
        {"角色 (Role)": role, "文本 (Text)": info["text"] or "-", "描述 (Description)": info["description"]}
        for role, info in roles.items()
    ]
    st.dataframe(pd.DataFrame(table_rows), use_container_width=True, hide_index=True)

    st.markdown("---")
    st.markdown('<p class="section-header">依存关系详情 (Dependency Details)</p>', unsafe_allow_html=True)
    dep_info = [
        {
            "Token": token.text,
            "POS": token.pos_,
            "Dep": token.dep_,
            "Head": token.head.text,
            "Entity": token.ent_type_ or "-",
        }
        for token in doc
    ]
    st.dataframe(pd.DataFrame(dep_info), use_container_width=True, hide_index=True)

    st.markdown("---")
    st.markdown('<p class="section-header">依存句法图 (Dependency Parse Tree)</p>', unsafe_allow_html=True)
    svg = displacy.render(doc, style="dep", options={"distance": 100}, page=False)
    st.markdown(f'<div style="overflow-x: auto;">{svg}</div>', unsafe_allow_html=True)
    st.caption("箭头表示依存关系，标签表示依存关系类型。")


def main() -> None:
    st.title("🔎 语义分析系统 | Semantic Analysis System")
    tab1, tab2 = st.tabs(["📘 词义消歧 (WSD)", "🏷️ 语义角色标注 (SRL)"])

    with tab1:
        wsd_tab()

    with tab2:
        srl_tab()

    st.markdown("---")
    st.markdown(
        "<p style='text-align: center; color: gray;'>"
        "Built with Streamlit | NLTK | spaCy | Hugging Face Transformers"
        "</p>",
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
